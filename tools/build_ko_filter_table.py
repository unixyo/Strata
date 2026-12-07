#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build compact 2-byte-per-token Eke-Hive Korean code-switching filter table for Strata.

Classifies every token in the serving tokenizer using the exact Eke-Hive 2-stage rules
(unconditional multi-ideograph/kana, kor single-ideograph/other-script/han-lead, glue Latin
pieces, eng lowercase/function/derivational English words + 1-byte streaming context class).

Binary format ("KOFT" v1, little-endian):
  header (32 bytes):
    0..4   : b"KOFT"
    4..8   : version (uint32 = 1)
    8..12  : vocab_size (uint32, padded to --vocab-size if larger than len(tok))
    12..16 : flags (uint32 = 0)
    16..20 : uncond_count (uint32)
    20..24 : kor_count (uint32)
    24..28 : glue_count (uint32)
    28..32 : eng_count (uint32)
  body (2 * vocab_size bytes):
    list_mask[vocab_size] : uint8 (bit0=uncond, bit1=kor, bit2=glue, bit3=eng)
    ctx_class[vocab_size] : uint8 (Eke-Hive token_mask.h context class bits)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import unicodedata
from pathlib import Path

HAN = [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F)]
KANA = [(0x3040, 0x309F), (0x30A0, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)]
HANGUL = (0xAC00, 0xD7A3)
RESET = set("\n\r([{<「『“‘\"':=：|（【《〈［〔→⇒➜➔►▶`")
_NOT_OTHER = (
    (0x0370, 0x03FF), (0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F),
    (0xD7B0, 0xD7FF), (0x1E00, 0x1EFF), (0xFF00, 0xFFEF), (0x1D00, 0x1DBF),
    (0x2070, 0x209F), (0x2100, 0x214F), (0x1D400, 0x1D7FF),
)
LEAD_HAN = (0xE4, 0xE9)
OPENERS = "([{（［【《〈「『〔“"
CLOSERS = ")]}）］】》〉」』〕”"

EXT_KEEP = {
    "pdf", "txt", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "hwp", "hwpx", "jpg", "jpeg", "png", "gif",
    "svg", "bmp", "webp", "heic", "mp", "mov", "avi", "mkv", "wav", "zip", "rar", "tar", "gz", "csv", "tsv",
    "json", "xml", "html", "htm", "css", "js", "ts", "jsx", "tsx", "py", "md", "sh", "sql", "yaml", "yml",
    "toml", "ini", "log", "exe", "apk", "ipa", "dmg", "iso", "com", "net", "org", "kr", "co", "io", "ai",
    "dev", "app", "edu", "gov", "go", "rs", "rb", "cc", "hs", "kt", "pl", "db", "so", "id", "me", "tv", "us",
    "uk", "jp", "cn", "de", "fr",
}
GLUE_PUNCT = "-._/,~·"

ENG_KEEP = {
    "kcal", "cal", "kwh", "ppm", "ppb", "rpm", "fps", "mph", "kph", "bps", "kbps", "mbps", "gbps", "dpi",
    "ppi", "lux", "mol",
}
ENG_FUNC = set(
    """the and but for nor yet not with from into onto upon over under about above below after before between among through during
without within against across along around behind beside beyond despite except inside outside toward towards until unless since because although
though whereas while when whenever where wherever whether which whoever whom whose what whatever why how however therefore thus hence moreover
furthermore nevertheless nonetheless otherwise meanwhile instead indeed anyway besides also just only even still already always never often
sometimes usually perhaps maybe probably really very quite rather too much many more most less least few several some any every each both either
neither none all such same other another this that these those there here then than now soon later again once twice ever almost enough
you your yours yourself they them their theirs themselves she her hers herself his him himself its itself our ours ourselves myself
who are was were been being have has had having does did doing done should would could might must shall cannot
someone somebody something anyone anybody anything everyone everybody everything nobody nothing nowhere somewhere anywhere everywhere
basically actually especially generally typically simply certainly definitely obviously clearly exactly really finally recently
currently eventually suddenly quickly slowly easily hardly nearly mostly mainly partly fully highly deeply truly totally completely
lots yes yeah okay sure""".split()
)
ENG_SUFFIX_ADV = ("ally", "ably", "ibly", "ously", "ively", "ently", "antly", "ingly", "edly")
ENG_SUFFIX = ("tion", "sion", "ment", "ness", "ful", "less", "ous", "ive", "able", "ible", "ity", "ance", "ence", "ing")
ENG_NAMES = {
    "beijing", "nanjing", "chongqing", "sterling", "fleming", "browning", "hawking", "darjeeling", "kipling",
    "pershing", "spalding", "wyoming", "reading", "manning", "harding", "downing", "keating", "activision",
    "progressive", "renaissance", "perseverance", "jinping", "lansing", "rowling",
}

BIT_UNCOND = 1
BIT_KOR = 2
BIT_GLUE = 4
BIT_ENG = 8


def _in(c: str, ranges) -> bool:
    o = ord(c)
    return any(a <= o <= b for a, b in ranges)


def classify(text: str, single: bool = False):
    if not text or "\ufffd" in text:
        return None
    if any(_in(c, KANA) for c in text):
        return "kana"
    core = [c for c in text if not c.isspace()]
    if len(core) >= 2 and all(_in(c, HAN) for c in core):
        return "han"
    if single and any(_in(c, HAN) for c in core):
        return "han1"
    return None


def is_hangul(c: str) -> bool:
    return HANGUL[0] <= ord(c) <= HANGUL[1]


def is_latin(c: str) -> bool:
    o = ord(c)
    return c.isalpha() and (o < 0x80 or 0xC0 <= o <= 0x24F or 0x1E00 <= o <= 0x1EFF)


def other_script(c: str) -> bool:
    o = ord(c)
    if not c.isalpha() or o < 0x0370 or _in(c, HAN) or _in(c, KANA) or is_hangul(c):
        return False
    return not any(a <= o <= b for a, b in _NOT_OTHER)


def context_class(text: str, han_lead: bool = False) -> int:
    st, han, latin, depth, close, line = 0, False, False, 0, False, False
    fence = "```" in text
    quote_only = False
    for c in list(text) + (["\u4e00"] if han_lead else []):
        if c == "\ufffd":
            continue
        if c in "\n\r":
            line = True
        if c in CLOSERS:
            if depth > 0:
                depth -= 1
            else:
                close, st, han, latin, quote_only = True, 0, False, False, False
            continue
        if c in OPENERS:
            depth += 1
        if is_hangul(c):
            st, latin, quote_only = 1, False, False
        elif _in(c, KANA) or other_script(c):
            st, quote_only = 3, False
        elif _in(c, HAN):
            if st == 2:
                st, quote_only = 3, False
            elif st == 0:
                han = True
        elif c in RESET:
            if st != 3:
                if c == '"' and not line and st != 2:
                    st, quote_only = 2, True
                else:
                    st, quote_only = 2, False
        elif is_latin(c) or (c.isascii() and c.isdigit()):
            latin = True
    if fence:
        return 2 | 8 | (16 if latin else 0) | (128 if line else 0)
    b2 = 4 if ((st == 1 and text and is_hangul(text[-1]) and not han_lead) or (st == 2 and quote_only)) else 0
    b3 = 8 if (st == 0 and han) else 0
    return st | b2 | b3 | (16 if latin else 0) | (32 if depth > 0 else 0) | (64 if close else 0) | (128 if line else 0)


def _latin_text(text: str) -> bool:
    return bool(text) and all(c.isascii() or is_latin(c) for c in text)


def glue_piece(text: str) -> bool:
    if len(text) < 2 or not _latin_text(text):
        return False
    if text[0] in GLUE_PUNCT:
        w = text[1:]
        return len(w) >= 2 and w.isalpha() and w.islower() and w not in EXT_KEEP
    if text.lower() in EXT_KEEP:
        return False
    a, b = text[0], text[1]
    if is_latin(a) and is_latin(b) and a.islower() and b.islower():
        return True
    return len(text) >= 3 and is_latin(a) and a.isupper() and is_latin(b) and b.islower() and is_latin(text[2]) and text[2].islower()


def eng_word(text: str) -> bool:
    w = text[1:]
    if text[:1] != " " or len(w) < 3 or not w.isalpha() or not all(is_latin(c) for c in w):
        return False
    if w.islower():
        return w not in ENG_KEEP
    if w[0].isupper() and w[1:].islower() and w.isascii():
        lw = w.lower()
        if lw in ENG_NAMES:
            return False
        return (
            lw in ENG_FUNC
            or (len(w) >= 7 and (lw.endswith(ENG_SUFFIX_ADV) or lw.endswith("ing")))
            or (len(w) >= 8 and lw.endswith(ENG_SUFFIX))
        )
    return False


def byte_table() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def han_lead_at(raw: bytes) -> int:
    for k in range(1, min(3, len(raw)) + 1):
        b = raw[-k]
        if b < 0x80:
            return -1
        if b >= 0xC0:
            need = 2 if b < 0xE0 else 3 if b < 0xF0 else 4
            return len(raw) - k if k < need and LEAD_HAN[0] <= b <= LEAD_HAN[1] else -1
    return -1


def build_from_tokenizer_json(tok_dir: Path, vocab_size: int | None = None):
    tj_path = tok_dir / "tokenizer.json"
    vj_path = tok_dir / "vocab.json"
    tt_path = tok_dir / "token_type.json"
    inv: dict[int, str] = {}
    added: dict[int, str] = {}
    hash_path = tj_path

    if vj_path.is_file():
        # Strata pack tokenizer format: vocab.json ({token_str: id}) + optional token_type.json (int list; 3=control, 4=user_defined)
        vocab = json.loads(vj_path.read_text(encoding="utf-8"))
        ttypes = json.loads(tt_path.read_text(encoding="utf-8")) if tt_path.is_file() else []
        for tok_str, idx in vocab.items():
            ii = int(idx)
            is_ctrl = (ii < len(ttypes) and ttypes[ii] in (3, 4))
            if is_ctrl or tok_str in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
                added[ii] = tok_str
            else:
                inv[ii] = tok_str
        hash_path = vj_path
    elif tj_path.is_file():
        tj = json.loads(tj_path.read_text(encoding="utf-8"))
        vocab = tj["model"]["vocab"]
        for tok_str, idx in vocab.items():
            inv[int(idx)] = tok_str
        for item in tj.get("added_tokens", []):
            added[int(item["id"])] = item["content"]
    else:
        raise FileNotFoundError(f"Neither vocab.json nor tokenizer.json found in {tok_dir}")

    n_tok = max(max(inv.keys(), default=0), max(added.keys(), default=0)) + 1
    V = max(n_tok, vocab_size or 0)
    btable = byte_table()

    list_mask = bytearray(V)
    ctx_class = bytearray(V)
    counts = {"uncond": 0, "kor": 0, "kor_lead": 0, "glue": 0, "eng": 0}
    special_ids = {}

    # ID-order FNV-1a 32-bit tokenizer fingerprint (matches strata::core::ko_gguf_inspect_vocab)
    h = 2166136261
    for i in range(n_tok):
        s_tok = added.get(i) if i in added else inv.get(i, "")
        for b in s_tok.encode("utf-8"):
            h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        h = ((h ^ 0) * 16777619) & 0xFFFFFFFF
    vocab_fp32 = h if h != 0 else 1

    for i in range(n_tok):
        if i in added:
            s = added[i]
            if s in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
                special_ids[s] = i
            ctx_class[i] = 0
            continue
        tok_str = inv.get(i)
        if tok_str is None:
            continue
        try:
            raw = bytes(btable[ch] for ch in tok_str)
        except KeyError:
            raw = tok_str.encode("utf-8", "ignore")
        t0 = raw.decode("utf-8", "replace")
        t = unicodedata.normalize("NFC", t0)

        k = classify(t, single=False)
        if k:
            list_mask[i] = BIT_UNCOND
            counts["uncond"] += 1

        lead = han_lead_at(raw) if "\ufffd" in t0 else -1
        if lead >= 0:
            ctx_class[i] = context_class(unicodedata.normalize("NFC", raw[:lead].decode("utf-8", "ignore")), han_lead=True)
            if list_mask[i] == 0:
                list_mask[i] = BIT_KOR
                counts["kor"] += 1
                counts["kor_lead"] += 1
            continue

        ctx_class[i] = context_class(t)
        if list_mask[i] == 0 and t and "\ufffd" not in t:
            if classify(t, single=True) == "han1" or any(other_script(c) for c in t):
                list_mask[i] = BIT_KOR
                counts["kor"] += 1
            elif eng_word(t):
                list_mask[i] = BIT_ENG
                counts["eng"] += 1
            elif glue_piece(t):
                list_mask[i] = BIT_GLUE
                counts["glue"] += 1

    return V, bytes(list_mask), bytes(ctx_class), counts, special_ids, hashlib.sha256(hash_path.read_bytes()).hexdigest(), vocab_fp32


def main():
    ap = argparse.ArgumentParser(description="Build Strata KOFT v1 Eke-Hive Korean filter table")
    ap.add_argument("tokenizer_dir", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--vocab-size", type=int, default=248320, help="Pad table to engine n_vocab (default 248320)")
    args = ap.parse_args()

    V, list_mask, ctx_class, counts, special_ids, tok_sha, vocab_fp32 = build_from_tokenizer_json(args.tokenizer_dir, args.vocab_size)
    hdr = struct.pack(
        "<4sIIIIIII",
        b"KOFT", 1, V, vocab_fp32,
        counts["uncond"], counts["kor"], counts["glue"], counts["eng"],
    )
    payload = hdr + list_mask + ctx_class
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    meta = {
        "format": "KOFT-v1",
        "vocab_size": V,
        "vocab_fp32": f"0x{vocab_fp32:08x}",
        "bytes": len(payload),
        "counts": counts,
        "special_ids": special_ids,
        "table_sha256": hashlib.sha256(payload).hexdigest(),
        "tokenizer_sha256": tok_sha,
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(payload)} bytes, V={V}, fp=0x{vocab_fp32:08x}): {counts}, specials={special_ids}")


if __name__ == "__main__":
    main()
