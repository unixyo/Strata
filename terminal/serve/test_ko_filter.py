"""The Korean code-switching filter's request fields (serve/ko_filter.py), their GEN keys, and the table builder's classifiers
(tools/build_ko_filter_table.py).

    PYTHONPATH=terminal python -m unittest serve.test_ko_filter -v
"""
import http.client
import importlib.util
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import ko_filter
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, check_request_sampling, serve

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent


def load_builder():
    spec = importlib.util.spec_from_file_location("build_ko_filter_table", REPO / "tools" / "build_ko_filter_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Engine:
    def __init__(self, info):
        self.info = info


TABLE_OFF = {"ko_filter": 1, "ko_filter_mode": "off", "ko_delta": 5, "ko_para_delta": "3.5"}
TABLE_CONTEXT = {"ko_filter": 1, "ko_filter_mode": "context", "ko_delta": 5, "ko_para_delta": "3.5"}
KOREAN = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "서울의 날씨를 알려줘"}]


class RequestFields(unittest.TestCase):
    def test_modes_and_eke_hive_aliases(self):
        cases = (
            ({}, None),
            ({"ko_filter": "context"}, "context"),
            ({"ko_filter": " Static "}, "static"),
            ({"ko_filter": "off"}, "off"),
            ({"ko_filter": True}, "context"),
            ({"ko_filter": False}, "off"),
            ({"hanja_filter": True}, "context"),
            ({"hanja_filter": True, "hanja_context": False}, "static"),
            ({"hanja_filter": True, "hanja_context": True}, "context"),
            ({"hanja_filter": False}, "off"),
            ({"hanja_context": True}, "context"),
            ({"hanja_context": False}, None),                          # the kind alone does not ask for the filter
            ({"ko_filter": "static", "hanja_filter": True}, "static"),   # ko_filter wins
        )
        for req, want in cases:
            with self.subTest(req=req):
                self.assertEqual(ko_filter.requested(req)[0], want)

    def test_shifts(self):
        self.assertEqual(ko_filter.requested({"ko_filter_delta": 2})[1], 2.0)
        self.assertEqual(ko_filter.requested({"ko_filter_delta": "inf"})[1], math.inf)
        self.assertEqual(ko_filter.requested({"hanja_penalty": "Infinity"})[1], math.inf)
        self.assertEqual(ko_filter.requested({"hanja_penalty": 7.5})[1], 7.5)
        self.assertEqual(ko_filter.requested({"hanja_penalty": 9, "ko_filter_delta": 3})[1], 3.0)   # ko_filter_delta wins
        self.assertEqual(ko_filter.requested({"ko_filter_delta": "1.25"})[1], 1.25)
        self.assertEqual(ko_filter.requested({"ko_filter_para_delta": 0})[2], 0.0)
        self.assertEqual(ko_filter.requested({"ko_filter_para_delta": "4"})[2], 4.0)

    def test_bad_fields_name_the_field(self):
        for bad, field in (
            ({"ko_filter": "strict"}, "ko_filter"),
            ({"ko_filter": 1}, "ko_filter"),
            ({"ko_filter": ["context"]}, "ko_filter"),
            ({"hanja_filter": "yes"}, "hanja_filter"),
            ({"hanja_filter": 1}, "hanja_filter"),
            ({"hanja_context": "true"}, "hanja_context"),
            ({"ko_filter_delta": -1}, "ko_filter_delta"),
            ({"ko_filter_delta": "lots"}, "ko_filter_delta"),
            ({"ko_filter_delta": True}, "ko_filter_delta"),
            ({"ko_filter_delta": float("nan")}, "ko_filter_delta"),
            ({"ko_filter_delta": "-inf"}, "ko_filter_delta"),
            ({"hanja_penalty": "high"}, "hanja_penalty"),
            ({"hanja_penalty": "bad", "ko_filter_delta": 2}, "hanja_penalty"),   # both are checked
            ({"ko_filter_para_delta": "inf"}, "ko_filter_para_delta"),
            ({"ko_filter_para_delta": -0.5}, "ko_filter_para_delta"),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    check_request_sampling(dict(bad))      # every route's sampling check: a 400 before anything is sent
                self.assertTrue(str(ctx.exception).startswith(field + ":"), str(ctx.exception))


class PromptFlags(unittest.TestCase):
    def test_last_user_message_decides(self):
        for text, want in (
            ("서울의 날씨를 알려줘", (1, 0)),
            ("漢字와 한글이 섞인 문장", (1, 0)),
            ("請用中文回答", (0, 1)),
            ("日本語でおねがいします", (0, 1)),
            ("カタカナ", (0, 1)),
            ("What is the weather in Seoul?", (0, 0)),
            ("", (0, 0)),
        ):
            with self.subTest(text=text):
                self.assertEqual(ko_filter.prompt_flags([{"role": "user", "content": text}]), want)
        history = [{"role": "user", "content": "한국어로 시작"}, {"role": "assistant", "content": "네"},
                   {"role": "user", "content": "Now in English please"}]
        self.assertEqual(ko_filter.prompt_flags(history), (0, 0))
        parts = [{"role": "user", "content": [{"type": "text", "text": "Look:"}, {"type": "image_url", "image_url": {}},
                                              {"type": "input_text", "text": "이 그림 설명해줘"}]}]
        self.assertEqual(ko_filter.prompt_flags(parts), (1, 0))
        self.assertEqual(ko_filter.prompt_flags([{"role": "system", "content": "한국어"}]), (0, 0))   # no user message


class Resolve(unittest.TestCase):
    def test_engine_without_a_table(self):
        for info in ({}, {"loop_passes": 2}):
            for req in ({}, {"ko_filter": "off"}, {"hanja_filter": False}, {"ko_filter_delta": 3}):
                with self.subTest(info=info, req=req):
                    r = dict(req)
                    self.assertIsNone(ko_filter.resolve(r, Engine(info), KOREAN))
                    self.assertNotIn(ko_filter.KEY, r)
            for req in ({"ko_filter": "context"}, {"ko_filter": "static"}, {"hanja_filter": True}):
                with self.subTest(info=info, req=req):
                    with self.assertRaises(ValueError) as ctx:
                        ko_filter.resolve(dict(req), Engine(info), KOREAN)
                    self.assertTrue(str(ctx.exception).startswith("ko_filter:"))

    def test_default_off_sends_nothing_unless_asked(self):
        r = {}
        self.assertIsNone(ko_filter.resolve(r, Engine(TABLE_OFF), KOREAN))
        self.assertNotIn(ko_filter.KEY, r)
        r = {"ko_filter": "context", "ko_filter_delta": "inf", "ko_filter_para_delta": 2}
        self.assertEqual(ko_filter.resolve(r, Engine(TABLE_OFF), KOREAN),
                         {"mode": "context", "kor_prompt": 1, "foreign_start": 0, "delta": math.inf, "para_delta": 2.0})
        r = {"hanja_filter": True, "hanja_context": False}
        out = ko_filter.resolve(r, Engine(TABLE_OFF), [{"role": "user", "content": "日本語"}])
        self.assertEqual(out, {"mode": "static", "kor_prompt": 0, "foreign_start": 1})

    def test_engine_default_on(self):
        r = {}
        self.assertEqual(ko_filter.resolve(r, Engine(TABLE_CONTEXT), KOREAN), {"mode": "context", "kor_prompt": 1, "foreign_start": 0})
        r = {"ko_filter": "off"}
        self.assertEqual(ko_filter.resolve(r, Engine(TABLE_CONTEXT), KOREAN), {"mode": "off"})
        r = {ko_filter.KEY: {"mode": "context"}, "ko_filter": "off"}    # a client's own copy of the private key is replaced
        self.assertEqual(ko_filter.resolve(r, Engine(TABLE_CONTEXT), KOREAN), {"mode": "off"})

    def test_json_output_turns_the_default_off(self):
        for fmt in ({"type": "json_object"}, {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}):
            with self.subTest(fmt=fmt):
                r = {}
                self.assertEqual(ko_filter.resolve(r, Engine(TABLE_CONTEXT), KOREAN, fmt), {"mode": "off"})
                r = {}
                self.assertIsNone(ko_filter.resolve(r, Engine(TABLE_OFF), KOREAN, fmt))
                r = {"ko_filter": "context"}      # asked for by name: kept
                self.assertEqual(ko_filter.resolve(r, Engine(TABLE_CONTEXT), KOREAN, fmt)["mode"], "context")
                r = {"hanja_filter": True}
                self.assertEqual(ko_filter.resolve(r, Engine(TABLE_CONTEXT), KOREAN, fmt)["mode"], "context")
        r = {}
        self.assertEqual(ko_filter.resolve(r, Engine(TABLE_CONTEXT), KOREAN, {"type": "text"})["mode"], "context")

    def test_batch_slots_refuse_active_filter(self):
        batch_off = Engine({**TABLE_OFF, "batch": 4})
        batch_on = Engine({**TABLE_CONTEXT, "batch": 4})
        self.assertIsNone(ko_filter.resolve({}, batch_off, KOREAN))
        self.assertEqual(ko_filter.resolve({"ko_filter": "off"}, batch_on, KOREAN), {"mode": "off"})
        for eng, req in ((batch_off, {"ko_filter": "context"}), (batch_off, {"hanja_filter": True}), (batch_on, {})):
            with self.assertRaises(ValueError) as ctx:
                ko_filter.resolve(dict(req), eng, KOREAN)
            self.assertIn("parallel", str(ctx.exception))


class GenKeys(unittest.TestCase):
    def test_serialization(self):
        s = {ko_filter.KEY: {"mode": "context", "kor_prompt": 1, "foreign_start": 0, "delta": math.inf, "para_delta": 3.5}}
        toks = StrataEngine.sampling_keys(s).split()
        for key in ("ko_filter=context", "ko_kor_prompt=1", "ko_foreign_start=0", "ko_delta=inf", "ko_para_delta=3.5"):
            self.assertIn(key, toks)
        toks = StrataEngine.sampling_keys({ko_filter.KEY: {"mode": "static", "kor_prompt": 0, "foreign_start": 1, "delta": 2.0}}).split()
        self.assertEqual([t for t in toks if t.startswith("ko_")], ["ko_filter=static", "ko_kor_prompt=0", "ko_foreign_start=1", "ko_delta=2.0"])
        self.assertEqual(StrataEngine.sampling_keys({ko_filter.KEY: {"mode": "off"}}).split(), ["ko_filter=off"])
        self.assertEqual(StrataEngine.sampling_keys({}), "")
        self.assertEqual(StrataEngine.sampling_keys({"ko_filter": "context", "hanja_filter": True}), "")   # only the resolved key is sent
        for kw in ({"hy4": True}, {"inkling": True}, {"ling32": True}, {"split": True}):
            with self.subTest(kw=kw):
                self.assertNotIn("ko_", StrataEngine.sampling_keys(s, **kw))


class RecordingEngine(MockEngine):
    def __init__(self, tok, text, info):
        super().__init__(tok, text, max_context=4096)
        self.info = info
        self.seen = []

    def generate(self, prompt_ids, max_new, sampling=None, cancel=None, embeddings=None):
        self.seen.append(dict(sampling or {}))
        return super().generate(prompt_ids, max_new, sampling=sampling, cancel=cancel, embeddings=embeddings)


class Http(unittest.TestCase):
    def start(self, info, text="안녕하세요."):
        tok = ByteTokenizer()
        self.engine = RecordingEngine(tok, text, info)
        svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.port = httpd.server_address[1]

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    @staticmethod
    def routes(text, **extra):
        return (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 8, **extra}),
            ("/v1/responses", {"model": "m", "input": text, "store": False, "max_output_tokens": 8, **extra}),
            ("/v1/messages", {"messages": [{"role": "user", "content": text}], "max_tokens": 8, **extra}),
        )

    def test_a_request_turns_the_filter_on_on_every_route(self):
        self.start(TABLE_OFF)
        for path, body in self.routes("한국어로 설명해줘", ko_filter="context", ko_filter_delta="inf"):
            with self.subTest(path=path):
                code, out = self.post(path, body)
                self.assertEqual(code, 200, out)
                seen = self.engine.seen[-1]
                self.assertEqual(seen[ko_filter.KEY], {"mode": "context", "kor_prompt": 1, "foreign_start": 0, "delta": math.inf})
                gen = StrataEngine.sampling_keys(seen).split()
                self.assertIn("ko_filter=context", gen)
                self.assertIn("ko_delta=inf", gen)
        for path, body in self.routes("中文问题", hanja_filter=True, hanja_context=False):
            with self.subTest(path=path, alias=True):
                code, out = self.post(path, body)
                self.assertEqual(code, 200, out)
                self.assertEqual(self.engine.seen[-1][ko_filter.KEY], {"mode": "static", "kor_prompt": 0, "foreign_start": 1})

    def test_a_request_that_names_nothing_sends_nothing(self):
        self.start(TABLE_OFF)
        for path, body in self.routes("한국어"):
            with self.subTest(path=path):
                code, out = self.post(path, body)
                self.assertEqual(code, 200, out)
                self.assertNotIn(ko_filter.KEY, self.engine.seen[-1])
                self.assertNotIn("ko_", StrataEngine.sampling_keys(self.engine.seen[-1]))

    def test_bad_values_and_a_missing_table_are_400(self):
        self.start({})
        for bad, field in (({"ko_filter": "strict"}, "ko_filter"), ({"hanja_filter": "on"}, "hanja_filter"),
                           ({"ko_filter_delta": -2}, "ko_filter_delta"), ({"hanja_penalty": "x"}, "hanja_penalty"),
                           ({"ko_filter_para_delta": "inf"}, "ko_filter_para_delta"),
                           ({"ko_filter": "context"}, "ko_filter"), ({"hanja_filter": True}, "ko_filter")):
            for path, body in self.routes("한국어", **bad):
                with self.subTest(path=path, bad=bad):
                    sent = len(self.engine.seen)
                    with mock.patch("builtins.print"):
                        code, out = self.post(path, body)
                    self.assertEqual(code, 400, out)
                    self.assertIn(field, json.dumps(out))
                    self.assertEqual(len(self.engine.seen), sent, "a refused request reached the engine")

    def test_json_output_bypasses_the_engine_default(self):
        self.start(TABLE_CONTEXT, text='{"ok": true}')
        no_think = {"chat_template_kwargs": {"enable_thinking": False}}   # the mock's text is the answer, not thinking
        code, out = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "한국어 JSON"}], "max_tokens": 16,
                                                       "response_format": {"type": "json_object"}, **no_think})
        self.assertEqual(code, 200, out)
        self.assertEqual(StrataEngine.sampling_keys(self.engine.seen[-1]).split(), ["ko_filter=off"])
        code, out = self.post("/v1/responses", {"model": "m", "input": "한국어 JSON", "store": False, "max_output_tokens": 16,
                                                "reasoning": {"effort": "none"}, "text": {"format": {"type": "json_object"}}})
        self.assertEqual(code, 200, out)
        self.assertEqual(self.engine.seen[-1][ko_filter.KEY], {"mode": "off"})
        code, out = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "한국어 JSON"}], "max_tokens": 16,
                                                       "response_format": {"type": "json_object"}, "ko_filter": "context", **no_think})
        self.assertEqual(code, 200, out)
        self.assertEqual(self.engine.seen[-1][ko_filter.KEY]["mode"], "context")
        code, out = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "한국어"}], "max_tokens": 16})
        self.assertEqual(code, 200, out)
        self.assertEqual(self.engine.seen[-1][ko_filter.KEY], {"mode": "context", "kor_prompt": 1, "foreign_start": 0})


class Builder(unittest.TestCase):
    """The table builder's rules: Eke-Hive's lists and context classes (the bits ko_filter.hpp reads)."""

    @classmethod
    def setUpClass(cls):
        cls.b = load_builder()

    def test_unconditional_and_single_ideograph(self):
        b = self.b
        self.assertEqual(b.classify("漢字"), "han")
        self.assertEqual(b.classify(" 漢字"), "han")
        self.assertEqual(b.classify("の"), "kana")
        self.assertEqual(b.classify("カナ"), "kana")
        self.assertIsNone(b.classify("漢"))
        self.assertEqual(b.classify("漢", single=True), "han1")
        self.assertIsNone(b.classify("漢a", single=False))
        self.assertIsNone(b.classify("한국"))
        self.assertIsNone(b.classify(""))
        self.assertIsNone(b.classify("\ufffd"))

    def test_context_classes(self):
        b = self.b
        for text, want in (("한국어", 1 | 4), (" 한국", 1 | 4), ("한a", 1 | 16), ("\n", 2 | 128), ("\n\n", 2 | 128),
                           ('"', 2 | 4), ("```", 2 | 8), ("```py", 2 | 8 | 16), ("\n```", 2 | 8 | 128), ("(", 2 | 32),
                           (")", 64), ("漢", 8), ("の", 3), ("привет", 3), (" the", 16), (".", 0), (":", 2)):
            with self.subTest(text=text):
                self.assertEqual(b.context_class(text), want)
        self.assertEqual(b.context_class("a", han_lead=True), 8 | 16)   # a token that ends in the lead bytes of an ideograph

    def test_glue_and_english(self):
        b = self.b
        for text, want in (("ing", True), ("-ing", True), ("Abc", True), ("pdf", False), (".py", False), ("AB", False),
                           ("a", False), ("한a", False), (" ing", False)):
            with self.subTest(glue=text):
                self.assertEqual(b.glue_piece(text), want)
        for text, want in ((" the", True), (" The", True), (" information", True), (" Running", True), (" kcal", False),
                           (" Beijing", False), (" Reading", False), (" Apple", False), ("the", False), (" ab", False),
                           (" naïve", True)):
            with self.subTest(eng=text):
                self.assertEqual(b.eng_word(text), want)

    def test_scripts_and_bytes(self):
        b = self.b
        self.assertTrue(b.other_script("п"))
        self.assertFalse(b.other_script("α"))
        self.assertFalse(b.other_script("a"))
        self.assertFalse(b.other_script("한"))
        self.assertEqual(b.han_lead_at(b"a\xe4"), 1)
        self.assertEqual(b.han_lead_at(b"a\xe4\xb8"), 1)
        self.assertEqual(b.han_lead_at("a中".encode()), -1)    # the whole character is there
        self.assertEqual(b.han_lead_at(b"a\xea"), -1)          # a Hangul syllable's lead byte
        self.assertEqual(b.han_lead_at(b"ab"), -1)
        table = b.byte_table()
        self.assertEqual(table["Ġ"], 0x20)
        self.assertEqual(table["Ċ"], 0x0A)
        self.assertEqual(len(table), 256)

    def test_table_file(self):
        b = self.b
        enc = {v: k for k, v in b.byte_table().items()}
        bpe = lambda raw: "".join(enc[x] for x in raw)   # noqa: E731
        vocab = {bpe(b" the"): 0, "ing": 1, bpe("漢字".encode()): 2, bpe("한국어".encode()): 3, bpe(b"a\xe4"): 4,
                 bpe("漢".encode()): 5, "<think>": 6, "</think>": 7, "<tool_call>": 8, "</tool_call>": 9, "<|im_start|>": 10}
        types = [1] * 10 + [3]
        with tempfile.TemporaryDirectory() as d:
            tok = Path(d) / "tok"
            tok.mkdir()
            (tok / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
            (tok / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
            out = Path(d) / "t.bin"
            with mock.patch.object(sys, "argv", ["build", str(tok), str(out), "--vocab-size", "16"]), mock.patch("builtins.print"):
                b.main()
            data = out.read_bytes()
            meta = json.loads(out.with_suffix(".bin.json").read_text(encoding="utf-8"))
        magic, version, n, fp32, uncond, kor, glue, eng = struct.unpack("<4sIIIIIII", data[:32])
        self.assertEqual((magic, version, n), (b"KOFT", 1, 16))
        self.assertNotEqual(fp32, 0)
        self.assertEqual(meta["vocab_fp32"], f"0x{fp32:08x}")
        self.assertEqual(len(data), 32 + 2 * 16)
        lists, classes = data[32:48], data[48:64]
        self.assertEqual(list(lists[:11]), [8, 4, 1, 0, 2, 2, 0, 0, 0, 0, 0])
        self.assertEqual(list(classes[:11]), [16, 16, 8, 1 | 4, 8 | 16, 8, 0, 0, 0, 0, 0])
        self.assertEqual(list(lists[11:]) + list(classes[11:]), [0] * 10)   # padding to the engine's vocabulary
        self.assertEqual((uncond, kor, glue, eng), (1, 2, 1, 1))
        self.assertEqual(meta["counts"]["kor_lead"], 1)
        self.assertEqual(meta["special_ids"], {"<think>": 6, "</think>": 7, "<tool_call>": 8, "</tool_call>": 9})


if __name__ == "__main__":
    unittest.main()
