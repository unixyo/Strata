"""The Korean code-switching filter's request fields (the engine's --ko-filter-table, src/program/generate.cpp).

A request names the filter with "ko_filter": "off" | "static" | "context" (true / false: context / off), or with Eke-Hive's
fields "hanja_filter": bool (with "hanja_context": false: static), "hanja_context": true and "hanja_penalty": number | "inf".
"ko_filter_delta" (a number >= 0 or "inf"; hanja_penalty's name) and "ko_filter_para_delta" (a number >= 0) tune it.
`requested` checks the fields (ValueError: a 400 that names the field); `resolve` decides what the engine is sent and
leaves it in req[KEY], which StrataEngine.sampling_keys turns into the GEN keys ko_filter=, ko_kor_prompt=, ko_foreign_start=,
ko_delta= and ko_para_delta=.  Nothing is sent when the engine has no table, or when its default is off and the request
names no filter: the GEN line is then the one it was before."""
from __future__ import annotations

import math
import re

KEY = "strata_ko"
MODES = ("off", "static", "context")

_HANGUL = re.compile("[\uac00-\ud7a3]")
_HAN_KANA = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff\uff66-\uff9f"
                       "\U00020000-\U0002fa1f]")


def _mode(value, field: str) -> str:
    if isinstance(value, bool):
        return "context" if value else "off"
    if isinstance(value, str) and value.strip().lower() in MODES:
        return value.strip().lower()
    raise ValueError(f'{field}: "off", "static" or "context"')


def _shift(value, field: str, allow_inf: bool) -> float:
    want = 'a number >= 0 or "inf"' if allow_inf else "a number >= 0"
    if isinstance(value, str):
        text = value.strip().lower()
        if allow_inf and text in ("inf", "+inf", "infinity"):
            return math.inf
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{field}: {want}") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field}: {want}")
    value = float(value)
    if math.isnan(value) or value < 0 or (math.isinf(value) and not allow_inf):
        raise ValueError(f"{field}: {want}")
    return value


def requested(req) -> tuple[str | None, float | None, float | None]:
    """(mode, delta, para_delta) as the request names them, None where it names nothing.  ValueError for a bad field."""
    if not isinstance(req, dict):
        return None, None, None
    mode = _mode(req["ko_filter"], "ko_filter") if req.get("ko_filter") is not None else None
    hf, hc = req.get("hanja_filter"), req.get("hanja_context")
    for name, value in (("hanja_filter", hf), ("hanja_context", hc)):
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{name}: true or false")
    if mode is None:          # "ko_filter" wins over Eke-Hive's names
        if hf is True:
            mode = "static" if hc is False else "context"
        elif hf is False:
            mode = "off"
        elif hc is True:
            mode = "context"
    delta = None
    for name in ("hanja_penalty", "ko_filter_delta"):   # (both checked; ko_filter_delta wins)
        if req.get(name) is not None:
            delta = _shift(req[name], name, True)
    para = _shift(req["ko_filter_para_delta"], "ko_filter_para_delta", False) if req.get("ko_filter_para_delta") is not None else None
    return mode, delta, para


def json_format(response_format) -> bool:
    return isinstance(response_format, dict) and response_format.get("type") in ("json_object", "json_schema")


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_text(part) for part in content)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if "content" in content:
            return _text(content["content"])
    return ""


def last_user_text(messages) -> str:
    for m in reversed(messages if isinstance(messages, list) else []):
        if isinstance(m, dict) and m.get("role") == "user":
            return _text(m.get("content"))
    return ""


def prompt_flags(messages) -> tuple[int, int]:
    """(ko_kor_prompt, ko_foreign_start) from the last user message: Hangul -> (1, 0); else Chinese characters or kana -> (0, 1);
    else (0, 0) - the engine's own reading of the prompt's tokens (ko_infer_prompt_flags), from the text."""
    text = last_user_text(messages)
    if _HANGUL.search(text):
        return 1, 0
    if _HAN_KANA.search(text):
        return 0, 1
    return 0, 0


def shift_text(value: float) -> str:
    return "inf" if math.isinf(value) else repr(float(value))


def _batch_slots_on(engine) -> bool:
    """True when the engine serves requests across --parallel / --batch slots (where slot rows cannot run ko_filter)."""
    replicas = getattr(engine, "replicas", None)
    if replicas:
        return any(_batch_slots_on(r) for r in replicas)
    info = getattr(engine, "info", None) or {}
    return int(getattr(engine, "batch", 0) or 0) > 1 or int(info.get("batch") or 0) > 1


def resolve(req: dict, engine, messages, response_format=None) -> dict | None:
    """What this request sends the engine, in req[KEY] (removed when nothing): {"mode": ...} and, with the filter on, the
    prompt's flags and the request's own shifts.  ValueError when the request turns the filter on and the engine has no table
    or runs --parallel batch slots.  A JSON response_format turns the engine's default filter off unless the request names
    the filter itself."""
    mode, delta, para = requested(req)
    req.pop(KEY, None)
    info = getattr(engine, "info", None) or {}
    loaded = info.get("ko_filter") == 1
    if mode not in (None, "off") and not loaded:
        raise ValueError("ko_filter: this engine has no Korean filter table (start it with --ko-filter-table)")
    if not loaded:
        return None
    default = info.get("ko_filter_mode") if info.get("ko_filter_mode") in MODES else "off"
    if mode is None and json_format(response_format):
        mode = "off"
    effective = default if mode is None else mode
    if effective != "off" and _batch_slots_on(engine):
        raise ValueError('ko_filter: not supported with "parallel" (batch slots); run without "--parallel" or set ko_filter="off"')
    if effective == "off":
        if default == "off":
            return None
        req[KEY] = {"mode": "off"}
        return req[KEY]
    kor, foreign = prompt_flags(messages)
    out = {"mode": effective, "kor_prompt": kor, "foreign_start": foreign}
    if delta is not None:
        out["delta"] = delta
    if para is not None:
        out["para_delta"] = para
    req[KEY] = out
    return out
