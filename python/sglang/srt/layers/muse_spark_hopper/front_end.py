"""Muse Spark's chat front end: stock's prompt ids, text and errors in fewer passes over the conversation, each part
behind a Config switch; chat_segments and chat_prompt_ids use their own result once CHECKS of them matched stock's.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import threading
import types
from collections import OrderedDict

from . import hooks

logger = logging.getLogger(__name__)

ARCHITECTURE = "MuseSparkForConditionalGeneration"
PARTS = ("chat_segments", "chat_lazy_text", "chat_prompt_ids", "chat_schema_memo")
CHECKS = 2
SCHEMAS = 1024  # valid tool schemas kept (least recently used out)
SCHEMA_CHARS = 1 << 16  # longer schemas (as JSON) are validated every time

_LOCK = threading.Lock()
_STATE: dict = {}  # "muse"; a part: its results that matched stock's (None: off); "cut", "wrap": (tokenizer, value)
_SCHEMAS: OrderedDict = OrderedDict()
_REQUEST = contextvars.ContextVar("muse_spark_chat_request")  # while process_messages runs
_LAST = threading.local()  # the text-route request process_messages returned last
_TEXT_ONLY = types.SimpleNamespace(prompt_ids=[0], image_data=None, video_data=None, audio_data=None, modalities=None)


class _Request:
    lazy = skipped = False
    rendered = result = None  # (text, ids, encode kwargs) of the prompt's encode; process_messages' result


def _on(serving, part: str) -> bool:
    config = hooks.get_config()
    if "muse" not in _STATE:
        hf_config = serving.tokenizer_manager.model_config.hf_config
        _STATE["muse"] = ARCHITECTURE in (getattr(hf_config, "architectures", None) or ())
        if _STATE["muse"]:
            logger.info("Muse Spark chat front end: %s", ", ".join(
                f"{p} {'on' if config.enabled and getattr(config, p) else 'off'}" for p in PARTS))
    return _STATE["muse"] and config.enabled and getattr(config, part) and _STATE.get(part, 0) is not None


def _check(part: str, ours, stock):
    """ours once CHECKS of the part's results have matched stock's; until then stock(), compared with ours (a
    difference turns the part off)."""
    with _LOCK:
        matched = _STATE.get(part, 0)
    if matched is not None and matched >= CHECKS:
        return ours
    ref = stock()
    same = list(ref) == list(ours)
    with _LOCK:
        on = _STATE.get(part, 0) is not None
        if on:
            _STATE[part] = _STATE.get(part, 0) + 1 if same else None
    if on and not same:
        logger.warning("Muse Spark chat front end: %s", f"{part} differs from stock's, off from here")
    return ref


def _cut(tokenizer):
    """The pattern splitting a prompt at the tokenizer's special tokens (kept as pieces), or None."""
    if _STATE.get("cut", (None,))[0] is not tokenizer:
        try:
            tokens = {t.content for t in tokenizer.added_tokens_decoder.values() if t.special and t.content}
        except Exception:  # noqa: BLE001 - (not an HF tokenizer: stock's encode)
            tokens = set()
        pattern = "|".join(map(re.escape, sorted(tokens, key=len, reverse=True)))
        _STATE["cut"] = (tokenizer, re.compile(f"({pattern})") if tokens else None)
    return _STATE["cut"][1]


def encode_prompt(serving, text, encode_kwargs, stock_encode):
    """_render_and_encode_chat_template's stock_encode(tokenizer, text, encode_kwargs) of a Jinja-rendered prompt."""
    tokenizer = serving.tokenizer_manager.tokenizer
    cut = _cut(tokenizer) if isinstance(text, str) and _on(serving, "chat_segments") else None
    if cut is None:
        ids = stock_encode(tokenizer, text, encode_kwargs)
    else:
        from sglang.srt.entrypoints.openai.parallel_prompt_encode import (
            encode_prompt_segments,
        )

        ids = _check("chat_segments", encode_prompt_segments(tokenizer, cut.split(text), encode_kwargs),
                     lambda: stock_encode(tokenizer, text, encode_kwargs))
    request = _REQUEST.get(None)
    if request is not None:
        request.rendered = (text, ids, encode_kwargs or {})
    return ids


def process_messages(serving, request, is_multimodal: bool):
    """_convert_to_internal_request's self._process_messages(request, is_multimodal); with chat_lazy_text, the
    prompt's decodes are left out where it goes as ids, and made here if it carries media after all."""

    def sends_ids(result):
        return request.input_ids is not None or serving._can_reuse_text_only_prompt_ids(result, is_multimodal)

    state = _Request()
    state.lazy = _on(serving, "chat_lazy_text") and sends_ids(_TEXT_ONLY)
    token = _REQUEST.set(state)
    try:
        result = serving._process_messages(request, is_multimodal)
    finally:
        _REQUEST.reset(token)
    ids_route = sends_ids(result)
    if state.skipped and not ids_route:
        result.prompt = serving.tokenizer_manager.tokenizer.decode(result.prompt_ids)
    state.result, _LAST.request = result, None if ids_route else state
    return result


def wants_text() -> bool:
    """At a decode of the prompt: False (noted) where process_messages leaves it out, else True."""
    state = _REQUEST.get(None)
    if state is None or not state.lazy:
        return True
    state.skipped = True
    return False


def _encode_text(tokenizer, text: str) -> list:
    """TokenizerManager._tokenize_texts' ids of one text."""
    if getattr(tokenizer, "is_fast", False):
        return list(tokenizer([text])["input_ids"][0])
    return list(tokenizer.encode(text))


def _wrap(tokenizer):
    """(prefix, suffix): the special tokens _encode_text puts around a text's own ids (on a probe), or None."""
    if _STATE.get("wrap", (None,))[0] is not tokenizer:
        full, core = _encode_text(tokenizer, "a"), list(tokenizer.encode("a", add_special_tokens=False))
        at = next((i for i in range(len(full) - len(core) + 1) if core and full[i:i + len(core)] == core), None)
        _STATE["wrap"] = (tokenizer, None if at is None else (full[:at], full[at + len(core):]))
    return _STATE["wrap"][1]


def add_prompt_ids(serving, result, prompt_kwargs: dict, sampling_params: dict) -> None:
    """_convert_to_internal_request's text route: with chat_prompt_ids, input_ids beside a rendered text-only prompt."""
    state, _LAST.request = getattr(_LAST, "request", None), None
    rendered = state.rendered if state is not None and state.result is result else None
    if (rendered is None or not _on(serving, "chat_prompt_ids") or rendered[1] is not result.prompt_ids
            or list(prompt_kwargs) != ["text"] or rendered[2].get("add_special_tokens", True)
            or result.image_data or result.video_data or result.audio_data or result.modalities
            or sampling_params.get("n", 1) != 1 or serving.tokenizer_manager.async_dynamic_batch_tokenizer is not None
            or prompt_kwargs["text"] != rendered[0]):
        return
    tokenizer = serving.tokenizer_manager.tokenizer
    wrap = _wrap(tokenizer)
    if wrap is not None:
        ids = [*wrap[0], *result.prompt_ids, *wrap[1]]
        prompt_kwargs["input_ids"] = _check("chat_prompt_ids", ids, lambda: _encode_text(tokenizer, rendered[0]))


def check_schema(serving, validator, schema) -> None:
    """_validate_request's validator.check_schema(schema); with chat_schema_memo, once a schema (as JSON) is valid."""
    key = None
    if _on(serving, "chat_schema_memo"):
        try:
            text = json.dumps(schema, sort_keys=True, allow_nan=False)
            key = (validator, text) if len(text) <= SCHEMA_CHARS and json.loads(text) == schema else None
        except (TypeError, ValueError, RecursionError):
            pass
    with _LOCK:
        if key in _SCHEMAS:
            _SCHEMAS.move_to_end(key)
            return
    validator.check_schema(schema)
    if key is not None:
        with _LOCK:
            _SCHEMAS[key] = None
            if len(_SCHEMAS) > SCHEMAS:
                _SCHEMAS.popitem(last=False)
