from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List

import numpy as np
import tqdm

from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.io_struct import GenerateReqInput

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__file__)

_warmup_registry = {}


def warmup(name: str):
    def decorator(fn):
        _warmup_registry[name] = fn
        return fn

    return decorator


async def execute_warmups(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
):
    for warmup_name in warmup_names:
        if warmup_name not in _warmup_registry:
            logger.warning(f"Could not find custom warmup {warmup_name}")
            continue
        logger.info(f"Running warmup {warmup_name}")
        await _warmup_registry[warmup_name](disaggregation_mode, tokenizer_manager)


@warmup("whisper_autodetect")
async def whisper_autodetect(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Pre-compile the xgrammar FSM for both Whisper auto-detect regexes.

    The first request that uses each structured-generation regex incurs a
    ~15-20s compilation cost. xgrammar caches compiled grammars by the
    exact regex string, so we warm both the notimestamps and timestamps
    variants here — otherwise the first ``language=None +
    timestamp_granularities`` request would still pay the full spike.
    """
    # A short silent audio encoded as base64 WAV (0.1s, 16kHz, mono) —
    # soundfile produces the WAV header + PCM data from a list of floats.
    import base64
    import io

    import soundfile as sf

    from sglang.srt.entrypoints.openai.transcription_adapters.whisper import (
        FUSED_AUTODETECT_FLAG,
        WHISPER_AUTODETECT_REGEX,
        WHISPER_AUTODETECT_TS_REGEX,
    )

    sr, dur = 16000, 0.1
    n = int(sr * dur)
    buf = io.BytesIO()
    sf.write(buf, [0.0] * n, sr, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode()
    audio_data_uri = f"data:audio/wav;base64,{audio_b64}"

    for variant_name, regex in (
        ("notimestamps", WHISPER_AUTODETECT_REGEX),
        ("timestamps", WHISPER_AUTODETECT_TS_REGEX),
    ):
        logger.info(
            "Compiling Whisper auto-detect regex FSM (%s, one-time, ~15-20s)...",
            variant_name,
        )
        req = GenerateReqInput(
            text="",
            audio_data=audio_data_uri,
            sampling_params={
                "max_new_tokens": 4,
                "temperature": 0,
                "regex": regex,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
                FUSED_AUTODETECT_FLAG: True,
            },
            modalities=["audio"],
        )
        # PD prefill servers assert req.bootstrap_room is not None in the
        # default follow_bootstrap_room scheduler; the fake values match
        # what the voice_chat warmup uses for the same reason.
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        # Drain the generator so the FSM is fully installed and any
        # downstream exception surfaces instead of being swallowed after
        # the first yield.
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
    logger.info("Whisper auto-detect regex FSMs compiled.")


@warmup("voice_chat")
async def voice_chat(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    # this warms up the fused_moe triton kernels and caches them
    # if we don't do this we break real time inference for voice chat
    for i in tqdm.trange(1, 512):
        size = i * 4
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 30,
                "temperature": 0.8,
                "stop_token_ids": [1],
                "min_p": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup("prefill_shapes")
async def prefill_shapes(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Warmup Triton kernels across a wide range of prefill seq_lens (up to 32K).

    Uses power-of-2 sizes plus intermediate points to cover the shape space
    that fused_moe, attention extend, and other Triton kernels may encounter.
    """
    page_size = 64
    sizes = set()
    base = 64
    while base <= 32768:
        sizes.add(base)
        mid = base * 3 // 2
        mid = (mid + page_size - 1) // page_size * page_size
        if mid <= 32768:
            sizes.add(mid)
        base *= 2
    sizes = sorted(sizes)

    for size in tqdm.tqdm(sizes, desc="Warmup prefill shapes (up to 32K)"):
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


# latency_report: a diagnostic, off unless --warmups names it.
_LR_SUBJECTS = ("scheduler", "cache layer", "router", "tokenizer pool", "metrics agent",
                "storage client", "retry queue", "config loader")
_LR_ACTIONS = ("batches", "validates", "retries", "streams", "deduplicates",
               "compacts", "throttles", "snapshots")
_LR_OBJECTS = ("pending writes", "user sessions", "index pages", "shard leases",
               "upload chunks", "audit records", "feature flags", "health probes")
_LR_EVENTS = ("each deploy", "a leader change", "the nightly backup", "a cold start",
              "a schema migration", "peak traffic", "a node drain", "a config reload")
_LR_FIELDS = ("ready", "stale", "pinned", "dirty", "expired", "healthy", "queued")
# (turn, max_tokens). Turns 2 and 3 time a later-turn prefill; turn 2 is the
# process's first extend over a cached prefix, turn 3 repeats it warm.
_LR_TURNS = ((1, 32), (2, 1), (3, 1), (4, 32))
_LR_TURN_TIMEOUT_S = 120.0


def _latency_report_paragraph(i: int) -> str:
    def pick(words, k):
        return words[(i * k + k) % len(words)]

    subject, action = pick(_LR_SUBJECTS, 3), pick(_LR_ACTIONS, 5)
    obj, event = pick(_LR_OBJECTS, 7), pick(_LR_EVENTS, 11)
    name = subject.replace(" ", "_")
    return (
        f"## Note {i}: {subject}\n"
        f"The {subject} {action} {obj} before {event}. When more than {i % 97 + 3} "
        f"requests wait, it backs off for {(i * 37) % 900 + 100} ms and records the "
        f"delay in the {pick(_LR_SUBJECTS, 13)} dashboard. Owners review the {obj} "
        f"after {event} and file a ticket if the error rate passes {i % 7 + 1}%.\n"
        f"```python\ndef {name}_step_{i}(items, limit={i % 61 + 4}):\n"
        f"    done = [x for x in items[:limit] if x.{pick(_LR_FIELDS, 17)}]\n"
        f"    return len(done), sum(x.{pick(_LR_FIELDS, 19)}_count for x in done)\n```\n\n"
    )


def _latency_report_text(tokenizer, n_tokens: int, start: int) -> str:
    """Deterministic engineering notes of about ``n_tokens`` tokens."""
    probe = "".join(_latency_report_paragraph(start + i) for i in range(8))
    try:
        per = len(tokenizer.encode(probe, add_special_tokens=False)) / 8
    except Exception:
        per = len(probe) / 32  # about 4 characters per token
    count = max(1, int(n_tokens / max(per, 1.0)))
    return "".join(_latency_report_paragraph(start + i) for i in range(count))


async def _latency_report_turn(chat, body: bytes) -> dict:
    """One streamed chat turn through the steps of OpenAIServingBase.handle_request."""
    import asyncio
    import time

    import orjson

    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.observability.req_time_stats import monotonic_time

    t0 = time.perf_counter()
    request = ChatCompletionRequest(**orjson.loads(body))  # FastAPI's body parse
    t1 = time.perf_counter()
    received_time = monotonic_time()
    error = chat._validate_request(request)
    if error:
        raise ValueError(error)
    adapted, processed = await asyncio.get_running_loop().run_in_executor(
        None, chat._convert_to_internal_request, request, None
    )
    adapted.received_time = received_time
    t2 = time.perf_counter()
    # Returns once the generator has produced its first SSE chunk (the role chunk).
    response = await chat._handle_streaming_request(adapted, processed, None)
    t3 = time.perf_counter()
    if not hasattr(response, "body_iterator"):
        raise RuntimeError(f"no stream: {getattr(response, 'body', response)!r:.300}")
    t4, usage, text = None, {}, []
    async for chunk in response.body_iterator:
        if isinstance(chunk, bytes):
            chunk = chunk.decode()
        for line in chunk.splitlines():
            if not line.startswith("data: {"):
                continue
            data = orjson.loads(line[6:])
            if "error" in data:
                raise RuntimeError(f"stream error: {data['error']!r:.300}")
            usage = data.get("usage") or usage
            delta = ((data.get("choices") or [{}])[0].get("delta")) or {}
            if t4 is None and (delta.get("content") or delta.get("reasoning_content")):
                t4 = time.perf_counter()
            text.append(delta.get("content") or "")
    t5 = time.perf_counter()

    def ms(t):
        return -1.0 if t is None else (t - t0) * 1e3

    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "parse_ms": ms(t1),
        "convert_ms": (t2 - t1) * 1e3,
        "first_chunk_ms": ms(t3),
        "first_content_ms": ms(t4),
        "done_ms": ms(t5),
        "prompt_form": "ids" if getattr(adapted, "input_ids", None) else "text",
        "text": "".join(text),
    }


def _latency_report_line(turn: int, max_tokens: int, r: dict, parallel_ok) -> str:
    return (
        f"latency_report turn={turn} rid=latency_report-{turn} max_tokens={max_tokens} "
        f"prompt_tokens={r['prompt_tokens']} cached_tokens={r['cached_tokens']} "
        f"completion_tokens={r['completion_tokens']} parse_ms={r['parse_ms']:.1f} "
        f"convert_ms={r['convert_ms']:.1f} first_chunk_ms={r['first_chunk_ms']:.1f} "
        f"first_content_ms={r['first_content_ms']:.1f} done_ms={r['done_ms']:.1f} "
        f"parallel_encode={parallel_ok} prompt_form={r['prompt_form']}"
    )


async def _latency_report_run(chat, tokenizer_manager: TokenizerManager):
    import asyncio
    import uuid

    import orjson

    from sglang.srt.entrypoints.openai import parallel_prompt_encode

    # A per-process cache_salt puts every warm-up KV entry in its own radix /
    # HiCache namespace: no request without this salt can match it.
    salt = f"latency_report-{uuid.uuid4().hex}"
    tokenizer = tokenizer_manager.tokenizer
    first = min(tokenizer_manager.context_len // 2, 65536)
    messages = [
        {"role": "system", "content": "You review engineering notes and answer briefly."},
        {
            "role": "user",
            "content": "Here are this quarter's engineering notes.\n\n"
            + _latency_report_text(tokenizer, first, 0)
            + "Which component is the biggest operational risk, and why?",
        },
    ]
    cache = getattr(chat, "_chat_template_cache", None)
    cached_keys = set(cache) if cache is not None else None
    rid = None
    try:
        for turn, max_tokens in _LR_TURNS:
            rid = f"latency_report-{turn}"
            body = orjson.dumps(
                {
                    "model": tokenizer_manager.served_model_name or "default",
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "rid": rid,
                    "cache_salt": salt,
                }
            )
            r = await asyncio.wait_for(
                _latency_report_turn(chat, body), _LR_TURN_TIMEOUT_S
            )
            rid = None
            parallel_ok = getattr(parallel_prompt_encode, "_parallel_ok", "n/a")
            logger.info(_latency_report_line(turn, max_tokens, r, parallel_ok))
            messages += [
                {"role": "assistant", "content": r["text"] or "The retry queue."},
                {
                    "role": "user",
                    "content": "More notes from the same quarter.\n\n"
                    + _latency_report_text(tokenizer, 768, 100000 * turn)
                    + "Does this change your answer?",
                },
            ]
    finally:
        if rid is not None:
            tokenizer_manager.abort_request(rid)
        if cached_keys is not None:
            for key in [k for k in cache if k not in cached_keys]:
                cache.pop(key, None)


@warmup("latency_report")
async def latency_report(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Time a long chat and two follow-up turns through the OpenAI chat path and
    log one line per turn. Runs only when named in --warmups; never raises."""
    try:
        if disaggregation_mode != "null":
            raise RuntimeError(f"needs disaggregation_mode null, got {disaggregation_mode}")
        from sglang.srt.entrypoints.http_server import app

        await _latency_report_run(app.state.openai_serving_chat, tokenizer_manager)
    except Exception as e:  # a diagnostic must never stop the server start
        logger.warning("latency_report warmup skipped: %r", e)
