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


@warmup("token_ladder")
async def token_ladder(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Load the eager serving paths' kernels and JIT builds (token-count-sized GEMMs,
    prefix attention, decode/mixed batches) before serving; flushes empty the caches."""
    import asyncio
    import time

    from sglang.srt.runtime_context import get_exec, get_schedule

    t0, num_reqs, num_tokens = time.perf_counter(), 0, 0
    sched = get_schedule()
    chunk = sched.chunked_prefill_size or 8192
    chunk = chunk if chunk > 0 else 8192
    max_len = tokenizer_manager.context_len - 64
    max_bs = (
        sched.max_running_requests
        or get_exec().graph.cuda_graph_config.decode.max_bs
        or 1
    )
    tok = tokenizer_manager.tokenizer
    vocab = (
        getattr(tok, "vocab_size", None) or tokenizer_manager.model_config.vocab_size
    )
    skip = list(getattr(tok, "all_special_ids", None) or [])
    if hasattr(tok, "get_added_vocab"):
        skip += list(tok.get_added_vocab().values())
    rng = np.random.default_rng(0)

    def new_ids(n: int) -> List[int]:
        ids = rng.integers(0, vocab, size=n)
        ids[np.isin(ids, skip)] = 0 if 0 not in skip else vocab // 2
        return ids.tolist()

    async def run(ids: List[int], out: int = 1):
        nonlocal num_reqs, num_tokens
        req = GenerateReqInput(
            input_ids=ids,
            sampling_params={
                "max_new_tokens": out,
                "temperature": 0.0,
                "ignore_eos": True,
            },
            log_metrics=False,
        )
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
        num_reqs, num_tokens = num_reqs + 1, num_tokens + len(ids)

    async def flush():
        for _ in range(5):
            if (await tokenizer_manager.flush_cache(timeout_s=60)).success:
                return
            await asyncio.sleep(1)
        raise RuntimeError("token_ladder warmup: cache flush failed")

    # Every count up to max_bs, then ~6% steps to the chunk size with varied residues.
    sizes, n = list(range(1, max_bs + 1)), max_bs
    while n < chunk:
        n = min(n + max(8, n // 16), chunk)
        sizes.append(n - (len(sizes) % 4) * (n < chunk))
    for n in reversed(sizes):
        await run(new_ids(n))
        if n >= 1024:
            await flush()
    # A chunked long context, then extends and decode on top of it.
    for p in (min(3 * chunk + chunk // 3, max_len - 4096), 3 * chunk // 4 + 5):
        base = new_ids(p)
        await run(base, out=8)
        for e in (1, 7, 300, 3001):
            await run(base + new_ids(e), out=2)
        await flush()
    # Decode batches, then mixed batches: extends of odd and even size join decoding.
    for bs in sorted({1, 2, 3, 4, 6, 8, 12, 16, 24, max_bs}):
        await asyncio.gather(
            *(run(new_ids(64 + i), out=4) for i in range(min(bs, max_bs)))
        )
    for bs in (2, max(2, max_bs // 2)):
        decoding = asyncio.gather(*(run(new_ids(100 + i), out=80) for i in range(bs)))
        await asyncio.sleep(0.05)
        for e in (50, 51, 700, 5000, chunk // 2 + 3):
            await run(new_ids(e), out=2)
        await decoding
        await flush()

    await asyncio.sleep(1)  # last host-cache write-backs
    await flush()
    logger.info(
        "token_ladder warmup: %d requests, %d prompt tokens, %.1f s",
        num_reqs,
        num_tokens,
        time.perf_counter() - t0,
    )
