"""Muse Spark attention fusion on the FA3 backend for decode and verify steps.

Prep (``SGLANG_ENABLE_MUSE_SPARK_FUSED_ATTN_PREP``): FusedQKNorm also stores K and V
to the FP8 KV cache and returns q in FP8, the mode the TRT-LLM backend already runs.
It replaces the separate K and V casts, store_cache and the query cast; the kernel
math is unchanged, so q, the cache bytes and the attention output stay bit-identical.
The cache rows and write slots come from the FA backend's ``get_fused_kv_write_buffers``.

Checked once at load against the stock chain on synthetic steps; a failure disables
the fusion for the process.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import msgspec
import torch

from sglang.srt.distributed import get_tp_group
from sglang.srt.environ import envs
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

_FP8 = torch.float8_e4m3fn


class _FusionState:
    def __init__(self) -> None:
        self.prep = envs.SGLANG_ENABLE_MUSE_SPARK_FUSED_ATTN_PREP.get()
        # Stays off until the load-time self-test has run and passed.
        self.tested = False
        # Whether the first decode or verify step logged if prep engaged.
        self.prep_reported = False


_STATE = _FusionState()


# ===== Eligibility =====


def _plain_pool(pool) -> bool:
    """Token-slot pools whose ``set_kv_buffer`` is a cast plus a row scatter."""
    if type(pool) is SWAKVPool:
        return (
            type(pool.full_kv_pool) is MHATokenToKVPool
            and type(pool.swa_kv_pool) is MHATokenToKVPool
        )
    return type(pool) is MHATokenToKVPool


def _is_fa3(backend) -> bool:
    # Imported here: the FA3 backend loads sgl_kernel, which needs a CUDA driver.
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    return isinstance(backend, FlashAttentionBackend)


def _fa3_unsupported_reason(*, layer: RadixAttention, backend, pool) -> Optional[str]:
    """The first backend or pool condition that keeps a step on the stock chain, or None.

    ``get_fused_kv_write_buffers`` checks the rest (scales, cross attention, context
    parallelism, skipped or translated KV cache, row layout)."""
    if not _is_fa3(backend):
        return f"attention backend is {type(backend).__name__}, not FA3"
    if backend.fa_impl_ver != 3:
        return f"FA version {backend.fa_impl_ver}"
    if backend.page_size != 1:
        return f"page size {backend.page_size}"
    if backend.kv_cache_dtype != _FP8 or backend.kv_cache_is_mxfp8:
        mxfp8 = backend.kv_cache_is_mxfp8
        return f"KV cache dtype {backend.kv_cache_dtype} (MXFP8: {mxfp8})"
    if not _plain_pool(pool):
        return f"KV pool {type(pool).__name__} is not a plain token pool"
    return None


def _kv_store(
    *, layer: RadixAttention, backend, forward_batch: ForwardBatch
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """The layer's cache as [slots, Hkv * D] E4M3 rows plus this step's write slots."""
    buffers = backend.get_fused_kv_write_buffers(
        layer, forward_batch, allow_fp8_e4m3=True
    )
    if buffers is None:
        return None
    k_cache, v_cache, locations = buffers
    if not all(
        cache.dtype == _FP8 and cache.dim() == 3 and cache.is_contiguous()
        for cache in (k_cache, v_cache)
    ):
        return None
    return (
        k_cache.view(k_cache.shape[0], -1),
        v_cache.view(v_cache.shape[0], -1),
        locations,
    )


def _report_prep(
    *, layer: RadixAttention, backend, pool, forward_batch: ForwardBatch
) -> None:
    """Rank 0, at the first decode or verify step: whether prep engaged, else why not."""
    _STATE.prep_reported = True
    if get_tp_group().rank_in_group != 0:
        return
    if not _STATE.tested:
        reason = "the load-time self-test did not run"
    else:
        reason = _fa3_unsupported_reason(layer=layer, backend=backend, pool=pool)
        if reason is None and (
            _kv_store(layer=layer, backend=backend, forward_batch=forward_batch) is None
        ):
            reason = (
                "the FA backend declines a fused FP8 KV write for this layer and step"
            )
    if reason is None:
        logger.info(
            "[muse-attn] fused %s engaged on decode and verify steps", _NAMES["prep"]
        )
    else:
        logger.warning(
            "[muse-attn] fused %s passed its self-test but does not engage on decode "
            "and verify steps: %s",
            _NAMES["prep"],
            reason,
        )


def fa3_kv_store(
    *, layer: RadixAttention, backend, pool, forward_batch: ForwardBatch
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """FusedQKNorm's ``kv_store`` for an FA3 step, or None to keep the stock chain."""
    mode = forward_batch.forward_mode
    if not (_STATE.prep and (mode.is_decode() or mode.is_target_verify())):
        return None
    if not _STATE.prep_reported:
        _report_prep(
            layer=layer, backend=backend, pool=pool, forward_batch=forward_batch
        )
    if not _STATE.tested or (
        _fa3_unsupported_reason(layer=layer, backend=backend, pool=pool) is not None
    ):
        return None
    return _kv_store(layer=layer, backend=backend, forward_batch=forward_batch)


# ===== Load-time self-test against the stock chain =====


class SelfTestLayer(msgspec.Struct, frozen=True):
    """One attention layer's stock ops and geometry, as the self-test drives them."""

    qk_norm: Callable  # FusedQKNorm: (qkv, positions, cos_sin, kv_store=...) -> (q, k)
    o_norm_gate: Callable  # FusedRMSNormGate: (attn_out [T, Hq*D], gate) -> [T, Hq*D]
    cos_sin_cache: Optional[torch.Tensor]  # fp32 [max_pos, D]; None without RoPE
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    scaling: float
    eps: float
    window: int  # keys a query sees, itself included; 0 for full attention


class _Step(msgspec.Struct, frozen=True):
    """A synthetic decode or verify step over a paged FP8 cache (page size one)."""

    qkv: torch.Tensor  # bf16 [T, (2 Hq + 2 Hkv) D]
    positions: torch.Tensor  # int64 [T]
    cache_loc: torch.Tensor  # int64 [T]; 0 for the padding request
    page_table: torch.Tensor  # int32 [B, pages]
    cache_seqlens: torch.Tensor  # int32 [B], step tokens included
    cu_seqlens_q: torch.Tensor  # int32 [B + 1]
    k_cache: torch.Tensor  # E4M3 [slots, Hkv * D], initial contents
    v_cache: torch.Tensor
    live_tokens: torch.Tensor  # bool [T]: False on the padding request
    q_len: int


# (q_len, batch): decode and 8-token verify steps, one to 32 requests, odd counts included.
_SELF_TEST_SHAPES = (
    (1, 1),
    (1, 4),
    (1, 5),
    (1, 32),
    (8, 1),
    (8, 4),
    (8, 5),
    (8, 16),
    (8, 32),
)
# Cached keys per request, cycled: empty, short, around the 2,048-key window and beyond it.
_SELF_TEST_LENS = (0, 3, 37, 2041, 2047, 2048, 2049, 2300, 3000)


class _SelfTestFailure(Exception):
    pass


@torch.no_grad()
def run_load_self_test(
    *, sliding: Optional[SelfTestLayer], full: Optional[SelfTestLayer]
) -> None:
    """Check the enabled fusion once per process; a failure disables it with one log line."""
    if _STATE.tested or not _STATE.prep:
        return
    _STATE.tested = True
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9):
        _disable("prep", "needs FA3 on SM90")
        return
    layers = [layer for layer in (sliding, full) if layer is not None]
    try:
        _report("prep", _check_prep(layers))
    except Exception as e:
        _disable("prep", repr(e))
    finally:
        torch.cuda.empty_cache()


def _disable(fusion: str, reason: str) -> None:
    if not getattr(_STATE, fusion):
        return
    setattr(_STATE, fusion, False)
    logger.warning(
        "[muse-attn] fused %s disabled, keeping the stock attention chain: %s",
        _NAMES[fusion],
        reason,
    )


def _report(fusion: str, summary: str) -> None:
    if get_tp_group().rank_in_group == 0:
        logger.info("[muse-attn] fused %s on: %s", _NAMES[fusion], summary)


_NAMES = {"prep": "attention prep (QK norm + KV store + q cast)"}


def _synthetic_step(
    layer: SelfTestLayer, *, q_len: int, batch: int, generator: torch.Generator
) -> _Step:
    """Random q/k/v and cache contents, cached lengths from ``_SELF_TEST_LENS``, scattered
    cache slots (slot 0 reserved) and, when batch > 1, a CUDA-graph padding request last.
    """
    hq, hkv, d = layer.num_q_heads, layer.num_kv_heads, layer.head_dim
    device = generator.device
    live = batch - 1 if batch > 1 else batch
    cached = [
        _SELF_TEST_LENS[(i * 5 + q_len) % len(_SELF_TEST_LENS)] for i in range(live)
    ]
    seqlens = [n + q_len for n in cached] + [1 + q_len] * (batch - live)
    slots = 1 + torch.randperm(sum(seqlens[:live]), generator=generator, device=device)
    page_table = torch.zeros((batch, max(seqlens)), dtype=torch.int32, device=device)
    start = 0
    for b in range(live):
        page_table[b, : seqlens[b]] = slots[start : start + seqlens[b]].int()
        start += seqlens[b]
    tokens = batch * q_len
    seq_t = torch.tensor(seqlens, dtype=torch.int64, device=device)
    j = torch.arange(q_len, device=device)
    positions = ((seq_t - q_len)[:, None] + j[None, :]).reshape(-1)
    cache_loc = torch.gather(
        page_table.long(), 1, positions.view(batch, q_len)
    ).reshape(-1)
    live_tokens = (torch.arange(batch, device=device) < live).repeat_interleave(q_len)
    cache_loc = torch.where(live_tokens, cache_loc, 0)
    width = (2 * hq + 2 * hkv) * d
    qkv = torch.randn(tokens, width, generator=generator, device=device).bfloat16()
    num_slots = 1 + int(slots.numel())

    def cache() -> torch.Tensor:
        x = torch.randn(num_slots, hkv * d, generator=generator, device=device)
        return x.to(_FP8)

    return _Step(
        qkv=qkv,
        positions=positions,
        cache_loc=cache_loc,
        page_table=page_table,
        cache_seqlens=seq_t.int(),
        cu_seqlens_q=torch.arange(
            0, tokens + 1, q_len, dtype=torch.int32, device=device
        ),
        k_cache=cache(),
        v_cache=cache(),
        live_tokens=live_tokens,
        q_len=q_len,
    )


def _rope_args(layer: SelfTestLayer, step: _Step) -> tuple:
    return () if layer.cos_sin_cache is None else (step.positions, layer.cos_sin_cache)


def _stock_prep(layer: SelfTestLayer, step: _Step, k_cache, v_cache) -> torch.Tensor:
    """FusedQKNorm, then set_kv_buffer's cast + scatter and FA3's query cast; returns q8."""
    hq, hkv, d = layer.num_q_heads, layer.num_kv_heads, layer.head_dim
    q, k = layer.qk_norm(step.qkv, *_rope_args(layer, step))
    v = step.qkv[:, (hq + hkv) * d : (hq + 2 * hkv) * d]
    # Index through uint8: CUDA index_put has no float8 kernel (the pool stores uint8 too).
    k_cache.view(torch.uint8)[step.cache_loc] = (
        k.reshape(-1, hkv * d).to(_FP8).view(torch.uint8)
    )
    v_cache.view(torch.uint8)[step.cache_loc] = v.to(_FP8).view(torch.uint8)
    return q.reshape(-1, hq, d).to(_FP8)


def _fa3_gated(layer: SelfTestLayer, step: _Step, q8, k_cache, v_cache) -> torch.Tensor:
    """FA3 over the paged cache as the backend calls it, then the stock output norm-gate."""
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

    hq, hkv, d = layer.num_q_heads, layer.num_kv_heads, layer.head_dim
    out = flash_attn_with_kvcache(
        q=q8.view(-1, hq, d),
        k_cache=k_cache.view(-1, 1, hkv, d),
        v_cache=v_cache.view(-1, 1, hkv, d),
        page_table=step.page_table,
        cache_seqlens=step.cache_seqlens,
        cu_seqlens_q=step.cu_seqlens_q,
        max_seqlen_q=step.q_len,
        softmax_scale=layer.scaling,
        causal=True,
        window_size=(layer.window - 1, 0) if layer.window else (-1, -1),
    )
    out = out[0] if isinstance(out, tuple) else out
    gate = step.qkv[:, (hq + 2 * hkv) * d :]
    return layer.o_norm_gate(out.reshape(-1, hq * d), gate)


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _check_prep(layers: list[SelfTestLayer]) -> str:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    for layer in layers:
        for q_len, batch in _SELF_TEST_SHAPES:
            step = _synthetic_step(layer, q_len=q_len, batch=batch, generator=generator)
            where = f"{'sliding' if layer.window else 'full'} layer, q_len={q_len}, batch={batch}"
            k_ref, v_ref = step.k_cache.clone(), step.v_cache.clone()
            q8_ref = _stock_prep(layer, step, k_ref, v_ref)
            k_got, v_got = step.k_cache.clone(), step.v_cache.clone()
            q8_got, _ = layer.qk_norm(
                step.qkv,
                *_rope_args(layer, step),
                kv_store=(k_got, v_got, step.cache_loc),
            )
            # Slot 0 is the CUDA-graph padding slot, which the fused store skips.
            if not (
                _bytes_equal(q8_got.reshape(q8_ref.shape), q8_ref)
                and _bytes_equal(k_got[1:], k_ref[1:])
                and _bytes_equal(v_got[1:], v_ref[1:])
            ):
                raise _SelfTestFailure(f"q or KV cache bytes differ ({where})")
            out_ref = _fa3_gated(layer, step, q8_ref, k_ref, v_ref)
            out_got = _fa3_gated(layer, step, q8_got, k_got, v_got)
            if not torch.equal(out_got[step.live_tokens], out_ref[step.live_tokens]):
                raise _SelfTestFailure(f"attention outputs differ ({where})")
    return (
        f"q, KV cache bytes and outputs bit-exact vs stock over {len(_SELF_TEST_SHAPES)} "
        f"decode/verify shapes x {len(layers)} layer kinds"
    )
