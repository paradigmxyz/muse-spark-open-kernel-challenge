"""Muse Spark's 8-token verify attention on Hopper, one fused kernel per layer.

Each call takes the fused QKV-and-gate projection of a verify block and
replaces the QK norm, RoPE, KV-cache write, FA3 attention and the gated output
norm of one layer: `verify_attention_sliding` for a 2,048-token window layer,
`verify_attention_full` for a full-context layer. Both read an FP8 E4M3 paged
cache of page size 1 through FA3's metadata (token-slot page table, lengths
that include the block). Which calls qualify is decided by the attention layer,
see ``srt/layers/muse_spark/muse_spark_verify_attention.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.attention.mha_q8kv8_prefill_sm90 import log2_softmax_scale

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 64
DRAFT_TOKENS = 8
# KV heads per rank: one KV-head pair, so both kernels' grids are a single wave.
NUM_KV_HEADS = 2
# The global-path combine needs one CTA per (request, part, KV-head pair) resident at once.
MAX_BATCH = 33
MIN_BATCH = 1
WINDOW = 2048
_SLOT_ROW_FLOATS = 128 * 72
_FULL_SLOT_FLOATS = 128 * (HEAD_DIM + 2)
_FULL_COUNTER_INTS = 2048


@cache_once
def _jit_sliding_module() -> Module:
    return load_jit(
        "muse_spark_verify_attention_sliding",
        cuda_files=["muse_spark/verify_attention_sliding.cuh"],
        cuda_wrappers=[("run", "muse_verify_sliding::run")],
    )


@cache_once
def _jit_full_module() -> Module:
    return load_jit(
        "muse_spark_verify_attention_full",
        cuda_files=["muse_spark/verify_attention_full.cuh"],
        cuda_wrappers=[("run", "muse_verify_full::run")],
    )


def supports_device(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


def max_batch(device: torch.device) -> int:
    """Largest batch the sliding kernel accepts: at that batch its 4 parts per
    request need one SM each at once."""
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return min(MAX_BATCH, num_sms // 4)


def sliding_slots_floats(num_kv_heads: int) -> int:
    """Floats of the sliding kernel's partial-row slots, for batches up to ``MAX_BATCH``."""
    hp = num_kv_heads // 2
    return hp * max(16 * 8, MAX_BATCH * 4) * _SLOT_ROW_FLOATS


def full_workspace_floats(num_kv_heads: int, device: torch.device) -> int:
    """Floats of the full kernel's partial slots: one per (KV-head pair, SM, 2)."""
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return (num_kv_heads // 2) * num_sms * 2 * _FULL_SLOT_FLOATS


def full_counter_ints(num_kv_heads: int) -> int:
    return (num_kv_heads // 2) * _FULL_COUNTER_INTS


def new_sliding_slots(num_kv_heads: int, device: torch.device) -> torch.Tensor:
    """The sentinel-filled slot buffer; the kernel leaves every slot it consumed sentinel-filled."""
    return torch.full(
        (sliding_slots_floats(num_kv_heads),), -1, dtype=torch.int32, device=device
    ).view(torch.float32)


def new_full_workspace(
    num_kv_heads: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The full kernel's partial slots and its zeroed arrival counters, which it resets itself."""
    return (
        torch.empty(
            (full_workspace_floats(num_kv_heads, device),),
            dtype=torch.float32,
            device=device,
        ),
        torch.zeros(
            (full_counter_ints(num_kv_heads),), dtype=torch.int32, device=device
        ),
    )


@debug_kernel_api
def verify_attention_sliding(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cache_loc: torch.Tensor,
    cache_seqlens: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    sm_scale_log2: float,
    qk_norm_eps: float,
    o_norm_eps: float,
    allow_cluster: bool = True,
) -> torch.Tensor:
    """One sliding-window layer's verify attention, writing the block's K/V to the cache."""
    out = torch.empty(
        (qkv.shape[0], (qkv.shape[1] - 2 * k_cache.shape[1] * HEAD_DIM) // 2),
        dtype=qkv.dtype,
        device=qkv.device,
    )
    _jit_sliding_module().run(
        qkv,
        positions,
        cache_loc,
        cache_seqlens,
        k_cache,
        v_cache,
        page_table,
        cos_sin_cache,
        slots,
        out,
        WINDOW,
        sm_scale_log2,
        qk_norm_eps,
        o_norm_eps,
        allow_cluster,
    )
    return out


@debug_kernel_api
def verify_attention_full(
    qkv: torch.Tensor,
    cache_loc: torch.Tensor,
    cache_seqlens: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    workspace: torch.Tensor,
    counters: torch.Tensor,
    *,
    sm_scale_log2: float,
    qk_norm_eps: float,
    o_norm_eps: float,
) -> torch.Tensor:
    """One full-context layer's verify attention (no RoPE), writing the block's K/V to the cache."""
    if page_table.shape[0] == 1 and page_table.stride(0) < page_table.shape[1]:
        # A lone row may carry any row stride; the kernel bounds the table by rows x stride.
        page_table = page_table.as_strided(
            page_table.shape, (page_table.shape[1], 1)
        )
    out = torch.empty(
        (qkv.shape[0], (qkv.shape[1] - 2 * k_cache.shape[1] * HEAD_DIM) // 2),
        dtype=qkv.dtype,
        device=qkv.device,
    )
    _jit_full_module().run(
        qkv,
        cache_loc,
        cache_seqlens,
        k_cache,
        v_cache,
        page_table,
        workspace,
        counters,
        out,
        sm_scale_log2,
        qk_norm_eps,
        o_norm_eps,
    )
    return out


__all__ = [
    "DRAFT_TOKENS",
    "HEAD_DIM",
    "MAX_BATCH",
    "MIN_BATCH",
    "NUM_KV_HEADS",
    "WINDOW",
    "log2_softmax_scale",
    "max_batch",
    "new_full_workspace",
    "new_sliding_slots",
    "supports_device",
    "verify_attention_full",
    "verify_attention_sliding",
]
