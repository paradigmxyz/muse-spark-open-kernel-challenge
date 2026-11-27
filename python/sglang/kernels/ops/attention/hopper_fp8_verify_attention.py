"""Split-KV attention of a speculative verify block over an FP8 paged KV cache on Hopper,
bit-identical to the FlashAttention-3 call it replaces (see
csrc/attention/hopper_fp8_verify_attn.cuh)."""

from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from sglang.kernels.jit.utils import (
    cache_once,
    get_jit_cuda_arch,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The tile of FA3's kernel for this case: packed query rows x keys of a block.
TILE_ROWS = 64
TILE_KEYS = 128
HEAD_DIM = 64
_MAX_SPLITS = 128
# Blocks of keys in flight per CTA; one is being multiplied, one transposed, the rest in transit.
_STAGES = 4
# Key blocks a tile must keep for two tiles per SM to beat one (H200: with 5 the doubled
# merge and the tiles' start-up cost more than the pair saves, with 10 they do not).
_MIN_TILE_KEY_BLOCKS = 8


@cache_once
def _jit_module(stages: int) -> Module:
    args = make_cpp_args(stages)
    return load_jit(
        "hopper_fp8_verify_attn",
        *args,
        cuda_files=["attention/hopper_fp8_verify_attn.cuh"],
        cuda_wrappers=[("run", f"fp8_verify_attn::HopperFp8VerifyAttn<{args}>::run")],
        extra_cuda_cflags=[
            "-O3",
            "-DNDEBUG",
            "-DCUTE_USE_PACKED_TUPLE=1",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "--use_fast_math",
        ],
        extra_dependencies=["cutlass"],
    )


@cache_once
def _is_sm90() -> bool:
    return (
        torch.cuda.is_available()
        and not is_hip_runtime()
        and get_jit_cuda_arch().major == 9
    )


def fa3_num_splits(
    total_q: int, q_per_kv: int, kv_heads: int, seqlen_k: int, window_left: int, num_sm: int
) -> int:
    """The split count FA3 allocates for these rows (``get_num_splits`` and
    ``num_splits_heuristic`` of its Hopper build, in its single-precision arithmetic).
    """
    f32 = np.float32
    total_m_blocks = math.ceil(total_q * q_per_kv / TILE_ROWS) * kv_heads
    keys = seqlen_k if window_left < 0 else min(seqlen_k, window_left + 1 + TILE_ROWS)
    num_n_blocks = math.ceil(keys / TILE_KEYS)
    if f32(total_m_blocks) >= f32(0.8) * f32(num_sm) or num_n_blocks <= 4:
        return 1
    efficiency = []
    for num_splits in range(1, min(_MAX_SPLITS, num_sm, num_n_blocks) + 1):
        n_waves = f32(total_m_blocks * num_splits) / f32(num_sm)
        efficiency.append(n_waves / np.ceil(n_waves))
    threshold = 0.85 * float(max(efficiency))
    return next(i + 1 for i, e in enumerate(efficiency) if float(e) >= threshold)


def hopper_fp8_verify_attention_supported(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, max_seqlen_q: int
) -> bool:
    """Whether the kernel covers attention of these queries over this paged cache:
    FP8 E4M3 throughout, head_dim 64, one cache row per page, grouped queries, and at
    most 64 query rows per request and KV head (FA3's single-warpgroup tile)."""
    q_heads, kv_heads = q.shape[-2], k_cache.shape[-2]
    return (
        _is_sm90()
        and q.dtype == k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and q.shape[-1] == k_cache.shape[-1] == v_cache.shape[-1] == HEAD_DIM
        and k_cache.dim() == 4
        and k_cache.shape[1] == 1
        and k_cache.shape == v_cache.shape
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and q_heads % kv_heads == 0
        and max_seqlen_q * (q_heads // kv_heads) <= TILE_ROWS
    )


def hopper_fp8_verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float,
    window_left: int = -1,
    out: Optional[torch.Tensor] = None,
    tiles_per_sm: int = 1,
) -> Optional[torch.Tensor]:
    """Causal attention of ``q [total_q, q_heads, 64]`` (request ``i`` owns rows
    ``cu_seqlens_q[i]:cu_seqlens_q[i + 1]``, the last positions of its
    ``cache_seqlens[i]`` cached tokens) over the paged cache ``[pages, 1, kv_heads, 64]``
    addressed by ``page_table [batch, max_pages]``; ``window_left >= 0`` limits a query
    to that many earlier tokens.

    ``tiles_per_sm`` 1 keeps FA3's split count and bits. An SM holds two of this kernel's
    tiles; with 2 the keys are split for that many where a tile keeps enough key blocks
    (no window, more than one request at long contexts). Faster, and another realisation
    of FA3's FP8 softmax quantisation, as FA3's own count for another batch is.
    """
    total_q, q_heads, _ = q.shape
    kv_heads = k_cache.shape[-2]
    seqlen_k = page_table.shape[1]
    if out is not None and not out.is_contiguous():
        return None
    page_table, cache_seqlens, cu_seqlens_q = (
        t.to(torch.int32).contiguous() for t in (page_table, cache_seqlens, cu_seqlens_q)
    )
    if window_left >= seqlen_k - 1:
        window_left = -1
    num_sm = torch.cuda.get_device_properties(q.device).multi_processor_count
    tiles = math.ceil(total_q * (q_heads // kv_heads) / TILE_ROWS) * kv_heads
    if (
        window_left < 0
        and tiles * math.ceil(seqlen_k / TILE_KEYS)
        >= _MIN_TILE_KEY_BLOCKS * tiles_per_sm * num_sm
    ):
        # FA3's split rule, here and in the kernel, for that many tile slots.
        num_sm *= tiles_per_sm
    num_splits = fa3_num_splits(
        total_q, q_heads // kv_heads, kv_heads, seqlen_k, window_left, num_sm
    )
    if num_splits == 1:
        return None
    o_partial = q.new_empty((num_splits, q_heads, total_q, HEAD_DIM), dtype=torch.float32)
    lse_partial = q.new_empty((num_splits, q_heads, total_q), dtype=torch.float32)
    if out is None:
        out = q.new_empty((total_q, q_heads, HEAD_DIM), dtype=torch.bfloat16)
    scale = struct.unpack("f", struct.pack("f", softmax_scale))[0]
    _jit_module(_STAGES).run(
        q,
        k_cache.view(-1, kv_heads, HEAD_DIM),
        v_cache.view(-1, kv_heads, HEAD_DIM),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        o_partial,
        lse_partial,
        out,
        window_left,
        scale * math.log2(math.e),
        num_sm,
    )
    return out
