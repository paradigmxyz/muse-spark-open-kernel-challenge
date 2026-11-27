"""FP8 (E4M3) attention over a paged KV cache for a few query rows per request, on SM90.

The JIT kernel (``jit/csrc/attention/paged_fp8_verify_sm90.cuh``) computes a verify or decode step with the
precision and rounding points of FlashAttention-3's FP8 path, in its own block layout (so another FP32 summation
order): at most 64 packed query rows per request and KV head against a long key range.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

BLOCK_ROWS = 64
HEAD_DIM = 64
MAX_SPLITS = 64


@cache_once
def _jit_paged_fp8_verify_module() -> Module:
    return load_jit(
        "paged_fp8_verify_sm90",
        cuda_files=["attention/paged_fp8_verify_sm90.cuh"],
        cuda_wrappers=[
            ("run", "paged_fp8_verify_attention"),
            ("plan", "paged_fp8_tile_plan"),
        ],
        # --use_fast_math: exp2 of the softmax as the ex2.approx instruction, as in FlashAttention-3's build.
        extra_cuda_cflags=[
            "-O3",
            "-DNDEBUG",
            "-DCUTE_USE_PACKED_TUPLE=1",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "--use_fast_math",
        ],
        extra_dependencies=["cutlass"],
    )


# FP32 scratch of the split key ranges: one buffer per device serves every call that fits it (calls on a device
# run one after the other). A buffer is never replaced, because a captured CUDA graph keeps its address.
_scratch: Dict[torch.device, List[Tuple[int, torch.Tensor, torch.Tensor]]] = {}
# The smallest scratch, in blocks: about twice an SM90 device's block slots, so one buffer serves a server.
_SCRATCH_BLOCKS = 768


def _split_scratch(device: torch.device, batch: int, kv_heads: int, splits: int):
    blocks = 0 if splits == 1 else batch * kv_heads * splits
    buffers = _scratch.setdefault(device, [])
    for capacity, o_partial, lse_partial in buffers:
        if capacity >= blocks:
            return o_partial, lse_partial
    capacity = 0 if blocks == 0 else max(blocks, _SCRATCH_BLOCKS)
    o_partial = torch.empty(capacity * BLOCK_ROWS * HEAD_DIM, dtype=torch.float32, device=device)
    lse_partial = torch.empty(capacity * BLOCK_ROWS, dtype=torch.float32, device=device)
    buffers.append((capacity, o_partial, lse_partial))
    return o_partial, lse_partial


KEYS_PER_TILE = 128


def warm_up() -> None:
    """Compile (or load) the kernel module, e.g. before a CUDA graph capture."""
    _jit_paged_fp8_verify_module()


def cache_layout_fits(cache: torch.Tensor) -> bool:
    """Whether a paged KV view is one row of ``heads * 64`` bytes (or a wider slot) per token, pages in line."""
    if cache.dtype != torch.float8_e4m3fn or cache.ndim not in (3, 4):
        return False
    stride = cache.stride()
    if cache.shape[-1] != HEAD_DIM or stride[-1] != 1 or stride[-2] != HEAD_DIM:
        return False
    if stride[-3] < cache.shape[-2] * HEAD_DIM or stride[-3] % 16 != 0:
        return False
    return cache.ndim == 3 or stride[0] == cache.shape[1] * stride[1]


MIN_BATCH = 3

# Blocks of this kernel that an SM runs at the same time (their registers and shared memory allow three).
_BLOCKS_PER_SM = 3


@functools.lru_cache(maxsize=None)
def block_slots(device: torch.device) -> int:
    """Blocks of the kernel that run at the same time on a device."""
    return _BLOCKS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count


def choose_splits(batch: int, kv_heads: int, sliding: bool, device: torch.device) -> int:
    """Blocks per (request, KV head) of a call, or 0 where FlashAttention serves the call better.

    The kernel pays off where a call has many key tiles to share among the SMs: full-attention layers (sliding
    windows are not routed here) from ``MIN_BATCH`` requests up; below that, measured on SM90 with two KV heads,
    FlashAttention's own key split was as fast. The blocks of a call fill the SMs' block slots once.
    """
    if sliding or batch < MIN_BATCH:
        return 0
    return max(1, min(MAX_SPLITS, block_slots(device) // (batch * kv_heads)))


TilePlan = Tuple[torch.Tensor, torch.Tensor]


def paged_fp8_tile_plan(
    page_table: torch.Tensor,  # [batch, pages] int32
    seqlens_k: torch.Tensor,  # [batch] int32
    page_size: int = 1,
    splits: int = 1,
    out: Optional[TilePlan] = None,
) -> TilePlan:
    """The plan of a page table for calls with ``splits`` splits: (tile rows, split bounds).

    Tile rows [batch, tiles]: a tile's first cache row if the request fills it with consecutive rows (such a
    tile is fetched with bulk copies), else -1. Split bounds [batch, splits + 1]: the first tile of each split,
    placed so that the splits cost about the same. One plan serves every layer over the same page table.
    """
    if out is None:
        batch = seqlens_k.shape[0]
        tiles = -(-page_table.shape[1] * page_size // KEYS_PER_TILE)
        out = (
            torch.empty((batch, tiles), dtype=torch.int32, device=page_table.device),
            torch.empty((batch, splits + 1), dtype=torch.int32, device=page_table.device),
        )
    _jit_paged_fp8_verify_module()["plan"](page_table, seqlens_k, out[0], out[1], page_size)
    return out


def paged_fp8_verify_attention(
    q: torch.Tensor,  # [rows, q_heads, 64] float8_e4m3fn
    k_cache: torch.Tensor,  # [tokens, kv_heads, 64] or [pages, page_size, kv_heads, 64] float8_e4m3fn
    v_cache: torch.Tensor,
    page_table: torch.Tensor,  # [batch, pages] int32
    seqlens_k: torch.Tensor,  # [batch] int32, the new rows included
    cu_seqlens_q: torch.Tensor,  # [batch + 1] int32
    softmax_scale: float,
    *,
    window_left: int = -1,
    splits: int = 1,
    tile_plan: Optional[TilePlan] = None,  # from paged_fp8_tile_plan for this page table and split count
    out: Optional[torch.Tensor] = None,  # [rows, q_heads, 64] bfloat16
) -> torch.Tensor:
    """Causal attention of each request's last rows against its keys; ``window_left`` keys back if >= 0."""
    rows, q_heads, head_dim = q.shape
    kv_heads = k_cache.shape[-2]
    page_size = k_cache.shape[1] if k_cache.ndim == 4 else 1
    kv_row_stride = k_cache.stride(-3)
    kv_rows = k_cache.shape[0] * page_size
    if tile_plan is None:
        tile_plan = paged_fp8_tile_plan(page_table, seqlens_k, page_size, splits)
    if out is None:
        out = torch.empty((rows, q_heads, head_dim), dtype=torch.bfloat16, device=q.device)
    o_partial, lse_partial = _split_scratch(q.device, seqlens_k.shape[0], kv_heads, splits)
    _jit_paged_fp8_verify_module()["run"](
        q.view(torch.uint8),
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        page_table,
        seqlens_k,
        cu_seqlens_q,
        tile_plan[0],
        tile_plan[1],
        out,
        o_partial,
        lse_partial,
        kv_heads,
        kv_rows,
        kv_row_stride,
        page_size,
        splits,
        window_left,
        float(softmax_scale),
    )
    return out
