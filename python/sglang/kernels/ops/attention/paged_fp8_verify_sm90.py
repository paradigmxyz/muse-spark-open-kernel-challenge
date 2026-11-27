"""Paged FP8 attention for short causal query blocks (speculative verify) on Hopper.

Every request attends with at most ``64 // group`` query tokens (``group`` = query heads per KV
head), bottom-right causal, to an FP8 E4M3 paged KV cache with unit scales and head_dim 64.
QK^T is FA3's e4m3 x e4m3 -> fp32 product; P is kept in f16 (FA3 rounds it to e4m3) against V
widened exactly to f16; accumulation and the split-KV merge are fp32. See the .cuh for the layout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HEAD_DIM = 64
ROWS_PER_KV_HEAD = 64  # query rows (tokens x group) one consumer warpgroup holds
MAX_BATCH = 1024
_ROWS_PER_PAIR = 2 * ROWS_PER_KV_HEAD


@cache_once
def _jit_module(group: int, merge_rows: int) -> Module:
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("paged_fp8_verify_attention requires an SM90 (Hopper) GPU")
    if group < 1 or ROWS_PER_KV_HEAD % group:
        raise RuntimeError(f"unsupported GQA group size {group}")
    use_pdl = is_arch_support_pdl()
    return load_jit(
        "paged_fp8_verify_sm90",
        group,
        merge_rows,
        use_pdl,
        cuda_files=["attention/paged_fp8_verify_sm90.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"PagedFp8VerifyAttention<{group}, {merge_rows}, {str(use_pdl).lower()}>::run",
            )
        ],
        # exp2f -> ex2.approx.ftz.f32, the instruction FA3's softmax uses.
        extra_cuda_cflags=["--use_fast_math"],
    )


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def workspace_bytes(num_chunks: int, batch_size: int, num_kv_heads: int) -> int:
    """Split-KV partials: (O [rows, 64] fp32, (rowmax, rowsum) fp32) per chunk-request-parity slot."""
    slots = (num_chunks + batch_size) * 2 * (num_kv_heads // 2) * _ROWS_PER_PAIR
    return slots * (HEAD_DIM * 4 + 8)


def paged_fp8_verify_supported(
    *,
    device_capability: tuple[int, int],
    kv_cache_dtype: torch.dtype,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_seqlen_q: int,
    page_size: int,
) -> bool:
    """Whether the kernel covers this attention configuration; the batch must also be <= MAX_BATCH."""
    if tuple(device_capability) != (9, 0) or kv_cache_dtype != torch.float8_e4m3fn:
        return False
    if head_dim != HEAD_DIM or num_kv_heads % 2 or num_q_heads % num_kv_heads:
        return False
    group = num_q_heads // num_kv_heads
    return (
        ROWS_PER_KV_HEAD % group == 0
        and 1 <= max_seqlen_q * group <= ROWS_PER_KV_HEAD
        and page_size >= 1
        and page_size & (page_size - 1) == 0
    )


def paged_fp8_verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float,
    page_size: int = 1,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Causal attention of each request's query block to its paged FP8 KV cache (SM90).

    q: [num_tokens, num_q_heads, 64] float8_e4m3fn, contiguous; request ``b`` owns rows
    ``cu_seqlens_q[b]:cu_seqlens_q[b + 1]`` and its last query token sits at KV position
    ``cache_seqlens[b] - 1``. k_cache / v_cache: [num_pages * page_size, num_kv_heads, 64]
    float8_e4m3fn. page_table: [batch, max_pages] int32. Returns bf16 like ``q``; rows of tokens
    outside ``cu_seqlens_q`` are left untouched.
    """
    num_q_heads, num_kv_heads = q.shape[1], k_cache.shape[1]
    batch = cache_seqlens.shape[0]
    num_chunks = _num_sms(q.device.index)
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    if workspace is None:
        workspace = torch.empty(
            workspace_bytes(num_chunks, batch, num_kv_heads),
            dtype=torch.uint8,
            device=q.device,
        )
    # Each request's rows have ~2 * (num_chunks / batch + 1) split partials; spread them over more
    # threads when there are many (measured on H100: rows per CTA 1 below batch 8, 2 below 32, else 8).
    merge_rows = 1 if batch < 8 else 2 if batch < 32 else 8
    module = _jit_module(num_q_heads // num_kv_heads, merge_rows)
    module.run(
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        workspace,
        page_size.bit_length() - 1,
        softmax_scale,
        num_chunks,
    )
    return out
