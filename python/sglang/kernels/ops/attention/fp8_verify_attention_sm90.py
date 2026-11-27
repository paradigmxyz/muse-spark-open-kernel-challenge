"""Speculative-verify attention over a paged FP8 KV cache on Hopper.

A drop-in for the FlashAttention-3 call of a target-verify step (every request
checks a block of 8 draft tokens, causal inside the block) when the KV cache is
FP8 e4m3: same inputs (e4m3 q, paged cache, page table, cache lengths, scalar
k/v descales, softmax scale, optional left window), same math (e4m3 QK and PV
products with fp32 accumulation, fp32 softmax). The keys of all requests are
split evenly over the SMs, so long contexts at small batch fill the GPU.

Supported: SM90, head dim 64, 8 query heads per KV head, an even power-of-two
number of KV heads, power-of-two page size, q_len 8, at most 120 requests.
``is_supported`` says whether a call qualifies; callers keep FA3 otherwise.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

Q_LEN = 8
HEAD_DIM = 64
GROUP = 8
# Mirrors MAXB in the CUDA source (per-request offsets kept in shared memory).
MAX_BATCH = 120
# Row offsets are 32-bit byte offsets into one layer's K (or V) buffer.
_MAX_CACHE_BYTES = 1 << 32

_workspaces: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
_ones: Dict[torch.device, torch.Tensor] = {}


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "fp8_verify_attention_sm90",
        cuda_files=["attention/fp8_verify_attention_sm90.cuh"],
        cuda_wrappers=[("run", "sglang::fp8_verify_attention_sm90::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _canonical(device) -> torch.device:
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    return device


def _rows(batch: int, num_kv_heads: int) -> int:
    return batch * (num_kv_heads // 2) * Q_LEN * 2 * GROUP


def reserve_workspace(device: torch.device, batch: int, num_kv_heads: int) -> None:
    """Allocate the zeroed accumulator for ``batch`` requests; call before CUDA graph capture."""
    device = _canonical(device)
    rows = _rows(min(batch, MAX_BATCH), num_kv_heads)
    ws = _workspaces.get(device)
    if ws is None or ws[1].numel() < rows:
        _workspaces[device] = (
            torch.zeros(rows * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(rows, dtype=torch.float32, device=device),
        )


def is_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_size: int,
    batch: int,
) -> bool:
    """q [batch * 8, HQ, 64] e4m3; k_cache / v_cache [pages, page_size, HKV, 64] e4m3."""
    if q.dim() != 3 or k_cache.dim() != 4 or not q.is_cuda:
        return False
    num_q_heads, head_dim = q.shape[1], q.shape[2]
    num_kv_heads = k_cache.shape[2]
    return (
        torch.cuda.get_device_capability(q.device)[0] == 9
        and q.dtype == torch.float8_e4m3fn
        and k_cache.dtype == torch.float8_e4m3fn
        and v_cache.dtype == torch.float8_e4m3fn
        and head_dim == HEAD_DIM
        and k_cache.shape[3] == HEAD_DIM
        and v_cache.shape[3] == HEAD_DIM
        and num_q_heads == GROUP * num_kv_heads
        and num_kv_heads % 2 == 0
        and num_kv_heads & (num_kv_heads - 1) == 0
        and page_size >= 1
        and page_size & (page_size - 1) == 0
        and k_cache.shape[1] == page_size
        and 1 <= batch <= MAX_BATCH
        and q.shape[0] == batch * Q_LEN
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and k_cache.numel() < _MAX_CACHE_BYTES
        and v_cache.numel() < _MAX_CACHE_BYTES
    )


def _scale(x: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
    if x is None:
        one = _ones.get(device)
        if one is None:
            one = _ones[device] = torch.ones(1, dtype=torch.float32, device=device)
        return one
    return x.reshape(-1)[:1].float()


def fp8_verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    softmax_scale: float,
    window_left: int = -1,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Causal attention of each request's 8 block tokens over its paged cache.

    Shapes as ``is_supported``; page_table int32 [batch, max_pages]; cache_seqlens
    int32 [batch], counting the block's own 8 rows (already stored). window_left
    follows FA3: a query at position p sees keys p - window_left .. p (-1: all).
    Descales are per-tensor (only the first value is read). Returns bf16
    [batch * 8, HQ, 64], or None when no workspace can be allocated (inside a
    CUDA graph capture that did not reserve one).
    """
    batch = cache_seqlens.shape[0]
    device = q.device
    num_kv_heads = k_cache.shape[2]
    rows = _rows(batch, num_kv_heads)
    ws = _workspaces.get(_canonical(device))
    if ws is None or ws[1].numel() < rows:
        if torch.cuda.is_current_stream_capturing():
            return None
        reserve_workspace(device, batch, num_kv_heads)
        ws = _workspaces[_canonical(device)]
    if out is None or not out.is_contiguous() or out.dtype != torch.bfloat16:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=device)
    num_ctas = _num_sms(_canonical(device).index) // (num_kv_heads // 2)
    _jit_module().run(
        q.contiguous(),
        k_cache.view(-1, num_kv_heads, HEAD_DIM),
        v_cache.view(-1, num_kv_heads, HEAD_DIM),
        page_table,
        cache_seqlens,
        _scale(k_descale, device),
        _scale(v_descale, device),
        ws[0],
        ws[1],
        out.view(q.shape),
        k_cache.shape[1],
        max(1, num_ctas),
        window_left + 1 if window_left >= 0 else 0,
        float(softmax_scale),
    )  # fmt: skip
    return out.view(q.shape)
