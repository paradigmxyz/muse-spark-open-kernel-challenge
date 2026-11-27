"""Short-query-block attention over a page-size-1 FP8 E4M3 KV cache on SM90 (speculative verify).

One split-KV kernel whose CTAs each gather whole 128-byte cache rows of a KV-head pair, plus a combine kernel; the
arithmetic is FlashAttention-3's FP8 path (see ``attention/paged_fp8_verify_attention.cuh``). Splits are planned on
the device from the sequence lengths, so CUDA graphs replay with any lengths.
"""

from __future__ import annotations

import logging
import math
import struct
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HEAD_DIM = 64
GROUP = 8  # query heads per KV head
MAX_Q_LEN = 8
_ROWS = 64  # query rows per KV head in a CTA: q_len * GROUP


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "paged_fp8_verify_attention",
        cuda_files=["attention/paged_fp8_verify_attention.cuh"],
        cuda_wrappers=[("run", "paged_fp8_verify_attention")],
    )


@cache_once
def _target_parts(device_index: int) -> int:
    # One wave: one CTA per SM.
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def is_supported(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: torch.dtype,
    page_size: int,
    device: torch.device,
) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
        and head_dim == HEAD_DIM
        and kv_dtype == torch.float8_e4m3fn
        and page_size == 1
        and num_kv_heads % 2 == 0
        and num_q_heads == GROUP * num_kv_heads
    )


def layout_supported(
    k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor
) -> bool:
    """The compact layouts the kernel addresses: K and V slots of num_kv_heads * 64 bytes back to back, and an int32
    page table with contiguous rows. Other pool layouts (e.g. token-major unified pools) keep FA3."""
    return (
        k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and k_cache.shape == v_cache.shape
        and page_table.dtype == torch.int32
        and page_table.dim() == 2
        and page_table.is_contiguous()
    )


def try_build() -> bool:
    """Compile the kernel now (outside graph capture); False if the build fails."""
    try:
        _jit_module()
    except Exception:  # a broken toolchain keeps FA3
        logger.warning(
            "paged FP8 verify attention kernel failed to build; using FA3",
            exc_info=True,
        )
        return False
    return True


def make_workspace(
    *, max_batch: int, num_kv_heads: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP32 partials for up to ``max_batch`` requests: one wave of CTAs, or one per (request, KV-head pair)."""
    parts = max(_target_parts(device.index), max_batch * (num_kv_heads // 2))
    ws_o = torch.empty(parts, 2, _ROWS, HEAD_DIM, dtype=torch.float32, device=device)
    ws_ml = torch.empty(parts, 2, _ROWS, 2, dtype=torch.float32, device=device)
    return ws_o, ws_ml


def max_batch_of(
    workspace: Tuple[torch.Tensor, torch.Tensor], num_kv_heads: int
) -> int:
    return workspace[0].shape[0] // (num_kv_heads // 2)


def paged_fp8_verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    softmax_scale: float,
    window_left: int,
    workspace: Tuple[torch.Tensor, torch.Tensor],
    out: Optional[torch.Tensor] = None,
    norm_gate: Optional[Tuple[Optional[torch.Tensor], torch.Tensor, float]] = None,
) -> torch.Tensor:
    """Causal attention of each request's ``q_len`` newest tokens over its cached keys.

    q: [batch * q_len, num_q_heads, 64] E4M3, token-major per request; k_cache / v_cache: [slots, ..., 64] E4M3 with
    num_kv_heads * 64 bytes per slot; page_table: [batch, >= max seqlen] int32 slots; cache_seqlens: [batch] int32
    including the q_len new tokens; window_left: FA3's left window (keys at query position - window_left and later),
    -1 for none; norm_gate: (norm weight [64] or None, gate [tokens, groups, heads_per_group * 64], eps) to write
    rms_norm(out) * weight * sigmoid(gate) per head instead of out. Returns [batch * q_len, num_q_heads, 64] BF16.
    """
    tokens, num_q_heads, head_dim = q.shape
    if out is None:
        out = torch.empty(
            tokens, num_q_heads, head_dim, dtype=torch.bfloat16, device=q.device
        )
    slots = k_cache.shape[0]
    # FA3 rounds the scale to FP32 before multiplying by log2(e) in double.
    scale32 = struct.unpack("f", struct.pack("f", softmax_scale))[0]
    weight, gate, eps = norm_gate if norm_gate is not None else (None, None, 0.0)
    _jit_module().run(
        q.view(torch.uint8),
        k_cache.view(torch.uint8).view(slots, -1),
        v_cache.view(torch.uint8).view(slots, -1),
        page_table,
        cache_seqlens,
        workspace[0],
        workspace[1],
        out,
        window_left,
        scale32 * math.log2(math.e),
        _target_parts(q.device.index),
        gate,
        weight,
        eps,
    )
    return out
