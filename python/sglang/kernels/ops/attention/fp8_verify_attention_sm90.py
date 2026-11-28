"""FP8 page-size-1 verify attention on sm_90a with FA3's FP8 numerics (see the .cuh)."""

from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

FP8_VERIFY_MAX_QUERY_LEN = 8
# Measured on H200 (256-1024 within ~2 us at 80k keys).
_MIN_CHUNK = 256
_WINDOW_MIN_CHUNK = 64
# H200: the wide combine (a CTA merges a head's 8 rows) wins up to ~8 pieces per request;
# both combines are bitwise-equal.
_WIDE_COMBINE_MAX_PIECES_PER_REQUEST = 9


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "fp8_verify_attention_sm90",
        cuda_files=["attention/fp8_verify_attention_sm90.cuh"],
        cuda_wrappers=[("run", "fp8_verify_attention_sm90")],
    )


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def fp8_verify_norm_gate_exact(num_tokens: int, num_q_heads: int, device) -> bool:
    """Whether norm_gate.cuh picks the 8-byte vectors the fused gate reproduces."""
    return num_tokens * num_q_heads * 16 <= _num_sms(device.index or 0) * 256


def fp8_verify_attention_sm90(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    softmax_scale: float,
    out: Optional[torch.Tensor] = None,
    window_left: int = -1,
    gate: Optional[torch.Tensor] = None,
    gate_eps: float = 0.0,
) -> torch.Tensor:
    """Shapes: see the kernel's Doxygen; ``gate``: sigmoid(gate) * rms_norm(out) (norm_gate.cuh)."""
    batch_size, num_kv_heads = cache_seqlens.shape[0], k_cache.shape[1]
    # One CTA per SM; fixed per batch size, so a captured graph keeps its grid.
    num_pieces = max(
        _num_sms(q.device.index or 0) // (num_kv_heads // 2), batch_size + 1
    )
    if out is None:
        out = q.new_empty(q.shape, dtype=torch.bfloat16)
    partial_o = q.new_empty(num_pieces, num_kv_heads, 64, 64, dtype=torch.float32)
    partial_ml = q.new_empty(num_pieces, num_kv_heads, 64, 2, dtype=torch.float32)
    # FA3 forms scale * log2(e) from the FP32 scale.
    scale = struct.unpack("f", struct.pack("f", softmax_scale))[0]
    _jit_module().run(
        q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, out, partial_o,
        partial_ml, scale * math.log2(math.e),
        _MIN_CHUNK if window_left < 0 else _WINDOW_MIN_CHUNK, window_left,
        num_pieces <= _WIDE_COMBINE_MAX_PIECES_PER_REQUEST * batch_size, gate, gate_eps,
    )  # fmt: skip
    return out
