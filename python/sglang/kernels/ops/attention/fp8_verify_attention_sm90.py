from __future__ import annotations
from typing import TYPE_CHECKING, Optional
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
if TYPE_CHECKING:
    from tvm_ffi.module import Module
Q_LEN = 8
GROUP = 8
HEAD_DIM = 64
MAX_SEGMENTS = 1024
MAX_CTAS = 256
SWA_FALLBACK_BATCH = 16
"""Sliding-window layers at or above this batch size fall back to FA3: the kernel's fixed start
latency is amortized over too few steps per CTA there. Larger windows spread their steps over
more CTAs and may prefer the kernel even here."""
_ROWS = Q_LEN * GROUP
@cache_once
def _module() -> Module:
    return load_jit(
        "fp8_verify_attention_sm90",
        cuda_files=["attention/fp8_verify_attention_sm90.cuh"],
        cuda_wrappers=[("run", "sglang::fp8_verify_sm90::run")],
    )
def is_supported(
    *,
    device: torch.device,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    q_len: int,
    page_size: int,
    kv_dtype: torch.dtype,
) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability(device) != (9, 0):
        return False
    return (
        kv_dtype == torch.float8_e4m3fn
        and head_dim == HEAD_DIM
        and v_head_dim == HEAD_DIM
        and q_len == Q_LEN
        and num_q_heads == GROUP * num_kv_heads
        and num_kv_heads % 2 == 0
        and page_size > 0
        and page_size & (page_size - 1) == 0
    )
class Fp8VerifyWorkspace:
    def __init__(self, device: torch.device):
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.num_ctas = min(sms, MAX_CTAS)
        partials = self.num_ctas * 2 * 2 * _ROWS
        self.o = torch.empty(partials * HEAD_DIM, dtype=torch.float32, device=device)
        self.lse = torch.empty(partials, dtype=torch.float32, device=device)
        self.seg = torch.empty(MAX_SEGMENTS + 1, dtype=torch.int32, device=device)
def fp8_verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    page_size: int,
    softmax_scale: float,
    window_left: int,
    workspace: Fp8VerifyWorkspace,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"q must be BF16 or E4M3, got {q.dtype}")
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    _module().run(
        q,
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        page_table,
        cache_seqlens,
        out,
        workspace.o,
        workspace.lse,
        workspace.seg,
        page_size,
        window_left,
        softmax_scale,
        min(workspace.num_ctas, (window_left + Q_LEN + 63) // 64)
        if window_left >= 0 and q.shape[0] == Q_LEN and q.shape[1] == 2 * GROUP
        else workspace.num_ctas,
    )
    return out
