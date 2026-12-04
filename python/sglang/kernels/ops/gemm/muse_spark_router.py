"""Muse Spark bf16 router score GEMM (CUDA JIT, sm_90a / Hopper)."""
from __future__ import annotations
from typing import Optional
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
_K = 8192
_N_EXPERTS = 256
_MAX_M = 256
_MAX_SPLIT = 16
_ZC_ENTRIES = 64
@cache_once
def _module():
    return load_jit(
        "muse_spark_bf16_router",
        cuda_files=["muse_spark/muse_spark_bf16_router.cuh"],
        # cgemv (WU-4 qkv m=1 projection) is exported from the same module/kernels.
        cuda_wrappers=[("rgemv", "rgemv"), ("rk", "rk"), ("cgemv", "cgemv")],
    )
def ensure_ready() -> None:
    if _is_hopper():
        _module()
_zc_cache: dict[torch.device, torch.Tensor] = {}
def _zc_buffer(device: torch.device) -> torch.Tensor:
    buf = _zc_cache.get(device)
    if buf is None:
        buf = torch.zeros(_ZC_ENTRIES, dtype=torch.int32, device=device)
        _zc_cache[device] = buf
    return buf
def _is_hopper() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (9, 0)
def _supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        _is_hopper()
        and weight.shape == (_N_EXPERTS, _K)
        and x.dim() == 2
        and x.shape[1] == _K
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.float32
        and x.is_contiguous()
        and weight.is_contiguous()
    )
def _rd(fired: bool, reason: str = "") -> None:
    if fired:
        _RD["fired"] += 1
    else:
        _RD["fb"] += 1
        if reason:
            _RD["why"][reason] = _RD["why"].get(reason, 0) + 1
# Per-layer precomputed weight splits, keyed by weight data_ptr: (Wc=[hi|lo], W_hi).
# Built once at startup (post_load_weights) so the timed path is a single kernel
# launch per router call (no per-call cast/split/cat epilogue).
_WC: dict = {}
_RD = {"fired": 0, "fb": 0, "why": {}}
def muse_router_prepare(weight: torch.Tensor) -> None:
    if not _is_hopper() or weight.dtype != torch.float32 or tuple(weight.shape) != (_N_EXPERTS, _K):
        return
    key = weight.data_ptr()
    if key in _WC:
        return
    hi = weight.to(torch.bfloat16)
    lo = (weight.float() - hi.float()).to(torch.bfloat16)
    _WC[key] = (torch.cat((hi, lo), dim=1), hi)
def muse_router_diag() -> str:
    w = ",".join(f"{k}:{v}" for k, v in sorted(_RD["why"].items()))
    return f"router fired={_RD['fired']} fb={_RD['fb']} why[{w}]"
def router_logits(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """x @ weight.T via rgemv (m=1) or rk (m>1); None keeps the stock router."""
    M = x.shape[0]
    if M == 0 or M > _MAX_M or not _supported(x, weight):
        _rd(False, "gate")
        return None
    ent = _WC.get(weight.data_ptr())
    if ent is None:
        muse_router_prepare(weight)
        ent = _WC.get(weight.data_ptr())
    if ent is None:
        _rd(False, "wcache")
        return None
    out = torch.empty(M, _N_EXPERTS, dtype=torch.float32, device=x.device)
    if M == 1:
        _module().rgemv(ent[1], x, out, 1)
    else:
        ntt = (M + 63) // 64
        nsm = torch.cuda.get_device_properties(x.device).multi_processor_count
        split = max(1, min(_MAX_SPLIT, nsm // (4 * ntt)))
        _module().rk(ent[0], x, out, split, _zc_buffer(x.device))
    _rd(True)
    return out
