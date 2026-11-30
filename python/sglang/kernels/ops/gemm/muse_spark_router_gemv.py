from __future__ import annotations
from typing import TYPE_CHECKING, Dict, Optional
import torch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs
if TYPE_CHECKING:
    from tvm_ffi.module import Module
MAX_TOKENS = 8
_SPLIT_K = 8
_ROWS_PER_WARP = 2
_THREADS = 256
_ROWS_PER_CTA = (_THREADS // 32) * _ROWS_PER_WARP
_workspaces: Dict[tuple, torch.Tensor] = {}
@cache_once
def _jit_module(max_tokens: int, hidden_size: int) -> Module:
    args = make_cpp_args(
        max_tokens,
        hidden_size,
        _SPLIT_K,
        _ROWS_PER_WARP,
        _THREADS,
        is_arch_support_pdl(),
    )
    return load_jit(
        "muse_spark_router_gemv",
        *args,
        cuda_files=["muse_spark/router_gemv.cuh"],
        cuda_wrappers=[("run", f"MuseSparkRouterGemv<{args}>::run")],
    )
def _workspace(max_tokens: int, num_experts: int, device: torch.device) -> torch.Tensor:
    key = (max_tokens, num_experts, device)
    ws = _workspaces.get(key)
    if ws is None:
        n_tiles = num_experts // _ROWS_PER_CTA
        ws = torch.zeros(
            _SPLIT_K * max_tokens * num_experts + n_tiles,
            dtype=torch.float32,
            device=device,
        )
        _workspaces[key] = ws
    return ws
def router_gemv_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.float32
        and w.dtype == torch.float32
        and x.dim() == 2
        and w.dim() == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == w.shape[1]
        and w.shape[0] % _ROWS_PER_CTA == 0
        and w.shape[1] % (_SPLIT_K * 128) == 0
        and w.is_contiguous()
        and x.stride(1) == 1
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )
def router_gemv_eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    return envs.SGLANG_ENABLE_MUSE_SPARK_ROUTER_GEMV.get() and router_gemv_supported(
        x, w
    )
def router_gemv(
    x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    assert router_gemv_supported(x, w)
    x = x.contiguous()
    num_tokens, hidden_size = x.shape
    num_experts = w.shape[0]
    if out is None:
        out = torch.empty(num_tokens, num_experts, dtype=torch.float32, device=x.device)
    _jit_module(MAX_TOKENS, hidden_size).run(
        x, w, out, _workspace(MAX_TOKENS, num_experts, x.device)
    )
    return out
