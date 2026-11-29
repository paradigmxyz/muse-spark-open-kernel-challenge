"""Exact FP32 router GEMV for Muse decode sizes (M <= 8) on SM90; see kernels/jit/csrc/gemm/muse_router_gemv.cuh."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from sglang.srt.environ import envs

_MAX_ROWS = 8
_N, _K, _SPLITS, _TILES = 256, 8192, 16, 8
_module_cache: list = []
_workspaces: Dict[torch.device, tuple] = {}


def _module():
    if not _module_cache:
        mod = None
        if torch.cuda.get_device_capability() == (9, 0):
            from sglang.kernels.jit.utils import load_jit

            wrappers = [(f"run_m{m}", f"muse_router_gemv_run<{m}>") for m in range(1, _MAX_ROWS + 1)]
            try:
                mod = load_jit(
                    "muse_router_gemv",
                    cuda_files=["gemm/muse_router_gemv.cuh"],
                    cuda_wrappers=wrappers,
                    extra_cuda_cflags=["-O3"],
                )
            except Exception:
                mod = None
        _module_cache.append(mod)
    return _module_cache[0]


def _workspace(device: torch.device):
    ws = _workspaces.get(device)
    if ws is None:
        # Partials are fully rewritten each call; the counters self-reset in the kernel.
        ws = _workspaces[device] = (
            torch.empty((_SPLITS * _MAX_ROWS * _N,), dtype=torch.float32, device=device),
            torch.zeros((_TILES,), dtype=torch.int32, device=device),
        )
    return ws


def router_gemv(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """x [M, 8192] fp32 @ weight[256, 8192]^T fp32, or None when the shape or device is not covered."""
    if not (
        envs.SGLANG_ENABLE_MUSE_SPARK_ROUTER_GEMV.get()
        and x.is_cuda
        and x.dtype == torch.float32
        and weight.dtype == torch.float32
        and x.dim() == 2
        and 1 <= x.shape[0] <= _MAX_ROWS
        and x.shape[1] == _K
        and tuple(weight.shape) == (_N, _K)
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    ):
        return None
    mod = _module()
    if mod is None:
        return None
    part, counters = _workspace(x.device)
    out = torch.empty((x.shape[0], _N), dtype=torch.float32, device=x.device)
    getattr(mod, f"run_m{x.shape[0]}")(x, weight, part, counters, out)
    return out
