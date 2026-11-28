"""Small-M bf16 GEMM for decode / verify linears on Hopper (csrc/gemm/hopper_skinny_gemm.cuh): ``x[M, K] @ w[N, K]^T``
for 1 <= M <= 32 in one launch, fp32 split-K partials summed in a fixed order and rounded once. The K split depends
only on (N, K), so a row's result does not depend on its batch.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 32
MIN_TOKENS = 2
Plan = Tuple[int, int, Tuple[Optional[Tuple[int, int, int]], ...]]

_PLAN_FILE = Path(__file__).with_name("hopper_skinny_gemm_plans.json")

_workspaces: Dict[tuple, torch.Tensor] = {}


@functools.lru_cache(maxsize=None)
def _is_hopper(index: int) -> bool:
    props = torch.cuda.get_device_properties(index)
    return (props.major, props.minor) == (9, 0)


@functools.lru_cache(maxsize=None)
def _plans() -> Dict[Tuple[int, int], Plan]:
    try:
        table = json.loads(_PLAN_FILE.read_text())
    except FileNotFoundError:
        return {}
    return {
        tuple(map(int, key.split(","))): (wk, sp, tuple(tuple(b) if b else None for b in buckets))
        for key, (wk, sp, buckets) in table.items()
    }


def _bucket(m: int) -> int:
    return 0 if m <= 8 else (1 if m <= 16 else 2)


@cache_once
def _jit_module(row_tiles: int, warps_n: int, warps_k: int, token_tiles: int, stages: int) -> Module:
    args = make_cpp_args(row_tiles, warps_n, warps_k, token_tiles, stages, is_arch_support_pdl())
    return load_jit(
        "hopper_skinny_gemm",
        *args,
        cuda_files=["gemm/hopper_skinny_gemm.cuh"],
        cuda_wrappers=[("run", f"sglang::HopperSkinnyGemm<{args}>::run")],
    )


def _workspace(n: int, k: int, splits: int, device) -> torch.Tensor:
    """fp32 partials + counters, shared by all calls of this shape (launches on one stream run in order)."""
    key = (n, k, splits, device)
    ws = _workspaces.get(key)
    if ws is None:
        size = splits * MAX_TOKENS * n + n // 16 if splits > 1 else 1
        ws = torch.zeros(size, dtype=torch.float32, device=device)
        _workspaces[key] = ws
    return ws


def use_hopper_skinny_gemm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (
        x.is_cuda
        and x.dim() == 2
        and MIN_TOKENS <= x.shape[0] <= MAX_TOKENS
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    ):
        return False
    plan = _plans().get((weight.shape[0], weight.shape[1]))
    return plan is not None and _is_hopper(x.device.index) and plan[2][_bucket(x.shape[0])] is not None


def prepare_all(device: torch.device) -> None:
    """Build every planned shape's kernels and workspace at load (Hopper only)."""
    if _is_hopper(device.index):
        for n, k in sorted(_plans()):
            prepare(n, k, device)


def prepare(n: int, k: int, device: torch.device) -> None:
    """Build the kernels and workspace for one shape before CUDA-graph capture."""
    warps_k, splits, buckets = _plans()[(n, k)]
    for tiles, b in zip((1, 2, 4), buckets):
        if b:
            _jit_module(b[1], b[0], warps_k, tiles, b[2])
    _workspace(n, k, splits, device)


def hopper_skinny_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ weight.T`` for bf16 ``x: [M, K]`` (M <= 32) and ``weight: [N, K]``; fp32 sums, one rounding."""
    n, k = weight.shape
    warps_k, splits, buckets = _plans()[(n, k)]
    b = _bucket(x.shape[0])
    warps_n, row_tiles, stages = buckets[b]
    if out is None:
        out = torch.empty(x.shape[0], n, dtype=x.dtype, device=x.device)
    _jit_module(row_tiles, warps_n, warps_k, (1, 2, 4)[b], stages).run(
        x, weight, out, _workspace(n, k, splits, x.device), splits
    )
    return out
