"""Weight-streaming projections for small token counts on SM90 (see muse_spark/skinny_gemm.cuh).

``skinny_gemm(x, w)``           == ``F.linear(x, w)`` for bf16, up to MAX_TOKENS rows: same FP32 accumulation and
                                   one bf16 rounding of the sum (the split-K summation order differs from cuBLAS).
``router_tf32(h, w)``           == ``F.linear(h, w)`` for fp32 with TF32 matmuls allowed: operands rounded to
                                   TF32 (nearest even) as cuBLAS rounds them, FP32 accumulation.
``router_split2(x, hi, lo)``    == ``x @ hi.T`` (FP32 out) ``+ x @ lo.T`` (FP32 out): the MuseSpark router above
                                   8 tokens, each product summed in FP32, then one FP32 add.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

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
_MODE_BF16, _MODE_TF32, _MODE_SPLIT2 = 0, 1, 2
_VECS = 8  # 16-byte vectors per weight row per pipeline stage
_WARPS = 4  # warps per CTA, each owning 16 weight rows
_SMEM_LIMIT = 96 * 1024
_WAVE_FRACTION = 0.9  # split K until the grid fills this fraction of the SMs
# The router runs on a side stream beside the pooler: a grid on every SM would keep the pooler's CTAs
# from becoming resident, so it takes only this fraction.
_ROUTER_WAVE_FRACTION = 0.3

_workspaces: Dict[tuple, torch.Tensor] = {}


@cache_once
def _jit_module(mode: int, warps: int, groups: int, vecs: int) -> Module:
    args = make_cpp_args(mode, warps, groups, vecs, is_arch_support_pdl())
    return load_jit(
        "muse_spark_skinny_gemm",
        *args,
        cuda_files=["muse_spark/skinny_gemm.cuh"],
        cuda_wrappers=[("run", f"MuseSparkSkinnyGemm<{args}>::run")],
    )


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@cache_once
def _is_sm90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] == 9


def _rows_per_cta(mode: int) -> int:
    return _WARPS * (8 if mode == _MODE_SPLIT2 else 16)


def _elem_bytes(mode: int) -> int:
    return 4 if mode == _MODE_TF32 else 2


def _groups(m: int) -> int:
    for g in (1, 2, 4):
        if m <= 8 * g:
            return g
    raise ValueError(m)


def _wave(mode: int) -> float:
    return _WAVE_FRACTION if mode == _MODE_BF16 else _ROUTER_WAVE_FRACTION


def _plan(m: int, n: int, k: int, mode: int, device_index: int) -> int:
    """K split: about one CTA per SM, each streaming a long run of its rows, in whole stages, within the
    x staging budget."""
    eb = _elem_bytes(mode)
    stage_k = 4 * (16 // eb) * _VECS
    row_blocks = n // _rows_per_cta(mode)
    nsplit = 1
    while (
        row_blocks * nsplit < _wave(mode) * _num_sms(device_index)
        and k % (2 * nsplit * stage_k) == 0
    ):
        nsplit *= 2
    rows = 8 * _groups(m)
    while rows * (k // nsplit * eb + 16) > _SMEM_LIMIT and k % (2 * nsplit * stage_k) == 0:
        nsplit *= 2
    return nsplit


def _workspace(device: torch.device, n: int, k: int, mode: int) -> torch.Tensor:
    # One buffer per projection shape (calls of one shape are stream-ordered), sized for the largest
    # token count so it is allocated once, before graph capture, and never reallocated.
    key = (device, n, k, mode)
    ws = _workspaces.get(key)
    if ws is None:
        nsplit = max(_plan(m, n, k, mode, device.index) for m in (1, 9, 17))
        planes = 2 if mode == _MODE_SPLIT2 else 1
        ws = torch.zeros(
            (n // _rows_per_cta(mode) + 3) // 4 * 4 + nsplit * MAX_TOKENS * planes * n,
            dtype=torch.float32,
            device=device,
        )
        _workspaces[key] = ws
    return ws


def _shape_ok(x: torch.Tensor, w: torch.Tensor, mode: int) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and w.dim() == 2
        and x.shape[1] == w.shape[1]
        and w.is_contiguous()
        and w.shape[0] % _rows_per_cta(mode) == 0
        and w.shape[1] % (2 * 4 * (16 // _elem_bytes(mode)) * _VECS) == 0
        and _is_sm90(x.device.index)
    )


# Measured on H200 in the layer: the engine beats cuBLAS (whose split-K adds a reduce kernel) for up to
# 8 tokens on weights up to 8 MiB; on larger weights and from 16 tokens cuBLAS is as fast or faster.
BF16_MAX_TOKENS = 8
BF16_MAX_WEIGHT_BYTES = 8 << 20


def skinny_gemm_eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.dim() == 2
        and x.shape[0] <= BF16_MAX_TOKENS
        and w.numel() * 2 <= BF16_MAX_WEIGHT_BYTES
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and 1 <= x.shape[0] <= MAX_TOKENS
        and _shape_ok(x, w, _MODE_BF16)
    )


def router_tf32_eligible(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Multi-row FP32 logits that cuBLAS runs as a TF32 GEMM (one row stays on cuBLAS's FP32 GEMV)."""
    return (
        x.dtype == torch.float32
        and w.dtype == torch.float32
        and 2 <= x.shape[0] <= 8
        and torch.get_float32_matmul_precision() != "highest"
        and _shape_ok(x, w, _MODE_TF32)
    )


def router_split2_eligible(x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> bool:
    return (
        hi.dtype == torch.bfloat16
        and lo.dtype == torch.bfloat16
        and lo.shape == hi.shape
        and lo.is_contiguous()
        and 1 <= x.shape[0] <= MAX_TOKENS
        and _shape_ok(x, hi, _MODE_SPLIT2)
    )


def _run(x, w, w2, mode: int, out_dtype: torch.dtype, out: Optional[torch.Tensor]) -> torch.Tensor:
    x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    if out is None:
        out = torch.empty(m, n, dtype=out_dtype, device=x.device)
    nsplit = _plan(m, n, k, mode, x.device.index)
    ws = _workspace(x.device, n, k, mode)
    _jit_module(mode, _WARPS, _groups(m), _VECS).run(x, w, w2, out, ws, nsplit)
    return out


def skinny_gemm(x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _run(x, w, None, _MODE_BF16, torch.bfloat16, out)


def router_tf32(x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    return _run(x, w, None, _MODE_TF32, torch.float32, out)


def router_split2(
    x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    return _run(x.to(torch.bfloat16), hi, lo, _MODE_SPLIT2, torch.float32, out)
