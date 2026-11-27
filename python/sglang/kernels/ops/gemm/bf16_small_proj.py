"""Up to 32 BF16 rows on SM90: ``x @ w.T`` (BF16) and the FP32 hi + lo router logits from one
launch that streams both weights once (csrc/gemm/bf16_small_proj.cuh). cuBLAS operand
precision (BF16 in, FP32 sums, one rounding) in a fixed order: deterministic, CUDA-graph safe."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, is_arch_support_pdl, load_jit, make_cpp_args

MAX_ROWS = 32


@cache_once
def _module(*args):
    args = make_cpp_args(*args, is_arch_support_pdl())
    name = f"sglang::small_proj::SmallProjKernel<{args}>"
    return load_jit(
        "bf16_small_proj",
        *args,
        cuda_files=["gemm/bf16_small_proj.cuh"],
        cuda_wrappers=[("run2", f"{name}::run2")],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def _tiles(m: int) -> int:
    """8-row token tiles: one kernel variant up to 8 rows, one up to 32."""
    return 1 if m <= 8 else 4


def _stages(m: int, k: int, warps: int, cl: int, ku: int) -> int:
    room = 227 * 1024 - (cl - 1) * warps * _tiles(m) * 512
    return min(k // cl // 64 // ku, room // ((warps * 16 + m) * ku * 128 + 16))


def small_proj_eligible(plan: tuple, x: torch.Tensor) -> bool:
    """SM90, BF16 ``x`` [up to 32 rows, K], aligned, K a multiple of the plan's stage."""
    return (
        x.is_cuda
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and x.shape[1] % (plan[2] * plan[3] * 64) == 0
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def warm_small_proj(plan: tuple) -> None:
    """Build every kernel variant of ``plan`` (at model load, not while serving)."""
    for tiles in (1, 4):
        _module(plan[0], plan[1], plan[3], tiles)


def split_hi_lo(w: torch.Tensor) -> torch.Tensor:
    """FP32 ``[N, K]`` as BF16 ``[2N, K]``: 16-row tiles of 8 hi rows, then their 8 lo rows."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    n, k = w.shape
    return torch.stack([hi.view(n // 8, 8, k), lo.view(n // 8, 8, k)], 1).reshape(2 * n, k).contiguous()


def small_proj2(plan: tuple, x: torch.Tensor, w: torch.Tensor, hilo: torch.Tensor):
    """``(x @ w.T, x @ hi.T + x @ lo.T in FP32)`` for ``hilo = split_hi_lo(router weight)``."""
    warps, kw, cl, ku = plan
    m = x.shape[0]
    out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=x.device)
    out2 = torch.empty((m, hilo.shape[0] // 2), dtype=torch.float32, device=x.device)
    _module(warps, kw, ku, _tiles(m)).run2(x, w, hilo, out, out2, cl, _stages(m, w.shape[1], warps, cl, ku))
    return out, out2
