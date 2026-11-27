from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    cuda_stubs_dir,
    get_jit_cuda_arch,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Hopper skinny bf16 GEMM for 2 <= M <= 256 (csrc/gemm/hopper_skinny_gemm.cuh).

_MAX_M = 256
_SMEM_BYTES = 227 * 1024  # HopperSkinnyGemm::kMaxSmem


class SkinnyGemmConfig(NamedTuple):
    rows: int  # weight rows per CTA (16 per consumer warp)
    split: int  # split-K factor == cluster size
    slices: int  # 64-wide k slices per pipeline stage
    ring_kb: int  # shared memory reserved for in-flight stages


_c = SkinnyGemmConfig

# (N, K) -> {n8 tiles: (rows, split, slices, ring_kb)} for Muse Spark TP8 / DFlash2 decode GEMMs, tuned on H100
# with cold weights in a CUDA graph; None: cuBLAS is as fast; absent: _heuristic.
# M <= 32: ceil(M / 8) mma.sync tiles; larger M: wgmma in 64-token chunks, 1 slice/stage.
_TUNED_BY_SHAPE = {
    (2304, 8192): {1: (32, 1, 8, 160), 2: (32, 3, 4, 96), 3: (32, 3, 2, 96), 4: (64, 6, 2, 96), 8: (64, 3, 1, 160),
        16: (64, 3, 1, 160)},
    (1280, 8192): {1: (64, 8, 2, 48), 2: (64, 8, 2, 96), 3: (64, 8, 2, 48), 4: (128, 8, 2, 96), 8: (64, 5, 1, 160),
        16: (64, 5, 1, 160)},
    (8192, 1024): {1: (32, 1, 4, 48), 2: (32, 1, 2, 48), 3: (64, 1, 2, 96), 4: (64, 1, 2, 96), 8: (64, 1, 1, 160),
        16: (64, 1, 1, 200)},
    (512, 8192): {1: (32, 8, 8, 80), 2: (32, 8, 2, 48), 3: (32, 8, 2, 48), 4: (64, 8, 2, 96), 8: (64, 7, 1, 160)},
    (1024, 4096): {1: (32, 4, 8, 80), 2: (32, 4, 2, 48), 3: (32, 4, 2, 48), 4: (64, 4, 2, 96), 8: (64, 5, 1, 200),
        16: (64, 6, 1, 160)},
    (7168, 8192): {1: (32, 1, 8, 96)},
    (8192, 3584): {1: (32, 1, 8, 48), 8: (64, 1, 1, 200)},
    (1024, 40960): {1: (16, 4, 4, 48), 2: (32, 4, 2, 48), 3: (64, 4, 2, 96), 4: (64, 4, 4, 160), 8: (64, 6, 1, 160),
        16: (64, 6, 1, 200), 24: (64, 6, 1, 200)},
    (2048, 8192): {1: (16, 1, 4, 48), 2: (32, 1, 4, 96), 3: (16, 1, 2, 96), 4: (16, 1, 4, 160)},
    (4096, 8192): {1: (32, 1, 8, 160), 2: (32, 1, 8, 160), 3: (16, 1, 8, 48), 4: (16, 1, 8, 48)},
    (8192, 512): {2: None, 3: None, 4: None},
    (8192, 4096): {2: (32, 1, 8, 48)},
}
_TUNED = {(t, n, k): None if c is None else _c(*c) for (n, k), per in _TUNED_BY_SHAPE.items() for t, c in per.items()}


class _Plan(NamedTuple):
    rows: int
    split: int
    slices: int
    ring: int  # pipeline stages resident in shared memory


@cache_once
def _is_sm90() -> bool:
    return torch.version.hip is None and get_jit_cuda_arch().major == 9


def _tiles(m: int) -> int:
    return -(-m // 8) if m <= 32 else 8 * -(-m // 64)


def _heuristic(tiles: int, n: int, k: int) -> Optional[SkinnyGemmConfig]:
    # M > 32 runs the tuned shapes only.
    if tiles > 4 or not (512 <= n <= 16384 and 512 <= k <= 65536):
        return None
    # Past M = 8, cuBLAS matched or beat this kernel on wide, deep weights (7168x8192).
    if tiles > 1 and n > 4096 and k > 1024:
        return None
    # 64+ CTAs saturate H100 HBM: split K only when the rows alone give fewer CTAs.
    row_options = (64, 32, 16) if tiles > 2 else (32, 16)
    rows = next((r for r in row_options if n % r == 0 and n // r >= 64), None)
    split = 1
    if rows is None:
        rows = next((r for r in (32, 16) if n % r == 0), None)
        if rows is None:
            return None
        while n // rows * split < 64 and split < 8 and k % (256 * split) == 0:
            split *= 2
    # The deepest stage with a <= 32 KB weight box and at least two stages per CTA.
    depth = k // split // 64
    slices = next(
        (s for s in (8, 4, 2) if rows * s <= 256 and depth % (2 * s) == 0), None
    )
    if slices is None:
        return None
    return _c(rows, split, slices, 96 if rows == 16 or tiles > 2 else 64)


def _make_plan(tiles: int, k: int, cfg: SkinnyGemmConfig) -> _Plan:
    stage_bytes = (cfg.rows + 8 * tiles) * cfg.slices * 128
    stages_per_cta = k // (64 * cfg.slices) // cfg.split
    warps = cfg.rows // 16
    inbox = -(-warps // cfg.split) * cfg.split * tiles * 512 if cfg.split > 1 else 0
    # M > 32 overlays the split-K inbox on the drained ring if both do not fit.
    ring_smem = _SMEM_BYTES - 1024 - 8 - (0 if tiles > 4 else inbox)
    fit = ring_smem // (stage_bytes + 16)
    ring = min(max(2, -(-cfg.ring_kb * 1024 // stage_bytes)), fit, stages_per_cta)
    return _Plan(rows=cfg.rows, split=cfg.split, slices=cfg.slices, ring=ring)


@cache_once
def _plan(tiles: int, n: int, k: int) -> Optional[_Plan]:
    cfg = _TUNED[(tiles, n, k)] if (tiles, n, k) in _TUNED else _heuristic(tiles, n, k)
    if cfg is None or n % cfg.rows or k % (64 * cfg.slices):
        return None
    return _make_plan(tiles, k, cfg)


@cache_once
def _jit_hopper_skinny_gemm_module(
    tiles: int, rows: int, slices: int, use_pdl: bool
) -> Module:
    args = make_cpp_args(tiles, rows, slices, use_pdl)
    return load_jit(
        "hopper_skinny_gemm",
        *args,
        cuda_files=["gemm/hopper_skinny_gemm.cuh"],
        cuda_wrappers=[("run", f"sglang::HopperSkinnyGemm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def use_hopper_skinny_gemm(m: int, n: int, k: int) -> bool:
    if _is_sm90():
        _prewarm(n, k)
    return 2 <= m <= _MAX_M and _is_sm90() and _plan(_tiles(m), n, k) is not None


@cache_once
def _prewarm(n: int, k: int) -> None:
    """Build every token count's variant for this weight."""
    from sglang.kernels.jit.utils.compile.loader import prewarm_jit

    plans = {(t, p.rows, p.slices) for t in map(_tiles, range(2, _MAX_M + 1)) if (p := _plan(t, n, k))}
    prewarm_jit(_jit_hopper_skinny_gemm_module, [(*p, is_arch_support_pdl()) for p in plans])


def hopper_skinny_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """y[M, N] = x[M, K] @ w[N, K]^T (bf16, M <= 256); see use_hopper_skinny_gemm."""
    m = x.shape[0]
    n, k = w.shape
    tiles = _tiles(m)
    plan = _plan(tiles, n, k)
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    module = _jit_hopper_skinny_gemm_module(
        tiles, plan.rows, plan.slices, is_arch_support_pdl()
    )
    module.run(x, w, out, plan.split, plan.ring)
    return out
