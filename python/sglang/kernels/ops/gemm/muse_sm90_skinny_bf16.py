"""Decode-sized BF16 projections on Hopper for GEMM shapes where cuBLAS leaves HBM bandwidth unused.

``_bf16_gemm_dispatch_impl`` routes a call here when ``supports(m, n, k)``; everything else stays on ``F.linear``.
The kernel (``csrc/gemm/muse_sm90_skinny_bf16.cuh``) streams the weight as given (row-major, no repack, no extra
memory) with TMA, for M <= 32. A row slice of a larger weight and a strided output work as is
(``skinny_bf16_gemm_into``), so tensor-parallel column slices can write straight into a gathered buffer.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

# Source of the kernel, relative to kernels/jit/csrc (tests may point it at a copy).
CUDA_FILE = "gemm/muse_sm90_skinny_bf16.cuh"

# (N, K) -> (geometry for M <= 16, geometry for M <= 32): indices into the .cuh's dispatch table. Measured on H200
# against cuBLAS (CUDA-graph replay, cold L2, net of the graph launch floor; in-chain = consecutive calls on their own
# weights in one graph). Add a shape only with a measurement.
_SKINNY_SHAPES = {
    (2304, 8192): (0, 1),  # net 1.20x at M = 8, 1.08x at M = 32; in-chain 1.24x / 1.21x
    (512, 8192): (2, 3),  # net 1.46x at M = 8, 1.15x at M = 32; in-chain 1.76x / 1.31x
    (1024, 4096): (2, 3),  # net 1.72x at M = 8, 1.45x at M = 32; in-chain 2.06x / 1.68x
    (1280, 8192): (4, 5),  # net 1.39x at M = 8, 1.08x at M = 32; in-chain 1.34x / 1.24x
}
_SKINNY_MAX_M = 32
_PDL_STAGES = 2  # weight stages issued before the PDL wait


@cache_once
def _module():
    return load_jit(
        "muse_sm90_skinny_bf16",
        cuda_files=[CUDA_FILE],
        cuda_wrappers=[("run", "sglang::MuseSm90SkinnyBf16::run")],
    )


def prepare() -> None:
    """Compile at startup, before graph capture."""
    _module()


def supports(m: int, n: int, k: int) -> bool:
    return 0 < m <= _SKINNY_MAX_M and (n, k) in _SKINNY_SHAPES


def skinny_bf16_gemm_into(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, pdl: bool = True) -> torch.Tensor:
    """``out = x @ weight.T`` for a ``supports`` shape. ``weight`` [N, K] contiguous rows (a row slice of a larger matrix
    is fine); ``out`` [M, N] BF16 with unit column stride and any row stride. ``pdl``: launch with programmatic
    dependent launch, streaming the first weight stages before the previous kernel finishes."""
    cfg = _SKINNY_SHAPES[(weight.shape[0], weight.shape[1])][0 if x.shape[0] <= 16 else 1]
    _module().run(x.contiguous(), weight, out, cfg, _PDL_STAGES if pdl else 0)
    return out


def skinny_bf16_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x [M, K] @ weight[N, K].T`` in BF16 (FP32 accumulation) for a ``supports`` shape; ``x`` 2-D."""
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    return skinny_bf16_gemm_into(x, weight, out)
