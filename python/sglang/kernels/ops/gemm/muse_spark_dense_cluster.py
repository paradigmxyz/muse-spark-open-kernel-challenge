"""MuseSpark's bias-free BF16 projections at decode / DFlash verify sizes on SM90, one launch each.

``out[T, N] = x[T, K] @ weight[N, K].T`` with the operands and FP32 accumulation of the
cuBLAS GEMM behind ``F.linear``, rounded once to BF16. cuBLAS runs these shapes as a
split-K GEMM plus a reduce launch; the kernel (``muse_spark/dense_cluster.cuh``, MIT, from
qkvbig) reduces its K splits inside the launch in a fixed order, so the two differ only in
the order of the FP32 sum.

The kernel serves a (weight shape, row count) only after ``init_dense_cluster`` has checked
it on this GPU; every other call returns ``None`` and the caller keeps its own GEMM.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Set, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import (
    cache_once,
    cuda_stubs_dir,
    is_hip_runtime,
    load_jit,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# A TP8 rank's weight [N, K] -> the fewest rows at which the kernel beat cuBLAS on H200:
# the target's QKV + gate projection, its unpooler and pooler slices, and the DFlash
# draft's QKV. The kernel runs one 128-row tile whatever the row count, so below these
# cuBLAS's split-K kernels are faster.
SHAPES = {(2304, 8192): 8, (1024, 4096): 8, (512, 8192): 8, (1280, 8192): 8}
# The kernel's one tile.
MAX_TOKENS = 128
# (N, K, rows) that passed the startup check on the GPU _device.
_on: Set[Tuple[int, int, int]] = set()
_device: Optional[torch.device] = None


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_dense_cluster",
        cuda_files=["muse_spark/dense_cluster.cuh"],
        cuda_wrappers=[("run", "muse_spark_dense_cluster")],
        # cuTensorMapEncodeTiled is a driver API call.
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def _run(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    _jit_module().run(x, weight, out)
    return out


def dense_cluster_supported(device: torch.device) -> bool:
    """SM90 only (wgmma, TMA, CTA clusters); ROCm reports gfx90a as (9, 0) too."""
    device = torch.device(device)
    return (
        device.type == "cuda"
        and not is_hip_runtime()
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def dense_cluster_gemm(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """``x @ weight.T`` for a checked (N, K, rows), else ``None`` for the caller's GEMM."""
    if x.dim() != 2:
        return None
    key = (*weight.shape, x.shape[0])
    if (
        key not in _on
        or x.shape[1] != weight.shape[1]
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.device != _device
        or weight.device != _device
        or not (x.is_contiguous() and weight.is_contiguous())
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
        or x.requires_grad
        or weight.requires_grad
    ):
        return None
    try:
        return _run(x, weight)
    except Exception:
        logger.warning(
            "Muse Spark dense cluster kernel failed at %s, using cuBLAS.",
            key,
            exc_info=True,
        )
        _on.discard(key)
        return None


@torch.no_grad()
def init_dense_cluster(device: torch.device) -> bool:
    """Build the kernel and check every (shape, rows) on ``device``; True if any is on.

    A (shape, rows) is on when the kernel's output is finite, bit-equal on a rerun and
    to the same rows of the 128-row call, and as close to the FP64 product as cuBLAS's
    (relative L2 within 1.25x, largest error within 2x). Rank-local, with no collective:
    every output of these projections is gathered or all-reduced afterwards, so a rank
    that keeps cuBLAS changes only the rounding of its own slice.
    """
    global _device
    if not dense_cluster_supported(device):
        return False
    try:
        _jit_module()
    except Exception:
        logger.warning(
            "Muse Spark dense cluster kernel failed to build, using cuBLAS.",
            exc_info=True,
        )
        return False
    _on.clear()
    # Tensors report their GPU with its index.
    _device = torch.empty(0, device=device).device
    generator = torch.Generator(device=device).manual_seed(1234)
    for (n, k), first in SHAPES.items():
        weight = torch.randn((n, k), generator=generator, device=device) * 0.02
        weight = weight.to(torch.bfloat16)
        x = torch.randn((MAX_TOKENS, k), generator=generator, device=device)
        x = x.to(torch.bfloat16)
        exact = x.double() @ weight.double().T
        off, why = [], "mismatch"
        for t in range(first, MAX_TOKENS + 1):
            try:
                out, again = _run(x[:t], weight), _run(x[:t], weight)
                full = _run(x, weight)
            except Exception as e:
                off.append(t)
                why = repr(e)
                continue
            err = out.double() - exact[:t]
            base = F.linear(x[:t], weight).double() - exact[:t]
            if (
                torch.isfinite(out).all()
                and torch.equal(out, again)
                and torch.equal(out, full[:t])
                and err.norm() <= 1.25 * base.norm() + 1e-6 * exact[:t].norm()
                and err.abs().max() <= 2 * base.abs().max() + 1e-6
            ):
                _on.add((n, k, t))
            else:
                off.append(t)
        if off:
            logger.warning(
                "Muse Spark dense cluster kernel off at %s, T %s: %s", (n, k), off, why
            )
        del weight, x, exact
    torch.cuda.empty_cache()
    logger.info(
        "Muse Spark dense cluster kernel on at %d of %d (shape, T)",
        len(_on),
        sum(MAX_TOKENS + 1 - first for first in SHAPES.values()),
    )
    return bool(_on)
