"""Decode / verify bf16 GEMM ``x @ weight.T`` for 1..128 tokens (sm90, MuseSpark)."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit, make_cpp_args
from sglang.kernels.jit.utils.occupancy import (
    NoSchedulableClustersError,
    get_max_active_clusters,
)

# Measured on H200: from ~176 tokens cuBLAS is faster.
MIN_TOKENS, MAX_TOKENS = 1, 128
# A gather, whose epilogue pushes its rows, runs two 128-token tiles at most: past that each CTA's K run grows.
MAX_GATHER_TOKENS = 2 * MAX_TOKENS


@cache_once
def _module(*gather: int):  # wide_gemm_ag's (n, world_size)
    args = make_cpp_args(*gather)
    run = f"MuseSparkWideGemmAg<{args}>::run" if gather else "MuseSparkWideGemm::run"
    return load_jit(
        "muse_spark_wide_gemm_ag" if gather else "muse_spark_wide_gemm",
        *args,
        cuda_files=["muse_spark/wide_gemm.cuh"],
        cuda_wrappers=[("run", run)],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


@cache_once
def _splits(n: int, k: int, device: int) -> int:
    """K splits per 128 weight rows, one cluster each, sized to run in one wave."""
    if torch.cuda.get_device_capability(device)[0] != 9 or n % 128 or k % 64:
        return 0
    k_blocks = k // 64
    for splits in range(min(16, k_blocks), 0, -1):
        try:
            with torch.cuda.device(device):
                if get_max_active_clusters(splits, 1) >= n // 128:
                    # Fewest splits keeping the slowest CTA at ceil(k_blocks / splits) blocks.
                    longest = -(-k_blocks // splits)
                    return -(-k_blocks // longest)
        except NoSchedulableClustersError:
            pass
    return 0


def wide_gemm_supported(
    x: torch.Tensor, weight: torch.Tensor, max_tokens: int = MAX_TOKENS, weight_kn=False
) -> bool:
    n, k = weight.shape[::-1] if weight_kn else weight.shape
    return (
        x.dim() == 2
        and MIN_TOKENS <= x.shape[0] <= max_tokens
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == weight.data_ptr() % 16 == 0  # TMA
        and _splits(n, k, x.device.index) > 0
    )


def wide_gemm(
    x: torch.Tensor, weight: torch.Tensor, out_dtype=None, weight_kn=False, side=False
) -> torch.Tensor:
    """``x @ weight.T`` (``x @ weight`` if ``weight_kn``); callers hold ``wide_gemm_supported``.
    ``side``: beside another wide GEMM, whose clusters take whole GPCs: half-size ones fit."""
    n, k = weight.shape[::-1] if weight_kn else weight.shape
    out = x.new_empty(x.shape[0], n, dtype=out_dtype)
    splits = _splits(n, k, x.device.index)
    _module().run(x, weight, out, max(1, splits // 2) if side else splits, weight_kn)
    return out


def wide_gemm_ag_splits(x: torch.Tensor, w_slice: torch.Tensor) -> int:
    """K splits for ``wide_gemm_ag``, 0 if unsupported. At <= 32 rows a CTA takes 512 K, which the kernel
    sums as 4 chains of 128 K: the order of the mma.sync producer it replaced."""
    if not wide_gemm_supported(x, w_slice, MAX_GATHER_TOKENS):
        return 0
    tiles = -(-x.shape[0] // MAX_TOKENS)  # each with its own clusters, all in one wave
    splits = _splits(w_slice.shape[0] * tiles, w_slice.shape[1], x.device.index)
    k = x.shape[1]
    if x.shape[0] > 32:
        return splits
    return k // 512 if k % 512 == 0 and k // 512 <= splits else 0  # no wider a cluster than _splits found


def wide_gemm_ag(comm, x: torch.Tensor, w_slice: torch.Tensor, n: int, splits: int, gather=True, prefetch=None):
    """``gemm_ag`` from this rank's ``w_slice`` of the [n, K] weight; ``splits`` from ``wide_gemm_ag_splits``,
    and callers hold ``gemm_ag_supported``. ``prefetch`` (contiguous) goes to L2 while the kernel waits."""
    out = x.new_empty(x.shape[0], n) if gather else None
    # Past 64 rows, two tiles on grid z if their clusters fit one wave at the same splits.
    two = _splits(2 * len(w_slice), x.shape[1], x.device.index) == splits
    tiles = 2 if two and len(x) > MAX_TOKENS // 2 else 1
    _module(n, comm.world_size).run(comm.obj, x, w_slice, out, splits, tiles, prefetch)
    return out
