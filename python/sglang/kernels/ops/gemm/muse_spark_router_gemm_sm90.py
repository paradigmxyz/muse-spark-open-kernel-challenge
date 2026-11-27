"""Decode router GEMM for Muse Spark on SM90: FP32 logits for up to 256 tokens.

The router weight is FP32 [256, 8192]. It is split once into BF16 hi and lo parts
(w ~= hi + lo, as `MuseSpark1xRouter._build_split2` does) and packed into mma.sync A
fragments. One launch of 16 clusters of 16 CTAs reads the 8 MiB packed copy once: each
cluster owns 16 experts, each warp one 64-wide K tile, and the K partial sums are reduced
across the cluster through distributed shared memory. That kernel covers up to 32 tokens.

From 33 to 256 tokens a second kernel reads its own 8 MiB copy, packed as 64 x 64 tiles that
TMA loads and wgmma consumes (muse_spark_router_gemm_wide_sm90.cuh). The hidden states are
BF16, which holds them exactly, since the router's FP32 input is the BF16 activation upcast.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Set, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN_SIZE = 8192
NUM_EXPERTS = 256
NARROW_MAX_TOKENS = 32
MAX_TOKENS = 256

_WARMED_UP: Set[torch.device] = set()


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_router_gemm_sm90",
        cuda_files=["gemm/muse_spark_router_gemm_sm90.cuh"],
        cuda_wrappers=[("muse_spark_router_gemm_sm90", "muse_spark_router_gemm_sm90")],
    )


@cache_once
def _wide_jit_module() -> Module:
    return load_jit(
        "muse_spark_router_gemm_wide_sm90",
        cuda_files=["gemm/muse_spark_router_gemm_wide_sm90.cuh"],
        cuda_wrappers=[
            ("muse_spark_router_gemm_wide_sm90", "muse_spark_router_gemm_wide_sm90")
        ],
    )


def supports(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Shapes, dtypes and layout the kernel takes; the caller checks for an SM90 device."""
    return (
        x.dim() == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == HIDDEN_SIZE
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and x.is_cuda
        and weight.device == x.device
        and weight.dtype == torch.float32
        and weight.shape == (NUM_EXPERTS, HIDDEN_SIZE)
    )


def _fragments(part: torch.Tensor) -> torch.Tensor:
    # Axes of the view: expert block, +8 expert half, expert in half, K tile, lane quad,
    # K chunk, +8 K half, pair element. The permute puts each lane's A fragment of one chunk
    # (4 registers) in 16 contiguous bytes and orders K inside a tile to match the kernel's
    # contiguous 16-element x loads.
    v = part.view(16, 2, 8, 128, 4, 4, 2, 2)
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7)


def _split(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.to(torch.float32)).to(torch.bfloat16)
    return hi, lo


def _tiles(part: torch.Tensor) -> torch.Tensor:
    # Axes: block of 64 experts, K tile, expert in block, K in tile.
    return part.view(NUM_EXPERTS // 64, 64, HIDDEN_SIZE // 64, 64).permute(0, 2, 1, 3)


@torch.no_grad()
def pack_router_weight(weight: torch.Tensor) -> torch.Tensor:
    """BF16 hi and lo fragments of an FP32 [256, 8192] router weight, flat (8 MiB)."""
    hi, lo = _split(weight)
    packed = torch.stack([_fragments(hi), _fragments(lo)], dim=2).contiguous().view(-1)
    del hi, lo
    return packed


@torch.no_grad()
def pack_router_weight_wide(weight: torch.Tensor) -> torch.Tensor:
    """BF16 hi and lo 64 x 64 tiles of an FP32 [256, 8192] router weight, flat (8 MiB).

    For each block of 64 experts and each 64-wide K tile, the hi tile then the lo tile, each
    row-major over (expert, K).
    """
    hi, lo = _split(weight)
    packed = torch.stack([_tiles(hi), _tiles(lo)], dim=2).contiguous().view(-1)
    del hi, lo
    return packed


def muse_spark_router_gemm_sm90(
    x: torch.Tensor, packed: torch.Tensor, packed_wide: torch.Tensor
) -> torch.Tensor:
    """Logits [T, 256] in FP32; `packed` serves T <= 32 and `packed_wide` T from 33 to 256."""
    out = torch.empty((x.shape[0], NUM_EXPERTS), dtype=torch.float32, device=x.device)
    if x.shape[0] <= NARROW_MAX_TOKENS:
        _jit_module().muse_spark_router_gemm_sm90(x, packed, out)
    else:
        _wide_jit_module().muse_spark_router_gemm_wide_sm90(x, packed_wide, out)
    return out


def warm_up(device: torch.device) -> None:
    """Build both kernels and launch each of their four variants once, before graph capture.

    The first launch of a variant sets a function attribute (the narrow kernel's non-portable
    cluster size, the wide kernel's shared memory size) and the wide kernel's first launch
    resolves the tensor map encoder; those host calls must stay out of capture.
    """
    if device in _WARMED_UP:
        return
    packed = torch.zeros(2 * NUM_EXPERTS * HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    for num_tokens in (1, 9, 17, NARROW_MAX_TOKENS + 1):
        x = torch.zeros((num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        muse_spark_router_gemm_sm90(x, packed, packed)
    torch.cuda.synchronize(device)
    _WARMED_UP.add(device)
