"""Expand Marlin-packed NVFP4 weights to the BF16 [K, N] operand for a GEMM.

The 16-element block scale is included, but the per-expert global scale is
not: Marlin applies it after rounding the accumulator. E2M1 times a finite
E4M3 scale has at most six significant bits and is exact in BF16.
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _marlin_nvfp4_dequant_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    size_n,
    q_stride,
    s_stride,
    out_stride,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
):
    expert = tl.program_id(2).to(tl.int64)
    k = tl.arange(0, 16)[:, None]
    cols = tl.arange(0, BLOCK_N)[None, :]
    n = tl.program_id(1) * BLOCK_N + cols
    n_in = cols % 64

    # gptq_marlin_repack stores a 16 x 64 tile in 128 int32 words. Keep
    # the column permutation and nibble shifts across successive K tiles.
    word = 4 * ((k % 8) // 2) + (n // 64) * 128 + 16 * (n_in % 8) + n_in // 16
    shift = 16 * (k % 2) + 4 * (k // 8) + 8 * ((n_in // 8) % 2)

    # marlin_permute_scales transposes 8 x 8 blocks. FP4 scale processing
    # then swaps the middle two columns of each four and retains the high byte.
    p = 8 * (n_in % 8) + n_in // 8
    u = p % 4
    scale_col = n - n_in + p - u + ((u & 1) << 1) + (u >> 1)
    for i in tl.static_range(K_TILES):
        kt = tl.program_id(0) * K_TILES + i
        q = tl.load(q_ptr + expert * q_stride + kt * (2 * size_n) + word)
        nib = (q >> shift) & 15
        mag = nib & 7
        bits = tl.where(
            mag > 1, (mag << 22) + 0x3F000000, tl.where(mag == 1, 0x3F000000, 0)
        )
        weight = (bits | ((nib >> 3) << 31)).to(tl.float32, bitcast=True)
        byte = tl.load(s_ptr + expert * s_stride + kt * size_n + scale_col).to(tl.int16)
        scale = (byte << 7).to(tl.float16, bitcast=True).to(tl.float32) * (1.0 / 128.0)
        tl.store(
            out_ptr + expert * out_stride + (kt * 16 + k) * size_n + n,
            (weight * scale).to(tl.bfloat16),
        )


def marlin_nvfp4_dequant_experts(
    qweight: torch.Tensor, scales: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Expand contiguous [experts, K/16, 2N] packed weights into BF16 [experts, K, N]."""
    if qweight.ndim != 3 or qweight.dtype != torch.int32 or not qweight.is_contiguous():
        raise ValueError("qweight must be a contiguous 3-D int32 Marlin tensor")
    experts, k_tiles, packed_n = qweight.shape
    if packed_n % 128:
        raise ValueError("packed_n must contain complete 64-column Marlin tiles")
    n = packed_n // 2
    if (
        scales.shape != (experts, k_tiles, n)
        or scales.element_size() != 1
        or scales.device != qweight.device
        or not scales.is_contiguous()
    ):
        raise ValueError(
            "scales must be contiguous packed scale bytes on the weight device"
        )
    if (
        out.shape != (experts, k_tiles * 16, n)
        or out.dtype != torch.bfloat16
        or out.device != qweight.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must be contiguous BF16 [experts, K, N] on the weight device"
        )
    if not out.numel():
        return out

    block_n = 256 if n % 256 == 0 else 64
    tiles = 1
    # The caller batches experts on Hopper; singleton expansions keep the scalar tile.
    if experts > 1 and k_tiles % 4 == 0 and n % 128 == 0:
        tiles, block_n = 4, 128
    _marlin_nvfp4_dequant_kernel[(k_tiles // tiles, n // block_n, experts)](
        qweight,
        scales.view(torch.uint8),
        out,
        n,
        qweight.stride(0),
        scales.stride(0),
        out.stride(0),
        BLOCK_N=block_n,
        K_TILES=tiles,
        num_warps=4,
    )
    return out


def marlin_nvfp4_dequant(
    qweight: torch.Tensor, scales: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Expand a single [K/16, 2N] matrix; the grouped path uses the same layout."""
    if qweight.ndim != 2 or scales.ndim != 2:
        raise ValueError("expected one packed matrix and its 2-D block scales")
    if out is None:
        out = torch.empty(
            (qweight.shape[0] * 16, qweight.shape[1] // 2),
            device=qweight.device,
            dtype=torch.bfloat16,
        )
    marlin_nvfp4_dequant_experts(
        qweight.unsqueeze(0), scales.unsqueeze(0), out.unsqueeze(0)
    )
    return out
