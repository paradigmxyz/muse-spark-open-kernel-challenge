"""Dequantize Marlin-repacked NVFP4 MoE weights to plain BF16 [E, N, K] column chunks.

Reads the tensors exactly as prepare_moe_nvfp4_layer_for_marlin leaves them
(srt/layers/quantization/marlin_utils_fp4.py), so no second weight layout is kept.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Marlin tile (jit/csrc/gemm/marlin/marlin.cuh): 16 K rows x 64 N columns,
# stored as 128 consecutive int32 words of 8 nibbles each.
_TILE_K = 16
_TILE_N = 64

# Net power of two Marlin folds into its FP4 decode (2^-126, dequant.h) and its
# processed block scales (2^7, nvfp4_marlin_process_scales); BF16 activations only.
_MARLIN_NVFP4_BF16_EXPONENT_BIAS = 119


@triton.jit
def _dequant_marlin_nvfp4_kernel(
    qweight_ptr,
    scales_ptr,
    out_ptr,
    n_start,
    n_count,
    SIZE_N: tl.constexpr,
    SIZE_K: tl.constexpr,
    K_TILES: tl.constexpr,
):
    expert = tl.program_id(0).to(tl.int64)
    n_tile_local = tl.program_id(1)
    n_tile = n_start // 64 + n_tile_local
    k_tiles = tl.program_id(2) * K_TILES + tl.arange(0, K_TILES)

    # Word 4 * lane + warp of a tile, lane = 4 * col8 + t4 (gptq_marlin_repack.cuh).
    tile_words = tl.arange(0, 128)
    words = (k_tiles[:, None] * (SIZE_N // 64) + n_tile) * 128 + tile_words[None, :]
    q = tl.load(qweight_ptr + expert * (SIZE_K // 16 * SIZE_N * 2) + words)
    code = (q[:, :, None] >> (tl.arange(0, 8) * 4)[None, None, :]) & 0xF

    # E2M1 magnitude times two: 0, 1, 2, 3, 4, 6, 8, 12.
    exp = (code >> 1) & 0x3
    man = code & 0x1
    mag2 = tl.where(exp == 0, man, (2 + man) << tl.maximum(exp - 1, 0))
    val = mag2.to(tl.float32) * 0.5
    val = tl.where((code & 0x8) != 0, -val, val)

    # Byte p of each 64-wide scale row holds column n with p's bits = n's bits
    # (2, 1, 0, 5, 3, 4): marlin_permute_scales then the [0, 2, 1, 3] swap.
    s_offs = k_tiles[:, None] * SIZE_N + n_tile * 64 + tl.arange(0, 64)[None, :]
    s_ptrs = scales_ptr + expert * (SIZE_K // 16 * SIZE_N) + s_offs
    s_byte = tl.load(s_ptrs).to(tl.int32)
    # The byte is bits [14:7] of fp16(scale * 2^7) (sign dropped, scales are >= 0).
    scale_x128 = tl.cast((s_byte << 7).to(tl.int16), tl.float16, bitcast=True)
    scale = scale_x128.to(tl.float32) * 0.0078125
    scale = tl.permute(tl.reshape(scale, (K_TILES, 8, 2, 2, 2)), (0, 1, 2, 4, 3))
    scale = tl.reshape(scale, (K_TILES, 8, 1, 4, 1, 2, 1))

    # Nibble 4a + 2h + b of word (col8, t4, warp) is column 16 * warp + 8 * h + col8,
    # row 8 * b + 2 * t4 + a of the 16 x 64 tile (pack_idx {0, 2, 4, 6, 1, 3, 5, 7}).
    w = tl.reshape(val, (K_TILES, 8, 4, 4, 2, 2, 2)) * scale
    w = tl.permute(w.to(tl.bfloat16), (3, 5, 1, 0, 6, 2, 4))
    w = tl.reshape(w, (64, K_TILES * 16))

    rows = expert * n_count + n_tile_local * 64 + tl.arange(0, 64)
    cols = tl.program_id(2) * (K_TILES * 16) + tl.arange(0, K_TILES * 16)
    tl.store(out_ptr + rows[:, None] * SIZE_K + cols[None, :], w)


def dequantize_marlin_nvfp4_experts(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
    n_start: int,
    n_count: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand Marlin NVFP4 expert weights to BF16 fp4_value * block_scale.

    ``qweight`` is the Marlin int32 tensor [E, size_k / 16, size_n * 2] and
    ``scales`` the processed fp8 block scales [E, size_k / 16, size_n].
    Returns ``out`` [E, n_count, size_k] BF16 where row n is output column
    ``n_start + n`` of the Marlin GEMM, without the per-expert global scale
    (see marlin_nvfp4_output_scale). ``n_start`` and ``n_count`` must be
    multiples of 64. No host sync; the grid depends only on the Python ints,
    so the call is CUDA-graph capturable.
    """
    num_experts = qweight.shape[0]
    if size_k % _TILE_K or size_n % _TILE_N:
        raise ValueError(
            f"Marlin NVFP4 needs K % 16 == 0, N % 64 == 0: {size_k=} {size_n=}"
        )
    if (
        n_start % _TILE_N
        or n_count % _TILE_N
        or not 0 <= n_start < n_start + n_count <= size_n
    ):
        raise ValueError(
            f"chunk [{n_start}, {n_start + n_count}) not 64-aligned in [0, {size_n})"
        )
    if (
        qweight.shape != (num_experts, size_k // _TILE_K, size_n * 2)
        or not qweight.is_contiguous()
    ):
        raise ValueError(f"unexpected Marlin qweight {tuple(qweight.shape)}")
    if (
        scales.shape != (num_experts, size_k // _TILE_K, size_n)
        or not scales.is_contiguous()
    ):
        raise ValueError(f"unexpected Marlin scales {tuple(scales.shape)}")
    if out is None:
        out = torch.empty(
            (num_experts, n_count, size_k), dtype=torch.bfloat16, device=qweight.device
        )
    elif (
        out.shape != (num_experts, n_count, size_k)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError("out must be a contiguous BF16 [E, n_count, size_k] tensor")

    # Arbitrary: 8 Marlin K tiles (128 columns) per program when K allows it.
    k_tiles = next(t for t in (8, 4, 2, 1) if (size_k // _TILE_K) % t == 0)
    grid = (num_experts, n_count // _TILE_N, size_k // (_TILE_K * k_tiles))
    _dequant_marlin_nvfp4_kernel[grid](
        qweight,
        scales.view(torch.uint8),
        out,
        n_start,
        n_count,
        SIZE_N=size_n,
        SIZE_K=size_k,
        K_TILES=k_tiles,
        num_warps=4,
    )
    return out


def marlin_nvfp4_output_scale(marlin_global_scale: torch.Tensor) -> torch.Tensor:
    """Per-expert FP32 factor g with Marlin out == bf16(bf16(x @ W^T) * g).

    ``marlin_global_scale`` is the processed BF16 ``w*_weight_scale_2`` that
    Marlin reads (nvfp4_marlin_process_global_scale), and W the output of
    dequantize_marlin_nvfp4_experts. The values of g are BF16-representable.
    """
    if marlin_global_scale.dtype != torch.bfloat16:
        raise ValueError("the 2^119 bias holds for BF16 activations only")
    return marlin_global_scale.float() * 2.0**-_MARLIN_NVFP4_BF16_EXPONENT_BIAS
