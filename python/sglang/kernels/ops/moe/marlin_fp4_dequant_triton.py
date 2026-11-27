"""Expand one Marlin-packed NVFP4 weight matrix to a dense ``[N, K]`` tensor.

The inverse of ``gptq_marlin_repack`` (4-bit) and of the scale layout written by
``marlin_permute_scales`` + ``nvfp4_marlin_process_scales``. Every product of an
E2M1 value and an E4M3 block scale has at most six significant bits, so the
BF16 result is exact. The per-matrix global scale is not applied here; the
Marlin kernel applies it to the GEMM output and so does the caller.
"""

import torch
import triton
import triton.language as tl

_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_BLOCK_K = 1024


@triton.jit
def _marlin_fp4_dequant_kernel(
    q_ptr,
    s_ptr,
    code_lut_ptr,
    scale_lut_ptr,
    out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    n = tl.program_id(0)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    k_tile = k // 16
    k_local = k % 16
    n_tile = n // 64
    n_local = n % 64

    # gptq_marlin_repack: a 16x64 tile is 128 words; word th * 4 + warp packs
    # two columns (c, c + 8) of four rows (r, r + 1, r + 8, r + 9).
    warp = n_local // 16
    column = n_local % 16
    thread = (column % 8) * 4 + (k_local % 8) // 2
    word = tl.load(q_ptr + k_tile * (2 * N) + n_tile * 128 + thread * 4 + warp)
    nibble = (k_local % 2) * 4 + (column // 8) * 2 + k_local // 8
    code = (word >> (nibble * 4)) & 15
    value = tl.load(code_lut_ptr + code)

    # marlin_permute_scales transposes each 8x8 block of 64 columns, then
    # nvfp4_marlin_process_scales swaps the middle pair of every four.
    transposed = (n_local % 8) * 8 + n_local // 8
    lane = transposed % 4
    swapped = lane ^ ((((lane + 1) // 2) % 2) * 3)
    scale_column = n_tile * 64 + transposed - lane + swapped
    scale_code = tl.load(s_ptr + k_tile * N + scale_column).to(tl.int32)
    scale = tl.load(scale_lut_ptr + scale_code)

    tl.store(out_ptr + n * K + k, (value * scale).to(out_ptr.dtype.element_ty))


def marlin_fp4_dequant_tables(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 lookup tables: 16 E2M1 codes and the 256 Marlin scale bytes."""
    magnitudes = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float32, device=device)
    code_lut = torch.cat((magnitudes, -magnitudes))
    # dequant_fp8_scales<nv_bfloat162> places the byte's top bit at the BF16
    # exponent MSB and the other seven below it; the stored byte is scale * 2^7.
    byte = torch.arange(256, dtype=torch.int32, device=device)
    bits = ((byte & 0x80) << 7) | ((byte & 0x7F) << 4)
    scale_lut = bits.to(torch.int16).view(torch.bfloat16).to(torch.float32) * 2.0**-7
    return code_lut.contiguous(), scale_lut.contiguous()


def marlin_fp4_dequant(
    q_weight: torch.Tensor,
    scales: torch.Tensor,
    code_lut: torch.Tensor,
    scale_lut: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``q_weight`` int32 ``[K/16, 2N]``, ``scales`` E4M3 ``[K/16, N]``; fills ``out [N, K]``."""
    n, k = out.shape
    assert q_weight.shape == (k // 16, 2 * n) and scales.shape == (k // 16, n)
    assert k % _BLOCK_K == 0 and n % 64 == 0
    _marlin_fp4_dequant_kernel[(n, k // _BLOCK_K)](
        q_weight,
        scales.view(torch.uint8),
        code_lut,
        scale_lut,
        out,
        N=n,
        K=k,
        BLOCK_K=_BLOCK_K,
        num_warps=4,
    )
    return out


__all__ = ["marlin_fp4_dequant", "marlin_fp4_dequant_tables"]
