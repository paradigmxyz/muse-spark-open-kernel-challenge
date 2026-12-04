"""Dequantize Marlin-packed NVFP4 expert weights to dense BF16.

Marlin keeps NVFP4 weights in its own layout: per 16 (K) x 64 (N) tile, 128
int32 words of eight E2M1 codes each, ordered for the MMA fragment loads
(`gptq_marlin_repack`), and one permuted block-scale byte per 16 K values
(`marlin_permute_scales` + `nvfp4_marlin_process_scales`). This kernel undoes
both and writes `weight[n, k] = e2m1(code) * block_scale` as BF16, the exact
value Marlin feeds its MMAs (an E2M1 value times an E4M3 scale has at most six
significant bits). The per-expert global scale stays with the caller, as in
Marlin, which applies it to the GEMM output.

Used where a dense GEMM beats Marlin's in-kernel dequantization: large grouped
GEMMs on GPUs whose Marlin MMA path is compute-bound.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

TILE_K = 16
TILE_N = 64
_WORDS_PER_TILE = TILE_K * TILE_N // 8
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_LUTS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(E2M1 code -> value [16], Marlin scale byte -> block scale [256]), float32."""
    luts = _LUTS.get(device)
    if luts is None:
        mags = torch.tensor(_E2M1_VALUES, dtype=torch.float32)
        e2m1 = torch.cat((mags, -mags))
        # `nvfp4_marlin_process_scales` stores the top eight bits below the sign of
        # half(scale * 128): a 5-bit exponent and a 3-bit mantissa. Marlin widens only
        # exponents with the top bit set, which covers every normal E4M3 scale; a
        # subnormal block scale underflows to zero there, so it is zero here too.
        byte = torch.arange(256, dtype=torch.float32)
        exponent = torch.floor(byte / 8)
        mantissa = byte - 8 * exponent
        scale = torch.where(
            byte >= 128,
            (1 + mantissa / 8) * torch.pow(2.0, exponent - 15 - 7),
            torch.zeros(()),
        )
        luts = (e2m1.to(device), scale.to(device))
        _LUTS[device] = luts
    return luts


# One variant for every expert group: Triton would otherwise specialize on the
# value of the first expert index.
@triton.jit(do_not_specialize=["first_expert"])
def _nvfp4_marlin_dequant_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    e2m1_ptr,
    scale_ptr,
    first_expert,
    w_expert_stride,
    s_expert_stride,
    out_expert_stride,
    size_n,
    size_k,
    n_tiles,
    k_chunks,
    TILES_PER_PROGRAM: tl.constexpr,
):
    pid = tl.program_id(0)
    programs_per_expert = n_tiles * k_chunks
    slot = pid // programs_per_expert
    rest = pid % programs_per_expert
    n_tile = rest // k_chunks
    k_chunk = rest % k_chunks
    expert = (first_expert + slot).to(tl.int64)

    nn = tl.arange(0, 64)
    kk = tl.arange(0, 16)
    # gptq_marlin_repack, inverted: word (thread) and nibble of element (kk, nn).
    word = ((nn % 8)[:, None] * 4 + ((kk % 8) // 2)[None, :]) * 4 + (nn // 16)[:, None]
    shift = 4 * ((kk // 8)[None, :] + 2 * ((nn % 16) // 8)[:, None] + 4 * (kk % 2)[None, :])
    # marlin_permute_scales (8x8 transpose per 64 columns), then the [0, 2, 1, 3]
    # swap of nvfp4_marlin_process_scales, inverted.
    transposed = 8 * (nn % 8) + nn // 8
    low = transposed % 4
    scale_col = transposed - low + tl.where((low == 1) | (low == 2), 3 - low, low)

    w_base = w_ptr + expert * w_expert_stride + n_tile * 128
    s_base = s_ptr + expert * s_expert_stride + n_tile * 64
    out_base = (
        out_ptr
        + slot.to(tl.int64) * out_expert_stride
        + (n_tile * 64 + nn).to(tl.int64)[:, None] * size_k
        + kk[None, :]
    )
    for i in range(TILES_PER_PROGRAM):
        k_tile = k_chunk * TILES_PER_PROGRAM + i
        words = tl.load(w_base + k_tile.to(tl.int64) * (2 * size_n) + word)
        codes = (words >> shift) & 15
        values = tl.load(e2m1_ptr + codes)
        scale_bytes = tl.load(s_base + k_tile.to(tl.int64) * size_n + scale_col)
        scales = tl.load(scale_ptr + scale_bytes.to(tl.int32))
        tl.store(out_base + k_tile * 16, (values * scales[:, None]).to(tl.bfloat16))


def nvfp4_marlin_dequant(
    weight: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor,
    first_expert: int = 0,
) -> torch.Tensor:
    """Write experts ``first_expert .. first_expert + out.shape[0] - 1`` as BF16.

    weight: int32 [E, K / 16, 2 * N], Marlin-packed E2M1 codes.
    scales: 8-bit [E, K / 16, N], Marlin-processed block scales.
    out:    bfloat16 [G, N, K], without the per-expert global scale.
    """
    num_slots, size_n, size_k = out.shape
    k_tiles = size_k // TILE_K
    assert out.dtype == torch.bfloat16 and out.is_contiguous()
    assert size_n % TILE_N == 0 and size_k % TILE_K == 0
    assert weight.shape[1:] == (k_tiles, 2 * size_n) and weight.is_contiguous()
    assert scales.shape[1:] == (k_tiles, size_n) and scales.is_contiguous()
    assert scales.element_size() == 1 and weight.element_size() == 4
    assert 0 <= first_expert and first_expert + num_slots <= weight.shape[0]
    tiles_per_program = 16 if k_tiles % 16 == 0 else 1
    k_chunks = k_tiles // tiles_per_program
    n_tiles = size_n // TILE_N
    e2m1, scale_values = _luts(out.device)
    _nvfp4_marlin_dequant_kernel[(num_slots * n_tiles * k_chunks,)](
        weight,
        scales.view(torch.uint8),
        out,
        e2m1,
        scale_values,
        first_expert,
        k_tiles * 2 * size_n,
        k_tiles * size_n,
        size_n * size_k,
        size_n,
        size_k,
        n_tiles,
        k_chunks,
        TILES_PER_PROGRAM=tiles_per_program,
        num_warps=4,
    )
    return out
