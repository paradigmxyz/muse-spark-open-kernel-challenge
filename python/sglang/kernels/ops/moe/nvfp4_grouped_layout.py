"""Weight layout of the grouped NVFP4 W4A16 MoE kernel (nvfp4_grouped_moe.py).

The experts stay 4-bit E2M1 codes with one E4M3 scale byte per 16 weights;
only the order of the bytes changes. Each expert matrix ``[R, K]`` (output
rows by input features) is cut into tiles of 64 rows by 256 K:

* ``codes[e, R / 64, K / 256, 64, 128]`` uint8: one tile row is 32 words of
  8 codes each. Word ``j`` holds the 8 consecutive weights ``8 j .. 8 j + 7``
  of the 256-wide K step, placed so that the decode in the kernel (two LOP3,
  four PRMT) yields BF16 pairs in the order of the tensor-core A operand.
* ``scales[e, R / 64, K / 256, 64, 16]`` uint8: the 16 scale bytes of the row.

For the gated first GEMM, the gate and up halves are interleaved every 8 rows
(tile row ``16 a + r`` is gate channel ``8 a + r``, row ``16 a + 8 + r`` is up
channel ``8 a + r``), so one 16-row MMA tile holds matching gate and up
outputs and the SiLU-and-mul runs in the GEMM epilogue.

The weights are Marlin's effective operands (``prepare_moe_nvfp4_layer_for_marlin``
followed by Marlin's decode): Marlin drops the sign of every block scale and a
block whose scale is an E4M3 subnormal contributes zero. The repack applies
the same two rules, so both paths multiply with identical weight values.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

TILE_ROWS = 64
K_STEP = 256
# PRMT lookup word: the BF16 high byte (sign << 7 | e1) of an E2M1 code, for
# each (sign, e1); the low byte (e0, m) << 6 comes from the immediate 0xC0804000.
DECODE_LUT = 0x81800100
# Bit offset of code pair q (0..3) inside a word, see _pack_words.
_PAIR_SHIFT = (0, 2, 16, 18)

_DEQUANT_BLOCK_K = 128
_DEQUANT_WARPS = 8
# The same constants as seen from Triton kernels.
_TILE_ROWS_C = tl.constexpr(TILE_ROWS)
_K_STEP_C = tl.constexpr(K_STEP)


def marlin_effective_scales(scales: torch.Tensor) -> torch.Tensor:
    """E4M3 block-scale bytes as Marlin multiplies them: the sign is dropped and
    blocks with a zero exponent field (zero or subnormal scale) become zero."""
    s8 = scales.view(torch.uint8) & 0x7F
    return s8.masked_fill((s8 & 0x78) == 0, 0)


def _pack_words(codes: torch.Tensor) -> torch.Tensor:
    """uint8 ``[R, K / 2]`` packed codes (weight ``2 i`` in the low nibble) ->
    int32 ``[R, K / 8]`` words. Weight ``w = 4 i1 + 2 h + i0`` of a word sits in
    pair ``q = 2 h + i1``, lane ``i0``: bits ``SHIFT[q] + 8 i0 + {0, 1}`` hold
    ``code & 3`` and bits ``SHIFT[q] + 8 i0 + {4, 5}`` hold ``code >> 2``."""
    rows, half_k = codes.shape
    b = codes.view(rows, half_k // 4, 4).to(torch.int32)
    word = torch.zeros((rows, half_k // 4), dtype=torch.int32, device=codes.device)
    for w in range(8):
        code = (b[:, :, w // 2] >> (4 * (w % 2))) & 0xF
        i1, h, i0 = w // 4, (w // 2) % 2, w % 2
        shift = _PAIR_SHIFT[2 * h + i1] + 8 * i0
        word |= (code & 3) << shift
        word |= (code >> 2) << (shift + 4)
    return word


def _pack_matrix(codes: torch.Tensor, scales: torch.Tensor):
    """One expert matrix: packed codes ``[R, K / 2]`` and E4M3 scales
    ``[R, K / 16]`` -> (codes ``[R / 64, K / 256, 64, 128]``,
    scales ``[R / 64, K / 256, 64, 16]``)."""
    rows, half_k = codes.shape
    k = 2 * half_k
    s8 = marlin_effective_scales(scales)
    # The kernel maps a zero scale byte to a nonzero factor (one multiply-add
    # per scale), so blocks that contribute zero carry zero codes instead.
    zero_block = s8 == 0
    codes = codes.view(rows, k // 16, 8).masked_fill(zero_block[:, :, None], 0)
    words = _pack_words(codes.view(rows, half_k)).view(torch.uint8)
    packed = words.view(rows // TILE_ROWS, TILE_ROWS, k // K_STEP, K_STEP // 2)
    packed_scales = s8.view(rows // TILE_ROWS, TILE_ROWS, k // K_STEP, K_STEP // 16)
    return (
        packed.permute(0, 2, 1, 3).contiguous(),
        packed_scales.permute(0, 2, 1, 3).contiguous(),
    )


def gate_up_row_order(intermediate: int, device: torch.device) -> torch.Tensor:
    """Grouped w13 row ``16 a + 8 g + r`` <- checkpoint row ``g * I + 8 a + r``
    (gate ``g = 0``, up ``g = 1``)."""
    base = torch.arange(intermediate, device=device).view(intermediate // 8, 8)
    return torch.stack((base, base + intermediate), dim=1).reshape(2 * intermediate)


def check_scales(scales: torch.Tensor) -> None:
    """Raise if a scale byte is an E4M3 NaN, which Marlin does not define."""
    if bool(((scales.view(torch.uint8) & 0x7F) == 0x7F).any()):
        raise ValueError("NVFP4 block scales contain NaN")


def repack_nvfp4_experts(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
):
    """Checkpoint NVFP4 experts -> the grouped layout.

    ``w13`` is uint8 ``[E, 2 I, H / 2]`` (gate rows, then up rows), ``w13_scale``
    E4M3 ``[E, 2 I, H / 16]``, ``w2`` uint8 ``[E, H, I / 2]``, ``w2_scale`` E4M3
    ``[E, H, I / 16]``. Returns uint8 (w13 codes, w13 scales, w2 codes, w2
    scales). Works one expert at a time, so the transient memory is one expert.
    """
    num_experts, two_i, half_h = w13.shape
    hidden, inter = 2 * half_h, two_i // 2
    assert hidden % K_STEP == 0 and inter % K_STEP == 0, (hidden, inter)
    device = w13.device
    order = gate_up_row_order(inter, device)
    shapes = (
        (num_experts, two_i // TILE_ROWS, hidden // K_STEP, TILE_ROWS, K_STEP // 2),
        (num_experts, two_i // TILE_ROWS, hidden // K_STEP, TILE_ROWS, K_STEP // 16),
        (num_experts, hidden // TILE_ROWS, inter // K_STEP, TILE_ROWS, K_STEP // 2),
        (num_experts, hidden // TILE_ROWS, inter // K_STEP, TILE_ROWS, K_STEP // 16),
    )
    out = tuple(torch.empty(s, dtype=torch.uint8, device=device) for s in shapes)
    for e in range(num_experts):
        gate_up_scales = w13_scale[e].view(torch.uint8)[order]
        codes, scales = _pack_matrix(w13[e][order], gate_up_scales)
        out[0][e].copy_(codes)
        out[1][e].copy_(scales)
        codes, scales = _pack_matrix(w2[e], w2_scale[e].view(torch.uint8))
        out[2][e].copy_(codes)
        out[3][e].copy_(scales)
    return out


# One 32-bit code word -> 8 BF16 weights (4 registers of BF16 pairs). The PRMT
# gives e2m1 * 2**-126 exactly (exponent field 0 is a BF16 subnormal, as in
# Marlin's FP4 decode); the first HFMA2 multiplies by 2**126, the second by the
# block scale. Both products are exact in BF16. The addend -0 keeps the sign
# of every zero, as an FP32 e2m1 * scale product would.
_DEQUANT_ASM = tl.constexpr(
    """
{
.reg .b32 s0, s1, t, c, z, l, u;
mov.b32 c, 0x7E807E80;
mov.b32 z, 0x80008000;
mov.b32 l, 0x81800100;
lop3.b32 s0, $4, 0x33333333, 0x04040404, 0xea;
shr.u32 t, $4, 2;
lop3.b32 s1, t, 0x33333333, 0x04040404, 0xea;
prmt.b32 u, l, 0xC0804000, s0;
fma.rn.bf16x2 u, u, c, z;
fma.rn.bf16x2 $0, u, $5, z;
prmt.b32 u, l, 0xC0804000, s1;
fma.rn.bf16x2 u, u, c, z;
fma.rn.bf16x2 $2, u, $5, z;
shr.u32 s0, s0, 16;
shr.u32 s1, s1, 16;
prmt.b32 u, l, 0xC0804000, s0;
fma.rn.bf16x2 u, u, c, z;
fma.rn.bf16x2 $1, u, $5, z;
prmt.b32 u, l, 0xC0804000, s1;
fma.rn.bf16x2 u, u, c, z;
fma.rn.bf16x2 $3, u, $5, z;
}
"""
)


@triton.jit
def _scale_bf16_pair(b):
    # Effective E4M3 scale byte (sign already dropped) -> its BF16 bits in both
    # halves of a word; zero stays zero. Exact.
    bits = tl.where(b == 0, 0, (b << 4) + 0x3C00)
    return bits | (bits << 16)


@triton.jit
def _dequant_kernel(
    codes_ptr,
    scales_ptr,
    out_ptr,
    codes_expert_stride,
    scales_expert_stride,
    out_expert_stride,
    half_rows,
    K_STEPS: tl.constexpr,
    SIZE_K: tl.constexpr,
    GATE_UP: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Program (k block, row tile, expert): 64 grouped rows by BLOCK_K weights,
    # written in checkpoint row order (for w13: gate rows, then up rows).
    kb = tl.program_id(0)
    tile = tl.program_id(1)
    expert = tl.program_id(2).to(tl.int64)
    WORDS: tl.constexpr = BLOCK_K // 8
    BLOCKS_PER_STEP: tl.constexpr = _K_STEP_C // BLOCK_K
    row0 = (tile * K_STEPS + kb // BLOCKS_PER_STEP) * _TILE_ROWS_C
    word0 = (kb % BLOCKS_PER_STEP) * WORDS
    rows = tl.arange(0, _TILE_ROWS_C)
    words = tl.arange(0, WORDS)
    word = tl.load(
        codes_ptr
        + (expert * codes_expert_stride + (row0 * 32 + word0))
        + (rows[:, None] * 32 + words[None, :])
    )
    scale = tl.load(
        scales_ptr
        + (expert * scales_expert_stride + (row0 * 16 + word0 // 2))
        + (rows[:, None] * 16 + (words // 2)[None, :])
    ).to(tl.int32)
    o0, o1, o2, o3 = tl.inline_asm_elementwise(
        _DEQUANT_ASM,
        "=r,=r,=r,=r,r,r",
        [word, _scale_bf16_pair(scale)],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )
    pairs = tl.join(tl.join(o0, o2), tl.join(o1, o3)).reshape(_TILE_ROWS_C, WORDS * 4)
    if GATE_UP:
        out_rows = ((rows // 8) % 2) * half_rows + (rows // 16) * 8 + rows % 8
        first_row = (tile * (_TILE_ROWS_C // 2)).to(tl.int64)
    else:
        out_rows = rows
        first_row = (tile * _TILE_ROWS_C).to(tl.int64)
    tl.store(
        out_ptr
        + (expert * out_expert_stride + first_row * (SIZE_K // 2) + kb * (BLOCK_K // 2))
        + (out_rows[:, None] * (SIZE_K // 2) + tl.arange(0, WORDS * 4)[None, :]),
        pairs,
    )


def dequant_nvfp4_grouped(
    codes: torch.Tensor, scales: torch.Tensor, out: torch.Tensor, gate_up: bool
) -> torch.Tensor:
    """Grouped-layout experts -> BF16 ``e2m1 * block_scale`` in checkpoint row order.

    ``codes`` is ``[E, R / 64, K / 256, 64, 128]`` and ``scales``
    ``[E, R / 64, K / 256, 64, 16]`` (expert slices of the repacked tensors);
    ``out`` is BF16 ``[E, R, K]`` and may be a view into a scratch buffer.
    The values equal ``dequant_nvfp4_marlin`` of the same experts in Marlin's
    layout; only zeros inside blocks Marlin multiplies by zero may differ in
    sign. Depends on shapes only, so it can be captured in a CUDA graph.
    """
    num_experts, row_tiles, k_steps = codes.shape[0], codes.shape[1], codes.shape[2]
    rows, size_k = row_tiles * TILE_ROWS, k_steps * K_STEP
    assert out.shape == (num_experts, rows, size_k) and out.stride(2) == 1
    words = codes.view(torch.int32)
    out_pairs = out.view(torch.int32)
    grid = (size_k // _DEQUANT_BLOCK_K, row_tiles, num_experts)
    _dequant_kernel[grid](
        words,
        scales,
        out_pairs,
        words.stride(0),
        scales.stride(0),
        out_pairs.stride(0),
        rows // 2,
        K_STEPS=k_steps,
        SIZE_K=size_k,
        GATE_UP=gate_up,
        BLOCK_K=_DEQUANT_BLOCK_K,
        num_warps=_DEQUANT_WARPS,
    )
    return out
