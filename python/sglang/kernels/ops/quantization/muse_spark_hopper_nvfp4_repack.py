"""Lossless repack of ModelOpt NVFP4 expert weights into the layout of the Hopper MoE kernel.

Input per expert: ``packed`` uint8 [R, K / 2] (two E2M1 codes per byte, low nibble first) and linear block scales
float8_e4m3fn [R, K / 16]. Output per expert: one contiguous 18432-byte block per (128-row tile, 256-wide K chunk),
laid out ``[tile][chunk]``: 16384 bytes of FP4 codes bit-permuted into the per-thread ``mma.m16n8k16`` A fragments
the kernel dequantizes, then 2048 bytes of block scales. A block scale is re-encoded as
``code = ((log2 exponent + 15) << 3) | 3-bit mantissa``, so the kernel forms the bf16 value ``scale * 2^118`` as
``(code << 4) + 0x7300``; the global scale is applied by the kernel's epilogue. Every E4M3 scale is representable.
"""

from __future__ import annotations

import functools
import math

import torch

_TILE_ROWS = 128
_CHUNK_K = 256
BLOCK_BYTES = 18432

# (h, i) -> bit positions (sign, e1, e0, m) of that E2M1 value inside a fragment word, where h selects row g (0) or
# g + 8 (1) of the fragment and i is the K offset 0..3 within the thread's k-step.
_FRAGMENT_BITS = {
    (0, 0): (15, 8, 7, 6),
    (0, 1): (31, 24, 23, 22),
    (1, 0): (12, 5, 4, 3),
    (1, 1): (28, 21, 20, 19),
    (0, 2): (9, 2, 1, 0),
    (0, 3): (25, 18, 17, 16),
    (1, 2): (14, 11, 10, 13),
    (1, 3): (30, 27, 26, 29),
}


@functools.cache
def _scale_tables() -> tuple[torch.Tensor, torch.Tensor]:
    """Per E4M3 byte: the kernel's scale code, and a flag word (bit 0: negative, bit 1: zero)."""
    values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().abs().tolist()
    codes = torch.zeros(256, dtype=torch.int64)
    flags = torch.zeros(256, dtype=torch.int64)
    for byte, value in enumerate(values):
        flags[byte] = (byte >> 7) | ((byte & 0x7F) == 0) * 2
        if value > 0 and value == value:
            fraction, exponent = math.frexp(value)  # value = fraction * 2^exponent, fraction in [0.5, 1)
            mantissa = round((2 * fraction - 1.0) * 8)
            assert (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 1) == value
            codes[byte] = ((exponent - 1 + 15) << 3) | mantissa
    return codes, flags


def _repack_expert(
    packed: torch.Tensor,
    scale_code: torch.Tensor,
    flags: torch.Tensor,
    interleave_gate_up: bool,
) -> torch.Tensor:
    rows, k = packed.shape[0], packed.shape[1] * 2
    p = packed.to(torch.int32)
    codes = torch.stack((p & 0xF, p >> 4), dim=-1).flatten(-2)
    blocks = codes.view(rows, k // 16, 16)
    negative = (flags & 1).bool()
    zero = ((flags >> 1) & 1).bool()
    # A negative scale flips the sign of its codes; a zero scale zeroes them (the code of 0 is not a zero scale).
    blocks = torch.where(negative[..., None], blocks ^ 8, blocks)
    blocks = torch.where(zero[..., None], torch.zeros_like(blocks), blocks)
    codes = blocks.view(rows, k)
    if interleave_gate_up:
        # Row 16 m + 8 h + i comes from original row h * rows / 2 + 8 m + i, so each 16-row fragment pairs 8 gate
        # rows with the 8 matching up rows.
        codes = codes.view(2, rows // 16, 8, k).permute(1, 0, 2, 3).reshape(rows, k)
        scale_code = scale_code.view(2, rows // 16, 8, k // 16).permute(1, 0, 2, 3).reshape(rows, k // 16)
    tiles, chunks = rows // _TILE_ROWS, k // _CHUNK_K
    c = codes.view(tiles, 8, 2, 8, chunks, 4, 4, 4, 4).to(torch.int64)  # tile w h g chunk q t s i
    word = torch.zeros((tiles, 8, 8, chunks, 4, 4, 4), dtype=torch.int64, device=packed.device)
    for (h, i), (sign, exp1, exp0, mant) in _FRAGMENT_BITS.items():
        v = c[:, :, h, :, :, :, :, :, i]
        word |= ((v >> 3) & 1) << sign
        word |= ((v >> 2) & 1) << exp1
        word |= ((v >> 1) & 1) << exp0
        word |= (v & 1) << mant
    word = word.permute(0, 3, 1, 4, 2, 5, 6).contiguous()  # tile chunk w q g t s
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    code_bytes = word.view(tiles, chunks, -1).view(torch.uint8)
    sc = scale_code.view(tiles, 8, 2, 8, chunks, 4, 4).permute(0, 4, 1, 3, 6, 5, 2).contiguous()  # tile chunk w g t q h
    scale_bytes = sc.to(torch.uint8).view(tiles, chunks, 2048)
    return torch.cat((code_bytes, scale_bytes), dim=2).reshape(-1)


def repack_nvfp4_experts(
    packed: torch.Tensor,  # [E, R, K / 2] uint8
    scales: torch.Tensor,  # [E, R, K / 16] float8_e4m3fn, linear (not swizzled)
    *,
    interleave_gate_up: bool,
) -> torch.Tensor:
    """Repack ``E`` experts into ``[E, R / 128 * K / 256 * 18432]`` uint8.

    ``interleave_gate_up`` is for the fused gate/up matrix, whose rows are ``[gate (R / 2) | up (R / 2)]``.
    Raises ValueError if a block scale is NaN, which the kernel's scale code cannot represent.
    """
    experts, rows, half_k = packed.shape
    k = half_k * 2
    if rows % _TILE_ROWS or k % _CHUNK_K or (interleave_gate_up and rows % (2 * _TILE_ROWS)):
        raise ValueError(f"cannot repack {rows} x {k} NVFP4 experts into {_TILE_ROWS} x {_CHUNK_K} tiles")
    if scales.dtype != torch.float8_e4m3fn or scales.shape != (experts, rows, k // 16):
        raise ValueError(f"expected float8_e4m3fn scales of shape {(experts, rows, k // 16)}, got {scales.shape}")
    if bool(((scales.view(torch.uint8) & 0x7F) == 0x7F).any()):
        raise ValueError("NVFP4 block scales contain NaN")
    table, flag_table = (t.to(packed.device) for t in _scale_tables())
    out = torch.empty(
        (experts, rows // _TILE_ROWS * (k // _CHUNK_K) * BLOCK_BYTES), dtype=torch.uint8, device=packed.device
    )
    for e in range(experts):
        index = scales[e].view(torch.uint8).long()
        scale_code, flags = table[index], flag_table[index]
        out[e] = _repack_expert(packed[e], scale_code, flags, interleave_gate_up)
    return out
