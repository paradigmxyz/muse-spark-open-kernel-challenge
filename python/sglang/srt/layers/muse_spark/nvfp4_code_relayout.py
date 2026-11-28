"""In-place r1 re-layout of Marlin's NVFP4 code words: a GF(2)-linear bit permutation per
int32 word so ``decode_a_fragment`` needs masks/shifts only (same BF16 values)."""

from __future__ import annotations

import functools

import torch

# r1 image of each Marlin code bit 0..31; the map is GF(2)-linear, so these columns
# define it (derived from Marlin's A registers in test_nvfp4_marlin_moe_decode.py).
_R1_COLUMNS = (
    0x40, 0x80, 0x101, 0x8000, 0x10000000, 0x20000000, 0x40000000, 0x20,
    0x404, 0x8, 0x10, 0x800, 0x1, 0x2, 0x400, 0x202,
    0x400000, 0x800000, 0x1010000, 0x80000000, 0x1000, 0x2000, 0x4000, 0x200000,
    0x4040000, 0x80000, 0x100000, 0x8000000, 0x10000, 0x20202, 0x4000000, 0x2020202,
)  # fmt: skip


def _byte_image(k: int, v: int) -> int:
    """r1 image of byte ``k`` of a word holding ``v``."""
    out = 0
    for i in range(8):
        if (v >> i) & 1:
            out ^= _R1_COLUMNS[8 * k + i]
    return out


def _signed32(v: int) -> int:
    return v - (1 << 32) if v >= (1 << 31) else v


@functools.lru_cache(maxsize=None)
def _device_tables(device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [[_signed32(_byte_image(k, v)) for v in range(256)] for k in range(4)],
        dtype=torch.int32,
        device=device,
    )


def relayout_words_r1_(words: torch.Tensor, chunk_words: int = 1 << 22) -> torch.Tensor:
    """Re-encode Marlin NVFP4 code words to r1 in place, ``chunk_words`` at a time."""
    flat = words.view(-1).view(torch.int32)
    tables = _device_tables(flat.device)
    for start in range(0, flat.numel(), chunk_words):
        v = flat[start : start + chunk_words]
        out = tables[0][(v & 0xFF).long()]
        for k in range(1, 4):
            out ^= tables[k][((v >> (8 * k)) & 0xFF).long()]
        v.copy_(out)
    return words
