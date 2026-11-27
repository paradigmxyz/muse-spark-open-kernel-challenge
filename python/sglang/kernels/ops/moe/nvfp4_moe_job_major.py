"""In-place "job-major" re-pack of NVFP4 Marlin MoE weights (layout: csrc/moe/nvfp4_moe_job_major.cuh).

Permutes the tensors ``prepare_moe_nvfp4_layer_for_marlin`` produced (same shapes, dtypes and bytes): per expert,
tiles become contiguous over K and each code word's bits take the decode-friendly order. The decoded bf16
operands are bit-identical to Marlin's, which cannot read this layout: the layer re-packs only when the SM90
kernels take every batch.
"""

from __future__ import annotations

import torch

# Destination of Marlin nibble p (p = 0..7; see gptq_marlin_repack's pack order) in the job-major word:
# (bit of the sign, lowest bit of the 3-bit magnitude e1 e0 m). Marlin nibble p holds (column n + 8 * [p in
# {2, 3, 6, 7}], k = k0 + {0, 8, 0, 8, 1, 9, 1, 9}[p]) of the lane's 16 x 16 fragment.
_NIBBLE_DEST = (
    (15, 6),  # p0: (n,     k0)     -> a0 low half
    (14, 3),  # p1: (n,     k0 + 8) -> a2 low half
    (9, 0),  # p2: (n + 8, k0)     -> a1 low half
    (13, 10),  # p3: (n + 8, k0 + 8) -> a3 low half
    (31, 22),  # p4: (n,     k0 + 1) -> a0 high half
    (30, 19),  # p5: (n,     k0 + 9) -> a2 high half
    (25, 16),  # p6: (n + 8, k0 + 1) -> a1 high half
    (29, 26),  # p7: (n + 8, k0 + 9) -> a3 high half
)

TILE_COLUMNS = 64
_WORDS_PER_TILE_ROW = 128  # 512 B
_SCALE_BYTES_PER_TILE_ROW = 64


def permute_word_bits(words: torch.Tensor) -> torch.Tensor:
    """Marlin-order int32 code words -> job-major int32 words (same shape)."""
    q = words.to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(q)
    for p, (sign_bit, mag_bit) in enumerate(_NIBBLE_DEST):
        nibble = q >> (4 * p)
        out |= ((nibble >> 3) & 1) << sign_bit
        out |= (nibble & 7) << mag_bit
    out = torch.where(out >= 1 << 31, out - (1 << 32), out)
    return out.to(torch.int32)


def supported(size_n: int, size_k: int) -> bool:
    """Shapes the re-pack handles: whole Marlin tiles (N % 64 == 0, K % 16 == 0)."""
    return size_n % TILE_COLUMNS == 0 and size_k % 16 == 0


@torch.no_grad()
def repack_marlin_moe_to_job_major_(weight: torch.Tensor, scale: torch.Tensor) -> None:
    """Re-pack one Marlin NVFP4 expert stack in place.

    weight: [E, K/16, 2N] int32 Marlin codes; scale: [E, K/16, N] one-byte processed scales (any 1-byte dtype).
    One expert at a time, so the transient memory is a few times one expert's codes.
    """
    num_experts, k16_rows, words = weight.shape
    size_n = words // 2
    if weight.dtype != torch.int32 or words != 2 * size_n or not supported(size_n, 16 * k16_rows):
        raise ValueError(f"not a Marlin NVFP4 code tensor: {tuple(weight.shape)} {weight.dtype}")
    if tuple(scale.shape) != (num_experts, k16_rows, size_n) or scale.element_size() != 1:
        raise ValueError(f"scales {tuple(scale.shape)} do not match codes {tuple(weight.shape)}")
    if not (weight.is_contiguous() and scale.is_contiguous()):
        raise ValueError("job-major re-pack needs contiguous tensors")
    tiles = size_n // TILE_COLUMNS
    scale_bytes = scale.view(torch.uint8)
    for e in range(num_experts):
        codes = permute_word_bits(weight[e]).view(k16_rows, tiles, _WORDS_PER_TILE_ROW)
        weight[e].view(-1).copy_(codes.transpose(0, 1).reshape(-1))
        rows = scale_bytes[e].view(k16_rows, tiles, _SCALE_BYTES_PER_TILE_ROW)
        # clone: the source must not alias the destination (transpose is a view of it)
        scale_bytes[e].view(-1).copy_(rows.transpose(0, 1).clone(memory_format=torch.contiguous_format).view(-1))


__all__ = ["permute_word_bits", "repack_marlin_moe_to_job_major_", "supported"]
