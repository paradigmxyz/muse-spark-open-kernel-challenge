"""Exact BF16 dequantization of Marlin-packed NVFP4 MoE weights.

``prepare_moe_nvfp4_layer_for_marlin`` repacks NVFP4 expert weights into
Marlin's tiled layout and drops the originals. Marlin is the fastest W4A16
kernel for decode-sized batches, but on large prefill chunks it is held to
``mma.sync`` throughput. This module turns a group of experts back into plain
BF16 matrices so that a large batch can run on the device's dense BF16
grouped GEMM instead.

The conversion is exact: an E2M1 value times an E4M3 block scale has at most
six significant bits, so it is representable in BF16. The per-expert global
scale is *not* folded in; callers apply it to the FP32 GEMM output, as Marlin
does, so the result matches Marlin's math up to accumulation order.

Layout (``num_bits=4``, ``group_size=16``), per expert:

* weights: int32 ``[K / 16, N * 2]``. Each int32 packs eight consecutive
  4-bit codes of a row of the permuted ``[K / 16, N * 16]`` code matrix,
  lowest nibble first. Within chunks of 1024 codes, position ``j`` holds the
  tile-ordered code ``perm[j]`` (``get_weight_perm(4)`` in Marlin's tests);
  tile order is ``[K / 16, N / 16, 16 (k), 16 (n)]``.
* scales: one byte per ``[K / 16, N]`` block scale, permuted by the 8x8
  transpose ``scale_perm`` in chunks of 64, reordered ``[0, 2, 1, 3]`` in
  groups of four, and re-encoded by ``nvfp4_marlin_process_scales`` as the
  top byte of ``fp16(scale * 2**7) << 1`` (5 exponent bits, 3 mantissa bits).
"""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _marlin_inverse_weight_perm(device: torch.device) -> torch.Tensor:
    """For each tile-ordered position in a 1024-code chunk, its packed position."""
    perm = []
    for i in range(32):
        perm1 = []
        col = i // 4
        for block in (0, 1):
            for row in (
                2 * (i % 4),
                2 * (i % 4) + 1,
                2 * (i % 4 + 4),
                2 * (i % 4 + 4) + 1,
            ):
                perm1.append(16 * row + col + 8 * block)
        for j in range(4):
            perm.extend(p + 256 * j for p in perm1)
    interleave = (0, 2, 4, 6, 1, 3, 5, 7)
    perm = [perm[8 * (p // 8) + interleave[p % 8]] for p in range(len(perm))]
    inverse = [0] * len(perm)
    for packed_pos, tile_pos in enumerate(perm):
        inverse[tile_pos] = packed_pos
    return torch.tensor(inverse, dtype=torch.int32, device=device)


@triton.jit
def _dequant_marlin_nvfp4_kernel(
    qweight_ptr,  # int32 [E, K / 16, 2 * N]
    scales_ptr,  # uint8 [E, K / 16, N]
    inv_perm_ptr,  # int32 [1024]
    out_ptr,  # bf16 [G, N, K]
    expert_start,
    size_k,
    size_n,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    g = tl.program_id(2)
    e = expert_start + g
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)[:, None]
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]

    # Code: tile-ordered position within the k-tile row, then its packed slot.
    k_tile = k // 16
    tile_pos = (n // 16) * 256 + (k % 16) * 16 + (n % 16)
    packed_pos = (tile_pos // 1024) * 1024 + tl.load(inv_perm_ptr + tile_pos % 1024)
    row_words = 2 * size_n
    word = tl.load(
        qweight_ptr + (e.to(tl.int64) * (size_k // 16) + k_tile) * row_words + packed_pos // 8
    )
    code = (word >> ((packed_pos % 8) * 4)) & 0xF

    # E2M1: sign, two exponent bits, one mantissa bit.
    exp = (code >> 1) & 3
    mant = (code & 1).to(tl.float32)
    mag = tl.where(exp == 0, 0.5 * mant, tl.exp2((exp - 1).to(tl.float32)) * (1.0 + 0.5 * mant))
    value = tl.where((code & 8) != 0, -mag, mag)

    # Block scale: undo the 8x8 transpose and the [0, 2, 1, 3] reorder, then decode.
    flat = k_tile * size_n + n
    j = flat % 64
    s_perm = (flat // 64) * 64 + (j // 8) + 8 * (j % 8)
    q = (s_perm // 4) * 4 + tl.where((s_perm % 4 == 1) | (s_perm % 4 == 2), 3 - s_perm % 4, s_perm % 4)
    byte = tl.load(scales_ptr + e.to(tl.int64) * (size_k // 16) * size_n + q).to(tl.int32)
    scale = tl.where(
        byte == 0,
        0.0,
        tl.exp2(((byte >> 3) - 22).to(tl.float32)) * (1.0 + (byte & 7).to(tl.float32) / 8.0),
    )

    out = (value * scale).to(tl.bfloat16)
    tl.store(out_ptr + (g.to(tl.int64) * size_n + n) * size_k + k, out)


def dequant_marlin_nvfp4_experts(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    expert_start: int,
    expert_end: int,
    size_k: int,
    size_n: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """BF16 ``[G, size_n, size_k]`` weights (block scales applied, global scale not)
    for experts ``[expert_start, expert_end)`` of a Marlin-packed NVFP4 bank."""
    assert qweight.dtype == torch.int32 and qweight.shape[1:] == (size_k // 16, 2 * size_n)
    assert scales.shape[1:] == (size_k // 16, size_n)
    assert size_k % 64 == 0 and size_n % 64 == 0
    num = expert_end - expert_start
    if out is None:
        out = torch.empty((num, size_n, size_k), dtype=torch.bfloat16, device=qweight.device)
    block_n, block_k = 64, 64
    grid = (size_n // block_n, size_k // block_k, num)
    _dequant_marlin_nvfp4_kernel[grid](
        qweight,
        scales.view(torch.uint8),
        _marlin_inverse_weight_perm(qweight.device),
        out,
        expert_start,
        size_k,
        size_n,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return out


def marlin_nvfp4_global_scale(processed: torch.Tensor) -> torch.Tensor:
    """FP32 global scale from ``nvfp4_marlin_process_global_scale``'s BF16 output."""
    assert processed.dtype == torch.bfloat16
    return processed.float() * 2.0 ** -(2**7 - 2**1 - 7)


@functools.lru_cache(maxsize=None)
def bf16_grouped_mm_supported(device: torch.device) -> bool:
    """Whether ``torch._grouped_mm`` runs BF16 [T, K] x [G, K, N]^T groups here.

    Checked once per device against per-group ``torch.mm`` on a small problem,
    so a build without the kernel falls back to Marlin instead of failing.
    """
    try:
        a = torch.randn((48, 64), dtype=torch.bfloat16, device=device)
        b = torch.randn((3, 64, 64), dtype=torch.bfloat16, device=device)
        offs = torch.tensor([16, 16, 48], dtype=torch.int32, device=device)
        got = torch._grouped_mm(a, b.transpose(1, 2), offs=offs).float()
        want = torch.cat((a[:16] @ b[0].T, a[16:48] @ b[2].T)).float()
        ok = bool(torch.allclose(got, want, rtol=2e-2, atol=2e-2))
    except (AttributeError, RuntimeError, NotImplementedError) as exc:
        logger.warning("BF16 grouped GEMM unavailable (%s); keeping Marlin experts.", exc)
        return False
    if not ok:
        logger.warning("BF16 grouped GEMM self-check mismatched; keeping Marlin experts.")
    return ok
