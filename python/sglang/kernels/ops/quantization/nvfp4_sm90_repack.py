# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SGLang contributors.
# Adapted from SGLang PR #50801, revision bafb3d0b946aaccbf67cd7e39277652013cd2b60.
"""Pack the Marlin NVFP4 representation in 16-row by 64-column Hopper tiles."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

# Bit positions of the code bits (b0, b1, b2, sign) of A pair m's first and second value in the kernel's decode4.
_POS = [
    [(6, 7, 8, 15), (22, 23, 24, 31)],
    [(3, 4, 5, 12), (19, 20, 21, 28)],
    [(0, 1, 2, 9), (16, 17, 18, 25)],
    [(30, 26, 27, 29), (14, 10, 11, 13)],
]


class Nvfp4Sm90Experts(NamedTuple):
    """One MoE layer's local experts in the op's layout."""

    w13: torch.Tensor  # uint8 [E, 2 I / 256, H / 64, 16, 576]
    w2: torch.Tensor  # uint8 [E, H / 256, I / 64, 16, 576]
    gs13: torch.Tensor  # float32 [E]: prepared Marlin global scale for GEMM1
    gs2: torch.Tensor  # float32 [E]: prepared Marlin global scale for GEMM2
    hidden: int
    intermediate: int


def allocate_experts(e: int, h: int, i: int, device=None) -> Nvfp4Sm90Experts:
    if h <= 0 or i <= 0 or h % 256 or i % 128:
        raise ValueError("Hopper packed experts require positive H divisible by 256 and I divisible by 128")
    return Nvfp4Sm90Experts(
        w13=torch.empty((e, 2 * i // 256, h // 64, 16, 576), device=device, dtype=torch.uint8),
        w2=torch.empty((e, h // 256, i // 64, 16, 576), device=device, dtype=torch.uint8),
        gs13=torch.empty(e, device=device, dtype=torch.float32),
        gs2=torch.empty(e, device=device, dtype=torch.float32),
        hidden=h, intermediate=i,
    )


def checkpoint_views_from_packed(experts: Nvfp4Sm90Experts) -> dict:
    """Keep each expert's original codes and scales within its own storage.

    Its checkpoint views can be rewritten as a packed bank without touching any
    other expert. The same addresses remain valid across graph replay and reload.
    """
    views = {}
    e, h, i = experts.gs13.numel(), experts.hidden, experts.intermediate
    for bank, name, n, k in (
        (experts.w13, "gate_up_proj", 2 * i, h),
        (experts.w2, "down_proj", h, i),
    ):
        flat = bank.view(e, -1)
        split = n * (k // 2)
        views[name] = flat[:, :split].view(e, n, k // 2)
        views[name + "_weight_scale"] = flat[:, split:].view(torch.float8_e4m3fn).view(e, n, k // 16)
    return views


def kperm_index(n: int, device=None) -> torch.Tensor:
    """K order inside every 64-wide chunk: position 16 kk + 8 half + 2 q + j holds column 16 q + 4 kk + 2 half + j,
    so the 16 values lane q multiplies in one chunk share one block scale."""
    p = torch.arange(n, device=device)
    c, r = p // 64 * 64, p % 64
    kk, half, q, j = r // 16, (r // 8) % 2, (r // 2) % 4, r % 2
    return c + 16 * q + 4 * kk + 2 * half + j


def _scale_code(v: torch.Tensor) -> torch.Tensor:
    """Byte used by nvfp4_marlin_process_scales, before the tile permutation."""
    fp16 = v.view(torch.float8_e4m3fn).to(torch.float16) * 128
    return ((fp16.view(torch.int16).to(torch.int32) >> 7) & 255).to(torch.uint8)


def _decode4_layout(words: torch.Tensor) -> torch.Tensor:
    """int32 words with pair m's codes at bits 4 m (first) and 16 + 4 m (second) -> decode4's bit layout."""
    w = words.to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(w)
    for m in range(4):
        for h in range(2):
            code = (w >> (16 * h + 4 * m)) & 15
            for b, pos in enumerate(_POS[m][h]):
                out |= ((code >> b) & 1) << pos
    return torch.where(out >= 1 << 31, out - (1 << 32), out).to(torch.int32)


def _pack_one(w: torch.Tensor, sf: torch.Tensor, out: torch.Tensor) -> None:
    """One expert: codes [N, K / 2] and scale bytes [N, K / 16], rows in tile order -> out [N / 256, K / 64, 16, 576].
    Each 16-row x 64-k unit holds per lane and k16 step one word of codes, then the unit's 64 block scales."""
    N, K = w.shape[0], 2 * w.shape[1]
    codes = torch.stack((w & 0x0F, w >> 4), dim=-1).reshape(N, K)
    codes = codes.index_select(1, kperm_index(K, codes.device))
    G, C = N // 256, K // 64
    v = codes.view(G, 16, 2, 8, C, 4, 2, 4, 2)  # [G, tile, rr, g, c, kk, half, q, j]
    v = v.permute(0, 4, 1, 3, 7, 5, 8, 6, 2)  # [G, c, tile, g, q, kk, j, half, rr]
    nib = (v[..., 0] | (v[..., 1] << 4)).reshape(G, C, 16, 512)
    s = (
        _scale_code(sf)
        .view(G, 16, 2, 8, C, 4)
        .permute(0, 4, 1, 3, 5, 2)
        .reshape(G, C, 16, 64)
    )
    out[..., :512] = (
        _decode4_layout(nib.contiguous().view(torch.int32))
        .view(torch.uint8)
        .view(G, C, 16, 512)
    )
    out[..., 512:] = s


def _gate_up_rows(i, device):
    cols = kperm_index(i, device).view(i // 128, 2, 64)
    return torch.stack((cols, i + cols), dim=2).reshape(-1)


def _unpack_one(bank, inverse_columns, original_scale):
    # Invert _decode4_layout, then restore the row, K and scale tile orders.
    g, c = bank.shape[:2]
    src = bank[..., :512].contiguous().view(torch.int32).to(torch.int64)
    words = torch.zeros_like(src)
    for pair, halves in enumerate(_POS):
        for half, positions in enumerate(halves):
            for bit, pos in enumerate(positions):
                words |= ((src >> pos) & 1) << (16 * half + 4 * pair + bit)
    nibbles = words.to(torch.int32).view(torch.uint8).reshape(g, c, 16, 8, 4, 4, 2, 2)
    codes = torch.stack((nibbles & 15, nibbles >> 4), dim=-1)
    codes = codes.permute(0, 2, 8, 3, 1, 5, 7, 4, 6).reshape(g * 256, c * 64)
    codes = codes.index_select(1, inverse_columns)
    weight = codes[:, ::2] | (codes[:, 1::2] << 4)
    scale = bank[..., 512:].reshape(g, c, 16, 8, 4, 2)
    scale = scale.permute(0, 2, 5, 3, 1, 4).reshape(g * 256, c * 4)
    return weight, original_scale[scale.long()]


def restore_checkpoint_layout(experts: Nvfp4Sm90Experts) -> None:
    """Restore all checkpoint bytes before a full or partial weight update."""
    views = checkpoint_views_from_packed(experts)
    device, i = experts.w2.device, experts.intermediate
    original = torch.arange(127, dtype=torch.uint8, device=device)
    original_scale = torch.empty(256, dtype=torch.uint8, device=device)
    original_scale[_scale_code(original).long()] = original
    gate_order = _gate_up_rows(i, device).argsort()
    for bank, name, k in ((experts.w13, "gate_up_proj", experts.hidden), (experts.w2, "down_proj", i)):
        inverse_columns = kperm_index(k, device).argsort()
        for e in range(experts.gs13.numel()):
            weight, scale = _unpack_one(bank[e], inverse_columns, original_scale)
            if name == "gate_up_proj":
                weight, scale = weight.index_select(0, gate_order), scale.index_select(0, gate_order)
            views[name][e].copy_(weight)
            views[name + "_weight_scale"][e].view(torch.uint8).copy_(scale)


def _check_block_scales(sf: torch.Tensor, name: str) -> None:
    b = sf.view(torch.uint8)
    if bool((b & 0x80).any()):
        raise ValueError(f"{name}: negative E4M3 block scales are not supported")
    if bool(((b & 0x7F) == 0x7F).any()):
        raise ValueError(f"{name}: NaN E4M3 block scales")


def repack_modelopt_nvfp4_moe_for_sm90(
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w13_weight_scale_2: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w2_weight_scale_2: torch.Tensor,
    out: Optional[Nvfp4Sm90Experts] = None,
) -> Nvfp4Sm90Experts:
    """Repack one layer's local experts, into ``out`` when given (weight reload: captured CUDA graphs keep reading
    the same buffers). One expert at a time bounds the temporaries to one expert's size."""
    E, N13, H2 = w13_weight.shape
    H, I = 2 * H2, N13 // 2
    if (
        w13_weight_scale.dtype != torch.float8_e4m3fn
        or w2_weight_scale.dtype != torch.float8_e4m3fn
    ):
        raise ValueError("block scales must be float8_e4m3fn")
    if H % 256 or I % 128 or N13 % 2:
        raise ValueError(
            f"hidden must be a multiple of 256 and intermediate of 128, got hidden {H}, intermediate {I}"
        )
    if (
        tuple(w13_weight_scale.shape) != (E, 2 * I, H // 16)
        or tuple(w2_weight.shape) != (E, H, I // 2)
        or tuple(w2_weight_scale.shape) != (E, H, I // 16)
    ):
        raise ValueError(
            f"inconsistent NVFP4 MoE shapes: w13 {tuple(w13_weight.shape)}, w13 scale {tuple(w13_weight_scale.shape)}, "
            f"w2 {tuple(w2_weight.shape)}, w2 scale {tuple(w2_weight_scale.shape)}"
        )
    if w13_weight_scale_2.numel() != E or w2_weight_scale_2.numel() != E:
        raise ValueError("expected one Marlin global scale per expert per GEMM")
    _check_block_scales(w13_weight_scale, "w13_weight_scale")
    _check_block_scales(w2_weight_scale, "w2_weight_scale")
    dev = w13_weight.device
    if out is None:
        out = allocate_experts(E, H, I, device=dev)
    elif (out.hidden, out.intermediate, out.gs13.shape[0]) != (H, I, E):
        raise ValueError("out holds a different layer shape")
    # GEMM1 rows: each 256-row block covers 128 intermediate columns as two halves of 64 gate rows then the same 64 up
    # rows, and the intermediate columns run in the K order of GEMM2's packed weights, so GEMM1 writes the
    # intermediate in GEMM2's input order.
    rows = _gate_up_rows(I, dev)
    for e in range(E):
        _pack_one(
            w13_weight[e].index_select(0, rows),
            w13_weight_scale[e].view(torch.uint8).index_select(0, rows),
            out.w13[e],
        )
        _pack_one(w2_weight[e], w2_weight_scale[e].view(torch.uint8), out.w2[e])
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        nvfp4_marlin_process_global_scale,
    )

    for dest, src in ((out.gs13, w13_weight_scale_2), (out.gs2, w2_weight_scale_2)):
        dest.copy_(nvfp4_marlin_process_global_scale(src.reshape(E).to(torch.bfloat16)))
    return out
