"""Lossless NVFP4 packing for Muse's BF16 Marlin arithmetic on Hopper.

The byte layout is from SGLang PR 50800. Pack directly from checkpoint rows
without full BF16 weights or a second resident copy of the experts.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.nvfp4_sm90_repack import Nvfp4Sm90Experts


@triton.jit
def _source_row(row, N: tl.constexpr, GATED: tl.constexpr):
    if GATED:
        t = row % 256
        ip = row // 256 * 128 + t // 128 * 64 + t % 64
        p = ip % 64
        ip = ip // 64 * 64 + (p // 2 % 4) * 16 + p // 16 * 4 + p // 8 % 2 * 2 + p % 2
        row = ip + (t // 64 % 2) * (N // 2)
    return row


@triton.jit
def _pack(W, S, O32, O8, N: tl.constexpr, K: tl.constexpr, GATED: tl.constexpr):
    unit = tl.program_id(0)
    tile = unit % 16
    c = unit // 16 % (K // 64)
    block = unit // (16 * (K // 64)) % (N // 256)
    expert = unit // ((N // 256) * (K // 64) * 16)
    z = tl.arange(0, 128)
    g, q, kk = z // 16, z // 4 % 4, z % 4
    word = tl.full((128,), 0, tl.uint32)
    positions: tl.constexpr = (
        ((6, 7, 8, 15), (22, 23, 24, 31)),
        ((3, 4, 5, 12), (19, 20, 21, 28)),
        ((0, 1, 2, 9), (16, 17, 18, 25)),
        ((30, 26, 27, 29), (14, 10, 11, 13)),
    )
    for m in tl.static_range(4):
        row = _source_row(block * 256 + tile * 16 + (m % 2) * 8 + g, N, GATED)
        sf = tl.load(S + (expert * N + row) * (K // 16) + c * 4 + q)
        for h in tl.static_range(2):
            col = c * 64 + q * 16 + kk * 4 + (m // 2) * 2 + h
            byte = tl.load(W + (expert * N + row) * (K // 2) + col // 2).to(tl.uint32)
            code = tl.where(sf == 0, 0, (byte >> ((col % 2) * 4)) & 15)
            for b in tl.static_range(4):
                word |= ((code >> b) & 1) << positions[m][h][b]
    tl.store(O32 + unit * 144 + z, word)
    s = tl.arange(0, 64)
    row = _source_row(block * 256 + tile * 16 + s % 2 * 8 + s // 8, N, GATED)
    v = tl.load(S + (expert * N + row) * (K // 16) + c * 4 + s // 2 % 4).to(tl.int32)
    e, m = (v >> 3) & 15, v & 7
    p = tl.where(m >= 4, 2, tl.where(m >= 2, 1, 0))
    code = tl.where(e == 0, p * 8 + ((m << (3 - p)) & 7), (e + 2) * 8 + m)
    tl.store(O8 + unit * 576 + 512 + s, tl.where(v == 0, 0, code))


def pack_muse_nvfp4_sm90(w13, s13, g13, w2, s2, g2):
    """Same gate scale and BF16 rounding as prepare_moe_nvfp4_layer_for_marlin."""
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        nvfp4_marlin_process_global_scale,
    )

    e, n, half_h = w13.shape
    h, i = half_h * 2, n // 2
    if h % 256 or i % 128 or n % 2 or not 1 <= e <= 1024:
        raise ValueError("Unsupported Hopper expert dimensions")
    if tuple(w2.shape) != (e, h, i // 2):
        raise ValueError("Inconsistent Hopper expert dimensions")
    packed = []
    for w, s, gated in ((w13, s13, True), (w2, s2, False)):
        ee, nn, half_k = w.shape
        k = half_k * 2
        if w.dtype != torch.uint8 or s.dtype != torch.float8_e4m3fn:
            raise ValueError("Expected packed E2M1 weights and E4M3 scales")
        if tuple(s.shape) != (ee, nn, k // 16):
            raise ValueError("Expected one block scale per 16 weights")
        sb = s.view(torch.uint8)
        if bool(((sb & 128) != 0).any()) or bool((sb == 127).any()):
            raise ValueError("Expected finite nonnegative NVFP4 block scales")
        out = torch.empty((ee, nn // 256, k // 64, 16, 576),
                          dtype=torch.uint8, device=w.device)
        _pack[(out.numel() // 576,)](
            w.contiguous(), sb.contiguous(), out.view(torch.int32), out,
            nn, k, gated, num_warps=4,
        )
        packed.append(out)
    gate = g13.reshape(e, -1)[:, 0].contiguous()
    return Nvfp4Sm90Experts(
        w13=packed[0], w2=packed[1],
        gs13=nvfp4_marlin_process_global_scale(gate.to(torch.bfloat16)).float(),
        gs2=nvfp4_marlin_process_global_scale(g2.reshape(e).to(torch.bfloat16)).float(),
        hidden=h, intermediate=i,
    )
