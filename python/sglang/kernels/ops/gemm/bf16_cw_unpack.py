"""Exact BF16 weight from the 12-bit cw code (bf16_cw.py), for token counts the 12-bit kernels don't cover.

A registered weight that keeps no BF16 copy is unpacked into a shared buffer right before cuBLAS reads it. The code
is lossless, so the unpacked bits equal the original weight's.

Code layout (bf16_cw._cw_encode): per (64-row tile, k64 block) chunk of 6144 bytes, per 16-row warp W (1536 bytes):
two planes of low bytes [plane][lane][16] then one plane of packed exponent offsets and signs [lane][16]. Element
(row, k) of a chunk sits at lane 4 g + t4, step s, register i = 4 kh + 2 rh + p, with row = 16 W + 8 rh + g and
k = 16 s + 8 kh + 2 t4 + p. Values whose exponent falls below the row's window are restored from per-warp records.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack_chunks(code_ptr, chunk_pos_ptr, rbase_ptr, out_ptr, K, KB):
    pid = tl.program_id(0)
    tile = pid // KB
    kb = pid % KB
    base = tl.load(chunk_pos_ptr + pid).to(tl.int64) * 6144
    r = tl.arange(0, 64)[:, None]
    c = tl.arange(0, 64)[None, :]
    w = r >> 4
    rh = (r >> 3) & 1
    g = r & 7
    s = c >> 4
    kh = (c >> 3) & 1
    t4 = (c >> 1) & 3
    p = c & 1
    lane = 4 * g + t4
    i = 4 * kh + 2 * rh + p
    warp = base + w * 1536
    lo = tl.load(code_ptr + warp + (s >> 1) * 512 + lane * 16 + (s & 1) * 8 + i).to(tl.int32)
    nib = warp + 1024 + lane * 16 + s * 4
    b = tl.load(code_ptr + nib + (i & 3)).to(tl.int32)
    b_sign = tl.load(code_ptr + nib + ((i + 1) & 3)).to(tl.int32)
    low_half = i < 4
    off = tl.where(low_half, b & 7, (b >> 4) & 7)
    sign = tl.where(low_half, (b >> 7) & 1, (b_sign >> 3) & 1)
    row = tile * 64 + r
    hi7 = tl.load(rbase_ptr + row).to(tl.int32) + off
    bits = (sign << 15) | (hi7 << 8) | lo
    bits = tl.where(bits >= 32768, bits - 65536, bits)
    tl.store(out_ptr + row.to(tl.int64) * K + kb * 64 + c, bits.to(tl.int16))


@triton.jit
def _restore_escapes(recs_ptr, rbase_ptr, out_ptr, K, total, CAP: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = idx < total
    rec = tl.load(recs_ptr + idx, mask=inside, other=-16777216)  # 0xFF000000: empty
    kb = (rec >> 24) & 0xFF
    valid = inside & (kb != 0xFF)
    lane = (rec >> 19) & 31
    q = (rec >> 16) & 7
    jj = (rec >> 14) & 3
    dv = rec & 0xFF
    tw = idx // CAP
    row = (tw >> 2) * 64 + (tw & 3) * 16 + 8 * (jj >> 1) + (lane >> 2)
    col = kb * 64 + 16 * (q >> 1) + 8 * (q & 1) + 2 * (lane & 3) + (jj & 1)
    addr = row.to(tl.int64) * K + col
    old = tl.load(out_ptr + addr, mask=valid, other=0).to(tl.int32) & 0xFFFF
    hi7 = (tl.load(rbase_ptr + row, mask=valid, other=0).to(tl.int32) + dv) & 0x7F
    bits = (old & 0x80FF) | (hi7 << 8)
    bits = tl.where(bits >= 32768, bits - 65536, bits)
    tl.store(out_ptr + addr, bits.to(tl.int16), mask=valid)


def unpack_into(out: torch.Tensor, code: torch.Tensor, chunk_pos: torch.Tensor, rbase: torch.Tensor, recs: torch.Tensor) -> None:
    """Write the BF16 [N, K] weight of a 12-bit code into `out` (contiguous). `chunk_pos[tile * KB + kb]` is the index of
    that chunk in `code`; `recs` are cw's per-warp escape records [N / 16, CAP]."""
    n, k = out.shape
    kb = k // 64
    view = out.view(torch.int16)
    _unpack_chunks[(n // 64 * kb,)](code, chunk_pos, rbase, view, k, kb, num_warps=4)
    total = recs.numel()
    block = 1024
    _restore_escapes[(triton.cdiv(total, block),)](recs, rbase, view, k, total, CAP=recs.shape[-1], BLOCK=block, num_warps=4)


def w12_chunk_positions(n: int, k: int, nch: int, parts: int, device) -> torch.Tensor:
    """Index of plain chunk (tile64, kb) in bf16_cw._w12_layout's stream, as int32 [N / 64 * K / 64]."""
    kbs = k // 64
    tiles = n // (64 * nch)
    ku = kbs // 2
    pos = torch.empty(tiles, nch, kbs, dtype=torch.int64)
    for p in range(parts):
        lo, hi = 2 * ((p * ku) // parts), 2 * (((p + 1) * ku) // parts)
        step = torch.arange(hi - lo)[None, None, :]
        tile = torch.arange(tiles)[:, None, None]
        c = torch.arange(nch)[None, :, None]
        pos[:, :, lo:hi] = ((step * tiles + tile) * parts + p) * nch + c
    return pos.reshape(-1).to(torch.int32).to(device)
