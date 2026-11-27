# okc: problem=muse_bf16_proj
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 agol
# Adapted from https://github.com/chenwainuo/okc (commit 3d418e1): the c12 wgmma GEMMs
#   Copyright chenwainuo, Apache License, Version 2.0
# Adapted from https://github.com/vjeux/okc-2026 (commit f35a41e): the split-K router GEMM
#   Copyright vjeux, Apache License, Version 2.0
# Adapted from https://github.com/sgl-project/sglang (commit a55ab7d): the kernels for shapes no module claims
#   Copyright SGLang Team, Apache License, Version 2.0
# Adapted from https://github.com/NathenFernandes/muse-bf16-proj (commit 86aff75): v18's kernels and cuBLASLt plans
#   MIT License
#
#   Copyright (c) 2026 Nathen Fernandes
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
"""Muse Spark Open dense projections (qkv_gate, o, pooler, unpooler, router) on H200 (sm_90a), as CUDA C++ kernels in
PyTorch extensions. Generated from modular sources (one section per kernel module, then the dispatch); edit it only
through them.

Pipeline: each projection's token count m picks one kernel module per band of m (MODULES, in the dispatch section);
any other shape runs SGLang's own kernels. Most kernels read the weight in c11 / c12, lossless 11- and 12-bit forms
of BF16 (the low byte, a short exponent code and the sign; rare escapes patched exactly), repacked once in prepare:
the weight stream bounds them, and these forms shrink it by a quarter or more. Few tokens run register-direct GEMVs
(the weight decoded in registers into mma.sync fragments), more tokens wgmma token-tile kernels fed by TMA and
bulk-copy rings, and the largest counts (pooler 225-256, qkv_gate and unpooler 256) cuBLASLt plans with fixed algo
configurations.

Numerics: the lossless repacks are exact (prepare proves each bit for bit and checks the kernel on the GPU); products
accumulate in FP32 and outputs round once to BF16 (the router's stay FP32). The router's FP32 weight runs as SGLang's
BF16 hi + lo split (hi = bf16(W), lo = bf16(W - hi), both products into one FP32 accumulator), except at m = 1, which
reads the FP32 weight with FP32 FMA. Replays are bitwise identical except the router at m = 129-256, whose split-K
partials are added into the output with FP32 atomics (red.add) in an order that varies.

Entry points: prepare(weights) -> state (once, untimed) and kernel_fn(data, state) -> out.
"""

import torch
from torch.utils.cpp_extension import load_inline
import struct
from typing import TypedDict
import torch.nn.functional as F
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


# ==== shared: muse_kernels.build ====
# Building a kernel module's CUDA extension, the same way for every module.

FLAGS = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"]
# The host launchers' return codes: 0 on success, a CUDA status (> 0: the runtime's cudaError_t, or the driver's
# CUresult from tensor-map encoding), or one of the launchers' own checks below (< 0).
LAUNCH_ERRORS = {
    -2: "the device query failed",
    -5: "the token count (or split count) is outside the kernel's range",
    -6: "the dynamic shared memory is above the device limit or could not be set",
    -7: "the occupancy query failed",
    -99: "no kernel instance for these arguments",
    -100: "the driver has no cuTensorMapEncodeTiled",
}


def check_launch(what: str, rc: int) -> None:
    """Raises `<what> failed: <meaning>` for a nonzero host launcher return code (LAUNCH_ERRORS)."""
    if rc > 0:
        rt = torch.cuda.cudart()
        raise RuntimeError(f"{what} failed: CUDA error {rc} ({rt.cudaGetErrorString(rt.cudaError(rc))})")
    if rc:
        raise RuntimeError(f"{what} failed: {LAUNCH_ERRORS.get(rc, f'code {rc}')}")


def build(
    name: str,
    cpp: str,
    cuda: str | None,
    functions: list[str] | None,
    extra: tuple[str, ...] = (),
    torch_headers: bool = False,
    **kwargs,
):
    """load_inline with FLAGS (+ extra) under `<name>_<hash of sources and flags>`: two versions of a module loaded in
    one process (a layer board's candidate and control) never share an extension, while identical copies do. name:
    short (the pinned image fails to import modules whose name reaches ~220 characters). cuda None: a host-only C++
    extension (e.g. cuBLASLt glue in a `.cpp` file, `cuda_source(__file__, ".cpp")`). kwargs: passed through (e.g.
    extra_ldflags for a library)."""
    import hashlib

    assert len(name) < 48, name
    key = repr((cpp, cuda, functions, FLAGS, extra, torch_headers, sorted(kwargs.items())))
    name = f"{name}_{hashlib.sha256(key.encode()).hexdigest()[:10]}"
    return load_inline(
        name,
        cpp,
        cuda_sources=cuda,
        functions=functions,
        extra_cuda_cflags=FLAGS + list(extra),
        no_implicit_headers=not torch_headers,
        with_pytorch_error_handling=False,
        verbose=False,
        **kwargs,
    )


# ==== shared: muse_kernels.formats.bf16 ====
# BF16 weights as tensor-core A-fragment units, and their plain (uncompressed) byte image.

# layout -> (split of the 64-k chunk, permutation of [tile, h, g, chunk, *split] into [tile, chunk, lane..., value...])
LAYOUTS = {
    0: ((4, 4, 2, 2), (0, 3, 2, 4, 5, 6, 1, 7)),
    5: ((4, 2, 4, 2), (0, 3, 2, 6, 4, 5, 1, 7)),
    9: ((2, 4, 2, 2, 2), (0, 3, 2, 5, 4, 6, 7, 1, 8)),
}


def to_i16(v):
    """Unsigned 16-bit patterns (any integer dtype) -> int16 with the same bits."""
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)


def to_i32(v):
    """Unsigned 32-bit patterns (int64) -> int32 with the same bits."""
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)


def units(w, layout=0, dtype=torch.int32):
    """BF16 [n, k] -> [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns (0..65535) in `dtype`, in `layout`
    (module docstring). int64 is what the c11 routes index with."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(dtype) & 65535
    split, perm = LAYOUTS[layout]
    return bits.view(n // 16, 2, 8, k // 64, *split).permute(*perm).reshape(n // 16, k // 64, 32, 32)


def bf16_bytes(v):
    """Units [r, c, 32, 32] -> uint8 [r, c, 2048]: per unit, 4 slabs (values 8i..8i+7 of every lane) of 32 lanes x
    16 bytes, so each 16-byte load of a lane is one 8-value group."""
    r, c = v.shape[:2]
    words = to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)


# ==== shared: muse_kernels.formats.c12 ====
# c12: lossless 12-bit BF16 weights (v18's format and its variants), and the per-warp escape streams.

ORDERS = {
    'v18': ((0, 4, 8, 12, 16, 20, 24, 28), (3, 19, 7, 23, 11, 27, 15, 31)),
    'paired': ((0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 3, 11, 19, 27)),
    'paired_rot': ((0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 11, 19, 27, 3)),
}

# The v18-family kernels' decode template parameter -> pack_format arguments.
DECODE = {
    0: dict(order='v18', table='lut'),
    1: dict(order='v18', table='scale'),
    2: dict(order='paired', table='scale'),
    3: dict(order='paired', table='or_hi16'),
    4: dict(order='paired_rot', table='scale'),
    5: dict(order='paired_rot', table='or_hi16'),
}

ESC_SEQ_LIMIT = (1 << 14) - 1  # seq occupies entry bits 18..31; all-ones entries are the -1 end marker


class FormatError(RuntimeError):
    """A weight the requested packing cannot hold exactly (or a stream that does not fit): no fallback here; a
    route that has an alternative format catches this explicitly."""


def window_base(eh, width=8):
    """Start of the most populated window [base, base + width) of 7-bit exponents (first one on ties)."""
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    return int(torch.stack([hist[b : b + width].sum() for b in range(129 - width)]).argmax())


def _order(order, dev):
    nib, sign = ORDERS[order]
    return torch.tensor(nib, device=dev).long(), torch.tensor(sign, device=dev).long()


def c12_bytes(v, order='v18'):
    """Units [r, c, 32, 32] (int32 patterns) -> (bytes uint8 [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    lo, sign, eh = v & 255, v >> 15, v >> 8 & 127
    base = window_base(eh)
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib, pos = _order(order, v.device)
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    return data, base, (er, ec, el, ev, eh[er, ec, el, ev] ^ base)


def c12_scaled_bytes(v, order='paired_rot', base_round='up'):
    """c12 bytes for an OR-decode kernel: eh decodes as B | d, B = base rounded to a multiple of 8 ('up': every weight
    times 4^(B - base); 'down': times 4^-(base - B)). Zeros stay zero. Returns (bytes, base, B, target, escapes)
    where target holds the scaled patterns (what c12_unpack(bytes, B, escapes) must give) and xor7 = scaled eh ^ B.
    Raises FormatError when a weight has no exact scaled pattern (overflow; denormals or underflow)."""
    data, base, (er, ec, el, ev, _) = c12_bytes(v, order)
    lo, sign, eh = v & 255, v >> 15, v >> 8 & 127
    zero = (eh == 0) & (lo == 0)
    if base_round == 'up':
        b8 = (base + 7) // 8 * 8
        shift = b8 - base
        if b8 > 120 or int(eh.max()) + shift > 126 or (shift and bool(((eh == 0) & (lo != 0)).any())):
            raise FormatError('c12: weights outside the scaled c12 range (no fallback)')
    elif base_round == 'down':
        b8 = base & ~7
        shift = b8 - base
        if shift and bool((~zero & ((v >> 7 & 255) + 2 * shift < 1)).any()):
            raise FormatError('c12: a weight underflows the scaled c12 range (no fallback)')
    else:
        raise ValueError(f'c12: base_round {base_round!r}')
    teh = torch.where(zero, eh, eh + shift)
    return data, base, b8, sign << 15 | teh << 8 | lo, (er, ec, el, ev, teh[er, ec, el, ev] ^ b8)


def c12_unpack(data, base, esc, order='v18'):
    """Inverse of c12_bytes (with base = B and the scaled escapes: of c12_scaled_bytes): int32 units."""
    r, c = data.shape[:2]
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib, pos = _order(order, data.device)
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val


def decode_table(base, table):
    """The kernel's decode constant for window `base` (module docstring)."""
    if table == 'lut':
        t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
        t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
        v = t0 | t1 << 32
        return v - 2**64 if v >= 2**63 else v
    if table == 'scale':
        if not 1 <= base <= 119:
            raise FormatError(f'c12: window base {base} outside the scale decode range (no fallback)')
        scale = 127 + 2 * (base - 64) << 7
        return scale | scale << 16
    if table == 'or_hi16':
        return base << 8 | base << 24
    if table == 'or_bytes':
        return base * 0x01010101
    raise ValueError(f'c12: table {table!r}')


def pack_format(w, fmt, layout=0, order='v18', table='lut'):
    """One matrix in v18-family format `fmt`: 0 BF16, 1 c12, 2 HILO BF16 (FP32 w as BF16 hi + lo), 3 HILO c12.
    c12 is proven exact here (unpack == units). Returns dict: data uint8 [R, C, 2048 or 1536 per matrix], t01/u01
    decode tables (hi, lo), esc (r, c, lane, value, xor7, half; half 1 marks the lo matrix) or None, fmt, n_esc.
    HILO is packed in layout 0 only (as v18 does); another layout raises."""
    if fmt in (2, 3):
        if layout:
            raise ValueError('c12: HILO formats are packed in layout 0 only')
        hi = w.to(torch.bfloat16)
        mats = [units(hi), units((w - hi.float()).to(torch.bfloat16))]
    else:
        mats = [units(w, layout)]
    if fmt in (0, 2):
        data = torch.cat([bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = [], [], []
    for h, v in enumerate(mats):
        data, base, esc = c12_bytes(v, order)
        if not torch.equal(c12_unpack(data, base, esc, order), v):
            raise FormatError('c12: packing is not exact (no fallback)')
        parts.append(data)
        tabs.append(decode_table(base, table))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple(torch.cat([e[i] for e in escs]) for i in range(6))
    return {
        'data': torch.cat(parts, dim=-1).contiguous(),
        't01': tabs[0],
        'u01': tabs[-1] if fmt == 3 else 0,
        'esc': esc,
        'fmt': fmt,
        'n_esc': int(esc[0].numel()),
    }


def geometry(R, C, rt, wr, wk, ku, s):
    """Launch geometry for R x C units: gx = R / (wr * rt) CTAs across rows times s along k, nw = wr * wk warps per CTA,
    G = all warps. Warp (wri, wki) of CTA (bx, by) streams tiles (bx * wr + wri) * rt + j (j < rt) over chunks
    (by * wk + wki) * ku + si (si < ku). Returns (gx, nw, G), or None if it does not tile the matrix."""
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return gx, wr * wk, gx * s * wr * wk


def stream(data, esc, *, rt=1, wr=1, wk, ku, s=1, esc_cap=32, warp_major=False, rotate=False):
    """Stream-ordered units and per-warp escape lists for one launch geometry (see geometry).

    wp: the units of data [R, C, B] in step-major order [si][global warp][j] (warp_major: [global warp][si][j]),
    flattened. lists: int32 [G, esc_cap], each warp's escapes sorted by seq = step * rt + j (rotate: the step counted
    from bx % ku, for kernels that start each CTA at a rotated chunk), padded with -1. Entry: seq << 18 | lane << 13 |
    reg << 8 | odd << 7 | xor7 with reg = value // 2 + 16 * half (the lane's 32-bit fragment register; + 16 for the
    HILO lo matrix) and odd = value % 2 (its 16-bit half). esc: (r, c, lane, value, xor7[, half]) or None.
    Raises FormatError if the geometry does not tile data or a warp has more than esc_cap escapes."""
    R, C, B = data.shape
    geo = geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        raise FormatError('c12: geometry does not tile the weight (no fallback)')
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    idx = ((bx * wr + warp % wr) * rt + j) * C + (by * wk + warp // wr) * ku + si
    wp = data.view(R * C, B)[(idx.permute(1, 0, 2) if warp_major else idx).reshape(-1)].contiguous().view(-1)
    lists = torch.full((G, esc_cap), -1, dtype=torch.int32, device=dev)
    if esc is None or not esc[0].numel():
        return wp, lists
    er, ec, el, ev, x7 = esc[:5]
    half = esc[5] if len(esc) > 5 else torch.zeros_like(er)
    bx_e, rem = er // (wr * rt), er % (wr * rt)
    by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
    s_e = rem2 % ku
    g_e = (by_e * gx + bx_e) * nw + rem2 // ku * wr + rem // rt
    seq = ((s_e - bx_e % ku) % ku if rotate else s_e) * rt + rem % rt
    if int(seq.max()) >= ESC_SEQ_LIMIT:
        raise FormatError('c12: escape stream position overflows its entry field (no fallback)')
    most = int(torch.bincount(g_e, minlength=G).max())
    if most > esc_cap:
        raise FormatError(f'c12: a warp has {most} escapes, more than its list holds ({esc_cap}) (no fallback)')
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = g_e[order], seq[order]
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2 + 16 * half[order]
    entry = (
        seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    )
    lists[g_s, rank] = to_i32(entry)
    return wp, lists


# ==== shared: muse_kernels.formats.c11 ====
# c11: lossless 11-bit BF16 weights (the m = 1 GEMVs' format), and the per-CTA escape blobs.

_C11_SH = torch.tensor([[0, 4, 8, 12], [16, 20, 24, 28]])  # [g, i]: nibble of value 4g + i of a quarter


def c11_code_words(c):
    """3-bit codes [R, C, 32 lanes, 32 values] -> code words [R, C, 3, 32] (module docstring)."""
    R, C = c.shape[:2]
    c = c.view(R, C, 32, 4, 2, 4)
    sh = _C11_SH.to(c.device)
    w = [(c[:, :, :, q] << sh).sum((-2, -1)) for q in range(3)]
    for b in range(3):
        w[b] = w[b] | (((c[:, :, :, 3] >> b) & 1) << (sh + 3)).sum((-2, -1))
    return torch.stack(w, 2)


def c11_codes(wd):
    """Inverse of c11_code_words: [R, C, 3, 32] -> [R, C, 32, 32]."""
    R, C = wd.shape[:2]
    sh = _C11_SH.to(wd.device)
    q = [(wd[:, :, j, :, None, None] >> sh) & 7 for j in range(3)]
    q3 = sum((((wd[:, :, b, :, None, None] >> (sh + 3)) & 1) << b) for b in range(3))
    return torch.stack(q + [q3], 3).reshape(R, C, 32, 32)


def c11_slots(dev):
    """(row * 64 + k) of each (lane, value) slot of one 16 x 64 unit, and its inverse."""
    pat = torch.arange(16 * 64, device=dev).view(16, 64)
    mp = pat.view(1, 2, 8, 1, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(32, 32)
    inv = torch.empty(1024, dtype=torch.long, device=dev)
    inv[mp.flatten()] = torch.arange(1024, device=dev)
    return mp, inv


def c11_bytes(v):
    """Units [R, C, 32, 32] (int64 patterns) -> (bytes uint8 [R, C, 1408], base, in-window mask [R, C, 32, 32])."""
    R, C = v.shape[:2]
    eh = v >> 8 & 127
    base = window_base(eh, 4)
    dd = eh - base
    inwin = (dd >= 0) & (dd < 4)
    zero = torch.zeros_like(v)
    code = torch.where(inwin, dd + 4 * (v >> 15), zero)
    lo8 = torch.where(inwin, v & 255, zero).to(torch.uint8)
    wb = to_i32(c11_code_words(code)).contiguous().view(torch.uint8).view(R, C, 384)
    data = torch.cat([lo8[..., :16].reshape(R, C, 512), lo8[..., 16:].reshape(R, C, 512), wb], -1).contiguous()
    return data, base, inwin


def c11_unpack(data, base):
    """Inverse of c11_bytes' main data: int64 units, escaped slots reading W0 (base << 8)."""
    R, C = data.shape[:2]
    lo = torch.cat([data[..., :512].reshape(R, C, 32, 16), data[..., 512:1024].reshape(R, C, 32, 16)], -1).long()
    c = c11_codes(data[..., 1024:].contiguous().view(torch.int32).view(R, C, 3, 32).long() & 4294967295)
    return (c >> 2) << 15 | (base + (c & 3)) << 8 | lo


def c11_table(base):
    """The decode table t0: byte j = base + j."""
    return base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24


def c11_escapes(v, inwin):
    """The escapes of units v: (unit row, unit column, row in the 16 x 64 tile, k in it, pattern), in nonzero order."""
    mp, _ = c11_slots(v.device)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    rk = mp[el, ev]
    return er, ec, rk // 64, rk % 64, v[er, ec, el, ev]


def c11_blob(key, ent, nc, ng, hb, name):
    """Entries (int64) with key = cta * ng + group -> (blobs int32 [nc, words], most entries of a CTA): per CTA the
    u16 group starts, padded to hb bytes, then its entries in group order (stable)."""
    dev = key.device
    order = torch.argsort(key, stable=True)
    key, ent = key[order], ent[order]
    cnt = torch.bincount(key, minlength=nc * ng).view(nc, ng)
    tot = cnt.sum(1)
    ne = int(tot.max())
    starts = torch.cat([torch.zeros(nc, 1, dtype=torch.long, device=dev), cnt.cumsum(1)], 1)  # [nc, ng + 1]
    if ne >= 32768:
        raise RuntimeError(f'{name}: escape blob too large')
    bw = (hb // 4 + ne + 3) // 4 * 4  # words per CTA: a 16 B multiple (the kernels' bulk copy needs it)
    blob = torch.zeros(nc, bw, dtype=torch.int32, device=dev)
    hdr = torch.zeros(nc, hb // 2, dtype=torch.int16, device=dev)
    hdr[:, : ng + 1] = starts.to(torch.int16)
    blob[:, : hb // 4] = hdr.view(torch.int32)
    kc_ = key // ng
    pos = (
        torch.arange(key.numel(), device=dev)
        - torch.cat([torch.zeros(1, dtype=torch.long, device=dev), tot.cumsum(0)])[kc_]
    )
    blob[kc_, hb // 4 + pos] = to_i32(ent)
    return blob, ne


def c11_blob_entries(blob, ng, hb, ne, n_esc, name):
    """Inverse of c11_blob, checked (header monotone and within ne, each entry's row pair its group's, n_esc entries
    in all): (cta, group, row, k, pattern) of every entry."""
    nc, dev = blob.shape[0], blob.device
    hd = blob[:, : hb // 4].contiguous().view(torch.int16)[:, : ng + 1].long() & 65535
    gid = torch.arange(ng, device=dev)
    n_g = hd[:, 1:] - hd[:, :-1]
    if not bool((n_g >= 0).all()) or not bool((hd[:, ng] <= ne).all()):
        raise RuntimeError(f'{name}: bad blob header')
    cta_e = torch.arange(nc, device=dev).repeat_interleave(n_g.sum(1))
    grp = gid.repeat(nc).repeat_interleave(n_g.flatten())
    idx = (
        torch.cat([torch.arange(int(t), device=dev) for t in n_g.sum(1).tolist()])
        if ne
        else torch.zeros(0, dtype=torch.long, device=dev)
    )
    e = blob[cta_e, hb // 4 + idx].long() & 4294967295
    erow, ekl, wv = e >> 25 & 15, e >> 16 & 511, e & 65535
    if not bool(((erow & 7) == grp % 8).all()) or int(e.numel()) != n_esc:
        raise RuntimeError(f'{name}: blob entries misgrouped')
    return cta_e, grp, erow, ekl, wv


def c11_restore(val, tile, chunk, row, kc, w):
    """Write patterns w back into units val [R, C, 32, 32] at (tile, chunk, row in the tile, k in the chunk)."""
    _, inv = c11_slots(val.device)
    slot = inv[row * 64 + kc]
    val[tile, chunk, slot // 32, slot % 32] = w


# ==== shared: muse_kernels.verify ====
# GPU verification of a kernel in prepare: a lossless weight format is proven bit-exact as the kernel decodes it.

REL_TOL = 0.0025  # a quarter of the judge's 1% relative-error tolerance: margin for the inputs the check does not draw


def onehot(run, w, per_launch, name, out_dtype=torch.bfloat16):
    """Every column of W as a one-hot input, `per_launch` columns per launch: x = e_i must give out = W[:, i] exactly
    (bf16 weights times 1.0, FP32 accumulate: any decode error shows)."""
    n, k = w.shape
    eye = torch.eye(k, dtype=torch.bfloat16, device=w.device)
    got = torch.empty(k, n, dtype=out_dtype, device=w.device)
    for s in range(0, k, per_launch):
        run(eye[s : s + per_launch], got[s : s + per_launch])
    bad = int((got != w.t().to(out_dtype)).sum())
    if bad:
        raise RuntimeError(f"{name}: one-hot check failed ({bad} of {n * k} weights differ)")


def random_rows(run, w, ms, name, seed=11, rel_tol=REL_TOL, row_tol=0.01, spike_tol=0.00025, out_dtype=torch.bfloat16):
    """Random inputs for each m in ms, the last row a spike (one entry 16.0), against an FP64 reference rounded to
    out_dtype (bf16; an FP32 output, e.g. the router's, is compared unrounded): overall relative error <= rel_tol,
    every row <= row_tol (near-zero rows against a tenth of the mean row norm, as the judge does), the spike row
    <= spike_tol; defaults are a quarter of the judge's tolerances."""
    n, k = w.shape
    gen = torch.Generator(device=w.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w.device)
        x[m - 1].zero_()
        x[m - 1, (11 * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = x.double() @ w.double().T
        if out_dtype == torch.bfloat16:
            ref = ref.to(torch.bfloat16).double()
        out = torch.empty((m, n), dtype=out_dtype, device=w.device)
        run(x, out)
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if (
            not bool(torch.isfinite(out).all())
            or float(diff.norm() / ref.norm()) > rel_tol
            or float(rows.max()) > row_tol
            or float(rows[m - 1]) > spike_tol
        ):
            raise RuntimeError(f"{name}: random inputs (m = {m}) outside the verification tolerance")


# ==== shared: muse_kernels.formats.c12_lists ====
# c12_lists: the c12 escapes as per-thread lists for the register-A c12 wgmma kernels, plus those kernels' GPU check.


def esc_lists(esc, thread_of, threads, kc):
    """The c12 escapes (tile, chunk, lane, value, xor7) as per-thread lists: int32 [threads * cap], each sorted by
    stage and padded with -1 (the end marker); cap = a multiple of 4 above the longest list (the cursor loads 4 entries
    at a time). Entry: stage << 17 | lane << 12 | reg << 8 | half << 7 | xor7 with reg = value // 2, half = value % 2.
    thread_of(tile, chunk, lane) -> (slot, stage, key): the decoding thread, the chunk's stage in its range, and the
    key a thread's list is sorted by (the stage, or a value in the same order). kc: k64 chunks per row.
    The kernel applies a thread's escapes of one stage together, so their order is free; argsort leaves it
    implementation-defined, so the sort gets one fixed input order, (tile, chunk, k16 step, lane, value in the step),
    and the lists are reproducible byte for byte."""
    esc = [t.long() for t in esc[:5]]
    o = torch.argsort(((esc[0] * kc + esc[1]) * 4 + esc[3] // 8) * 256 + esc[2] * 8 + esc[3] % 8)
    tile, chunk, lane, value, xor7 = (t[o] for t in esc)
    slot, stage, key = thread_of(tile, chunk, lane)
    o = torch.argsort(slot * 65536 + key)
    slot, ent = slot[o], (stage << 17 | lane << 12 | value // 2 << 8 | value % 2 << 7 | xor7)[o]
    rank = torch.arange(len(slot), device=slot.device) - torch.searchsorted(slot, slot)
    cap = (int(rank.max()) + 1 if len(rank) else 0) // 4 * 4 + 4
    lists = torch.full((threads * cap,), -1, dtype=torch.int32, device=slot.device)
    lists[slot * cap + rank] = ent.int()
    return lists, cap


def check_lists(lists, cap, esc, origin, kc, name):
    """The lists hold exactly the escapes (each once, in its own thread's list); raises otherwise. origin(slot, stage)
    -> (tile, chunk): the inverse of esc_lists' thread_of."""
    idx = (lists != -1).nonzero().flatten()
    e, slot = lists[idx].long(), idx // cap
    lane = slot % 32
    tile, chunk = origin(slot, e >> 17)
    got = torch.stack([tile, chunk, lane, 2 * (e >> 8 & 15) + (e >> 7 & 1), e & 127])
    want = torch.stack([t.long() for t in esc[:5]])

    def ordered(t):
        return t[:, torch.argsort(((t[0] * kc + t[1]) * 32 + t[2]) * 32 + t[3])]

    if not (torch.equal(e >> 12 & 31, lane) and torch.equal(ordered(got), ordered(want))):
        raise RuntimeError(f"{name}: escape lists do not hold the escapes exactly")


def check_c12_kernel(run, w, m, name):
    """GPU check of a c12 kernel that takes exactly m rows, run(x) -> out: every column of W as a one-hot input
    (muse_kernels.verify.onehot, exact), then random rows (plain, with 1% of the columns scaled by 30, plain) against
    an FP64 reference: relative L2 <= 4e-3 and every row <= 8e-3; raises on any failure."""
    k = w.shape[1]
    onehot(lambda x, out: out.copy_(run(x)), w, m, name)
    gen = torch.Generator(device=w.device).manual_seed(1234)
    for scale in (1.0, 30.0, 1.0):
        x = torch.randn((m, k), generator=gen, device=w.device)
        if scale != 1.0:
            x[:, torch.randperm(k, generator=gen, device=w.device)[: k // 100]] *= scale
        x = x.to(torch.bfloat16)
        got, ref = run(x).double(), x.double() @ w.double().t()
        err = float((got - ref).norm() / ref.norm())
        row = float(((got - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
        if not (torch.isfinite(got).all() and err <= 4e-3 and row <= 8e-3):
            raise RuntimeError(f"{name}: random check failed (rel L2 {err:.3e}, worst row {row:.3e})")


# ==== shared: muse_kernels.formats.swizzle ====
# swizzle: a BF16 weight in 64 x 64 tiles, pre-swizzled into the 128-byte pattern a wgmma descriptor reads.


def sw128_tiles(w):
    """W [n, k] -> [n / 64 row tiles][k / 64 k tiles][64 rows][64 k], contiguous: in each 64 x 64 tile the 16-byte
    chunk c of row r holds chunk c ^ (r % 8) of that row."""
    n, k = w.shape
    col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(64, device=w.device)[:, None] & 7) * 8
    return (
        w.reshape(n // 64, 64, k // 64, 64)
        .permute(0, 2, 1, 3)
        .gather(-1, col.expand(n // 64, k // 64, 64, 64))
        .contiguous()
    )


# ==== shared: muse_kernels.formats.hilo ====
# hilo: an FP32 weight as SGLang's canonical BF16 hi + lo split, in 64 x 64 TMA tiles (the router kernels' format).


def hilo_tiles(w):
    """W fp32 [n, k] -> bf16 [n / 64 row blocks][k / 64 k blocks][hi, lo][64 rows][64 k], viewed as [-1, 64]: the hi
    and lo tiles of each (row block, k block) adjacent, in the order a 2D tensor map of box 64 x 128 (hi rows, then lo
    rows) loads them."""
    n, k = w.shape
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    return (
        torch.stack([p.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3) for p in (hi, lo)], dim=2)
        .contiguous()
        .view(-1, 64)
    )


# ==== shared: muse/ptx.cuh ====
CUH_PTX = r"""// PTX wrappers shared by the kernels; force-inlined (SASS as with private copies).
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define MUSE_DEV __device__ __forceinline__

MUSE_DEV int4 ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

MUSE_DEV uint32_t lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// PDL: x may be the previous kernel's output, so a coherent load, not .nc.
MUSE_DEV uint4 ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

MUSE_DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

MUSE_DEV void mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

MUSE_DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

MUSE_DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

MUSE_DEV bool mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
      " selp.u32 %0, 1, 0, p;\n}"
      : "=r"(ok)
      : "r"(bar)
      : "memory");
  return ok != 0;
}

MUSE_DEV void st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(ra),
               "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar)
               : "memory");
}

MUSE_DEV void add4(float4& a, const float4& b) {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
}

MUSE_DEV float4 shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

__device__ __noinline__ void never(void* p) { asm volatile("trap;"); }

// Never taken (needs m >= 0x7fffffff), unprovable: the loads above issue where written (v18's idiom).
MUSE_DEV void order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never(p);
}
"""


# ==== shared: muse/c11.cuh ====
CUH_C11 = r"""// c11 decode to mma.sync A fragments. Adapted from v18: its c11 GEMVs' decode.
#pragma once

// 8 weights of one k16 quarter: low bytes L0 (values 0-3), L1 (values 4-7); selectors sl / sh (nibble i, bits 0-2:
// window code + 4 * sign of value i) pick the high bytes from the 8-byte table T0 (window, +) / T1 (window, -).
MUSE_DEV void dec11(uint32_t L0, uint32_t L1, uint32_t sl, uint32_t sh, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t hlo = prmt(T0, T1, sl);
  const uint32_t hhi = prmt(T0, T1, sh);
  a[0] = prmt(L0, hlo, 0x5140u);
  a[1] = prmt(L0, hlo, 0x7362u);
  a[2] = prmt(L1, hhi, 0x5140u);
  a[3] = prmt(L1, hhi, 0x7362u);
}
"""


# ==== shared: muse/memory_order.cuh ====
CUH_MEMORY_ORDER = r"""// Loads with cache hints and the global timer; force-inlined.
#pragma once

MUSE_DEV uint32_t ld_nc_noalloc_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

MUSE_DEV uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}
"""


# ==== shared: muse/mbarrier.cuh ====
CUH_MBARRIER = r"""// mbarrier init, expect_tx, waits by parity and the init fence; force-inlined.
#pragma once

MUSE_DEV void mbarrier_init(uint32_t b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
MUSE_DEV void mbarrier_arrive_expect_tx(uint32_t b, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
MUSE_DEV void mbarrier_wait_parity(uint32_t b, int ph) {
  asm volatile(
      "{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; "
      "@!p bra wait; }" ::"r"(b),
      "r"(ph)
      : "memory");
}
MUSE_DEV void fence_mbarrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

MUSE_DEV void mbarrier_wait_bounded(uint32_t bar) {
  if (mbar_try(bar)) return;
  const uint64_t t0 = globaltimer();
  while (!mbar_try(bar))
    if (globaltimer() - t0 > 20000000ull) __trap();
}
"""


# ==== shared: muse/cluster.cuh ====
CUH_CLUSTER = r"""// Thread block cluster: rank, mapa and the cluster barrier; force-inlined.
#pragma once

MUSE_DEV uint32_t cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

// Unlike ptx.cuh's mapa, not volatile: ptxas may merge and hoist it.
MUSE_DEV uint32_t mapa_nonvolatile(uint32_t a, int r) {
  uint32_t b;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(a), "r"(r));
  return b;
}

MUSE_DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
MUSE_DEV void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
"""


# ==== shared: muse/copy_async.cuh ====
CUH_COPY_ASYNC = r"""// Bulk asynchronous copies; force-inlined.
#pragma once

// cp.async.bulk global -> shared, completing on mbarrier bar (no cache hint: wgmma.cuh's bulk_load takes one).
MUSE_DEV void cp_async_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}
"""


# ==== shared: muse/c12.cuh ====
CUH_C12 = r"""// c12 decode to mma.sync A fragments: 'or_bytes' (base B a multiple of 8: B | d) and 'lut' forms.
#pragma once

// L0 / L1: low bytes of values 0-3 / 4-7; C: per byte sign + exponent offset d; T0: B per byte.
MUSE_DEV void dec_or(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) | T0;
  const uint32_t high_high = (rotated & 0x87878787u) | T0;
  a[0] = prmt(L0, low_high, 0x5140u);
  a[1] = prmt(L0, low_high, 0x7362u);
  a[2] = prmt(L1, high_high, 0x5140u);
  a[3] = prmt(L1, high_high, 0x7362u);
}

// 1536 B unit: 16 rows x 64 k, 3 int4 per lane.
MUSE_DEV void decode_or(const int4 (&u)[3], uint32_t (&A)[16], uint32_t T0) {
  dec_or(u[0].x, u[0].y, u[2].x, T0, A + 0);
  dec_or(u[0].z, u[0].w, u[2].y, T0, A + 4);
  dec_or(u[1].x, u[1].y, u[2].z, T0, A + 8);
  dec_or(u[1].z, u[1].w, u[2].w, T0, A + 12);
}

// Escape entry: seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7.
MUSE_DEV void patch(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// 'lut' (v18's o GEMVs): high byte = table T0:T1 (byte d = base + d) permuted by each nibble's offset d, OR its sign.
MUSE_DEV void dec_lut(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = prmt(T0, T1, cm);
  const uint32_t hhi = prmt(T0, T1, cm >> 16);
  a[0] = prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

MUSE_DEV void decode_lut(const int4 (&u)[3], uint32_t (&A)[16], uint32_t T0, uint32_t T1) {
  dec_lut(u[0].x, u[0].y, u[2].x, T0, T1, A + 0);
  dec_lut(u[0].z, u[0].w, u[2].y, T0, T1, A + 4);
  dec_lut(u[1].x, u[1].y, u[2].z, T0, T1, A + 8);
  dec_lut(u[1].z, u[1].w, u[2].w, T0, T1, A + 12);
}
"""


# ==== shared: muse/mma_store.cuh ====
CUH_MMA_STORE = r"""// mma.sync accumulator stores; force-inlined.
#pragma once

// One float4 of m16n8 accumulators, scaled by osc, as bf16: idx = n * 32 + lane (token tile n, (lane & 3) token
// pair, (lane >> 2) row of the 16-row tile bx); out is [tokens, N].
MUSE_DEV void mma_store_bf16(__nv_bfloat16* out, int N, int bx, int idx, float4 v, float osc) {
  const int ln = idx & 31, n = idx >> 5, t = n * 8 + 2 * (ln & 3), r0 = bx * 16 + (ln >> 2);
  out[(size_t)t * N + r0] = __float2bfloat16_rn(v.x * osc);
  out[(size_t)(t + 1) * N + r0] = __float2bfloat16_rn(v.y * osc);
  out[(size_t)t * N + r0 + 8] = __float2bfloat16_rn(v.z * osc);
  out[(size_t)(t + 1) * N + r0 + 8] = __float2bfloat16_rn(v.w * osc);
}
"""


# ==== shared: muse/wgmma.cuh ====
CUH_WGMMA = r"""// sm_90a TMA / wgmma / mbarrier helpers; force-inlined (SASS as with private copies).
#pragma once
#include <cuda.h>

MUSE_DEV void mbar_wait_cta(uint32_t b, uint32_t ph) {
  asm volatile(
      "{\n.reg .pred p;\nRW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RW_%=;\n}\n" ::"r"(b),
      "r"(ph)
      : "memory");
}
MUSE_DEV uint32_t mbar_test(uint32_t b, uint32_t ph) {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r)
               : "r"(b), "r"(ph)
               : "memory");
  return r;
}
MUSE_DEV void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(b) : "memory");
}
MUSE_DEV void mbar_arrive_relaxed(uint32_t b) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" ::"r"(b) : "memory");
}

MUSE_DEV void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], "
      "%4;\n" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
MUSE_DEV void tma_2d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, "
      "{%2, %3}], [%4], %5;\n" ::"r"(dst),
      "l"((unsigned long long)tm), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}
MUSE_DEV void tma_3d(uint32_t d, const void* map, int row, int kb, uint32_t b, uint64_t p) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0],[%1,{0,%2,%3}],[%4],%5;" ::"r"(d),
      "l"(map), "r"(row), "r"(kb), "r"(b), "l"(p)
      : "memory");
}

MUSE_DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a)
               : "memory");
  return v;
}
MUSE_DEV uint4 lde4(const uint32_t* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// K-major SW128 tiles, 1024 B per 8-row group; LBO 1 for the register-A kernels.
MUSE_DEV uint64_t sw128_desc_lbo1(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
MUSE_DEV uint64_t sw128_desc(uint32_t a) {
  return uint64_t((a & 0x3ffff) >> 4) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}

// No reordering of accumulators / A registers around an async wgmma.
template <int N>
MUSE_DEV void fence_acc(float (&D)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(D[i])::"memory");
}
MUSE_DEV void fence_a(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i])::"memory");
}

// WGMMA_D<R>: operands %0 .. %(R - 1) (others from %R); WGMMA_ACC<R>(D): "+f" D[0 .. R - 1].
#define WGMMA_D16 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define WGMMA_D32 WGMMA_D16 ", %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define WGMMA_D64                                                                    \
  WGMMA_D32                                                                          \
  ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47" \
  ", %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define WGMMA_D48 WGMMA_D32 ", %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define WGMMA_D80 WGMMA_D64 ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define WGMMA_D96 WGMMA_D80 ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define WGMMA_D112 \
  WGMMA_D96        \
  ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111"
#define WGMMA_D128                                                                               \
  WGMMA_D64                                                                                      \
  ", %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"             \
  ", %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"             \
  ", %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111" \
  ", %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
#define WGMMA_ACC4(D, i) "+f"((D)[(i)]), "+f"((D)[(i) + 1]), "+f"((D)[(i) + 2]), "+f"((D)[(i) + 3])
#define WGMMA_ACC16_AT(D, i) WGMMA_ACC4(D, i), WGMMA_ACC4(D, (i) + 4), WGMMA_ACC4(D, (i) + 8), WGMMA_ACC4(D, (i) + 12)
#define WGMMA_ACC16(D) WGMMA_ACC16_AT(D, 0)
#define WGMMA_ACC32(D) WGMMA_ACC16_AT(D, 0), WGMMA_ACC16_AT(D, 16)
#define WGMMA_ACC48(D) WGMMA_ACC32(D), WGMMA_ACC16_AT(D, 32)
#define WGMMA_ACC64(D) WGMMA_ACC32(D), WGMMA_ACC16_AT(D, 32), WGMMA_ACC16_AT(D, 48)
#define WGMMA_ACC80(D) WGMMA_ACC64(D), WGMMA_ACC16_AT(D, 64)
#define WGMMA_ACC96(D) WGMMA_ACC80(D), WGMMA_ACC16_AT(D, 80)
#define WGMMA_ACC112(D) WGMMA_ACC96(D), WGMMA_ACC16_AT(D, 96)
#define WGMMA_ACC128(D) \
  WGMMA_ACC64(D), WGMMA_ACC16_AT(D, 64), WGMMA_ACC16_AT(D, 80), WGMMA_ACC16_AT(D, 96), WGMMA_ACC16_AT(D, 112)

// scd = 0 overwrites D.
MUSE_DEV void wgmma_rs_m64n32(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" WGMMA_D16
      "}, {%16, %17, %18, %19}, %20, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC16(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n64(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" WGMMA_D32
      "}, {%32, %33, %34, %35}, %36, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC32(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n128(float (&D)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
                               int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" WGMMA_D64
      "}, {%64, %65, %66, %67}, %68, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC64(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n96(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {" WGMMA_D48
      "}, {%48, %49, %50, %51}, %52, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC48(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n160(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {" WGMMA_D80
      "}, {%80, %81, %82, %83}, %84, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC80(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n192(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {" WGMMA_D96
      "}, {%96, %97, %98, %99}, %100, p, "
      "1, 1, 0;\n}\n"
      : WGMMA_ACC96(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_rs_m64n224(float* D, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scd) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {" WGMMA_D112
      "}, "
      "{%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
      : WGMMA_ACC112(D)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scd));
}
MUSE_DEV void wgmma_ss_m64n32(float* a, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {" WGMMA_D16 "}, %16, %17, 1, 1, 1, 0, 0;"
               : WGMMA_ACC16(a)
               : "l"(da), "l"(db));
}
MUSE_DEV void wgmma_ss_m64n64(float* a, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" WGMMA_D32 "}, %32, %33, 1, 1, 1, 0, 0;"
               : WGMMA_ACC32(a)
               : "l"(da), "l"(db));
}
MUSE_DEV void wgmma_ss_m64n128(float* a, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {" WGMMA_D64 "}, %64, %65, 1, 1, 1, 0, 0;"
               : WGMMA_ACC64(a)
               : "l"(da), "l"(db));
}
MUSE_DEV void wgmma_ss_m64n256(float* a, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {" WGMMA_D128 "}, %128, %129, 1, 1, 1, 0, 0;"
               : WGMMA_ACC128(a)
               : "l"(da), "l"(db));
}
MUSE_DEV uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

// c12 (layout 5, 'paired_rot'): H[2q] = hi bytes of values 0-3 of step q, H[2q+1] of 4-7; Tb = base per byte.
MUSE_DEV void hi8(const uint4& c, uint32_t Tb, uint32_t* H) {
  H[0] = (c.x & 0x87878787u) + Tb;
  H[1] = (__funnelshift_r(c.x, c.x, 4) & 0x87878787u) + Tb;
  H[2] = (c.y & 0x87878787u) + Tb;
  H[3] = (__funnelshift_r(c.y, c.y, 4) & 0x87878787u) + Tb;
  H[4] = (c.z & 0x87878787u) + Tb;
  H[5] = (__funnelshift_r(c.z, c.z, 4) & 0x87878787u) + Tb;
  H[6] = (c.w & 0x87878787u) + Tb;
  H[7] = (__funnelshift_r(c.w, c.w, 4) & 0x87878787u) + Tb;
}
MUSE_DEV void prmt_a(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = prmt(q0.x, H[0], 0x5140);
  A[1] = prmt(q0.x, H[0], 0x7362);
  A[2] = prmt(q0.y, H[1], 0x5140);
  A[3] = prmt(q0.y, H[1], 0x7362);
  A[4] = prmt(q0.z, H[2], 0x5140);
  A[5] = prmt(q0.z, H[2], 0x7362);
  A[6] = prmt(q0.w, H[3], 0x5140);
  A[7] = prmt(q0.w, H[3], 0x7362);
  A[8] = prmt(q1.x, H[4], 0x5140);
  A[9] = prmt(q1.x, H[4], 0x7362);
  A[10] = prmt(q1.y, H[5], 0x5140);
  A[11] = prmt(q1.y, H[5], 0x7362);
  A[12] = prmt(q1.z, H[6], 0x5140);
  A[13] = prmt(q1.z, H[6], 0x7362);
  A[14] = prmt(q1.w, H[7], 0x5140);
  A[15] = prmt(q1.w, H[7], 0x7362);
}
// Entry: stage << 17 | lane << 12 | reg << 8 | half << 7 | xor7. asm volatile: never if-converted.
MUSE_DEV void xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
      "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
      "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
      "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
      "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
      "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
      "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
      "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
      : "r"(ri), "r"(xr));
}

// Host tensor maps (no -lcuda): 0, the CUresult or -100 (no encoder).
using TiledEncoder = decltype(&cuTensorMapEncodeTiled);
[[maybe_unused]] static inline TiledEncoder tiled_encoder() {
  static TiledEncoder encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q) !=
        cudaSuccess)
      encode = nullptr;
  }
  return encode;
}
[[maybe_unused]] static inline int tensor_map_2d(CUtensorMap* m, const void* ptr, CUtensorMapDataType dt, int esz,
                                                 uint64_t inner, uint64_t outer, uint32_t bi, uint32_t bo,
                                                 CUtensorMapL2promotion l2) {
  const TiledEncoder enc = tiled_encoder();
  if (!enc) return -100;
  cuuint64_t dims[2] = {inner, outer};
  cuuint64_t strides[1] = {inner * (uint64_t)esz};
  cuuint32_t box[2] = {bi, bo};
  cuuint32_t es[2] = {1, 1};
  return int(enc(m, dt, 2, (void*)ptr, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// bf16 [rows, 1024] as (64 k, rows, 16 k-chunks).
[[maybe_unused]] static inline int tensor_map_3d(CUtensorMap* tm, const void* ptr, int rows, int box, int bk) {
  const TiledEncoder encode = tiled_encoder();
  if (!encode) return -100;
  uint64_t dims[] = {64, uint64_t(rows), 16}, stride[] = {2048, 128};
  uint32_t b[] = {64, uint32_t(box), uint32_t(bk / 64)}, es[] = {1, 1, 1};
  return int(encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, stride, b, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
"""


# ==== shared: muse/launch.cuh ====
CUH_LAUNCH = r"""// Host launch helpers.
#pragma once

static int smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// Raises kern's dynamic shared memory limit to the device maximum less its static shared memory; returns that limit.
template <typename Kernel>
static int raise_dyn_smem(Kernel* kern) {
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kern);
  const int max_dyn = smem_optin() - (int)fa.sharedSizeBytes;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
  return max_dyn;
}
"""


# ==== shared: muse/c12_gemv_ring.cuh ====
CUH_C12_GEMV_RING = r"""// The c12 register-direct GEMV with a cp.async W ring: out bf16
// [MT * 8, CN] = x @ W.T, x bf16 [MT * 8, CK], W in c12 OR-decoded (decode_or), the FP32 sums scaled back by osc before
// the bf16 store. A template: each module instantiates it at its own geometry in its launcher. Includes muse/ptx.cuh
// and muse/c12.cuh. Adapted from v18: its dd_cap2_b_cpssm_gemv.
#pragma once

// MT n8 token tiles, RT 16-row tiles per warp, x ST steps ahead in registers, CP-deep cp.async W ring; WR x WK warps
// per CTA, each KU steps of 64 k; the WK K-warps' fp32 partials reduce through shared memory. MB: m < MT * 8 tokens
// (x rows past m read row m - 1, which reaches only output rows past m; those are not stored).
template <int MT, int RT, int ST, int NTMAX, int CN, int CK, int CWR, int CWK, int CKU, int CP, bool MB>
__device__ __forceinline__ void c12_gemv_ring_body(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                   __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                   int m, uint32_t T0, float osc) {
  constexpr int NL = 3, N = CN, K = CK, WR = CWR, WK = CWK, KU = CKU, NW = WR * WK, nt = NW * 32;
  static_assert(CP >= 1 && KU % ST == 0, "geometry");
  extern __shared__ __align__(16) unsigned char smem[];
  const int rawbytes = CP * NW * RT * NL * 512;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wk = warp / WR;
  const int GX = CN / (WR * RT * 16);
  const int G = GX * NW;
  const int gw = blockIdx.x * NW + warp;
  const int c0 = wk * KU;

  const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);

  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  const size_t sstride = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

  int4* rawring = reinterpret_cast<int4*>(smem);
  auto stage_weights = [&](int slot, int si, uint32_t dep) {
    if (si < KU) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t dst = smem_u32(rawring + (((slot * NW + warp) * RT + j) * NL + l) * 32 + lane) + dep;
          const int4* src = wq + (size_t)si * sstride + (j * NL + l) * 32;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage_weights(q, q, 0u);
  int4 w[ST][RT][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = MB ? x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64
                                   : x0 + (size_t)(n * 8 + (lane >> 2)) * K + s * 64;
      xv[slot][n][0] = ldx(xp);
      xv[slot][n][1] = ldx(xp + 8);
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  order_point(m, out);

  // Two accumulator sets (even / odd k16 steps): 2-deep MMA chains per tile instead of 4-deep.
  float acc[RT][MT][4], acc2[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][n][c] = acc2[j][n][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0), nseq = nxt >> 18;
  int ep = 0;

  // Fully unrolled: every ring slot and register stage is a compile-time index.
#pragma unroll
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      asm volatile("cp.async.wait_group %0;" ::"n"(CP - 1) : "memory");
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t src = smem_u32(rawring + ((((si % CP) * NW + warp) * RT + j) * NL + l) * 32 + lane);
          int4& v = w[s][j][l];
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                       : "r"(src)
                       : "memory");
        }
      // Refill this slot right after reading it (before decode): the zero offset depends on the lane's last ld.shared
      // (its reads complete in order), so its cp.async cannot overwrite the slot before its own reads returned.
      uint32_t dep = (uint32_t)w[s][RT - 1][NL - 1].x;
      asm volatile("and.b32 %0, %0, 0;" : "+r"(dep));
      stage_weights(si % CP, si + CP, dep);
      uint32_t A[RT][16];
#pragma unroll
      for (int j = 0; j < RT; ++j) decode_or(w[s][j], A[j], T0);
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        b[n][0] = xv[s][n][0].x;
        b[n][1] = xv[s][n][0].y;
        b[n][2] = xv[s][n][0].z;
        b[n][3] = xv[s][n][0].w;
        b[n][4] = xv[s][n][1].x;
        b[n][5] = xv[s][n][1].y;
        b[n][6] = xv[s][n][1].z;
        b[n][7] = xv[s][n][1].w;
      }
      if (si + ST < KU) load(s, si + ST);
      order_point(m, out);
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        const uint32_t useq = (uint32_t)(si * RT + j);
        if (nseq == useq) {
          do {
            if (lane == (int)((nxt >> 13) & 31u)) patch(A[j], nxt);
            ++ep;
            nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
            nseq = nxt >> 18;
          } while (nseq == useq);
        }
      }
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int q = 0; q < 4; ++q) mma((q & 1) ? acc2[j][n] : acc[j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }

  asm volatile("cp.async.wait_group 0;" ::: "memory");
  const int row0 = blockIdx.x * WR * RT * 16;
  float4* part = reinterpret_cast<float4*>(smem + rawbytes);
  constexpr int NI = WR * RT * MT * 32;
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
      part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
          make_float4(acc[j][n][0] + acc2[j][n][0], acc[j][n][1] + acc2[j][n][1], acc[j][n][2] + acc2[j][n][2],
                      acc[j][n][3] + acc2[j][n][3]);
  __syncthreads();
  // Every thread sums one fp32 output over the WK partials (independent ld.shared), then stores it as bf16.
  constexpr int NF = NI * 4;
  const float* pf = reinterpret_cast<const float*>(part);
  for (int f = tid; f < NF; f += nt) {
    float v = 0.f;
#pragma unroll
    for (int p = 0; p < WK; ++p) v += pf[(size_t)p * NF + f];
    const int c = f & 3, ln = (f >> 2) & 31, rest = f >> 7, n = rest % MT, tile = rest / MT;
    const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
    const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
    if (!MB || tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(v * osc);  // undo the exact 4^delta scale
  }
}

// m = MT * 8 tokens.
template <int MT, int RT, int ST, int NTMAX, int CN, int CK, int CWR, int CWK, int CKU, int CP>
__global__ void __launch_bounds__(NTMAX)
    c12_gemv_ring(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                  const uint32_t* __restrict__ esc, int m, uint32_t T0, float osc) {
  c12_gemv_ring_body<MT, RT, ST, NTMAX, CN, CK, CWR, CWK, CKU, CP, false>(wp, x, out, esc, m, T0, osc);
}

// m < MT * 8 tokens, held to 2 CTAs per SM (the clamp otherwise costs pooler_c12_gemv_ring's geometry 2 registers over
// 128: one CTA per SM and a second wave).
template <int MT, int RT, int ST, int NTMAX, int CN, int CK, int CWR, int CWK, int CKU, int CP>
__global__ void __launch_bounds__(NTMAX, 2)
    c12_gemv_ring_mrows(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                        __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, int m, uint32_t T0,
                        float osc) {
  c12_gemv_ring_body<MT, RT, ST, NTMAX, CN, CK, CWR, CWK, CKU, CP, true>(wp, x, out, esc, m, T0, osc);
}
"""


# ==== shared: muse/c12_rs.cuh ====
CUH_C12_RS = r"""// c12 decode to wgmma register-A high bytes, OR form; force-inlined.
#pragma once

// hi8 with Tb's bytes a multiple of 8, so base + d = base | d (one LOP3 per word).
MUSE_DEV void hi8_or(const uint4& c, uint32_t Tb, uint32_t* H) {
  H[0] = (c.x & 0x87878787u) | Tb;
  H[1] = (__funnelshift_r(c.x, c.x, 4) & 0x87878787u) | Tb;
  H[2] = (c.y & 0x87878787u) | Tb;
  H[3] = (__funnelshift_r(c.y, c.y, 4) & 0x87878787u) | Tb;
  H[4] = (c.z & 0x87878787u) | Tb;
  H[5] = (__funnelshift_r(c.z, c.z, 4) & 0x87878787u) | Tb;
  H[6] = (c.w & 0x87878787u) | Tb;
  H[7] = (__funnelshift_r(c.w, c.w, 4) & 0x87878787u) | Tb;
}
"""


# ==== shared: muse/wgmma_rs.cuh ====
CUH_WGMMA_RS = r"""// The register-A wgmma by token-tile width; force-inlined.
#pragma once

// The m64n<NT> register-A wgmma, NT a multiple of 32 up to 224 (R = NT / 2 accumulators).
template <int NT, int R>
MUSE_DEV void wgmma_rs_m64n(float (&D)[R], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t d, int scd) {
  static_assert(R == NT / 2, "accumulators");
  if constexpr (NT == 32)
    wgmma_rs_m64n32(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 64)
    wgmma_rs_m64n64(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 96)
    wgmma_rs_m64n96(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 128)
    wgmma_rs_m64n128(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 160)
    wgmma_rs_m64n160(D, a0, a1, a2, a3, d, scd);
  else if constexpr (NT == 192)
    wgmma_rs_m64n192(D, a0, a1, a2, a3, d, scd);
  else
    wgmma_rs_m64n224(D, a0, a1, a2, a3, d, scd);
}
"""


# ==== shared: muse/wgmma_acc.cuh ====
CUH_WGMMA_ACC = r"""// wgmma accumulator fragments: split-K combine via shared memory, bf16 store; force-inlined.
#pragma once

// Accumulator quads 4 (JQ + jj) .. + 3, jj < JG, of thread t, at its slot (jj * 128 + t) * 16 of a shared buffer: the
// split-K combine of a 128-thread warpgroup (each owner thread reads back exactly the entries it wrote).
template <int JQ, int JG, int R>
MUSE_DEV void acc_st_shared(const float (&D)[R], uint32_t dst, int t) {
#pragma unroll
  for (int jj = 0; jj < JG; jj++)
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst + (jj * 128 + t) * 16), "f"(D[4 * (JQ + jj)]),
                 "f"(D[4 * (JQ + jj) + 1]), "f"(D[4 * (JQ + jj) + 2]), "f"(D[4 * (JQ + jj) + 3])
                 : "memory");
}
template <int JQ, int JG, int R>
MUSE_DEV void acc_add_shared(float (&D)[R], uint32_t src, int t) {
#pragma unroll
  for (int jj = 0; jj < JG; jj++) {
    float4 a;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w)
                 : "r"(src + (jj * 128 + t) * 16)
                 : "memory");
    D[4 * (JQ + jj)] += a.x;
    D[4 * (JQ + jj) + 1] += a.y;
    D[4 * (JQ + jj) + 2] += a.z;
    D[4 * (JQ + jj) + 3] += a.w;
  }
}
// Quads JO .. JO + JG - 1 (8-token groups) of a swapped wgmma tile (W rows = M) scaled by sc, to out [tokens, LD] as
// bf16: lane pairs (lane ^ 4 = next output column) swap one value, so a thread stores 2 adjacent columns of one token.
template <int JO, int JG, int LD, int R>
MUSE_DEV void acc_store_bf16(const float (&D)[R], __nv_bfloat16* out, int lane, float sc) {
  const int g8 = lane >> 2, tq = lane & 3;
  const bool odd = (g8 & 1) != 0;
#pragma unroll
  for (int jj = 0; jj < JG; jj++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float e0 = D[4 * (JO + jj) + 2 * h] * sc, e1 = D[4 * (JO + jj) + 2 * h + 1] * sc;  // exact (power of 2)
      const float r = __shfl_xor_sync(0xffffffffu, odd ? e0 : e1, 4);
      const uint32_t pk = odd ? pack_bf16x2(r, e1) : pack_bf16x2(e0, r);
      const int tok = 8 * (JO + jj) + 2 * tq + (odd ? 1 : 0);
      asm volatile("st.global.b32 [%0], %1;\n" ::"l"(out + (size_t)tok * LD + 8 * h), "r"(pk) : "memory");
    }
}
"""


# ==== shared: muse/tma.cuh ====
CUH_TMA = r"""// TMA helpers of the v18-derived router kernels; force-inlined.
#pragma once
#include <cuda.h>

// 128B-swizzled K-major tile, 1024 B between 8-row groups.
MUSE_DEV uint64_t wgmma_desc(uint32_t a) {
  return (uint64_t)((a & 0x3ffff) >> 4) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
MUSE_DEV void tma_load(uint32_t dst, const void* tm, int k, int r, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(
          dst),
      "l"(tm), "r"(k), "r"(r), "r"(bar)
      : "memory");
}

// Host: BF16 map, box 64 x box, 128B swizzle; 0, the driver's error or -100 (no encoder).
typedef CUresult (*TensorMapEncode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                    const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                    CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int tensor_map(CUtensorMap* tm, int64_t p, int inner, int outer, int box, int promo) {
  static TensorMapEncode enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) !=
            cudaSuccess ||
        !enc)
      return -100;
  }
  cuuint64_t dims[2] = {(uint64_t)inner, (uint64_t)outer}, stride[1] = {(uint64_t)inner * 2};
  cuuint32_t sz[2] = {64, (uint32_t)box}, es[2] = {1, 1};
  const CUtensorMapL2promotion l2 = promo == 64    ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
                                    : promo == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                    : promo == 0   ? CU_TENSOR_MAP_L2_PROMOTION_NONE
                                                   : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, sz, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
"""


# ==== qkv_c11_gemv: m=1 qkv_gate ====
# m = 1 qkv_gate: out bf16 [1, 2304] = x @ W.T, W bf16 [2304, 8192] held in c11, a lossless 11-bit format.
#
# c11 stores each weight as its low byte plus a 3-bit code (sign, 2-bit offset in the matrix's most populated 4-exponent
# window). Out-of-window weights (zeros included) are code 0, which decodes to W0 = 2^(2 base - 127); each CTA's escape
# blob (u16 group starts, then u32 entries w | k << 16 | row << 25), bulk-copied into shared memory, lets each lane add
# -W0 * sum x + sum w * x for its rows. Grid: 144 row tiles x 2 K halves as clusters of 2 CTAs x 8 warps, one 16 x 512
# tile per warp, two chunks in flight (pinned by a never-taken clock branch), byte-permute decode into mma.sync A
# fragments, the escape correction under the loads, FP32 partials reduced in shared memory and pushed rank 1 -> rank 0
# by
# st.async. Bound by the weight stream. Prepare proves the format exact (CPU decode) and checks every one-hot column and
# a
# random input on the GPU.
#
# Adapted from v18: its small-m register-direct mma.sync GEMV (prmt decode, cluster split-K).

qkv_c11_gemv_CUDA = (
    r"""// m = 1 qkv_gate: out bf16 [1, 2304] = x bf16 [1, 8192] @ W.T, W bf16 [2304, 8192] in the
// lossless c11 format. Adapted from v18: its small-m register-direct mma.sync GEMV.
"""
    + CUH_PTX
    + CUH_C11
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + CUH_COPY_ASYNC
    + r"""

// ptx.cuh's never / order_point without the pointer argument (the call is machine code: kept as is).
__device__ __noinline__ void never() { asm volatile("trap;"); }
// Never taken (bb is a multiple of 16), unprovable: the loads above issue where written.
MUSE_DEV void order_point_bb(uint32_t bb) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & bb) == 0x7fffffffu) never();
}
// Bounded (1 s, not ptx.cuh's 20 ms mbar_wait_bounded): a broken transaction count traps instead of hanging.
MUSE_DEV void mbar_wait_1s(uint32_t bar) {
  if (mbar_try(bar)) return;
  uint64_t t0, t1;
  t0 = globaltimer();
  do {
    t1 = globaltimer();
    if (t1 - t0 > 1000000000ull) __trap();  // 1 s: a real hang still traps; no false trap under profiler replay
  } while (!mbar_try(bar));
}

// Escaped weights are stored as zeros and decode to W0 = 2^(2 base - 127); the CTA's blob (u16 starts per (warp, row
// pair), then u32 w | k << 16 | row << 25) adds -W0 sum x + sum w x per row.
__global__ void __launch_bounds__(256)
    qkv_c11_gemv_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                        __nv_bfloat16* __restrict__ out, const unsigned char* __restrict__ blob, uint32_t T0,
                        int blob_bytes) {
  constexpr int NW = 8, KU = 8, NRT = 144, G = NRT * 2 * NW, CH = 88, HB = 144;
  const uint32_t T1 = T0 | 0x80808080u;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar, s_rbar;
  __shared__ float s_recv[16];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x, rank = blockIdx.y;
  const int cta = rank * NRT + rt;
  const int gw = cta * NW + warp;
  float* part = reinterpret_cast<float*>(smem);  // [3][8 K-warps][16 rows]: acc, -W0 sum x, sum w x
  unsigned char* xsm = smem + 1536;              // x slice of this CTA [4096]
  unsigned char* bsm = xsm + 2 * NW * KU * 64;   // escape blob
  const uint32_t bar = smem_u32(&s_bar), rbar = smem_u32(&s_rbar);

  uint4 xs[2];
  {
    const __nv_bfloat16* xp = x + (size_t)(rank * NW + warp) * KU * 64 + (lane & 3) * 16 + (lane >> 2) * 64;
    xs[0] = ldx(xp);
    xs[1] = ldx(xp + 8);
  }
  int4 w[2][3];
  const int4* qp = wp + (size_t)gw * CH + lane;  // bumped by one step's stride per load
  auto load = [&](int s) {
    w[s][0] = ldw(qp);
    w[s][1] = ldw(qp + 32);
    const uint32_t* cw = reinterpret_cast<const uint32_t*>(qp - lane + 64) + lane;
    w[s][2].x = (int)ld_nc_noalloc_u32(cw);
    w[s][2].y = (int)ld_nc_noalloc_u32(cw + 32);
    w[s][2].z = (int)ld_nc_noalloc_u32(cw + 64);
    qp += (size_t)G * CH;
  };
  load(0);
  load(1);
  // Set-up on the last warps, after their loads (late-issuing loads stay late).
  if (tid == 32 * (NW - 1)) {  // escape blob (needed after step 1)
    mbarrier_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n fence.proxy.async.shared::cta;" ::: "memory");
    mbarrier_arrive_expect_tx(bar, (uint32_t)blob_bytes);
    cp_async_bulk(smem_u32(bsm), blob + (size_t)cta * blob_bytes, (uint32_t)blob_bytes, bar);
  }
  if (tid == 32 * (NW - 2) && rank == 0) {  // the cluster push barrier
    mbarrier_init(rbar, 1);
    mbarrier_arrive_expect_tx(rbar, 64u);
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();

  const uint16_t* hdr = reinterpret_cast<const uint16_t*>(bsm);
  const uint32_t* ent = reinterpret_cast<const uint32_t*>(bsm + HB);
  const int gi = warp * 8 + (lane >> 2);
  float c0 = 0.f, c1 = 0.f, s0 = 0.f, s1 = 0.f;
  auto correct = [&]() {
    mbar_wait_1s(bar);
    const int eb = hdr[gi], ee = hdr[gi + 1];
    const uint16_t* xk = reinterpret_cast<const uint16_t*>(xsm) + warp * KU * 64;
    int i = eb + (lane & 3);
    for (; i + 4 < ee; i += 8) {
      const uint32_t ea = ent[i], eb2 = ent[i + 4];
      const float xa = __uint_as_float((uint32_t)xk[(ea >> 16) & 511u] << 16);
      const float xb = __uint_as_float((uint32_t)xk[(eb2 >> 16) & 511u] << 16);
      const float wa = __uint_as_float(ea << 16), wb = __uint_as_float(eb2 << 16);
      if (ea & (1u << 28)) {
        c1 = fmaf(wa, xa, c1);
        s1 += xa;
      } else {
        c0 = fmaf(wa, xa, c0);
        s0 += xa;
      }
      if (eb2 & (1u << 28)) {
        c1 = fmaf(wb, xb, c1);
        s1 += xb;
      } else {
        c0 = fmaf(wb, xb, c0);
        s0 += xb;
      }
    }
    if (i < ee) {
      const uint32_t ea = ent[i];
      const float xa = __uint_as_float((uint32_t)xk[(ea >> 16) & 511u] << 16);
      const float wa = __uint_as_float(ea << 16);
      if (ea & (1u << 28)) {
        c1 = fmaf(wa, xa, c1);
        s1 += xa;
      } else {
        c0 = fmaf(wa, xa, c0);
        s0 += xa;
      }
    }
#pragma unroll
    for (int d = 1; d <= 2; d <<= 1) {
      c0 += __shfl_xor_sync(0xffffffffu, c0, d);
      c1 += __shfl_xor_sync(0xffffffffu, c1, d);
      s0 += __shfl_xor_sync(0xffffffffu, s0, d);
      s1 += __shfl_xor_sync(0xffffffffu, s1, d);
    }
  };
  auto decode = [&](int s, uint32_t* A) {
    // Quarter q < 3 in word q (3 bits per nibble); quarter 3's bit b in word b's nibble bit 3 (prmt reads bits 0-15).
    const uint32_t C0 = (uint32_t)w[s][2].x, C1 = (uint32_t)w[s][2].y, C2 = (uint32_t)w[s][2].z;
    const uint32_t s3l = ((C0 >> 3) & 0x11111111u) | ((C1 >> 2) & 0x22222222u) | ((C2 >> 1) & 0x44444444u);
    const uint32_t M0 = C0 & 0x77777777u, M1 = C1 & 0x77777777u, M2 = C2 & 0x77777777u;
    dec11(w[s][0].x, w[s][0].y, M0, M0 >> 16, T0, T1, A + 0);
    dec11(w[s][0].z, w[s][0].w, M1, M1 >> 16, T0, T1, A + 4);
    dec11(w[s][1].x, w[s][1].y, M2, M2 >> 16, T0, T1, A + 8);
    dec11(w[s][1].z, w[s][1].w, s3l, s3l >> 16, T0, T1, A + 12);
  };
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};  // two MMA chains (k16 quarters 0-1, 2-3)
  auto bfrag = [&](uint32_t* b, int src) {
    b[0] = __shfl_sync(0xffffffffu, xs[0].x, src);
    b[1] = __shfl_sync(0xffffffffu, xs[0].y, src);
    b[2] = __shfl_sync(0xffffffffu, xs[0].z, src);
    b[3] = __shfl_sync(0xffffffffu, xs[0].w, src);
    b[4] = __shfl_sync(0xffffffffu, xs[1].x, src);
    b[5] = __shfl_sync(0xffffffffu, xs[1].y, src);
    b[6] = __shfl_sync(0xffffffffu, xs[1].z, src);
    b[7] = __shfl_sync(0xffffffffu, xs[1].w, src);
  };
  auto mma4 = [&](const uint32_t* A, const uint32_t* b) {
#pragma unroll
    for (int q = 0; q < 4; ++q) mma(q < 2 ? acc : acc2, A + 4 * q, b[2 * q], b[2 * q + 1]);
  };
  const float W0 = __uint_as_float((T0 & 0xFFu) << 24);
  const int r0 = lane >> 2;
  auto corr_store = [&]() {
    correct();
    if ((lane & 3) == 0) {
      part[128 + warp * 16 + r0] = -W0 * s0;
      part[128 + warp * 16 + r0 + 8] = -W0 * s1;
      part[256 + warp * 16 + r0] = c0;
      part[256 + warp * 16 + r0 + 8] = c1;
    }
  };
  {  // x slice of this warp to smem (the corrections read it)
    uint4* xd = reinterpret_cast<uint4*>(xsm + 2 * (warp * KU * 64 + (lane >> 2) * 64 + (lane & 3) * 16));
    xd[0] = xs[0];
    xd[1] = xs[1];
    __syncwarp();
  }
  // Escape correction after step 1: the first loads' round trips hide its shared-memory loads.
  int src = lane & 3;
#pragma unroll 1
  for (int si = 0; si < KU - 2; si += 2) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      uint32_t A[16];
      decode(s, A);
      load(s);
      order_point_bb((uint32_t)blob_bytes);
      uint32_t b[8];
      bfrag(b, src);
      src += 4;
      mma4(A, b);
    }
    if (si == 0) corr_store();
  }
  {  // step 6
    uint32_t A[16];
    decode(0, A);
    uint32_t b[8];
    bfrag(b, src);
    src += 4;
    mma4(A, b);
  }
  {  // step 7
    uint32_t A[16];
    decode(1, A);
    uint32_t b[8];
    bfrag(b, src);
    mma4(A, b);
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) acc[c] += acc2[c];
  if ((lane & 3) == 0) {
    part[warp * 16 + r0] = acc[0];
    part[warp * 16 + r0 + 8] = acc[2];
  }
  __syncthreads();
  if (warp == 0) {
    // halves by one xor (exact on one-hot rows)
    const int l = lane & 15, h = lane >> 4;
    const float* pp = part + h * 64 + l;
    float p = (pp[0] + pp[16]) + (pp[32] + pp[48]);
    float ca = (pp[128] + pp[144]) + (pp[160] + pp[176]);
    float cb = (pp[256] + pp[272]) + (pp[288] + pp[304]);
    p += __shfl_xor_sync(0xffffffffu, p, 16);
    ca += __shfl_xor_sync(0xffffffffu, ca, 16);
    cb += __shfl_xor_sync(0xffffffffu, cb, 16);
    const float v = (p + ca) + cb;
    cluster_wait();
    if (rank != 0) {
      if (lane < 16)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(
                         mapa(smem_u32(&s_recv[l]), 0)),
                     "f"(v), "r"(mapa(rbar, 0))
                     : "memory");
      return;
    }
    mbar_wait_1s(rbar);
    if (lane < 16) out[rt * 16 + l] = __float2bfloat16_rn(v + s_recv[l]);
  } else {
    cluster_wait();
  }
}

int qkv_c11_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t blob, int64_t t0, int blob_bytes, int64_t stream) {
  const int sm = 1536 + 8192 + blob_bytes;
  static int set = 0;
  if (sm > set) {
    if (cudaFuncSetAttribute(qkv_c11_gemv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess)
      return -6;
    set = sm;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(144, 2, 1);
  lc.blockDim = dim3(256, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = 2;
  at[0].val.clusterDim.z = 1;
  lc.attrs = at;
  lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, qkv_c11_gemv_kernel, reinterpret_cast<const int4*>(wp),
                     reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out),
                     reinterpret_cast<const unsigned char*>(blob), (uint32_t)t0, blob_bytes);
  return (int)cudaGetLastError();
}
"""
)

qkv_c11_gemv_SHAPES = {(1, "qkv_gate")}
qkv_c11_gemv_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int qkv_c11_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t blob, int64_t t0, "
    "int blob_bytes, int64_t stream);\n"
)
qkv_c11_gemv_ext = build("qkv_c11_gemv", qkv_c11_gemv_CPP, qkv_c11_gemv_CUDA, ["qkv_c11_gemv_launch"])

qkv_c11_gemv_NRT, qkv_c11_gemv_S, qkv_c11_gemv_NW, qkv_c11_gemv_KU, qkv_c11_gemv_HB = 144, 2, 8, 8, 144
qkv_c11_gemv_G = qkv_c11_gemv_NRT * qkv_c11_gemv_S * qkv_c11_gemv_NW


def qkv_c11_gemv_pack(w):
    """c11: stream-ordered data (escapes stored as code 0 = W0) + per-CTA escape blobs; proved exact."""
    v = units(w, dtype=torch.int64)
    R, C = v.shape[:2]
    dev = v.device
    data, base, inwin = c11_bytes(v)
    nc = R * qkv_c11_gemv_S
    # escapes -> per-CTA blobs, grouped by (warp, row pair g = row & 7)
    er, ec, row, kc, ev = c11_escapes(v, inwin)
    cta = (ec // (qkv_c11_gemv_NW * qkv_c11_gemv_KU)) * R + er
    warp = (ec // qkv_c11_gemv_KU) % qkv_c11_gemv_NW
    kl = (ec % qkv_c11_gemv_KU) * 64 + kc
    blob, ne = c11_blob(
        cta * 64 + warp * 8 + (row & 7), ev | kl << 16 | row << 25, nc, 64, qkv_c11_gemv_HB, "qkv_c11_gemv"
    )
    # exactness proof: escaped slots read W0; with the blob decoded back == W
    val = c11_unpack(data, base)
    if not bool((val[~inwin] == base << 8).all()):
        raise RuntimeError("qkv_c11_gemv: escaped slots do not decode to W0")
    cta_e, grp, erow, ekl, wv = c11_blob_entries(blob, 64, qkv_c11_gemv_HB, ne, int((~inwin).sum()), "qkv_c11_gemv")
    c11_restore(
        val, cta_e % R, ((cta_e // R) * qkv_c11_gemv_NW + grp // 8) * qkv_c11_gemv_KU + ekl // 64, erow, ekl % 64, wv
    )
    if not torch.equal(val, v):
        raise RuntimeError("qkv_c11_gemv: pack is not exact")
    g = torch.arange(qkv_c11_gemv_G, device=dev)
    rt_g, ch_g = (
        (g // qkv_c11_gemv_NW) % R,
        ((g // (qkv_c11_gemv_NW * R)) * qkv_c11_gemv_NW + g % qkv_c11_gemv_NW) * qkv_c11_gemv_KU,
    )
    flat = data.view(R * C, 1408)
    wp = torch.cat([flat[rt_g * C + ch_g + si].reshape(-1) for si in range(qkv_c11_gemv_KU)]).contiguous()
    return {"wp": wp, "blob": blob.contiguous(), "blob_bytes": blob.shape[1] * 4, "t0": c11_table(base)}


def qkv_c11_gemv_run(state, x, out):
    rc = state["ext"].qkv_c11_gemv_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["blob"].data_ptr(),
        state["t0"],
        state["blob_bytes"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("qkv_c11_gemv launch", rc)
    return out


def qkv_c11_gemv_verify(state, w):
    """Every column as a one-hot input must reproduce W exactly; random inputs within a quarter of the tolerance."""
    n, k = w.shape
    onehot(lambda x, out: qkv_c11_gemv_run(state, x, out), w, 1, "qkv_c11_gemv")
    # not verify.random_rows: its last row is the spike (at m = 1 no random row)
    gen = torch.Generator(device=w.device).manual_seed(11)
    x = torch.randn((1, k), generator=gen, device=w.device).to(torch.bfloat16)
    out = qkv_c11_gemv_run(state, x, torch.empty(1, n, dtype=torch.bfloat16, device=w.device))
    ref = x.double() @ w.double().T
    err = float((out.double() - ref).norm() / ref.norm())
    if err > REL_TOL or not bool(torch.isfinite(out.float()).all()):
        raise RuntimeError(f"qkv_c11_gemv verify: random rel err {err:.5f}")


def qkv_c11_gemv_prepare(weights):
    w = weights["qkv_gate"]
    if w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("qkv_c11_gemv: needs the qkv_gate weight as CUDA bf16 [2304, 8192]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = qkv_c11_gemv_pack(w)
        state["ext"] = qkv_c11_gemv_ext
        qkv_c11_gemv_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


def qkv_c11_gemv_kernel_fn(data, state):
    x = data["x"]
    if x.shape != (1, 8192) or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise RuntimeError("qkv_c11_gemv: needs x as contiguous bf16 [1, 8192], 16-byte aligned")
    return qkv_c11_gemv_run(state, x, torch.empty((1, 2304), device=x.device, dtype=torch.bfloat16))


# ==== qkv_c12_gemv: m=2-8 qkv_gate ====
# m = 1-8 qkv_gate: out bf16 [m, 2304] = x @ W.T, W bf16 [2304, 8192] held in c12, a lossless 12-bit format.
#
# c12 (muse_kernels.formats.c12): low byte, sign and a 3-bit offset in an 8-wide exponent window, with XOR escapes
# patched
# into the A registers from per-warp lists (one entry per lane, found by one ballot per chunk). Grid: 144 row tiles x 4
# K
# quarters as clusters of 4 CTAs x 4 warps (one wave), one 16 x 512 tile per warp whose 8 chunks are contiguous in the
# stream (power-of-two strides camp DRAM partitions), two chunks in flight pinned by a never-taken clock branch,
# byte-permute decode into mma.sync A fragments, two accumulator chains. Split-K: each rank owns a quarter of the
# outputs
# and receives the others' FP32 partials by st.async; one warp tree-reduces them. Bound by the weight stream. Prepare
# proves the format exact (CPU decode) and checks random inputs at m = 2 and 7 on the GPU. m < 8 runs in the first m
# rows
# of a persistent [8, 8192] input, so a state serves one stream at a time.
#
# Adapted from v18: its qkv8 route (c12 packing, escape lists, register-direct GEMV, cluster split-K).

qkv_c12_gemv_CUDA = (
    r"""// m = 8 qkv_gate: out bf16 [8, 2304] = x bf16 [8, 8192] @ W.T, W bf16 [2304, 8192] in the
// lossless c12 format. Adapted from v18: its qkv8 GEMV.
"""
    + CUH_PTX
    + CUH_C12
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + r"""

// c12 decode 5: the masked high byte + T0 (base in both high bytes) is sign | exponent.
MUSE_DEV void dec_add_masked(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
  a[0] = prmt(L0, C, 0x5140u);
  a[1] = prmt(L0, C, 0x7362u);
  a[2] = prmt(L1, hi, 0x5140u);
  a[3] = prmt(L1, hi, 0x7362u);
#pragma unroll
  for (int q = 0; q < 4; ++q) a[q] = (a[q] & 0x87ff87ffu) + T0;
}
MUSE_DEV void decode_add_masked(const int4 (&w)[3], uint32_t (&A)[16], uint32_t T0) {
  dec_add_masked(w[0].x, w[0].y, w[2].x, T0, A + 0);
  dec_add_masked(w[0].z, w[0].w, w[2].y, T0, A + 4);
  dec_add_masked(w[1].x, w[1].y, w[2].z, T0, A + 8);
  dec_add_masked(w[1].z, w[1].w, w[2].w, T0, A + 12);
}
template <int CN, int CK, int WK, int KU, int S>
__global__ void __launch_bounds__(WK * 32, 5)
    qkv_c12_gemv_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                        __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, uint32_t T0) {
  constexpr int m = 8, N = CN, K = CK, NL = 3, NW = WK, GX = CN / 16, CH = NL * 32;
  constexpr int OWN = 32 / S, P = S * WK, H = 32 / OWN;
  static_assert(S * WK * KU * 64 == K && KU % 2 == 0 && 32 % S == 0 && P % H == 0, "geometry");
  extern __shared__ __align__(16) float4 recv[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bx = blockIdx.x, by = blockIdx.y;
  const int gw = (by * GX + bx) * NW + warp;
  const uint32_t bar = smem_u32(&s_bar);
  const int4* wq = wp + lane + (size_t)CH * gw * KU;
  const __nv_bfloat16* x0 = x + (size_t)(by * WK + warp) * KU * 64 + (lane & 3) * 16 + (size_t)(lane >> 2) * K;
  int4 w[2][NL];
  uint4 xv[2][2];
  auto load = [&](int slot, int c) {
#pragma unroll
    for (int l = 0; l < NL; ++l) w[slot][l] = ldw(wq + (size_t)c * CH + l * 32);
    xv[slot][0] = ldx(x0 + c * 64);
    xv[slot][1] = ldx(x0 + c * 64 + 8);
  };
  load(0, 0);
  load(1, 1);
  const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);
  order_point(m, out);
  const uint32_t rank = cluster_ctarank();
  if (tid == 0) mbarrier_init(bar, 1);
  __syncthreads();
  if (tid == 0) {
    mbarrier_arrive_expect_tx(bar, (uint32_t)((S - 1) * NW * 512 / S));
    fence_mbarrier_init();
  }
  cluster_arrive_relaxed();
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int i = 0; i < KU; i += 2) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int c = i + s;
      uint32_t A[16];
      decode_add_masked(w[s], A, T0);
      const uint32_t b[8] = {xv[s][0].x, xv[s][0].y, xv[s][0].z, xv[s][0].w,
                             xv[s][1].x, xv[s][1].y, xv[s][1].z, xv[s][1].w};
      if (c + 2 < KU) load(s, c + 2);
      order_point(m, out);
      // Ballot: one chunk's escape broadcasts are independent, not a chain.
      uint32_t mk = __ballot_sync(0xffffffffu, (my_e >> 18) == (uint32_t)c);
      while (mk) {
        const int k = __ffs(mk) - 1;
        mk &= mk - 1;
        const uint32_t ent = __shfl_sync(0xffffffffu, my_e, k);
        if (lane == (int)((ent >> 13) & 31u)) patch(A, ent);
      }
      mma(acc, A + 0, b[0], b[1]);
      mma(acc2, A + 4, b[2], b[3]);
      mma(acc, A + 8, b[4], b[5]);
      mma(acc2, A + 12, b[6], b[7]);
    }
  }
  // Slot idx = t * 8 + g (token pair t, row g); rank r owns [r * OWN, (r + 1) * OWN).
  cluster_wait();
  {
    const int idx = (lane & 3) * 8 + (lane >> 2), owner = idx / OWN;
    float4* dst = recv + (size_t)((int)rank * WK + warp) * OWN + idx % OWN;
    const float4 v = make_float4(acc[0] + acc2[0], acc[1] + acc2[1], acc[2] + acc2[2], acc[3] + acc2[3]);
    if (rank == (uint32_t)owner)
      *dst = v;
    else
      st_async4(mapa(smem_u32(dst), owner), v, mapa(bar, owner));
  }
  __syncthreads();
  if (warp) return;
  const int sl = lane % OWN, h = lane / OWN;
  mbarrier_wait_bounded(bar);
  float4 v = recv[h * OWN + sl];
#pragma unroll
  for (int p = 1; p < P / H; ++p) add4(v, recv[(h + p * H) * OWN + sl]);
#pragma unroll
  for (int o = OWN; o < 32; o <<= 1) add4(v, shfl_xor4(v, o));
  if (h == 0) {
    const int idx = (int)rank * OWN + sl, g = idx & 7, t = idx >> 3, r0 = bx * 16 + g;
    out[(size_t)(2 * t) * N + r0] = __float2bfloat16_rn(v.x);
    out[(size_t)(2 * t + 1) * N + r0] = __float2bfloat16_rn(v.y);
    out[(size_t)(2 * t) * N + r0 + 8] = __float2bfloat16_rn(v.z);
    out[(size_t)(2 * t + 1) * N + r0 + 8] = __float2bfloat16_rn(v.w);
  }
}

int qkv_c12_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t01, int64_t stream) {
  constexpr int CN = 2304, WK = 4, KU = 8, S = 4;
  auto kern = qkv_c12_gemv_kernel<CN, 8192, WK, KU, S>;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(CN / 16, S, 1);
  lc.blockDim = dim3(WK * 32, 1, 1);
  lc.dynamicSmemBytes = (size_t)WK * 512;
  lc.stream = (cudaStream_t)stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = S;
  at[0].val.clusterDim.z = 1;
  lc.attrs = at;
  lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), (uint32_t)t01);
  return (int)cudaGetLastError();
}
"""
)

qkv_c12_gemv_SHAPES = {(m, "qkv_gate") for m in range(1, 9)}
qkv_c12_gemv_M, qkv_c12_gemv_N, qkv_c12_gemv_K = 8, 2304, 8192
qkv_c12_gemv_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int qkv_c12_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t01, int64_t stream);\n"
)
qkv_c12_gemv_ext = build("qkv_c12_gemv", qkv_c12_gemv_CPP, qkv_c12_gemv_CUDA, ["qkv_c12_gemv_launch"])


def qkv_c12_gemv_pack(w):
    """c12 (decode 5) proved exact in pack_format; stream ordered [warp][chunk], per-warp escape lists."""
    pk = pack_format(w, 1, 0, **DECODE[5])
    wp, lists = stream(pk["data"], pk["esc"], rt=1, wr=1, wk=4, ku=8, s=4, warp_major=True)
    return {"wp": wp, "esc": lists, "t01": pk["t01"]}


def qkv_c12_gemv_run(state, x, out):
    rc = state["ext"].qkv_c12_gemv_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        state["t01"],
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    check_launch("qkv_c12_gemv launch", rc)
    return out


def qkv_c12_gemv_run_padded(state, x):
    """m < M: run on the state's M-row input holding x in its first m rows; return those rows."""
    m = x.shape[0]
    state["xpad"][:m].copy_(x)
    out = torch.empty((qkv_c12_gemv_M, qkv_c12_gemv_N), dtype=torch.bfloat16, device=x.device)
    return qkv_c12_gemv_run(state, state["xpad"], out)[:m]


def qkv_c12_gemv_prepare(weights):
    w = weights["qkv_gate"]
    if w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("qkv_c12_gemv: needs the qkv_gate weight as CUDA bf16 [2304, 8192]")
    with torch.cuda.device(w.device):
        state = qkv_c12_gemv_pack(w)
        state["ext"] = qkv_c12_gemv_ext
        qkv_c12_gemv_run(
            state,
            torch.zeros((8, 8192), dtype=torch.bfloat16, device=w.device),
            torch.empty((8, 2304), dtype=torch.bfloat16, device=w.device),
        )  # warm-up: the kernel loads before timing
        state["xpad"] = torch.zeros((qkv_c12_gemv_M, qkv_c12_gemv_K), dtype=torch.bfloat16, device=w.device)
        # m = 2 and 7 through the padded input
        random_rows(lambda x, out: out.copy_(qkv_c12_gemv_run_padded(state, x)), w, (2, 7), "qkv_c12_gemv")
        torch.cuda.synchronize(w.device)
    return state


def qkv_c12_gemv_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "qkv_gate") not in qkv_c12_gemv_SHAPES
        or x.shape[1] != qkv_c12_gemv_K
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("qkv_c12_gemv: needs x as contiguous bf16 [1 to 8, 8192], 16-byte aligned")
    if x.shape[0] < qkv_c12_gemv_M:
        return qkv_c12_gemv_run_padded(state, x)
    return qkv_c12_gemv_run(state, x, torch.empty((8, 2304), device=x.device, dtype=torch.bfloat16))


# ==== qkv_c12_gemv_or_regring: m=9-16 qkv_gate ====
# m = 1-16 qkv_gate: out bf16 [m, 2304] = x @ W.T, W bf16 [2304, 8192] held in c12, a lossless 12-bit format.
#
# c12 stores each weight as its low byte plus a 4-bit code (sign, 3-bit offset into the matrix's most populated
# 8-exponent window); out-of-window weights are XOR patches from a per-warp escape list. The window base is rounded up
# to a multiple of 8 so the decode is one LOP3 (base | offset) per half and two byte permutes per register; every
# decoded weight is then the true one times 4^(rounded - base), exactly, undone by one FP32 multiply at the store. The
# kernel: 144 row tiles x 4 K quarters as clusters of 4 CTAs x 4 warps (5 CTAs per SM, one wave), one 16-row tile x 8
# chunks of 64 k per warp, fully unrolled over 3-slot W / x register rings: chunks 0 and 1 load at entry, chunk c + 2's
# W as soon as chunk c has landed and its x after chunk c's MMAs (pinned there by fake data dependencies on a run-time
# zero and never-taken clock branches), so about two chunks stay in flight. Decode, escape patches (the per-warp list is
# sorted by chunk and k16 quarter) and mma.sync are fused per k16 quarter, which keeps 4 A registers live and frees the
# registers the ring needs. FP32 split-K partials are pushed to their owner rank with st.async and warp 0 of the owner
# tree-reduces them (independent loads, then xor shuffles). The kernel is bound by the weight stream. Prepare proves
# the format exact (CPU decode) and checks every one-hot column and random rows on the GPU.
#
# m < 16: x is copied into the first m rows of a persistent [16, 8192] input (its other rows feed only their own
# output rows), the kernel runs on it unchanged and the first m output rows are returned; a state therefore serves
# one stream at a time.
#
# Adapted from v18: its c12 packing, escape lists and register-direct GEMV with cluster split-K.

qkv_c12_gemv_or_regring_CUDA = (
    r"""// m = 16 qkv_gate: out bf16 [16, 2304] = x bf16 [16, 8192] @ W.T, W bf16 [2304,
// 8192] in the lossless c12 format. Adapted from v18: its c12 GEMV.
"""
    + CUH_PTX
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + CUH_MMA_STORE
    + r"""

// One warp: one 16-row tile x KU chunks of 64 k (c12, 1536 B each), m = 16 (two n8 MMA tiles), 3-slot W / x register
// rings, fully unrolled. Chunks 0 + 1 issue at entry; chunk c + 2's W loads issue the moment chunk c has landed (their
// offset is chunk c's first word AND a run-time zero, so they cannot move above that landing), its x loads after
// MMA(c) (offset from the accumulator, so ptxas cannot hoist them and raise the register pressure). Decode and MMA are
// fused per k16 quarter (4 live A registers). Split-K over the S CTAs of a cluster (rank r owns 1/S of the outputs;
// FP32 partials pushed with st.async) and the WK warps of a CTA; warp 0 of each owner tree-reduces its slots.
// 5 CTAs per SM (96 registers) keep the 576-CTA grid in one wave; measured on H200, a 4th ring slot spills.
template <int CN, int CK, int WK, int KU, int S>
__global__ void __launch_bounds__(WK * 32, 5)
    qkv_c12_gemv_or_regring_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                   __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, uint32_t T0,
                                   float osc, int om) {
  // om = 16 at run time: only the order points and the fake dependencies read it (a compile-time m lets ptxas delete
  // them).
  constexpr int N = CN, K = CK, NL = 3, NW = WK, GX = CN / 16, CH = NL * 32, G = GX * S * NW;
  constexpr int NI = 64, OWN = NI / S, P = S * WK, H = 32 / OWN;
  constexpr size_t SS = (size_t)G * CH;
  static_assert(S * WK * KU * 64 == K && NI % S == 0 && OWN <= 32 && P % H == 0, "geometry");
  extern __shared__ __align__(16) float4 recv[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bx = blockIdx.x, by = blockIdx.y;
  const int gw = (by * GX + bx) * NW + warp;
  const uint32_t bar = smem_u32(&s_bar);
  const int4* wq = wp + lane + (size_t)CH * gw;
  const __nv_bfloat16* x0 = x + (size_t)(by * WK + warp) * KU * 64 + (lane & 3) * 16 + (size_t)(lane >> 2) * K;
  const uint32_t zm = (uint32_t)(om >> 5);  // 0 at run time
  int4 w[3][NL];
  uint4 xv[3][2][2];
  auto loadw = [&](int c, uint32_t dep) {
#pragma unroll
    for (int l = 0; l < NL; ++l) w[c % 3][l] = ldw(wq + (size_t)c * SS + l * 32 + dep);
  };
  auto loadx = [&](int c, uint32_t dep) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      xv[c % 3][n][0] = ldx(x0 + (size_t)n * 8 * K + c * 64 + dep);
      xv[c % 3][n][1] = ldx(x0 + (size_t)n * 8 * K + c * 64 + 8 + dep);
    }
  };
  loadw(0, 0);
  loadx(0, 0);
  loadw(1, 0);
  loadx(1, 0);
  const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);
  order_point(om, out);
  const uint32_t rank = cluster_ctarank();
  if (tid == 0) mbarrier_init(bar, 1);
  __syncthreads();
  if (tid == 0) {
    mbarrier_arrive_expect_tx(bar, (uint32_t)((S - 1) * NW * OWN * 16));
    fence_mbarrier_init();
  }
  cluster_arrive_relaxed();
  float acc[2][4];
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
#pragma unroll
  for (int c = 0; c < KU; ++c) {
    if (c + 2 < KU) {  // W of chunk c + 2 as soon as chunk c has landed (before its decode)
      loadw(c + 2, (uint32_t)w[c % 3][0].x & zm);
      order_point(om, out);
    }
    const int4(&u)[NL] = w[c % 3];
    const uint4(&xc)[2][2] = xv[c % 3];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t L0 = q < 2 ? (q == 0 ? u[0].x : u[0].z) : (q == 2 ? u[1].x : u[1].z);
      const uint32_t L1 = q < 2 ? (q == 0 ? u[0].y : u[0].w) : (q == 2 ? u[1].y : u[1].w);
      const uint32_t C = q == 0 ? u[2].x : q == 1 ? u[2].y : q == 2 ? u[2].z : u[2].w;
      // 8 weights: low bytes in L0 (values 0-3) and L1 (4-7), 3-bit offsets + signs in C; T0's bytes are the window
      // base rounded up to a multiple of 8, so base + d is base | d (one LOP3 per half)
      uint32_t rot;
      asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(C));
      const uint32_t lh = (C & 0x87878787u) | T0, hh = (rot & 0x87878787u) | T0;
      uint32_t a0 = prmt(L0, lh, 0x5140u), a1 = prmt(L0, lh, 0x7362u);
      uint32_t a2 = prmt(L1, hh, 0x5140u), a3 = prmt(L1, hh, 0x7362u);
      // Escapes of chunk c, quarter q (entry: chunk << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the
      // high byte's exponent bits; register = quarter * 4 + A index): the list is sorted by (chunk, quarter), so a
      // cursor walks it once
      if ((nxt >> 18) * 4 + ((nxt >> 10) & 3u) == (uint32_t)(c * 4 + q)) {
        do {
          const uint32_t reg = (nxt >> 8) & 3u;
          const uint32_t xr = lane == (int)((nxt >> 13) & 31u) ? (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16) : 0u;
          a0 ^= reg == 0 ? xr : 0u;
          a1 ^= reg == 1 ? xr : 0u;
          a2 ^= reg == 2 ? xr : 0u;
          a3 ^= reg == 3 ? xr : 0u;
          ++ep;
          nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
        } while ((nxt >> 18) * 4 + ((nxt >> 10) & 3u) == (uint32_t)(c * 4 + q));
      }
      const uint32_t A[4] = {a0, a1, a2, a3};
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const uint4 v = xc[n][q >> 1];
        mma(acc[n], A, (q & 1) ? v.z : v.x, (q & 1) ? v.w : v.y);
      }
    }
    if (c + 2 < KU) {  // x of chunk c + 2 after MMA(c) (offset from the accumulator: ptxas cannot hoist it)
      loadx(c + 2, __float_as_uint(acc[1][3]) & zm);
      order_point(om, out);
    }
  }
  // Slot idx = n * 32 + lane; rank r owns [r * OWN, (r + 1) * OWN); partial p = source rank * WK + warp.
  cluster_wait();
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int idx = n * 32 + lane, owner = idx / OWN;
    float4* dst = recv + (size_t)((int)rank * WK + warp) * OWN + idx % OWN;
    const float4 v = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
    if (rank == (uint32_t)owner)
      *dst = v;
    else
      st_async4(mapa(smem_u32(dst), owner), v, mapa(bar, owner));
  }
  __syncthreads();
  // Warp 0: lane (h, sl) sums partials h, h + H, ... of slot sl (independent loads), then xor-shuffles over h.
  if (warp == 0) {
    const int sl = lane % OWN, h = lane / OWN;
    mbarrier_wait_bounded(bar);
    float4 v = recv[h * OWN + sl];
#pragma unroll
    for (int p = 1; p < P / H; ++p) add4(v, recv[(h + p * H) * OWN + sl]);
#pragma unroll
    for (int o = OWN; o < 32; o <<= 1) add4(v, shfl_xor4(v, o));
    if (h == 0) mma_store_bf16(out, N, bx, (int)rank * OWN + sl, v, osc);
  }
}

// Grid 144 row tiles x 4 K quarters, clusters (1, 4), 4 warps per CTA x 8 chunks (measured on H200: clusters of 8
// CTAs x 2 warps need a second wave).
int qkv_c12_gemv_or_regring_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t0, double osc,
                                   int64_t stream) {
  constexpr int CN = 2304, WK = 4, S = 4;
  auto kern = qkv_c12_gemv_or_regring_kernel<CN, 8192, WK, 8, S>;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(CN / 16, S, 1);
  lc.blockDim = dim3(WK * 32, 1, 1);
  lc.dynamicSmemBytes = (size_t)WK * 64 * 16;
  lc.stream = (cudaStream_t)stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = S;
  at[0].val.clusterDim.z = 1;
  lc.attrs = at;
  lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), (uint32_t)t0,
                     (float)osc, 16);
  return (int)cudaGetLastError();
}
"""
)

qkv_c12_gemv_or_regring_SHAPES = {(m, "qkv_gate") for m in range(1, 17)}
qkv_c12_gemv_or_regring_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int qkv_c12_gemv_or_regring_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t0, "
    "double osc, int64_t stream);\n"
)
qkv_c12_gemv_or_regring_ext = build(
    "qkv_c12_gemv_or_regring",
    qkv_c12_gemv_or_regring_CPP,
    qkv_c12_gemv_or_regring_CUDA,
    ["qkv_c12_gemv_or_regring_launch"],
)

# grid (N / 16, S), cluster (1, S), WK warps per CTA, KU chunks per warp
qkv_c12_gemv_or_regring_M, qkv_c12_gemv_or_regring_N, qkv_c12_gemv_or_regring_K = 16, 2304, 8192
qkv_c12_gemv_or_regring_WK, qkv_c12_gemv_or_regring_KU, qkv_c12_gemv_or_regring_S = 4, 8, 4


def qkv_c12_gemv_or_regring_pack(w):
    """c12 with the OR-decode's rounded window, proved exact, in the kernel's stream order and escape lists."""
    data, base, bp, target, esc = c12_scaled_bytes(units(w), "paired_rot", "up")
    if not torch.equal(c12_unpack(data, bp, esc, "paired_rot"), target):
        raise RuntimeError("qkv_c12_gemv_or_regring: c12 packing is not exact")
    wp, _ = stream(
        data, None, wk=qkv_c12_gemv_or_regring_WK, ku=qkv_c12_gemv_or_regring_KU, s=qkv_c12_gemv_or_regring_S
    )
    return {
        "wp": wp,
        "esc": qkv_c12_gemv_or_regring_esc_lists(esc, qkv_c12_gemv_or_regring_N // 16),
        "t0": decode_table(bp, "or_bytes"),
        "osc": 2.0 ** (-2 * (bp - base)),
    }


def qkv_c12_gemv_or_regring_esc_lists(esc, R):
    """Per-warp escape lists (32 entries, -1 padded) sorted by (chunk, k16 quarter): the kernel patches each quarter
    right after decoding it, with one cursor over the list. Entry: chunk << 18 | lane << 13 | register << 8 |
    half << 7 | xor7 (register = value // 2; its quarter is register // 4)."""
    er, ec, el, ev, x7 = esc
    G = R * qkv_c12_gemv_or_regring_S * qkv_c12_gemv_or_regring_WK
    lists = torch.full((G, 32), -1, dtype=torch.int32, device=er.device)
    if not er.numel():
        return lists
    g = ((ec // (qkv_c12_gemv_or_regring_WK * qkv_c12_gemv_or_regring_KU)) * R + er) * qkv_c12_gemv_or_regring_WK
    g = g + (ec % (qkv_c12_gemv_or_regring_WK * qkv_c12_gemv_or_regring_KU)) // qkv_c12_gemv_or_regring_KU
    seq = ec % qkv_c12_gemv_or_regring_KU
    if int(torch.bincount(g, minlength=G).max()) > 32:
        raise RuntimeError("qkv_c12_gemv_or_regring: a warp has more than 32 escapes")
    order = torch.argsort(g * (1 << 16) + seq * 4 + ev // 8)
    g_s = g[order]
    rank = torch.arange(len(g_s), device=er.device) - torch.searchsorted(g_s, g_s)
    entry = (
        seq[order].long() << 18
        | el[order].long() << 13
        | (ev[order] // 2).long() << 8
        | (ev[order] % 2).long() << 7
        | x7[order].long()
    )
    lists[g_s, rank] = to_i32(entry)
    return lists


def qkv_c12_gemv_or_regring_run(state, x, out):
    rc = state["ext"].qkv_c12_gemv_or_regring_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        state["t0"],
        state["osc"],
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    check_launch("qkv_c12_gemv_or_regring launch", rc)
    return out


def qkv_c12_gemv_or_regring_run_padded(state, x):
    """m < M: x into the first m rows of the state's M-row input, the tuned launch, the first m output rows."""
    m = x.shape[0]
    state["xpad"][:m].copy_(x)
    out = torch.empty((qkv_c12_gemv_or_regring_M, qkv_c12_gemv_or_regring_N), dtype=torch.bfloat16, device=x.device)
    return qkv_c12_gemv_or_regring_run(state, state["xpad"], out)[:m]


def qkv_c12_gemv_or_regring_verify(state, w):
    """One-hot over every column (16 per launch, exact), then three random inputs with a spike row against an FP64
    reference at a quarter of the judge's tolerances, and m = 9 and 15 through the padded input."""
    launch = lambda x, out: qkv_c12_gemv_or_regring_run(state, x, out)
    onehot(launch, w, 16, "qkv_c12_gemv_or_regring")
    random_rows(launch, w, (16, 16, 16), "qkv_c12_gemv_or_regring")
    random_rows(
        lambda x, out: out.copy_(qkv_c12_gemv_or_regring_run_padded(state, x)), w, (9, 15), "qkv_c12_gemv_or_regring"
    )


def qkv_c12_gemv_or_regring_prepare(weights):
    w = weights["qkv_gate"]
    if w.shape != (qkv_c12_gemv_or_regring_N, qkv_c12_gemv_or_regring_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("qkv_c12_gemv_or_regring: needs the qkv_gate weight as CUDA bf16 [2304, 8192]")
    with torch.cuda.device(w.device):
        state = qkv_c12_gemv_or_regring_pack(w)
        state["ext"] = qkv_c12_gemv_or_regring_ext
        state["xpad"] = torch.zeros(
            (qkv_c12_gemv_or_regring_M, qkv_c12_gemv_or_regring_K), dtype=torch.bfloat16, device=w.device
        )
        qkv_c12_gemv_or_regring_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


def qkv_c12_gemv_or_regring_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "qkv_gate") not in qkv_c12_gemv_or_regring_SHAPES
        or x.shape[1] != qkv_c12_gemv_or_regring_K
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise RuntimeError("qkv_c12_gemv_or_regring: needs x as contiguous bf16 [1 to 16, 8192]")
    if x.shape[0] < qkv_c12_gemv_or_regring_M:
        return qkv_c12_gemv_or_regring_run_padded(state, x)
    return qkv_c12_gemv_or_regring_run(
        state, x, torch.empty((16, qkv_c12_gemv_or_regring_N), device=x.device, dtype=torch.bfloat16)
    )


# ==== qkv_c12_gemm: m=17-32 qkv_gate ====
# m = 1-32 qkv_gate: out bf16 [m, 2304] = x @ W.T, W bf16 [2304, 8192] held in c12, a lossless 12-bit format.
#
# c12 (muse_kernels.formats.c12, unit layout 5 = m64nNk16 wgmma A fragments): low byte, sign and a 3-bit offset in an
# 8-wide exponent window, with XOR escapes from per-thread lists. Swap-AB (out.T = W x.T): 36 row blocks of 64 x K split
# 3, a cluster of 3 CTAs per row block (108 CTAs, one per SM). A producer warpgroup streams W by bulk copies through a
# 12 x 6 KB ring (L2 evict_first) and x by 2D TMA through a 20 x 4 KB SW128 ring (evict_last), each issuing a full ring
# before the CTA barrier; 4 math warpgroups take alternate k64 stages, decode by LOP3 + IADD + PRMT into wgmma A
# registers
# (x the smem B operand) and accumulate in FP32. Combine: warpgroups 1-3 hand partials to warpgroup 0 through shared
# memory, which st.async-pushes each slot another rank owns into that rank's receive buffer; the owner waits on its own
# mbarrier (exactly its bytes), sums the 3 ranks in a fixed order and stores BF16, with no cluster barrier after the
# mainloop. Prepare proves the packed buffers exact (CPU decode of the kernel's arithmetic) and checks one-hot rows over
# every k and random rows on the GPU. m < 32: x's tensor map has m rows (TMA zero-fills the rest).
#
# Adapted from chenwainuo/okc: its "rq" kernel (12-bit pack, decode, swap-AB register-A wgmma, producer).

qkv_c12_gemm_CUDA = (
    r"""// m = 32 qkv_gate: out bf16 [32, 2304] = x bf16 [32, 8192] @ W.T, W bf16 [2304, 8192] in the
// lossless c12 format. Adapted from chenwainuo/okc: its c12 format, decode and register-A wgmma mainloop.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
"""
    + CUH_PTX
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + r"""
// x's ring is the deeper one: each warpgroup holds its x slot until its next step.
constexpr int N = 2304, K = 8192, M = 32, NB = 36, KC = 128, KS = 3, STW = 12, STX = 20, NWG = 4;
constexpr int NT = 128 * (NWG + 1), PW = 4 * NWG;  // threads; first producer warp
constexpr int XB = 4096, WB = 6144;                // per k64 stage: x tile 32 tok x 64 k (SW128), W 64 rows x 64 k c12
constexpr int RW = 44;                             // receive buffer row: thread slots per (source, chunk), >= 43 owned
constexpr int SMEM = 1024 + STX * XB + STW * WB + 8192 * NWG + 16 * (STW + STX) + 16;
static_assert(KC / KS > STX && KC / KS > STW, "one ring of loads before the CTA barrier");
static_assert((KS - 1) * 4 * RW * 16 <= 8192 && 128 / KS + 1 <= RW, "receive buffer");

struct GemmParams {
  const uint8_t* W;     // packed [NB 64-row blocks][KC][4 tiles][1536]
  const uint32_t* esc;  // per-thread escape lists [KS][NB][NWG WGs][4 warps][32 lanes][cap], sentinel ~0 terminated
  __nv_bfloat16* out;   // [M][N]
  int cap;
  uint32_t Tb;  // window base byte x 0x01010101
};

__global__ void __cluster_dims__(1, KS, 1) __launch_bounds__(NT, 1)
    qkv_c12_gemm_kernel(const GemmParams p, const __grid_constant__ CUtensorMap tx) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STX * XB, slabA = wring + STW * WB, recv = slabA + 8192 * (NWG - 1),
                 bars = recv + 8192;
  const uint32_t wfull = bars, wempty = bars + 8 * STW, xempty = bars + 16 * STW, xfull = bars + 16 * STW + 8 * STX,
                 rbar = bars + 16 * (STW + STX);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y;  // cluster (1, KS, 1): cluster rank == ks
  const int s0 = ks * KC / KS, KCS = (ks + 1) * KC / KS - s0;
  const int g = (warp >> 2) % NWG, w = warp & 3;
  const int tlo = ks * 128 / KS, thi = (ks + 1) * 128 / KS;  // thread slots of the 64 x 32 tile this rank owns
  const uint32_t* el = p.esc + (size_t)(((((ks * NB + nb) * NWG + g) * 4 + w) * 32 + lane)) * p.cap;
  const uint8_t* const wsrc = p.W + ((size_t)nb * KC + s0) * WB;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < PW) E = lde4(el);
  // One ring of loads before the CTA barrier (no empty-slot wait before the ring wraps).
  uint64_t wpol = 0, xpol = 0;
  if (tid == PW * 32) {
    for (int i = 0; i < STW; i++) {
      mbarrier_init(wfull + 8 * i, 1);
      mbarrier_init(wempty + 8 * i, 4);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(wpol));
    for (int s = 0; s < STW; s++) {
      mbarrier_arrive_expect_tx(wfull + 8 * s, WB);
      bulk_load(wring + s * WB, wsrc + (size_t)s * WB, WB, wfull + 8 * s, wpol);
    }
  } else if (tid == (PW + 1) * 32) {
    asm volatile("prefetch.tensormap [%0];\n" ::"l"((unsigned long long)&tx) : "memory");
    for (int i = 0; i < STX; i++) {
      mbarrier_init(xfull + 8 * i, 1);
      mbarrier_init(xempty + 8 * i, 4);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xpol));
    for (int s = 0; s < STX; s++) {
      mbarrier_arrive_expect_tx(xfull + 8 * s, XB);
      tma_2d(xring + s * XB, &tx, (s0 + s) * 64, 0, xfull + 8 * s, xpol);
    }
  } else if (tid == 0) {
    mbarrier_init(rbar, 1);
    // the other ranks' st.async bytes complete this phase
    mbarrier_arrive_expect_tx(rbar, (uint32_t)((KS - 1) * (thi - tlo) * 64));
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();  // waited on before the st.async
  if (warp >= PW) {          // producer WG: W lane (warp PW), x lane (warp PW + 1)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0) {
      int slot = 0, r = 1;
      for (int s = STW; s < KCS; s++) {
        mbar_wait_cta(wempty + 8 * slot, (r & 1) ^ 1);
        mbarrier_arrive_expect_tx(wfull + 8 * slot, WB);
        bulk_load(wring + slot * WB, wsrc + (size_t)s * WB, WB, wfull + 8 * slot, wpol);
        if (++slot == STW) {
          slot = 0;
          r++;
        }
      }
    } else if (warp == PW + 1 && lane == 0) {
      int slot = 0, r = 1;
      for (int s = STX; s < KCS; s++) {
        mbar_wait_cta(xempty + 8 * slot, (r & 1) ^ 1);
        mbarrier_arrive_expect_tx(xfull + 8 * slot, XB);
        tma_2d(xring + slot * XB, &tx, (s0 + s) * 64, 0, xfull + 8 * slot, xpol);
        if (++slot == STX) {
          slot = 0;
          r++;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n");
  uint32_t hs = E.x >> 17;
  int ek = 0;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + w * 1536 + lane * 16;
  const uint64_t xd0 = sw128_desc_lbo1(xring);
  float D[16];
#pragma unroll
  for (int i = 0; i < 16; i++) D[i] = 0.f;
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Q0, Q1, Q2;
  auto ldr = [&](int s) {  // W slot released once its 48 B per lane are in registers
    const int slot = s % STW;
    mbar_wait_cta(wfull + 8 * slot, (s / STW) & 1);
    const uint32_t a = wl + slot * WB;
    Q0 = lds128(a);
    Q1 = lds128(a + 512);
    Q2 = lds128(a + 1024);
    // the generic W reads before the slot's async refill
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(wempty + 8 * slot);
  };
  auto dec = [&](int s, uint32_t(&A)[16]) {
    uint32_t H[8];
    hi8(Q2, Tb, H);
    while (__any_sync(0xffffffffu, hs == (uint32_t)s)) {
      if (hs == (uint32_t)s) {
        xor8(H, E.x);
        E.x = E.y;
        E.y = E.z;
        E.z = E.w;
        E.w = ~0u;
        if ((++ek & 3) == 0) E = lde4(el + ek);  // rare: a 5th+ escape in this thread's range
        hs = E.x >> 17;
      }
    }
    prmt_a(Q0, Q1, H, A);
  };
  auto mma = [&](int s, uint32_t(&A)[16]) {  // x full wait only here (the decode needs only W)
    mbar_wait_cta(xfull + 8 * (s % STX), (s / STX) & 1);
    fence_acc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)(((s % STX) * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++)
      wgmma_rs_m64n32(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, (s >= NWG) | (q != 0));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    fence_acc(D);
  };
  auto step = [&](int s, uint32_t(&A)[16], uint32_t(&An)[16]) {
    dec(s, A);
    mma(s, A);
    if (s + NWG < KCS) ldr(s + NWG);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fence_a(An);
    if (s >= NWG) {
      __syncwarp();
      if (lane == 0) mbar_arrive_relaxed(xempty + 8 * ((s - NWG) % STX));
    }
  };
  ldr(g);
  int s = g;
#pragma unroll 1
  for (; s + NWG < KCS; s += 2 * NWG) {
    step(s, A0, A1);
    step(s + NWG, A1, A0);
  }
  if (s < KCS) step(s, A0, A1);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_acc(D);
  fence_a(A0);
  fence_a(A1);
  // FP32 combine: WGs 1.. -> WG 0 via smem, then st.async to the owning rank, which waits for exactly its bytes and
  // sums ranks in order. No cluster barrier after the mainloop: a CTA lives until its own receive completes.
  const int tau = tid & 127;
  if (g >= 1) {
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(slabA + (g - 1) * 8192 + (i * 128 + tau) * 16),
                   "f"(D[4 * i]), "f"(D[4 * i + 1]), "f"(D[4 * i + 2]), "f"(D[4 * i + 3])
                   : "memory");
  }
  asm volatile("bar.sync 1, %0;\n" ::"r"(128 * NWG) : "memory");
  if (g != 0) return;
#pragma unroll
  for (int i = 0; i < 4; i++) {
#pragma unroll
    for (int j = 0; j < NWG - 1; j++) {
      float4 v;
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                   : "r"(slabA + j * 8192 + (i * 128 + tau) * 16)
                   : "memory");
      D[4 * i] += v.x;
      D[4 * i + 1] += v.y;
      D[4 * i + 2] += v.z;
      D[4 * i + 3] += v.w;
    }
  }
  cluster_wait();  // every rank's receive barrier is initialised
  int o = 0;
#pragma unroll
  for (int r = 1; r < KS; r++) o += (tau >= r * 128 / KS) ? 1 : 0;
  if (o != ks) {
    const int olo = o * 128 / KS, j = ks < o ? ks : ks - 1;  // source index j skips the owner
    const uint32_t rb = mapa(recv, o), rr = mapa(rbar, o);
#pragma unroll
    for (int i = 0; i < 4; i++)
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(
                       rb + ((j * 4 + i) * RW + tau - olo) * 16),
                   "f"(D[4 * i]), "f"(D[4 * i + 1]), "f"(D[4 * i + 2]), "f"(D[4 * i + 3]), "r"(rr)
                   : "memory");
    return;
  }
  mbarrier_wait_parity(rbar, 0);
  float a[16];
#pragma unroll
  for (int k = 0; k < KS; k++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float4 v;
      if (k == ks) {
        v = make_float4(D[4 * i], D[4 * i + 1], D[4 * i + 2], D[4 * i + 3]);
      } else {
        const int j = k < ks ? k : k - 1;
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "r"(recv + ((j * 4 + i) * RW + tau - tlo) * 16)
                     : "memory");
      }
      if (k == 0) {
        a[4 * i] = v.x;
        a[4 * i + 1] = v.y;
        a[4 * i + 2] = v.z;
        a[4 * i + 3] = v.w;
      } else {
        a[4 * i] += v.x;
        a[4 * i + 1] += v.y;
        a[4 * i + 2] += v.z;
        a[4 * i + 3] += v.w;
      }
    }
  }
  const int g8 = lane >> 2, t = lane & 3;
  __nv_bfloat16* const ob = p.out + nb * 64 + 16 * w + g8;
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const __nv_bfloat16 b = __float2bfloat16_rn(a[4 * j + 2 * h + e]);
        asm volatile("st.global.b16 [%0], %1;\n" ::"l"(ob + (size_t)(8 * j + 2 * t + e) * N + 8 * h),
                     "h"(*(const unsigned short*)&b)
                     : "memory");
      }
}

torch::Tensor qkv_c12_gemm_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, int64_t cap, int64_t Tb) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= M &&
                  x.size(1) == K && x.is_contiguous(),
              "x");
  TORCH_CHECK(W.numel() == (int64_t)NB * KC * WB && W.scalar_type() == torch::kUInt8 && W.is_contiguous(), "W");
  TORCH_CHECK(cap >= 4 && cap % 4 == 0 && esc.numel() == (int64_t)KS * NB * NWG * 4 * 32 * cap &&
                  esc.scalar_type() == torch::kInt32,
              "esc");
  TORCH_CHECK(((uintptr_t)x.data_ptr()) % 16 == 0 && ((uintptr_t)W.data_ptr()) % 16 == 0 &&
                  ((uintptr_t)esc.data_ptr()) % 16 == 0,
              "align");
  auto out = torch::empty({M, N}, x.options());
  // Box rows past m read as zeros (TMA OOB fill); the first m of M rows are returned.
  CUtensorMap tx;
  TORCH_CHECK(tensor_map_2d(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, x.size(0), 64, M,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B) == 0,
              "tensor map encode failed");
  GemmParams p;
  p.W = (const uint8_t*)W.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.cap = (int)cap;
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(
        cudaFuncSetAttribute(qkv_c12_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess,
        "smem attr");
    attr = true;
  }
  qkv_c12_gemm_kernel<<<dim3(NB, KS), dim3(NT), SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx);
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
  return out.narrow(0, 0, x.size(0));
}
"""
)

qkv_c12_gemm_SHAPES = {(m, "qkv_gate") for m in range(1, 33)}
qkv_c12_gemm_CPP = (
    "torch::Tensor qkv_c12_gemm_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, "
    "int64_t cap, int64_t Tb);"
)
qkv_c12_gemm_ext = build(
    "qkv_c12_gemm", qkv_c12_gemm_CPP, qkv_c12_gemm_CUDA, ["qkv_c12_gemm_launch"], torch_headers=True
)

qkv_c12_gemm_N, qkv_c12_gemm_K, qkv_c12_gemm_M = 2304, 8192, 32
qkv_c12_gemm_NWG = 4  # math warpgroups per CTA (stage s goes to WG s mod NWG)
qkv_c12_gemm_NB, qkv_c12_gemm_KC, qkv_c12_gemm_KS = qkv_c12_gemm_N // 64, qkv_c12_gemm_K // 64, 3
qkv_c12_gemm_S0 = tuple(ks * qkv_c12_gemm_KC // qkv_c12_gemm_KS for ks in range(qkv_c12_gemm_KS + 1))


def qkv_c12_gemm_thread_of(tile, chunk, lane):
    """(thread slot, stage, sort key = the stage) of the math thread decoding (16-row tile, k64 chunk, lane): warp
    tile % 4 of warpgroup stage % NWG of CTA (tile // 4, the chunk's K split)."""
    s0 = torch.tensor(qkv_c12_gemm_S0, device=chunk.device, dtype=torch.long)
    ks = torch.searchsorted(s0, chunk, right=True) - 1
    u = chunk - s0[ks]
    return (
        (((ks * qkv_c12_gemm_NB + tile // 4) * qkv_c12_gemm_NWG + u % qkv_c12_gemm_NWG) * 4 + tile % 4) * 32 + lane,
        u,
        u,
    )


def qkv_c12_gemm_unpack(lay, B, arr, cap):
    """Independent decode mirroring the kernel's arithmetic (LOP3 + IADD + PRMT, list XORs) -> BF16 bits as int32
    [N, K]."""
    T = qkv_c12_gemm_N // 16
    dev = lay.device
    words = (
        lay.permute(0, 2, 1, 3).reshape(T, qkv_c12_gemm_KC, 3, 32, 16).contiguous().view(torch.int32).long()
        & 0xFFFFFFFF
    )
    C = words[:, :, 2]  # [T, KC, 32, 4 steps]
    Tb = B * 0x01010101
    hl = ((C & 0x87878787) + Tb) & 0xFFFFFFFF
    rot = ((C >> 4) | (C << 28)) & 0xFFFFFFFF
    hh = ((rot & 0x87878787) + Tb) & 0xFFFFFFFF
    sh = 8 * torch.arange(4, device=dev)
    hi = torch.cat(((hl[..., None] >> sh) & 255, (hh[..., None] >> sh) & 255), -1)  # [T, KC, 32, 4, 8]
    L = words[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, qkv_c12_gemm_KC, 32, 4, 2)  # step q = 2 plane + word pair
    lo = torch.cat(((L[..., 0:1] >> sh) & 255, (L[..., 1:2] >> sh) & 255), -1)  # [T, KC, 32, 4, 8]
    ent = arr.long() & 0xFFFFFFFF
    idx = (ent != 0xFFFFFFFF).nonzero().flatten()
    if len(idx):
        e = ent[idx]
        slot = idx // cap
        ln, wt, gg = slot % 32, (slot // 32) % 4, (slot // 128) % qkv_c12_gemm_NWG
        nb = (slot // (128 * qkv_c12_gemm_NWG)) % qkv_c12_gemm_NB
        ks = slot // (128 * qkv_c12_gemm_NWG * qkv_c12_gemm_NB)
        u, lne, reg, half, xr = e >> 17, (e >> 12) & 31, (e >> 8) & 15, (e >> 7) & 1, e & 127
        if not torch.equal(lne, ln):
            raise RuntimeError("qkv_c12_gemm: escape entry lane mismatch")
        s0 = torch.tensor(qkv_c12_gemm_S0, device=dev, dtype=torch.long)
        if bool((u >= s0[ks + 1] - s0[ks]).any()) or not torch.equal(u % qkv_c12_gemm_NWG, gg):
            raise RuntimeError("qkv_c12_gemm: escape stage outside its K split or warpgroup")
        t_ = nb * 4 + wt
        c_ = s0[ks] + u
        q_, v_ = reg // 4, 2 * (reg % 4) + half
        flat = (((t_ * qkv_c12_gemm_KC + c_) * 32 + ln) * 4 + q_) * 8 + v_
        hi = hi.reshape(-1)
        hi[flat] ^= xr
        hi = hi.view(T, qkv_c12_gemm_KC, 32, 4, 8)
    val = (hi << 8) | lo  # [T, KC, lane, q, v]
    W = val.permute(0, 1, 3, 2, 4).reshape(T, qkv_c12_gemm_KC, 4, 8, 4, 2, 2, 2)  # T, c, q, g, t, kh, half, e
    return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(qkv_c12_gemm_N, qkv_c12_gemm_K).to(torch.int32)


def qkv_c12_gemm_pack(w):
    """c12 layout 5 as [NB][KC][4 tiles][1536 B], escape lists and decode table; proved exact by unpack."""
    data, B, esc = c12_bytes(units(w, 5), "paired_rot")
    lay = data.view(qkv_c12_gemm_NB, 4, qkv_c12_gemm_KC, 1536).permute(0, 2, 1, 3).contiguous()
    arr, cap = esc_lists(
        esc, qkv_c12_gemm_thread_of, qkv_c12_gemm_KS * qkv_c12_gemm_NB * qkv_c12_gemm_NWG * 4 * 32, qkv_c12_gemm_KC
    )
    if not torch.equal(qkv_c12_gemm_unpack(lay, B, arr, cap), w.view(torch.int16).to(torch.int32) & 0xFFFF):
        raise RuntimeError("qkv_c12_gemm: 12-bit pack is not bit-exact")
    return {"lay": lay, "esc": arr, "cap": cap, "Tb": B * 0x01010101}


def qkv_c12_gemm_run(x, state):
    return state["ext"].qkv_c12_gemm_launch(x, state["lay"], state["esc"], state["cap"], state["Tb"])


def qkv_c12_gemm_verify(state, w):
    """One-hot rows over every k (exact) and random rows (plain, with outliers) against FP64 (check_c12_kernel), then at
    m = 17 and 25; raises on failure."""
    check_c12_kernel(lambda x: qkv_c12_gemm_run(x, state), w, qkv_c12_gemm_M, "qkv_c12_gemm")
    random_rows(lambda x, out: out.copy_(qkv_c12_gemm_run(x, state)), w, (17, 25), "qkv_c12_gemm")


def qkv_c12_gemm_prepare(weights):
    w = weights["qkv_gate"]
    if w.shape != (qkv_c12_gemm_N, qkv_c12_gemm_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("qkv_c12_gemm: needs the qkv_gate weight as CUDA bf16 [2304, 8192]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = qkv_c12_gemm_pack(w)
        state["ext"] = qkv_c12_gemm_ext
        qkv_c12_gemm_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


def qkv_c12_gemm_kernel_fn(data, state):
    if (data["x"].shape[0], "qkv_gate") not in qkv_c12_gemm_SHAPES:
        raise RuntimeError("qkv_c12_gemm: needs m = 1 to 32")
    # qkv_c12_gemm_launch checks x (contiguous CUDA bf16 [<= 32, 8192], 16-byte aligned)
    return qkv_c12_gemm_run(data["x"], state)


# ==== qkv_bf16_gemm: m=33-128 qkv_gate ====
# m = 1-128 qkv_gate: out bf16 [m, 2304] = x @ W.T on the BF16 weight W [2304, 8192] as given (no copy, no reformat).
#
# 36 row groups of 64 W rows x K split 3 = 108 CTAs (one wave), each row group a cluster of 3. A producer thread streams
# 64 x 64 W tiles and 128 x 64 x tiles by 2D TMA (128-byte swizzle; W evict_first, x evict_last) into an 8-stage ring;
# the
# consumer warpgroup runs swapped m64n128k16 wgmma (W rows as M, tokens as N), 2 groups in flight. The 3 FP32 partials
# of
# a row group meet on chip: each 8-token block has an owner CTA, the other two st.async their partials into its shared
# memory, and the owner sums them, packs BF16 (stmatrix.trans) and stores 16-byte rows. Bound by the W stream. Below 128
# tokens the x box has m rows (out-of-bounds box rows are slow); tile rows past m feed only output rows that are not
# stored.
#
# Adapted from v18: its qkvbig route, qb_kernel<NR=64, G=36, TM=128, S=3, ST=8, PIPE=539, RED=5>.

qkv_bf16_gemm_CUDA = (
    r"""// m <= 128 qkv_gate: out bf16 [m, 2304] = x bf16 [m, 8192] @ W.T on the plain row-major BF16
// weight [2304, 8192]. Adapted from v18: its qb_kernel.
"""
    + CUH_PTX
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + r"""
// Not wgmma.cuh's tma_2d: the map pointer goes in uncast, which ptxas schedules differently.
MUSE_DEV void tma_2d_uncast(uint32_t p, const void* tm, int k, int r, uint32_t b, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0],[%1,{%2,%3}],[%4],%5;" ::"r"(p),
      "l"(tm), "r"(k), "r"(r), "r"(b), "l"(policy)
      : "memory");
}

// Swapped wgmma (W rows = M), K split 3: rank j % 3 sums token block j's st.async partials in a fixed order. stamps
// (null) keeps v18's parameter offsets. MB: tile rows past m keep stale smem, reaching only tokens past m.
template <bool MB>
__global__ __launch_bounds__(256) void qkv_bf16_gemm_kernel(const __grid_constant__ CUtensorMap tw,
                                                            const __grid_constant__ CUtensorMap tx, __nv_bfloat16* out,
                                                            int m, unsigned long long* stamps) {
  // v18's parameters for this shape
  constexpr int NR = 64, G = 36, TM = 128, S = 3, ST = 8;
  constexpr int LR = 2304 / G, WB = NR * 128, XB = TM * 128, SB = WB + XB;
  constexpr int NV = NR * TM / 4, OWN = ((NV / 128 + S - 1) / S) * 128;
  constexpr int RB = ST * SB + ST * 16, RECV = RB + 16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31, rank = blockIdx.x % S, group = blockIdx.x / S;
  const int tok = blockIdx.y * TM, row = group * 2304 / G;
  const int kb = 128 * rank / S, nkb = 128 * (rank + 1) / S - kb, own = ((NV / 128 + S - 1 - rank) / S) * 128;
  const uint32_t base = smem_u32(sm), bars = base + ST * SB, empty = bars + ST * 8, rb = base + RB;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load = [&](int i) {
    const int stage = i % ST;
    mbarrier_arrive_expect_tx(bars + stage * 8, LR * 128 + (MB ? m * 128 : XB));
    tma_2d_uncast(base + stage * SB, &tw, (kb + i) * 64, group * LR, bars + stage * 8, pw);
    tma_2d_uncast(base + stage * SB + WB, &tx, (kb + i) * 64, tok, bars + stage * 8, px);
  };
  if (tid == 128) {
#pragma unroll
    for (int i = 0; i < ST; i++) {
      mbarrier_init(bars + i * 8, 1);
      mbarrier_init(empty + i * 8, 4);
    }
    mbarrier_init(rb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int i = 0; i < ST; i++)
      if (i < nkb) load(i);
  }
  __syncthreads();
  if (tid == 128) {
    mbarrier_arrive_expect_tx(rb, (S - 1) * own * 16);
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();
  if (tid >= 128) {
    if (tid == 128)
      for (int i = ST; i < nkb; i++) {
        mbarrier_wait_parity(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
        load(i);
      }
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  float a[(TM / 64) * (NR / 2)];
#pragma unroll
  for (int h = 0; h < TM / 64; h++)
#pragma unroll
    for (int j = 0; j < NR / 2; j++) asm volatile("mov.b32 %0, 0;" : "=f"(a[h * (NR / 2) + j]));
#pragma unroll 1
  for (int i = 0; i < nkb; i++) {
    const int stage = i % ST;
    mbarrier_wait_parity(bars + stage * 8, (i / ST) & 1);
#pragma unroll
    for (int h = 0; h < TM / 64; h++)
#pragma unroll
      for (int j = 0; j < NR / 2; j++) asm volatile("" : "+f"(a[h * (NR / 2) + j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) {
      uint64_t dx = sw128_desc(base + stage * SB + WB + (k / 4) * XB + (k % 4) * 32),
               dw = sw128_desc(base + stage * SB + (k / 4) * WB + (k % 4) * 32);
      wgmma_ss_m64n128(a, dw, dx);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(2) : "memory");
#pragma unroll
    for (int h = 0; h < TM / 64; h++)
#pragma unroll
      for (int j = 0; j < NR / 2; j++) asm volatile("" : "+f"(a[h * (NR / 2) + j])::"memory");
    int done = i - 2;  // the stage whose wgmma group has retired: its slot goes back to the producer
    if (done >= 0 && done + ST < nkb) {
      if (lane == 0) mbar_arrive(empty + (done % ST) * 8);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < TM / 8; j++) {
    int dst = j % S, local = (j / S) * 128 + tid, slot = rank - (rank > dst);
    if (dst != rank)
      st_async4(mapa_nonvolatile(base + RECV + (slot * OWN + local) * 16, dst),
                make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]), mapa_nonvolatile(rb, dst));
  }
  mbarrier_wait_parity(rb, 0);
#pragma unroll
  for (int j = 0; j < TM / 8; j++)
    if (j % S == rank) {
      float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int r = 0; r < S; r++) {
        float4 z = r == rank ? make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3])
                             : *(float4*)(sm + RECV + ((r - (r > rank)) * OWN + (j / S) * 128 + tid) * 16);
        sum.x += z.x;
        sum.y += z.y;
        sum.z += z.z;
        sum.w += z.w;
      }
      a[4 * j] = sum.x;
      a[4 * j + 1] = sum.y;
      a[4 * j + 2] = sum.z;
      a[4 * j + 3] = sum.w;
    }
  asm volatile("bar.sync 1,128;" ::: "memory");
#pragma unroll
  for (int j = 0; j < TM / 8; j++)
    if (j % S == rank) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]),
                     hi = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
      int rr = (tid / 32) * 16 + ((tid % 16) / 8) * 8, cc = 8 * j + tid % 8;
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::"r"(base + 2 * (cc * 72 + rr)),
                   "r"(*(uint32_t*)&lo), "r"(*(uint32_t*)&hi)
                   : "memory");
    }
  asm volatile("bar.sync 1,128;" ::: "memory");
  for (int q = tid; q < (own / 128) * 64; q += 128) {
    int token = (rank + (q / 64) * S) * 8 + (q / 8) % 8, rr = (q % 8) * 8;
    if (tok + token < m)
      *(uint4*)(out + (tok + token) * 2304 + row + rr) = *(uint4*)((__nv_bfloat16*)sm + token * 72 + rr);
  }
}
int qkv_bf16_gemm_launch(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  constexpr int G = 36, S = 3, TM = 128,
                bytes = 8 * (64 + 128) * 128 + 8 * 16 + 16 + (S - 1) * 768 * 16;  // ring, barriers, receive buffer
  static bool ready = false;
  if (!ready) {
    for (auto k : {qkv_bf16_gemm_kernel<false>, qkv_bf16_gemm_kernel<true>}) {
      cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
      if (e != cudaSuccess) return (int)e;
      e = cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      if (e != cudaSuccess) return (int)e;
    }
    ready = true;
  }
  const bool mb = m < TM;  // below 128 tokens: one token block and an x box of m rows
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G * S, (m + TM - 1) / TM);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1] = {};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {S, 1, 1};
  cfg.attrs = attr;
  cfg.numAttrs = sizeof(attr) / sizeof(attr[0]);
  CUtensorMap tw, tx;
  int e = tensor_map_2d(&tw, (const void*)w, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 8192, G * 64, 64, 64,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  if (e) return e;
  e = tensor_map_2d(&tx, (const void*)x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 8192, m, 64, mb ? m : TM,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  if (e) return e;
  return int(cudaLaunchKernelEx(&cfg, mb ? qkv_bf16_gemm_kernel<true> : qkv_bf16_gemm_kernel<false>, tw, tx,
                                (__nv_bfloat16*)out, m, (unsigned long long*)nullptr));
}
"""
)

qkv_bf16_gemm_SHAPES = {(m, "qkv_gate") for m in range(1, 129)}
qkv_bf16_gemm_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int qkv_bf16_gemm_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
qkv_bf16_gemm_ext = build("qkv_bf16_gemm", qkv_bf16_gemm_CPP, qkv_bf16_gemm_CUDA, ["qkv_bf16_gemm_launch"])


def qkv_bf16_gemm_run(x, w, e):
    out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
    rc = e.qkv_bf16_gemm_launch(
        w.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    check_launch("qkv_bf16_gemm launch", rc)
    return out


def qkv_bf16_gemm_prepare(weights):
    w = weights["qkv_gate"]
    if w.shape != (2304, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("qkv_bf16_gemm: needs the qkv_gate weight as CUDA bf16 [2304, 8192]")
    if torch.cuda.get_device_capability(w.device) != (9, 0) or "H200" not in torch.cuda.get_device_name(w.device):
        raise RuntimeError("qkv_bf16_gemm: tuned for an H200")
    with torch.cuda.device(w.device):
        state = {"W": w.contiguous(), "ext": qkv_bf16_gemm_ext}  # the weight itself: the kernel reads it row-major
        qkv_bf16_gemm_run(
            torch.zeros((128, 8192), dtype=torch.bfloat16, device=w.device), state["W"], qkv_bf16_gemm_ext
        )  # warm-up
        # random rows on the m-row x box
        random_rows(
            lambda x, out: out.copy_(qkv_bf16_gemm_run(x, state["W"], qkv_bf16_gemm_ext)), w, (33, 127), "qkv_bf16_gemm"
        )
        torch.cuda.synchronize(w.device)
    return state


def qkv_bf16_gemm_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "qkv_gate") not in qkv_bf16_gemm_SHAPES
        or x.shape[1] != 8192
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.device != state["W"].device
        or x.data_ptr() % 16
    ):
        raise RuntimeError(
            "qkv_bf16_gemm: needs x as contiguous bf16 [1 to 128, 8192] on the weight's device, " "16-byte aligned"
        )
    return qkv_bf16_gemm_run(x, state["W"], state["ext"])


# ==== bf16_cublaslt_gemm: m=225-256 pooler, m=256 qkv_gate, m=256 unpooler ====
# m = 129-256 qkv_gate, pooler and unpooler: out bf16 [m, n] = x @ W.T with cuBLASLt (BF16 operands, FP32 compute),
# each on one fixed algo configuration rather than cuBLASLt's heuristic pick.
#
# The configs (algo 66, a per-layer tile and custom option) come from v18's cuBLASLt search on H200 with cuBLASLt
# 13.1.1;
# prepare restores them (deterministic, no search), accepts each only if cuBLASLt validates it with FP32 accumulation
# and
# no TF32, and raises on another cuBLASLt version. qkv_gate runs on W as stored (column-major descriptors), pooler and
# unpooler row-major on a transposed copy, the layout their configs were found for. One handle and a 128 MiB workspace
# serve all three plans. m < 256 runs the m = 256 plan in the first m rows of a persistent input per layer, so a state
# serves one stream at a time.
#
# Adapted from v18: its cuBLASLt plans.

bf16_cublaslt_gemm_HOST_CPP = r"""// m = 256 qkv_gate / pooler / unpooler: out bf16 = x @ W.T through cuBLASLt plans
// restored from fixed algo configs. Host C++ only (built as the extension's C++ source; no device code). Adapted
// from v18: its cuBLASLt plans.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <memory>
#include <vector>

#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)

// Namespaced: another extension may bind classes of the same names.
namespace bf16_cublaslt_gemm {
using AlgoConfig = std::array<int64_t, 9>;

// AlgoConfig fields: algo id, tile, split-K, reduction, swizzle, custom, stages, inner, cluster (the last two 16-bit).
AlgoConfig config_of(const cublasLtMatmulAlgo_t& a) {
  AlgoConfig c{};
  for (int i = 0; i < 9; ++i) {
    size_t written = 0;
    if (i >= 7) {
      uint16_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &value, sizeof(value),
                                           &written);
      c[i] = value;
    } else {
      uint32_t value = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &value, sizeof(value),
                                           &written);
      c[i] = value;
    }
  }
  return c;
}

bool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {
  if (attr >= 7) {
    uint16_t v = value;
    return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) ==
           CUBLAS_STATUS_SUCCESS;
  }
  uint32_t v = value;
  return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) ==
         CUBLAS_STATUS_SUCCESS;
}

struct LtContext {
  cublasLtHandle_t handle = nullptr;
  torch::Tensor workspace;
  explicit LtContext(torch::Tensor ws) : workspace(ws) {
    c10::cuda::CUDAGuard guard(ws.device());
    LT_OK(cublasLtCreate(&handle));
  }
  ~LtContext() {
    if (handle) cublasLtDestroy(handle);
  }
};

// FP32 compute, no fast accumulation. layout bit 0: row-major (x as A), else the weight as A; >= 2: weight [k, n].
struct LtPlan {
  std::shared_ptr<LtContext> context;
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;
  torch::Tensor weight;
  int m, n, k, layout;
  cublasLtMatmulAlgo_t algo{};
  size_t workspace = 0;

  LtPlan(std::shared_ptr<LtContext> ctx, torch::Tensor w, int rows, int cols, int inner, int variant)
      : context(ctx), weight(w), m(rows), n(cols), k(inner), layout(variant) {
    c10::cuda::CUDAGuard guard(w.device());
    LT_OK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    int8_t fast = 0;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    bool is_row = layout % 2;
    bool is_packed = layout >= 2;
    cublasOperation_t trans_a = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t trans_b = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    if (is_row) {
      LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, m, k, k));
      LT_OK(
          cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, is_packed ? k : n, is_packed ? n : k, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, m, n, n));
      cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
      for (auto d : {a_layout, b_layout, d_layout})
        LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    } else {
      LT_OK(
          cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k, is_packed ? k : n, is_packed ? n : k));
      LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
      LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF, n, m, n));
    }
    cublasLtEpilogue_t e = CUBLASLT_EPILOGUE_DEFAULT;
    LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
  }

  ~LtPlan() {
    if (operation) cublasLtMatmulDescDestroy(operation);
    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
  }

  // Accepted only with FP32 (or no) split-K reduction, FP32 accumulation, no TF32, cuBLASLt-validated.
  bool restore(std::vector<int64_t> values) {
    TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");
    cublasLtMatmulAlgo_t a{};
    if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                               CUDA_R_16BF, values[0], &a) != CUBLAS_STATUS_SUCCESS)
      return false;
    for (int i = 1; i < 9; ++i) {
      if (!set_config(a, i, values[i]) && values[i] != 0) return false;
    }
    AlgoConfig c = config_of(a);
    if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
    if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
    uint64_t flags = 0;
    size_t written = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags),
                                          &written) != CUBLAS_STATUS_SUCCESS)
      return false;
    if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
      return false;
    // Algo 66 reports INPUT_16F even for BF16 descriptors (cuBLASLt 13): only TF32 is rejected.
    if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) return false;
    cublasLtMatmulHeuristicResult_t result{};
    if (cublasLtMatmulAlgoCheck(context->handle, operation, a_layout, b_layout, d_layout, d_layout, &a, &result) !=
        CUBLAS_STATUS_SUCCESS)
      return false;
    if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(context->workspace.numel()))
      return false;
    algo = a;
    workspace = result.workspaceSize;
    return true;
  }

  std::vector<int64_t> config() const {
    AlgoConfig c = config_of(algo);
    return std::vector<int64_t>(c.begin(), c.end());
  }

  int run(torch::Tensor x, torch::Tensor out) {
    const float alpha = 1.0f, beta = 0.0f;
    const void* a = layout % 2 ? x.data_ptr() : weight.data_ptr();
    const void* b = layout % 2 ? weight.data_ptr() : x.data_ptr();
    return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout, &beta, out.data_ptr(),
                              d_layout, out.data_ptr(), d_layout, &algo, context->workspace.data_ptr(), workspace,
                              at::cuda::getCurrentCUDAStream(x.get_device())));
  }
};
}  // namespace bf16_cublaslt_gemm
using namespace bf16_cublaslt_gemm;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("version", []() { return cublasLtGetVersion(); });
  // module_local: two builds of this extension may load side by side.
  pybind11::class_<LtContext, std::shared_ptr<LtContext>>(m, "Context", pybind11::module_local())
      .def(pybind11::init<torch::Tensor>());
  pybind11::class_<LtPlan, std::shared_ptr<LtPlan>>(m, "Plan", pybind11::module_local())
      .def(pybind11::init<std::shared_ptr<LtContext>, torch::Tensor, int, int, int, int>())
      .def("restore", &LtPlan::restore)
      .def("config", &LtPlan::config)
      .def("run", &LtPlan::run);
}
"""

bf16_cublaslt_gemm_SHAPES = {(m, layer) for m in range(129, 257) for layer in ("qkv_gate", "pooler", "unpooler")}
bf16_cublaslt_gemm_BAND_CHECKS = {"pooler": (161, 200)}
bf16_cublaslt_gemm_M = 256
bf16_cublaslt_gemm_WORKSPACE_BYTES = 128 << 20  # v18's workspace size, the one its configs were found with
bf16_cublaslt_gemm_CUBLASLT_VERSION = 130101
# layer -> (layout, algo config fields 0-8); layout 0: column-major on W [n, k], 3: row-major on W.T [k, n].
bf16_cublaslt_gemm_PLANS = {
    "qkv_gate": (0, [66, 124, 1, 0, 0, 0, 35, 0, 2]),
    "pooler": (3, [66, 18, 1, 0, 0, 0, 35, 0, 2]),
    "unpooler": (3, [66, 20, 1, 0, 0, 4, 35, 0, 2]),
}
# Host C++ only; cuBLASLt linked by soname.
bf16_cublaslt_gemm_ext = build(
    "bf16_cublaslt_gemm",
    bf16_cublaslt_gemm_HOST_CPP,
    None,
    None,
    torch_headers=True,
    with_cuda=True,
    extra_cflags=["-O3", "-std=c++20", "-fno-gnu-unique"],
    extra_ldflags=["-l:libcublasLt.so.13"],
)


def bf16_cublaslt_gemm_pack(layer, w):
    """The matrix the plan multiplies: W (layout 0) or a contiguous W.T (layout 3)."""
    return w.t().contiguous() if bf16_cublaslt_gemm_PLANS[layer][0] >= 2 else w


def bf16_cublaslt_gemm_plan(context, layer, w):
    layout, config = bf16_cublaslt_gemm_PLANS[layer]
    n, k = w.shape
    p = bf16_cublaslt_gemm_ext.Plan(context, bf16_cublaslt_gemm_pack(layer, w), bf16_cublaslt_gemm_M, n, k, layout)
    if not p.restore(config) or p.config() != config:
        raise RuntimeError(f"bf16_cublaslt_gemm: cuBLASLt algo {config} for {layer} could not be restored")
    return {"plan": p, "n": n, "k": k}


def bf16_cublaslt_gemm_run(x, st):
    out = torch.empty((bf16_cublaslt_gemm_M, st["n"]), dtype=torch.bfloat16, device=x.device)
    rc = st["plan"].run(x, out)
    if rc:
        raise RuntimeError(f"bf16_cublaslt_gemm: cuBLASLt launch failed: status {rc}")
    return out


def bf16_cublaslt_gemm_run_padded(x, st):
    """m < M: the M-row plan on the layer's M-row input holding x in its first m rows; those rows."""
    m = x.shape[0]
    st["xpad"][:m].copy_(x)
    return bf16_cublaslt_gemm_run(st["xpad"], st)[:m]


def bf16_cublaslt_gemm_prepare(weights):
    device = weights["qkv_gate"].device
    with torch.cuda.device(device):
        if torch.cuda.get_device_capability(device) != (9, 0):
            raise RuntimeError("bf16_cublaslt_gemm: needs sm_90")
        if bf16_cublaslt_gemm_ext.version() != bf16_cublaslt_gemm_CUBLASLT_VERSION:
            raise RuntimeError(
                f"bf16_cublaslt_gemm: cuBLASLt version {bf16_cublaslt_gemm_ext.version()} != "
                f"{bf16_cublaslt_gemm_CUBLASLT_VERSION}"
            )
        workspace = torch.empty(bf16_cublaslt_gemm_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        context = bf16_cublaslt_gemm_ext.Context(workspace)
        layers = {}
        for layer in bf16_cublaslt_gemm_PLANS:
            w = weights[layer]
            if w.dtype != torch.bfloat16 or not w.is_cuda or w.device != device:
                raise RuntimeError(f"bf16_cublaslt_gemm: needs the {layer} weight as CUDA bf16 on {device}")
            layers[layer] = bf16_cublaslt_gemm_plan(context, layer, w.contiguous())
            bf16_cublaslt_gemm_run(
                torch.zeros((bf16_cublaslt_gemm_M, w.shape[1]), dtype=torch.bfloat16, device=device), layers[layer]
            )  # warm-up
            layers[layer]["xpad"] = torch.zeros((bf16_cublaslt_gemm_M, w.shape[1]), dtype=torch.bfloat16, device=device)
            # band m through the padded input
            if layer in bf16_cublaslt_gemm_BAND_CHECKS:
                st, ms = layers[layer], bf16_cublaslt_gemm_BAND_CHECKS[layer]
                random_rows(
                    lambda x, out, st=st: out.copy_(bf16_cublaslt_gemm_run_padded(x, st)), w, ms, "bf16_cublaslt_gemm"
                )
        torch.cuda.synchronize(device)
    return {"workspace": workspace, "context": context, "layers": layers}


def bf16_cublaslt_gemm_kernel_fn(data, state):
    x, st = data["x"], state["layers"][data["config"]["layer"]]
    if (
        (x.shape[0], data["config"]["layer"]) not in bf16_cublaslt_gemm_SHAPES
        or x.shape[1] != st["k"]
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 256
    ):
        raise RuntimeError("bf16_cublaslt_gemm: needs x as contiguous bf16 [m in its band, k], 256-byte aligned")
    if x.shape[0] < bf16_cublaslt_gemm_M:
        return bf16_cublaslt_gemm_run_padded(x, st)
    return bf16_cublaslt_gemm_run(x, st)


# ==== o_c12_gemv: m=1-8 o ====
# m = 1-8 o: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 1024] held in c12, a lossless 12-bit format.
#
# c12 stores each weight as its low byte plus a 4-bit code (a 3-bit offset into the matrix's most populated 8-exponent
# window, and the sign): 12 MiB of stream instead of 16 MiB. Weights outside the window (zeros, outliers) are escapes,
# patched into the decoded registers by XOR from a 32-entry list per warp. The kernel is a register-direct GEMV: each
# warp streams its two 16 x 64 units (1.5 KiB each, in stream order, 16-byte non-allocating loads), decodes them by byte
# permutes into mma.sync A fragments, multiplies 8 tokens (x as the B fragment, read from global), and the 8 K-warps of
# each 16-row tile reduce through shared memory. Two geometries over the same packed bytes: m = 1 runs 128 CTAs x 32
# warps (4 row tiles each), m = 8 runs 512 CTAs x 8 warps (1 row tile each). The kernel is bound by the weight stream.
# Prepare proves the format exact (CPU decode) and checks every one-hot column and random inputs on the GPU.
#
# Adapted from v18: its smallm2_gemv (m = 1) and v18s_gemv (m = 8), one kernel source.

o_c12_gemv_CUDA = (
    r"""// m = 1 and m = 8 o: out bf16 [m, 8192] = x bf16 [m, 1024] @ W.T, W bf16 [8192, 1024] in the
// lossless c12 format. Adapted from v18: its smallm2_gemv and v18s_gemv.
"""
    + CUH_PTX
    + CUH_C12
    + CUH_LAUNCH
    + r"""
constexpr int N = 8192, K = 1024;  // W rows, k
constexpr int WK = 8, KU = 2;      // K-warps per CTA, 64-k units per warp (WK * KU * 64 = K)

// CTA = WR row tiles of 16 rows x WK K-warps; warp (wr, wk) owns rows 16 * (CTA's tile wr) and k units
// KU * wk .. KU * wk + 1, stored contiguously per warp (stream order, see muse_kernels.formats.c12.stream). Each warp
// loads both of its units and its 32 escape entries up front (ESC_FIRST: the escapes before the units), decodes,
// patches its escapes, runs 4 MMAs per unit on 8 tokens (x read from global, the token clamped to m - 1), and the WK
// partials of each row tile are summed through shared memory. The unnamed arguments after m (N, K, WR, WK, KU,
// compile-time here, and an unused table U0:U1) stay: removing a parameter shifts the parameter offsets and so the
// machine code.
template <int WR, bool ESC_FIRST>
__global__ void __launch_bounds__(WR* WK * 32)
    o_c12_gemv_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
                      const uint32_t* __restrict__ esc, int m, int, int, int, int, int, uint32_t T0, uint32_t T1,
                      uint32_t, uint32_t) {
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = WR * WK * 32;
  const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
  const int GX = N / (WR * 16);
  const int G = GX * NW;
  // blockIdx.y is a split-K index, always 0 here (grid.y = 1).
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  uint32_t my_e = 0xFFFFFFFFu;
  if constexpr (ESC_FIRST) my_e = lde(esc + (size_t)gw * 32 + lane);

  const int4* wq = wp + (size_t)gw * (3 * 32) + lane;
  const size_t sstride = (size_t)G * (3 * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

  int4 w[KU][3];
#pragma unroll
  for (int s = 0; s < KU; ++s)
#pragma unroll
    for (int l = 0; l < 3; ++l) w[s][l] = ldw(wq + (size_t)s * sstride + l * 32);
  if constexpr (!ESC_FIRST) my_e = lde(esc + (size_t)gw * 32 + lane);

  float acc[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) acc[c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;

#pragma unroll
  for (int s = 0; s < KU; ++s) {
    uint32_t b[8];
    {
      const __nv_bfloat16* xp = x0 + (size_t)min(lane >> 2, m - 1) * K + s * 64;
      uint4 u = ldx(xp), v = ldx(xp + 8);
      b[0] = u.x;
      b[1] = u.y;
      b[2] = u.z;
      b[3] = u.w;
      b[4] = v.x;
      b[5] = v.y;
      b[6] = v.z;
      b[7] = v.w;
    }
    uint32_t A[16];
    decode_lut(w[s], A, T0, T1);
    // This warp's escapes are sorted by unit (seq = s): apply the ones of unit s.
    const uint32_t useq = (uint32_t)s;
    if ((nxt >> 18) == useq) {
      do {
        if (lane == (int)((nxt >> 13) & 31u)) patch(A, nxt);
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
      } while ((nxt >> 18) == useq);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) mma(acc, A + 4 * q, b[2 * q], b[2 * q + 1]);
  }

  // Shared-memory reduction over the WK K-warps: slot (wr, lane) of K-warp wk at part[warp * 32 + lane].
  const int row0 = blockIdx.x * WR * 16;
  float4* part = reinterpret_cast<float4*>(smem);
  const int NI = WR * 32;
  part[(size_t)warp * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < WK; ++p) add4(v, part[(size_t)p * NI + idx]);
    // Accumulator c of lane ln: token 2 * (ln % 4) + c % 2, row (ln / 4) + 8 * (c / 2) of row tile idx / 32.
    const int ln = idx & 31, tile = idx >> 5;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
    }
  }
}

template <int WR, bool ESC_FIRST>
static int launch_instance(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, int64_t stream) {
  auto kern = o_c12_gemv_kernel<WR, ESC_FIRST>;
  if (m < 1 || m > 8) return -5;
  const size_t sm = (size_t)WR * WK * 512;  // one float4 per lane per warp
  static int max_dyn = -1;
  if (max_dyn < 0) max_dyn = raise_dyn_smem(kern);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(N / (WR * 16), 1, 1);
  lc.blockDim = dim3(WR * WK * 32, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), 0u, 0u);
  return (int)cudaGetLastError();
}

// config 0 (the m = 1 plan): 4 row tiles per CTA, 128 CTAs x 1024 threads, escapes loaded after the units.
// config 1 (the m = 8 plan): 1 row tile per CTA, 512 CTAs x 256 threads, escapes loaded first.
int o_c12_gemv_launch(int config, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, int64_t stream) {
  switch (config) {
    case 0:
      return launch_instance<4, false>(wp, x, out, esc, m, t01, stream);
    case 1:
      return launch_instance<1, true>(wp, x, out, esc, m, t01, stream);
    default:
      return -99;
  }
}
"""
)

o_c12_gemv_SHAPES = {(m, "o") for m in range(1, 9)}
o_c12_gemv_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int o_c12_gemv_launch(int config, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, "
    "int64_t stream);\n"
)
o_c12_gemv_ext = build("o_c12_gemv", o_c12_gemv_CPP, o_c12_gemv_CUDA, ["o_c12_gemv_launch"])

# m -> (kernel config, row tiles per CTA): both with 8 K-warps of 2 units each per row tile; m = 2..7 run the m = 8 plan
# (the kernel clamps token loads to m - 1 and stores only rows < m).
o_c12_gemv_CONFIGS = {1: (0, 4), 8: (1, 1)}


def o_c12_gemv_pack(w):
    """W -> {m: plan}: one c12 pack (proven exact; raises otherwise), stream-ordered for each m's geometry."""
    pk = pack_format(w, 1)
    plans = {}
    for m, (config, wr) in o_c12_gemv_CONFIGS.items():
        wp, esc = stream(pk["data"], pk["esc"], rt=1, wr=wr, wk=8, ku=2, s=1)
        plans[m] = {"config": config, "wp": wp, "esc": esc, "t01": pk["t01"]}
    return plans


def o_c12_gemv_run(plan, x):
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    o_c12_gemv_launch(plan, x, out)
    return out


def o_c12_gemv_launch(plan, x, out):
    rc = o_c12_gemv_ext.o_c12_gemv_launch(
        plan["config"],
        plan["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        plan["esc"].data_ptr(),
        x.shape[0],
        plan["t01"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("o_c12_gemv launch", rc)


def o_c12_gemv_verify(plan, w):
    """Every column as a one-hot input (8 per launch) must give its weight column exactly; random inputs with a
    spike row at m = 1, 4, 8 must be within a quarter of the judge's tolerance of an FP64 reference."""
    kernel = lambda x, out: o_c12_gemv_launch(plan, x, out)
    onehot(kernel, w, 8, "o_c12_gemv")
    random_rows(kernel, w, (1, 4, 8), "o_c12_gemv")


def o_c12_gemv_prepare(weights):
    w = weights["o"]
    if w.shape != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("o_c12_gemv: needs the o weight as CUDA bf16 [8192, 1024]")
    w = w.contiguous()
    state = o_c12_gemv_pack(w)
    for plan in state.values():
        o_c12_gemv_verify(plan, w)
    torch.cuda.synchronize(w.device)
    return state


def o_c12_gemv_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "o") not in o_c12_gemv_SHAPES
        or x.shape[1] != 1024
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("o_c12_gemv: needs x as contiguous bf16 [1 to 8, 1024], 16-byte aligned")
    return o_c12_gemv_run(state[1 if x.shape[0] == 1 else 8], x)


# ==== o_c12_gemv_ahead: m=9-16 o ====
# m = 1-16 o: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 1024] held in c12, a lossless 12-bit format.
#
# c12 stores each weight as its low byte plus a 4-bit code (a 3-bit offset into the matrix's most populated 8-exponent
# window, and the sign): 12 MiB of stream instead of 16 MiB. Weights outside the window (zeros, outliers) are escapes,
# patched into the decoded registers by XOR from a 32-entry list per warp. The kernel is a register-direct GEMV: 256
# CTAs x 8 warps (2 row tiles of 16 rows x 4 K-warps); each warp streams its four 16 x 64 units (1.5 KiB each, in stream
# order, 16-byte non-allocating loads) with the next unit in flight while the current one is decoded by byte permutes
# into mma.sync A fragments and multiplied against two n8 token tiles (x as the B fragment, read from global); the 4
# K-warp partials of each tile reduce through shared memory. The kernel is bound by the weight stream. Prepare proves
# the format exact (CPU decode) and checks every one-hot column on the GPU.
#
# Adapted from v18: its m16trace_gemv.

o_c12_gemv_ahead_CUDA = (
    r"""// m = 16 o: out bf16 [16, 8192] = x bf16 [16, 1024] @ W.T, W bf16 [8192, 1024] in the
// lossless c12 format. Adapted from v18: its m16trace_gemv.
"""
    + CUH_PTX
    + CUH_C12
    + CUH_LAUNCH
    + r"""
constexpr int N = 8192, K = 1024;      // W rows, k
constexpr int WR = 2, WK = 4, KU = 4;  // row tiles and K-warps per CTA, 64-k units per warp (WK * KU * 64 = K)
constexpr int MT = 2;                  // n8 token tiles (16 tokens)

// CTA = 2 row tiles of 16 rows x 4 K-warps (256 threads, 256 CTAs); warp (wr, wk) owns rows 16 * (CTA's tile wr) and k
// units 4 wk .. 4 wk + 3, stored contiguously per warp (stream order, see muse_kernels.formats.c12.stream). Each warp
// keeps one unit in flight (unit si + 1 loads while unit si is decoded and multiplied), reads x from global per unit
// (two n8 token tiles, the token clamped to m - 1), loads its 32 escape entries up front and patches them in as their
// unit comes up; the 4 K-warp partials of each row tile are summed through shared memory. The unnamed arguments after
// m (N, K, WR, WK, KU, compile-time here, and an unused table U0:U1) stay: removing a parameter shifts the parameter
// offsets and so the machine code.
__global__ void __launch_bounds__(WR* WK * 32)
    o_c12_gemv_ahead_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
                            const uint32_t* __restrict__ esc, int m, int, int, int, int, int, uint32_t T0, uint32_t T1,
                            uint32_t, uint32_t) {
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = WR * WK * 32;
  const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
  const int GX = N / (WR * 16);
  const int G = GX * NW;
  // blockIdx.y is a split-K index, always 0 here (grid.y = 1).
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);

  const int4* wq = wp + (size_t)gw * (3 * 32) + lane;
  const size_t sstride = (size_t)G * (3 * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

  int4 w[3];
  auto load = [&](int s) {
#pragma unroll
    for (int l = 0; l < 3; ++l) w[l] = ldw(wq + (size_t)s * sstride + l * 32);
  };
  load(0);
  order_point(m, outp);

  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;

#pragma unroll 1
  for (int si = 0; si < KU; ++si) {
    int4 current[3];
#pragma unroll
    for (int z = 0; z < 3; ++z) current[z] = w[z];
    if (si + 1 < KU) load(si + 1);
    uint32_t b[MT][8];
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
      const uint4 z0 = ldx(xp), z1 = ldx(xp + 8);
      b[n][0] = z0.x;
      b[n][1] = z0.y;
      b[n][2] = z0.z;
      b[n][3] = z0.w;
      b[n][4] = z1.x;
      b[n][5] = z1.y;
      b[n][6] = z1.z;
      b[n][7] = z1.w;
    }
    order_point(m, outp);
    uint32_t A[16];
    decode_lut(current, A, T0, T1);
    order_point(m, outp);
    // This warp's escapes are sorted by unit (seq = si): apply the ones of unit si.
    const uint32_t useq = (uint32_t)si;
    if ((nxt >> 18) == useq) {
      do {
        if (lane == (int)((nxt >> 13) & 31u)) patch(A, nxt);
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
      } while ((nxt >> 18) == useq);
    }
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) mma(acc[n], A + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
  }

  // Shared-memory reduction over the WK K-warps: slot (wr, n, lane) of K-warp wk at part[(warp * MT + n) * 32 + lane].
  const int row0 = blockIdx.x * WR * 16;
  float4* part = reinterpret_cast<float4*>(smem);
  const int NI = WR * MT * 32;
#pragma unroll
  for (int n = 0; n < MT; ++n)
    part[((size_t)warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  __syncthreads();
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < WK; ++p) add4(v, part[(size_t)p * NI + idx]);
    // Accumulator c of lane ln in token tile n: token 8 n + 2 (ln % 4) + c % 2, row (ln / 4) + 8 (c / 2).
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
    }
  }
}

int o_c12_gemv_ahead_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, int64_t stream) {
  auto kern = o_c12_gemv_ahead_kernel;
  if (m < 1 || m > MT * 8) return -5;
  const size_t sm = (size_t)WR * WK * MT * 512;  // one float4 per lane per token tile per warp
  static int max_dyn = -1;
  if (max_dyn < 0) max_dyn = raise_dyn_smem(kern);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(N / (WR * 16), 1, 1);
  lc.blockDim = dim3(WR * WK * 32, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), 0u, 0u);
  return (int)cudaGetLastError();
}
"""
)

o_c12_gemv_ahead_SHAPES = {(m, "o") for m in range(1, 17)}
o_c12_gemv_ahead_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int o_c12_gemv_ahead_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, "
    "int64_t stream);\n"
)
o_c12_gemv_ahead_ext = build(
    "o_c12_gemv_ahead", o_c12_gemv_ahead_CPP, o_c12_gemv_ahead_CUDA, ["o_c12_gemv_ahead_launch"]
)


def o_c12_gemv_ahead_pack(w):
    """W -> the plan: c12 (proven exact; raises otherwise), stream-ordered for the kernel's geometry."""
    pk = pack_format(w, 1)
    wp, esc = stream(pk["data"], pk["esc"], rt=1, wr=2, wk=4, ku=4, s=1)
    return {"wp": wp, "esc": esc, "t01": pk["t01"]}


def o_c12_gemv_ahead_launch(plan, x, out):
    rc = o_c12_gemv_ahead_ext.o_c12_gemv_ahead_launch(
        plan["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        plan["esc"].data_ptr(),
        x.shape[0],
        plan["t01"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("o_c12_gemv_ahead launch", rc)


def o_c12_gemv_ahead_verify(plan, w):
    """Every column as a one-hot input (16 per launch) must give its weight column exactly."""
    onehot(lambda x, out: o_c12_gemv_ahead_launch(plan, x, out), w, 16, "o_c12_gemv_ahead")


def o_c12_gemv_ahead_prepare(weights):
    w = weights["o"]
    if w.shape != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("o_c12_gemv_ahead: needs the o weight as CUDA bf16 [8192, 1024]")
    with torch.cuda.device(w.device):
        plan = o_c12_gemv_ahead_pack(w)
        o_c12_gemv_ahead_verify(plan, w)
        torch.cuda.synchronize(w.device)
    return plan


def o_c12_gemv_ahead_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "o") not in o_c12_gemv_ahead_SHAPES
        or x.shape[1] != 1024
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("o_c12_gemv_ahead: needs x as contiguous bf16 [1 to 16, 1024], 16-byte aligned")
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    o_c12_gemv_ahead_launch(state, x, out)
    return out


# ==== o_bf16_gemm_preload: m=17-32 o ====
# m = 1-32 o: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 1024] (plain BF16, pre-swizzled; no compression).
#
# A WGMMA GEMM with one 64-row x 32-token output tile per CTA (grid 128 x 1, one warpgroup, 196,736 B of shared
# memory). The CTA's whole k range fits in its 8-stage ring, so thread 0 issues every load up front (per stage one
# cp.async.bulk of a 64 x 128 W tile, pre-swizzled on the host into the 128-byte pattern WGMMA reads, and one TMA box
# of x, 32 tokens x 128 k) and the warpgroup consumes stages as they land with m64n32k16 WGMMAs, storing bf16 straight
# from the accumulators. The time is the 16 MiB weight stream: 128 CTAs each with 128 KiB in flight; L2 hints evict W
# first and keep x.
#
# Adapted from v18: its olayer projection<32, 128, 8, 1, 1, 1, 1>.

o_bf16_gemm_preload_CUDA = (
    r"""// m = 32 o: out bf16 [32, 8192] = x bf16 [32, 1024] @ W.T, W bf16 [8192, 1024]
// pre-swizzled in 64 x 64 tiles. Adapted from v18: its olayer projection.
"""
    + CUH_PTX
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + r"""
// Bounded wait: a broken transaction count traps (after 20 ms) instead of hanging.
MUSE_DEV void mbar_wait_parity_bounded(uint32_t b, int ph) {
  asm volatile(
      "{ .reg .pred ready, expired; .reg .b64 start, now, elapsed;\n"
      "mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\n"
      "mov.u64 start, %%globaltimer;\n"
      "WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\n"
      "mov.u64 now, %%globaltimer; sub.u64 elapsed,now,start;\n"
      "setp.gt.u64 expired,elapsed,20000000; @expired trap; bra WAIT;\n"
      "DONE: }" ::"r"(b),
      "r"(ph)
      : "memory");
}

// BN tokens per CTA, BK k per stage, ST stages; R = 64 weight rows per CTA (the WGMMA M); T tokens of x per tile.
constexpr int BN = 32, BK = 128, ST = 8, T = BN, R = 64;
constexpr int AB = 64 * BK * 2, SB = (64 + T) * BK * 2, IT = 1024 / BK;  // W bytes per stage, stage bytes, k steps

// Grid (8192 / 64 rows, m / 32 token tiles), one warpgroup: thread 0 fills the 8-stage ring (all 8 k steps of the
// CTA in flight at once), then the warpgroup issues m64n32k16 WGMMAs. Per stage: one cp.async.bulk of a 64 x 128 W
// tile (16 KiB, already in the 128-byte swizzle) and one TMA box of x (32 tokens x 128 k). Accumulators are stored
// straight to global memory as bf16.
// tw: a tensor map of W the kernel does not read (W is bulk-copied from w); it is part of the launch arguments.
__global__ __launch_bounds__(128) void o_bf16_gemm_preload_kernel(const __grid_constant__ CUtensorMap tw,
                                                                  const __grid_constant__ CUtensorMap tx,
                                                                  const uint8_t* w, __nv_bfloat16* out, int m) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base = smem_u32(sm), full = base + ST * SB;
  int tid = threadIdx.x, nt = blockIdx.x, mt = blockIdx.y;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load = [&](int i) {
    int s = i % ST;
    mbarrier_arrive_expect_tx(full + s * 8, SB);
    const uint8_t* src = w + ((long)nt * IT + i) * AB;
    bulk_load(base + s * SB, src, AB, full + s * 8, pw);
    tma_3d(base + s * SB + AB, &tx, mt * T, i * (BK / 64), full + s * 8, px);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; s++) mbarrier_init(full + s * 8, 1);
    fence_mbarrier_init();
#pragma unroll
    for (int i = 0; i < ST && i < IT; i++) load(i);
  }
  __syncthreads();
  float a[BN / 2];
#pragma unroll
  for (int j = 0; j < BN / 2; j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j])::"memory");
#pragma unroll 1
  for (int i = 0; i < IT; i++) {
    int s = i % ST;
    mbar_wait_parity_bounded(full + s * 8, (i / ST) & 1);
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < BK / 16; kk++) {
      uint64_t aw = sw128_desc(base + s * SB + (kk / 4) * 8192 + (kk % 4) * 32);
      uint64_t ax = sw128_desc(base + s * SB + AB + (kk / 4) * T * 128 + (tid / 128) * BN * 128 + (kk % 4) * 32);
      wgmma_ss_m64n32(a, aw, ax);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    // Keep one WGMMA group in flight; refill the stage the previous group read (never taken: ST covers all of k).
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
    int done = i - 1;
    if (done >= 0 && done + ST < IT && tid % 128 == 0) load(done + ST);
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
  int row = (tid % 128 / 32) * 16 + (tid % 32) / 4;
  int col = 2 * (tid % 4);
#pragma unroll
  for (int j = 0; j < BN / 8; j++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      int token = mt * T + (tid / 128) * BN + col + 8 * j;
      if (token < m) out[(long)token * 8192 + nt * R + row + 8 * h] = __float2bfloat16_rn(a[4 * j + 2 * h]);
      if (token + 1 < m)
        out[(long)(token + 1) * 8192 + nt * R + row + 8 * h] = __float2bfloat16_rn(a[4 * j + 2 * h + 1]);
    }
  }
}

int o_bf16_gemm_preload_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
  constexpr int SMEM = ST * (SB + 16);  // the stages and their barriers
  auto fn = o_bf16_gemm_preload_kernel;
  static bool configured = false;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (rc) return rc;
    configured = true;
  }
  CUtensorMap tw, tx;
  int rc = tensor_map_3d(&tw, (void*)w, 8192, 64, BK);
  if (rc) return rc;
  rc = tensor_map_3d(&tx, (void*)x, m, T, BK);
  if (rc) return rc;
  fn<<<dim3(8192 / R, (m + T - 1) / T), 128, SMEM, (cudaStream_t)stream>>>(tw, tx, (const uint8_t*)w,
                                                                           (__nv_bfloat16*)out, m);
  return int(cudaGetLastError());
}
"""
)

o_bf16_gemm_preload_SHAPES = {(m, "o") for m in range(1, 33)}
o_bf16_gemm_preload_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int o_bf16_gemm_preload_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
o_bf16_gemm_preload_ext = build(
    "o_bf16_gemm_preload", o_bf16_gemm_preload_CPP, o_bf16_gemm_preload_CUDA, ["o_bf16_gemm_preload_launch"]
)


def o_bf16_gemm_preload_pack(w):
    """W [n, k] -> 64-row x 64-k tiles [n / 64, k / 64, 64, 64] in the 128-byte swizzle (sw128_tiles)."""
    return sw128_tiles(w)


def o_bf16_gemm_preload_run(x, wp):
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = o_bf16_gemm_preload_ext.o_bf16_gemm_preload_launch(
        x.data_ptr(), wp.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    check_launch("o_bf16_gemm_preload launch", rc)
    return out


def o_bf16_gemm_preload_prepare(weights):
    w = weights["o"]
    if w.shape != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("o_bf16_gemm_preload: needs the o weight as CUDA bf16 [8192, 1024]")
    with torch.cuda.device(w.device):
        state = {"wp": o_bf16_gemm_preload_pack(w.contiguous())}
        o_bf16_gemm_preload_run(torch.zeros((32, 1024), dtype=torch.bfloat16, device=w.device), state["wp"])  # warm-up
        torch.cuda.synchronize(w.device)
    return state


def o_bf16_gemm_preload_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "o") not in o_bf16_gemm_preload_SHAPES
        or x.shape[1] != 1024
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("o_bf16_gemm_preload: needs x as contiguous bf16 [1 to 32, 1024], 16-byte aligned")
    return o_bf16_gemm_preload_run(x, state["wp"])


# ==== o_bf16_gemm_halfstage: m=33-128 o ====
# m = 1-128 o: out bf16 [m, 8192] = x @ W.T on the BF16 weight W [8192, 1024] (re-laid out once, values unchanged).
#
# 128 CTAs x 256 threads (one wave), CTA t computing output columns 64t..64t+63 for all 128 tokens. A producer thread
# streams W by bulk copy and x by 3D TMA into a 4-stage ring of 48 KB (k128 per stage); each stage lands as two k64
# parts
# with their own mbarrier, so the wgmma starts on part 0 while part 1 is in flight, and the previous stage's slot is
# released mid-stage, once part 0's wgmma group has retired it. W is packed stage-major in the 128-byte TMA swizzle, so
# all CTAs read one contiguous 2 MB span at a time. The consumer warpgroup runs m64n128k16 wgmma (W = A, x = B) into
# FP32
# and stores BF16 through shared memory (stmatrix.trans) as 16-byte rows. Bound by the W + x stream. Below 128 tokens
# the x box has m rows (out-of-bounds box rows are slow); tile rows past m feed only output rows that are not stored.
#
# Adapted from v18: its ol_projection<128, 128, 4, 3, 1, 1, 1> and weight swizzle-pack.

o_bf16_gemm_halfstage_CUDA = (
    r"""// m <= 128 o: out bf16 [m, 8192] = x bf16 [m, 1024] @ W.T, W bf16 [8192, 1024]
// pre-swizzled, stage-major. Adapted from v18: its ol_projection.
"""
    + CUH_PTX
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + r"""
// A stage lands as 2 k-parts with their own mbarrier: the wgmma starts on part 0 while part 1 is in flight. tw
// (unread), dbg (null) keep the parameter offsets. MB: tile rows past m keep stale smem, reaching only tokens past m.
template <bool MB>
__global__ __launch_bounds__(256) void o_bf16_gemm_halfstage_kernel(const __grid_constant__ CUtensorMap tw,
                                                                    const __grid_constant__ CUtensorMap tx,
                                                                    const uint8_t* w, __nv_bfloat16* out, int m,
                                                                    long long* dbg) {
  constexpr int BN = 128, BK = 128, ST = 4, HV = 2, T = 128, R_ = 64, CT = 128;
  constexpr int AB = 64 * BK * 2, SB = (64 + T) * BK * 2, IT = 1024 / BK, TH = 256;
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int KP = BK / 64 / HV, PB = SB / HV, WP = AB / HV;
  uint32_t base = smem_u32(sm), full = base + ST * SB, empty = full + ST * HV * 8;
  int tid = threadIdx.x, nt = blockIdx.x, mt = blockIdx.y;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load = [&](int i) {
    int s = i % ST;
#pragma unroll
    for (int h = 0; h < HV; h++) {
      uint32_t fb = full + (s * HV + h) * 8;
      mbarrier_arrive_expect_tx(fb, MB ? WP + m * 128 : PB);
      // W is stage-major: all CTAs' current stage is one contiguous 2 MB span.
      const uint8_t* src = w + ((long)i * (8192 / R_) + nt) * AB + h * WP;
      bulk_load(base + s * SB + h * WP, src, WP, fb, pw);
      tma_3d(base + s * SB + AB + h * KP * T * 128, &tx, mt * T, i * (BK / 64) + h * KP, fb, px);
    }
  };
  if (tid == CT) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
#pragma unroll
      for (int h = 0; h < HV; h++) mbarrier_init(full + (s * HV + h) * 8, 1);
      mbarrier_init(empty + s * 8, 1);
    }
    fence_mbarrier_init();
#pragma unroll
    for (int i = 0; i < ST; i++) load(i);
  }
  __syncthreads();
  if (tid >= CT) {
    if (tid == CT) {
#pragma unroll 1
      for (int i = ST; i < IT; i++) {
        mbar_wait_cta(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
        load(i);
      }
    }
  } else {
    float a[BN / 2];
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j])::"memory");
#pragma unroll 1
    for (int i = 0; i < IT; i++) {
      int s = i % ST;
      mbar_wait_cta(full + (s * HV) * 8, (i / ST) & 1);
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < BK / 16; kk++) {
        if (kk > 0 && kk % (BK / 16 / HV) == 0) {
          // Part 0 is its own commit group: after wait_group 1 the previous stage is done and its slot freed. The
          // wgmma.fence after the mid-stage wait keeps ptxas from serializing the wgmmas.
          asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
          asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
          for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
          if (i >= 1 && i - 1 + ST < IT && tid % 128 == 0 && kk == BK / 16 / HV)
            mbar_arrive(empty + ((i - 1) % ST) * 8);
          mbar_wait_cta(full + (s * HV + kk / (BK / 16 / HV)) * 8, (i / ST) & 1);
          asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        }
        uint64_t aw = sw128_desc(base + s * SB + (kk / 4) * 8192 + (kk % 4) * 32);
        uint64_t ax = sw128_desc(base + s * SB + AB + (kk / 4) * T * 128 + (tid / 128) * BN * 128 + (kk % 4) * 32);
        wgmma_ss_m64n128(a, aw, ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
    asm volatile("bar.sync 1,%0;" ::"n"(CT) : "memory");
#pragma unroll
    for (int j = 0; j < BN / 8; j++) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]);
      __nv_bfloat162 hi = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
      int rb = ((tid % 128) / 32) * 16 + ((tid % 16) / 8) * 8, cb = (tid / 128) * BN + 8 * j + (tid % 8);
      uint32_t d = base + 2 * (cb * 72 + rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::"r"(d), "r"(*(uint32_t*)&lo),
                   "r"(*(uint32_t*)&hi)
                   : "memory");
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int q = tid; q < T * (R_ / 8); q += TH) {  // kept rolled (4 trips per thread)
    int token = q / (R_ / 8), row = (q % (R_ / 8)) * 8;
    if (mt * T + token < m) {
      uint4 v = *(uint4*)((__nv_bfloat16*)sm + token * 72 + row);
      __nv_bfloat16* dst = out + (long)(mt * T + token) * 8192 + nt * R_ + row;
      *(uint4*)dst = v;
    }
  }
}

int o_bf16_gemm_halfstage_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
  constexpr int SMEM = 4 * ((64 + 128) * 128 * 2 + 8 * 2 + 8);  // ring + barriers (> the 18 KB epilogue tile)
  static bool configured = false;
  if (!configured) {
    for (auto k : {o_bf16_gemm_halfstage_kernel<false>, o_bf16_gemm_halfstage_kernel<true>}) {
      int rc = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
      if (rc) return rc;
    }
    configured = true;
  }
  const bool mb = m < 128;  // below 128 tokens: one token block and an x box of m rows
  auto kern = mb ? o_bf16_gemm_halfstage_kernel<true> : o_bf16_gemm_halfstage_kernel<false>;
  CUtensorMap tw, tx;
  int rc = tensor_map_3d(&tw, (void*)w, 8192, 64, 128);
  if (rc) return rc;
  rc = tensor_map_3d(&tx, (void*)x, m, mb ? m : 128, 64);
  if (rc) return rc;
  kern<<<dim3(128, (m + 127) / 128), 256, SMEM, (cudaStream_t)stream>>>(tw, tx, (const uint8_t*)w, (__nv_bfloat16*)out,
                                                                        m, nullptr);
  return int(cudaGetLastError());
}
"""
)

o_bf16_gemm_halfstage_SHAPES = {(m, "o") for m in range(1, 129)}
o_bf16_gemm_halfstage_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int o_bf16_gemm_halfstage_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
o_bf16_gemm_halfstage_ext = build(
    "o_bf16_gemm_halfstage", o_bf16_gemm_halfstage_CPP, o_bf16_gemm_halfstage_CUDA, ["o_bf16_gemm_halfstage_launch"]
)


def o_bf16_gemm_halfstage_pack(w):
    """W [8192, 1024] -> [8 stages][128 tiles][2 k-blocks][64 rows][64 k], 128-byte swizzled 64 x 64 blocks."""
    return sw128_tiles(w).reshape(128, 8, 2, 64, 64).permute(1, 0, 2, 3, 4).contiguous()


def o_bf16_gemm_halfstage_run(x, W, e):
    out = torch.empty((x.shape[0], 8192), dtype=torch.bfloat16, device=x.device)
    rc = e.o_bf16_gemm_halfstage_launch(
        x.data_ptr(), W.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    check_launch("o_bf16_gemm_halfstage launch", rc)
    return out


def o_bf16_gemm_halfstage_check(W, w, e):
    """Random rows against FP64 (relative L2 and per element), then at m = 33 and 127; raises on failure."""
    g = torch.Generator(device=w.device).manual_seed(1234)
    for _ in range(3):
        x = torch.randn((128, 1024), generator=g, device=w.device, dtype=torch.float32).to(torch.bfloat16)
        out, ref = o_bf16_gemm_halfstage_run(x, W, e).double(), x.double() @ w.double().T
        err = float((out - ref).norm() / ref.norm())
        rms = ref.square().mean(dim=1, keepdim=True).sqrt()
        # Margins inside the judge's 1%: an exact-weight GEMM errs only by FP32 sum order and BF16 output.
        bad = int(((out - ref).abs() > 0.01 * ref.abs() + 0.01 * rms).sum())
        if not torch.isfinite(out).all() or err > 5e-3 or bad:
            raise RuntimeError(f"o_bf16_gemm_halfstage: check failed (rel L2 {err:.3e}, {bad} elements off)")
    random_rows(lambda x, out: out.copy_(o_bf16_gemm_halfstage_run(x, W, e)), w, (33, 127), "o_bf16_gemm_halfstage")


def o_bf16_gemm_halfstage_prepare(weights):
    w = weights["o"]
    if w.shape != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("o_bf16_gemm_halfstage: needs the o weight as CUDA bf16 [8192, 1024]")
    if torch.cuda.get_device_capability(w.device) != (9, 0):
        raise RuntimeError("o_bf16_gemm_halfstage: needs compute capability 9.0")
    with torch.cuda.device(w.device):
        state = {"W": o_bf16_gemm_halfstage_pack(w.contiguous()), "ext": o_bf16_gemm_halfstage_ext}
        o_bf16_gemm_halfstage_check(state["W"], w, o_bf16_gemm_halfstage_ext)
        torch.cuda.synchronize(w.device)
    return state


def o_bf16_gemm_halfstage_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "o") not in o_bf16_gemm_halfstage_SHAPES
        or x.shape[1] != 1024
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.device != state["W"].device
        or x.data_ptr() % 16
    ):
        raise RuntimeError(
            "o_bf16_gemm_halfstage: needs x as contiguous bf16 [1 to 128, 1024] on the weight's "
            "device, 16-byte aligned"
        )
    return o_bf16_gemm_halfstage_run(x, state["W"], state["ext"])


# ==== o_bf16_gemm: m=256 o ====
# m = 1-256 o: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 1024] (plain BF16, pre-swizzled; no compression).
#
# One 64-row x 256-token output tile per CTA (128 CTAs x 256 threads): a producer thread keeps a 5-stage mbarrier ring
# full (per stage a cp.async.bulk of a host-swizzled 64 x 64 W tile and a TMA box of x, 256 tokens x 64 k), one
# warpgroup
# issues m64n256k16 wgmma with one group in flight, and the epilogue goes through shared memory (stmatrix) to 16-byte
# stores. All tokens share each W tile, so W is read from DRAM once; L2 hints evict W first, keep x.
#
# Adapted from v18: its rl_early_projection<256, 64, 5, 7, 1, 1, 1>.

o_bf16_gemm_CUDA = (
    r"""// m = 256 o: out bf16 [256, 8192] = x bf16 [256, 1024] @ W.T, W bf16 [8192, 1024] pre-swizzled
// in 64 x 64 tiles. Adapted from v18: its rl_early_projection.
"""
    + CUH_PTX
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + r"""
// ST = 5: the most 40 KiB stages that fit the 227 KiB opt-in.
constexpr int BN = 256, BK = 64, ST = 5, T = BN, R = 64;
constexpr int AB = 64 * BK * 2, SB = (64 + T) * BK * 2, IT = 1024 / BK;  // W bytes per stage, stage bytes, k steps
constexpr int CT = 128, TH = CT + 128;  // consumer threads (one warpgroup), all threads (+ producer)

// tw (unread: W is bulk-copied, pre-swizzled) keeps the parameter offsets.
__global__ __launch_bounds__(TH) void o_bf16_gemm_kernel(const __grid_constant__ CUtensorMap tw,
                                                         const __grid_constant__ CUtensorMap tx, const uint8_t* w,
                                                         __nv_bfloat16* out, int m) {
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base = smem_u32(sm), full = base + ST * SB, empty = full + ST * 8;
  int tid = threadIdx.x, nt = blockIdx.x, mt = blockIdx.y;
  uint64_t pw, px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load = [&](int i) {
    int s = i % ST;
    mbarrier_arrive_expect_tx(full + s * 8, SB);
    const uint8_t* src = w + ((long)nt * IT + i) * AB;
    bulk_load(base + s * SB, src, AB, full + s * 8, pw);
    tma_3d(base + s * SB + AB, &tx, mt * T, i * (BK / 64), full + s * 8, px);
  };
  if (tid == CT) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
      mbarrier_init(full + s * 8, 1);
      mbarrier_init(empty + s * 8, 1);
    }
    fence_mbarrier_init();
  }
  __syncthreads();
  if (tid == CT) {
#pragma unroll
    for (int i = 0; i < ST && i < IT; i++) load(i);
  }
  if (tid >= CT) {
    if (tid == CT) {
#pragma unroll 1
      for (int i = ST; i < IT; i++) {
        mbar_wait_cta(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
        load(i);
      }
    }
  } else {
    float a[BN / 2];
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j])::"memory");
#pragma unroll 1
    for (int i = 0; i < IT; i++) {
      int s = i % ST;
      mbar_wait_cta(full + s * 8, (i / ST) & 1);
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < BK / 16; kk++) {
        uint64_t aw = sw128_desc(base + s * SB + (kk / 4) * 8192 + (kk % 4) * 32);
        uint64_t ax = sw128_desc(base + s * SB + AB + (kk / 4) * T * 128 + (tid / 128) * BN * 128 + (kk % 4) * 32);
        wgmma_ss_m64n256(a, aw, ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      // One WGMMA group in flight; release the stage the previous group read.
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
      int done = i - 1;
      if (done >= 0 && done + ST < IT && tid % 128 == 0) mbar_arrive(empty + (done % ST) * 8);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(a[j])::"memory");
    asm volatile("bar.sync 1,%0;" ::"n"(CT) : "memory");
#pragma unroll
    for (int j = 0; j < BN / 8; j++) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]);
      __nv_bfloat162 hi = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
      int rb = ((tid % 128) / 32) * 16 + ((tid % 16) / 8) * 8, cb = (tid / 128) * BN + 8 * j + (tid % 8);
      uint32_t d = base + 2 * (cb * 72 + rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::"r"(d), "r"(*(uint32_t*)&lo),
                   "r"(*(uint32_t*)&hi)
                   : "memory");
    }
  }
  __syncthreads();
  for (int q = tid; q < T * (R / 8); q += TH) {
    int token = q / (R / 8), row = (q % (R / 8)) * 8;
    if (mt * T + token < m)
      *(uint4*)(out + (long)(mt * T + token) * 8192 + nt * R + row) = *(uint4*)((__nv_bfloat16*)sm + token * 72 + row);
  }
}

int o_bf16_gemm_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
  constexpr int SMEM = ST * (SB + 16);  // the stages and their full / empty barriers (the epilogue reuses stage 0)
  static_assert(T * 72 * 2 <= SMEM);
  auto fn = o_bf16_gemm_kernel;
  static bool configured = false;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (rc) return rc;
    configured = true;
  }
  CUtensorMap tw, tx;
  int rc = tensor_map_3d(&tw, (void*)w, 8192, 64, BK);
  if (rc) return rc;
  rc = tensor_map_3d(&tx, (void*)x, m, T, BK);
  if (rc) return rc;
  fn<<<dim3(8192 / R, (m + T - 1) / T), TH, SMEM, (cudaStream_t)stream>>>(tw, tx, (const uint8_t*)w,
                                                                          (__nv_bfloat16*)out, m);
  return int(cudaGetLastError());
}
"""
)

o_bf16_gemm_SHAPES = {(m, "o") for m in range(1, 257)}
o_bf16_gemm_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int o_bf16_gemm_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
o_bf16_gemm_ext = build("o_bf16_gemm", o_bf16_gemm_CPP, o_bf16_gemm_CUDA, ["o_bf16_gemm_launch"])


def o_bf16_gemm_pack(w):
    """W [n, k] -> 64 x 64 tiles in (row tile, k tile) order in the 128-byte swizzle, flattened to [n, k]."""
    n, k = w.shape
    return sw128_tiles(w).reshape(n, k)


def o_bf16_gemm_run(x, wp):
    out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
    rc = o_bf16_gemm_ext.o_bf16_gemm_launch(
        x.data_ptr(), wp.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream(x.device).cuda_stream
    )
    check_launch("o_bf16_gemm launch", rc)
    return out


def o_bf16_gemm_prepare(weights):
    w = weights["o"]
    if w.shape != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("o_bf16_gemm: needs the o weight as CUDA bf16 [8192, 1024]")
    with torch.cuda.device(w.device):
        state = {"wp": o_bf16_gemm_pack(w.contiguous())}
        o_bf16_gemm_run(torch.zeros((256, 1024), dtype=torch.bfloat16, device=w.device), state["wp"])  # warm-up
        torch.cuda.synchronize(w.device)
    return state


def o_bf16_gemm_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "o") not in o_bf16_gemm_SHAPES
        or x.shape[1] != 1024
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("o_bf16_gemm: needs x as contiguous bf16 [1 to 256, 1024], 16-byte aligned")
    return o_bf16_gemm_run(x, state["wp"])


# ==== pooler_c11_gemv: m=1 pooler ====
# m = 1 pooler: out bf16 [1, 4096] = x @ W.T, W bf16 [4096, 8192] held in c11, a lossless 11-bit format.
#
# c11 stores each weight as its low byte plus a 3-bit code (a 2-bit offset into the matrix's most populated 4-exponent
# window, and the sign): 46.1 MB of stream instead of 67.1 MB. Weights outside the window (~1.4%, zeros included) are
# stored as code 0 and decode to W0 = 2^(2 base - 127); each CTA's escape blob (u16 group starts, then u32 entries
# w | k << 16 | row << 25) is bulk-copied into shared memory and each lane adds -W0 * sum x + sum w * x for its rows.
# The kernel: 128 CTAs x 32 warps (2 row-warps x 16 K-warps), one 16 x 512 tile per warp, one chunk in flight, decode
# by byte permutes into mma.sync A fragments; the last 2 steps of every tile are claimable by any warp of the CTA (work
# stealing through a shared-memory counter per tile), which evens out the warps' finishing times; the tail reduces FP32
# partials in shared memory without atomics, in an order that keeps one-hot rows exact. The kernel is bound by the
# weight stream; prepare proves the format exact (CPU decode) and checks every one-hot column on the GPU.
#
# Adapted from v18: its small-m register-direct mma.sync GEMV (loads, prmt decode, MMA).

pooler_c11_gemv_CUDA = (
    r"""// m = 1 pooler: out bf16 [1, 4096] = x bf16 [1, 8192] @ W.T, W bf16 [4096, 8192] in the
// lossless c11 format. Adapted from v18: its small-m register-direct mma.sync GEMV.
"""
    + CUH_PTX
    + CUH_C11
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_COPY_ASYNC
    + r"""
// mbarrier test without ptx.cuh's .acquire.cluster (this kernel has no cluster)
MUSE_DEV bool mbar_try_cta(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok)
               : "r"(bar)
               : "memory");
  return ok != 0;
}

// Geometry: 128 CTAs x 32 warps (2 row-warps x 16 K-warps); a warp owns a 16-row x 512-k tile, 8 steps of 64 k with
// one 1408 B chunk in flight (step s of all warps contiguous). Escaped weights are stored as code 0 / low byte 0 /
// sign 0, so the loop decodes them to W0 = 2^(2 base - 127) and does no escape work; each lane corrects its two
// output rows by -W0 * sum x + sum w * x over the CTA's escape blob (u16 group starts for the 256 (warp, row pair)
// groups, then u32 entries w | k-in-warp << 16 | row << 25; one bulk copy to shared memory). Work stealing: the last
// D steps of every tile are claimed through a per-tile smem counter; a warp done with its own tile takes other tiles'
// unclaimed steps, each stolen chunk's partial in its own smem slot. Tail without atomics: warp 0 sums (acc + stolen
// partials), then -W0 * sum x, then sum w * x, all FP32 (in that order one-hot rows stay exact).
__global__ void __launch_bounds__(1024)
    pooler_c11_gemv_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                           __nv_bfloat16* __restrict__ out, const unsigned char* __restrict__ blob, uint32_t T0,
                           int blob_bytes) {
  constexpr int WR = 2, KU = 8, NW = 32, K = 8192, N = 4096, RB = 32, G = (N / RB) * NW, HB = 528, D = 2, KF = KU - D;
  const uint32_t T1 = T0 | 0x80808080u;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  __shared__ int s_cl[NW];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int gw = blockIdx.x * NW + warp;
  float* part = reinterpret_cast<float*>(smem);       // [3][16 K-warps][RB]: acc, -W0 sum x, sum w x
  float* sb = reinterpret_cast<float*>(smem + 6144);  // [NW tiles][D][16 rows] stolen-chunk partials
  unsigned char* xsm = smem + 6144 + 2048 * D;        // x [K]
  unsigned char* bsm = xsm + 2 * K;                   // escape blob
  const uint32_t bar = smem_u32(&s_bar);

  uint4 xs[2];
  {
    const __nv_bfloat16* xp = x + (size_t)wk * KU * 64 + (lane & 3) * 16 + (lane >> 2) * 64;
    xs[0] = ldx(xp);
    xs[1] = ldx(xp + 8);
  }
  int4 w[3];
  auto load = [&](int t, int s) {
    const int4* q = wp + ((size_t)s * G + blockIdx.x * NW + t) * 88 + lane;
    w[0] = ldw(q);
    w[1] = ldw(q + 32);
    const uint32_t* cw = reinterpret_cast<const uint32_t*>(q - lane + 64) + lane;
    w[2].x = (int)ld_nc_noalloc_u32(cw);
    w[2].y = (int)ld_nc_noalloc_u32(cw + 32);
    w[2].z = (int)ld_nc_noalloc_u32(cw + 64);
  };
  const int4* qp = wp + (size_t)gw * 88 + lane;  // own fixed steps: bumped by one step's stride per load
  auto loadf = [&]() {
    w[0] = ldw(qp);
    w[1] = ldw(qp + 32);
    const uint32_t* cw = reinterpret_cast<const uint32_t*>(qp - lane + 64) + lane;
    w[2].x = (int)ld_nc_noalloc_u32(cw);
    w[2].y = (int)ld_nc_noalloc_u32(cw + 32);
    w[2].z = (int)ld_nc_noalloc_u32(cw + 64);
    qp += (size_t)G * 88;
  };
  loadf();
  for (int i = tid; i < NW * D * 16; i += 1024) sb[i] = 0.f;
  if (tid < NW) s_cl[tid] = 0;
  if (tid == 0) {
    mbarrier_init(bar, 1);
    fence_mbarrier_init();
  }
  __syncthreads();
  if (tid == 0) {
    mbarrier_arrive_expect_tx(bar, (uint32_t)blob_bytes);
    cp_async_bulk(smem_u32(bsm), blob + (size_t)blockIdx.x * blob_bytes, (uint32_t)blob_bytes, bar);
  }

  auto blob_wait = [&]() {  // bounded: a broken transaction count traps instead of hanging
    if (!mbar_try_cta(bar)) {
      uint64_t t0, t1;
      t0 = globaltimer();
      do {
        t1 = globaltimer();
        if (t1 - t0 > 20000000ull) __trap();
      } while (!mbar_try_cta(bar));
    }
  };
  const uint16_t* hdr = reinterpret_cast<const uint16_t*>(bsm);
  const uint32_t* ent = reinterpret_cast<const uint32_t*>(bsm + HB);
  const int gi = warp * 8 + (lane >> 2);
  float c0 = 0.f, c1 = 0.f, s0 = 0.f, s1 = 0.f;
  auto correct = [&]() {
    blob_wait();
    const int eb = hdr[gi], ee = hdr[gi + 1];
    const uint16_t* xk = reinterpret_cast<const uint16_t*>(xsm) + wk * KU * 64;
    int i = eb + (lane & 3);
    for (; i + 4 < ee; i += 8) {
      const uint32_t ea = ent[i], eb2 = ent[i + 4];
      const float xa = __uint_as_float((uint32_t)xk[(ea >> 16) & 511u] << 16);
      const float xb = __uint_as_float((uint32_t)xk[(eb2 >> 16) & 511u] << 16);
      const float wa = __uint_as_float(ea << 16), wb = __uint_as_float(eb2 << 16);
      if (ea & (1u << 28)) {
        c1 = fmaf(wa, xa, c1);
        s1 += xa;
      } else {
        c0 = fmaf(wa, xa, c0);
        s0 += xa;
      }
      if (eb2 & (1u << 28)) {
        c1 = fmaf(wb, xb, c1);
        s1 += xb;
      } else {
        c0 = fmaf(wb, xb, c0);
        s0 += xb;
      }
    }
    if (i < ee) {
      const uint32_t ea = ent[i];
      const float xa = __uint_as_float((uint32_t)xk[(ea >> 16) & 511u] << 16);
      const float wa = __uint_as_float(ea << 16);
      if (ea & (1u << 28)) {
        c1 = fmaf(wa, xa, c1);
        s1 += xa;
      } else {
        c0 = fmaf(wa, xa, c0);
        s0 += xa;
      }
    }
#pragma unroll
    for (int d = 1; d <= 2; d <<= 1) {
      c0 += __shfl_xor_sync(0xffffffffu, c0, d);
      c1 += __shfl_xor_sync(0xffffffffu, c1, d);
      s0 += __shfl_xor_sync(0xffffffffu, s0, d);
      s1 += __shfl_xor_sync(0xffffffffu, s1, d);
    }
  };
  // claim the next dynamic step of tile t: KF + j, or -1 when all D are taken
  auto claim = [&](int t) {
    int j = 0;
    if (lane == 0) j = atomicAdd(&s_cl[t], 1);
    j = __shfl_sync(0xffffffffu, j, 0);
    return j < D ? KF + j : -1;
  };
  // decode the chunk in w (sign folded into the prmt selector; one mask per code word)
  auto decode = [&](uint32_t* A) {
    // code words: quarter q < 3 in word q (low half: values 0-3, high half: 4-7, 3 bits per nibble); quarter 3's
    // bit b of each code in word b's nibble bit 3 (prmt reads only selector bits 0-15)
    const uint32_t C0 = (uint32_t)w[2].x, C1 = (uint32_t)w[2].y, C2 = (uint32_t)w[2].z;
    const uint32_t s3l = ((C0 >> 3) & 0x11111111u) | ((C1 >> 2) & 0x22222222u) | ((C2 >> 1) & 0x44444444u);
    const uint32_t M0 = C0 & 0x77777777u, M1 = C1 & 0x77777777u, M2 = C2 & 0x77777777u;
    dec11(w[0].x, w[0].y, M0, M0 >> 16, T0, T1, A + 0);
    dec11(w[0].z, w[0].w, M1, M1 >> 16, T0, T1, A + 4);
    dec11(w[1].x, w[1].y, M2, M2 >> 16, T0, T1, A + 8);
    dec11(w[1].z, w[1].w, s3l, s3l >> 16, T0, T1, A + 12);
  };
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};  // two MMA chains (k16 quarters 0-1, 2-3)
  // x B-fragments of step s: the 8 words of lane (s << 2) | (lane & 3)
  auto bfrag = [&](uint32_t* b, int src) {
    b[0] = __shfl_sync(0xffffffffu, xs[0].x, src);
    b[1] = __shfl_sync(0xffffffffu, xs[0].y, src);
    b[2] = __shfl_sync(0xffffffffu, xs[0].z, src);
    b[3] = __shfl_sync(0xffffffffu, xs[0].w, src);
    b[4] = __shfl_sync(0xffffffffu, xs[1].x, src);
    b[5] = __shfl_sync(0xffffffffu, xs[1].y, src);
    b[6] = __shfl_sync(0xffffffffu, xs[1].z, src);
    b[7] = __shfl_sync(0xffffffffu, xs[1].w, src);
  };
  auto mma4 = [&](const uint32_t* A, const uint32_t* b) {
#pragma unroll
    for (int q = 0; q < 4; ++q) mma(q < 2 ? acc : acc2, A + 4 * q, b[2 * q], b[2 * q + 1]);
  };
  const float W0 = __uint_as_float((T0 & 0xFFu) << 24);
  const int r0 = wr * 16 + (lane >> 2);
  {  // x slice of this K-warp to smem (the corrections read it)
    uint4* xd = reinterpret_cast<uint4*>(xsm + 2 * (wk * KU * 64 + (lane >> 2) * 64 + (lane & 3) * 16));
    xd[0] = xs[0];
    xd[1] = xs[1];
    __syncwarp();
  }
  // fixed steps 0 .. KF-2: no per-step control beyond the trip count
  int src = lane & 3;
#pragma unroll 1
  for (int si = 0; si < KF - 1; ++si) {
    uint32_t A[16];
    decode(A);
    loadf();
    uint32_t b[8];
    bfrag(b, src);  // shuffles after the load issue
    src += 4;
    mma4(A, b);
  }
  // last fixed step: claim the first dynamic step late (after the decode), correct during its flight
  int nx;
  {
    uint32_t A[16];
    decode(A);
    nx = claim(warp);
    if (nx >= 0) load(warp, nx);
    uint32_t b[8];
    bfrag(b, src);
    mma4(A, b);
    correct();
    if ((lane & 3) == 0) {
      part[512 + wk * RB + r0] = -W0 * s0;
      part[512 + wk * RB + r0 + 8] = -W0 * s1;
      part[1024 + wk * RB + r0] = c0;
      part[1024 + wk * RB + r0 + 8] = c1;
    }
  }
#pragma unroll 1
  while (nx >= 0) {
    const int sx = (nx << 2) | (lane & 3);
    uint32_t A[16];
    decode(A);
    nx = claim(warp);
    if (nx >= 0) load(warp, nx);
    uint32_t b[8];
    bfrag(b, sx);
    mma4(A, b);
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) acc[c] += acc2[c];
  if ((lane & 3) == 0) {
    part[wk * RB + r0] = acc[0];
    part[wk * RB + r0 + 8] = acc[2];
  }
  // steal: other tiles' unclaimed dynamic steps (x from global: 16 KB, L2-resident)
#pragma unroll 1
  while (true) {
    const int cl = *(volatile int*)(s_cl + lane);
    uint32_t mk = __ballot_sync(0xffffffffu, cl < D);
    if (!mk) break;
    const int r1 = (warp + 1) & 31;
    const int t = (__ffs(__funnelshift_r(mk, mk, r1)) - 1 + r1) & 31;  // first open tile after this warp's
    const int s = claim(t);
    if (s < 0) continue;
    load(t, s);
    const __nv_bfloat16* xp = x + (size_t)(t / WR) * KU * 64 + s * 64 + (lane & 3) * 16;
    const uint4 xa = ldx(xp), xb = ldx(xp + 8);
    const uint32_t b[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    uint32_t A[16];
    decode(A);
    float e[4] = {0.f, 0.f, 0.f, 0.f}, e2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < 4; ++q) mma(q < 2 ? e : e2, A + 4 * q, b[2 * q], b[2 * q + 1]);
    if ((lane & 3) == 0) {
      float* d = sb + (t * D + (s - KF)) * 16 + (lane >> 2);
      d[0] = e[0] + e2[0];
      d[8] = e[2] + e2[2];
    }
  }
  __syncthreads();
  if (warp == 0) {
    // row lane: owner acc + stolen partials, then -W0 sum x, then sum w x (exact on one-hot rows)
    const int lw = lane >> 4, lr = lane & 15;
    float p[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float v = part[j * RB + lane];
#pragma unroll
      for (int d = 0; d < D; ++d) v += sb[((2 * j + lw) * D + d) * 16 + lr];
      p[j] = v;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] += p[j + 8];
#pragma unroll
    for (int j = 0; j < 4; ++j) p[j] += p[j + 4];
    p[0] += p[2];
    p[1] += p[3];
    float ca[16], cb[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      ca[j] = part[512 + j * RB + lane];
      cb[j] = part[1024 + j * RB + lane];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      ca[j] += ca[j + 8];
      cb[j] += cb[j + 8];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ca[j] += ca[j + 4];
      cb[j] += cb[j + 4];
    }
    ca[0] += ca[2];
    ca[1] += ca[3];
    cb[0] += cb[2];
    cb[1] += cb[3];
    out[blockIdx.x * RB + lane] = __float2bfloat16_rn(((p[0] + p[1]) + (ca[0] + ca[1])) + (cb[0] + cb[1]));
  }
}

int pooler_c11_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t blob, int64_t t0, int blob_bytes,
                           int64_t stream) {
  const int sm = 6144 + 2048 * 2 + 2 * 8192 + blob_bytes;
  static int set = 0;
  if (sm > set) {
    if (cudaFuncSetAttribute(pooler_c11_gemv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess)
      return -6;
    set = sm;
  }
  pooler_c11_gemv_kernel<<<128, 1024, sm, (cudaStream_t)stream>>>(
      reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const unsigned char*>(blob), (uint32_t)t0, blob_bytes);
  return (int)cudaGetLastError();
}
"""
)

pooler_c11_gemv_SHAPES = {(1, "pooler")}
pooler_c11_gemv_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int pooler_c11_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t blob, int64_t t0, int blob_bytes, "
    "int64_t stream);\n"
)
pooler_c11_gemv_ext = build("pooler_c11_gemv", pooler_c11_gemv_CPP, pooler_c11_gemv_CUDA, ["pooler_c11_gemv_launch"])

# row-warps, K-warps, steps, warps per CTA, blob header bytes (257 u16 group starts, padded to a 16 B multiple)
pooler_c11_gemv_WR, pooler_c11_gemv_WK, pooler_c11_gemv_KU, pooler_c11_gemv_NW, pooler_c11_gemv_HB = 2, 16, 8, 32, 528


def pooler_c11_gemv_pack(w):
    """c11 pack: stream-ordered main data (escaped slots stored as 0 -> W0) + per-CTA escape blobs. Proved exact."""
    v = units(w, dtype=torch.int64)
    R, C = v.shape[:2]
    dev = v.device
    data, base, inwin = c11_bytes(v)
    nc = R // pooler_c11_gemv_WR
    # escapes -> per-CTA blobs, grouped by (warp, row pair g = row & 7)
    er, ec, row, kc, ev = c11_escapes(v, inwin)
    cta, warp = er // pooler_c11_gemv_WR, (ec // pooler_c11_gemv_KU) * pooler_c11_gemv_WR + er % pooler_c11_gemv_WR
    kl = (ec % pooler_c11_gemv_KU) * 64 + kc
    blob, ne = c11_blob(
        cta * 256 + warp * 8 + (row & 7), ev | kl << 16 | row << 25, nc, 256, pooler_c11_gemv_HB, "pooler_c11_gemv"
    )
    # exactness proof: main decode (escaped slots must read W0) + the blob decoded back == W
    val = c11_unpack(data, base)
    if not bool((val[~inwin] == base << 8).all()):
        raise RuntimeError("pooler_c11_gemv: escaped slots do not decode to W0")
    cta_e, grp, erow, ekl, wv = c11_blob_entries(
        blob, 256, pooler_c11_gemv_HB, ne, int((~inwin).sum()), "pooler_c11_gemv"
    )
    wq = grp // 8
    c11_restore(
        val,
        cta_e * pooler_c11_gemv_WR + wq % pooler_c11_gemv_WR,
        (wq // pooler_c11_gemv_WR) * pooler_c11_gemv_KU + ekl // 64,
        erow,
        ekl % 64,
        wv,
    )
    if not torch.equal(val, v):
        raise RuntimeError("pooler_c11_gemv: pack is not exact")
    # stream: step si of all warps contiguous
    g = torch.arange(nc * pooler_c11_gemv_NW, device=dev)
    tl = (g // pooler_c11_gemv_NW) * pooler_c11_gemv_WR + (g % pooler_c11_gemv_NW) % pooler_c11_gemv_WR
    flat = data.view(R * C, 1408)
    wp = torch.cat(
        [
            flat[tl * C + ((g % pooler_c11_gemv_NW) // pooler_c11_gemv_WR) * pooler_c11_gemv_KU + si].reshape(-1)
            for si in range(pooler_c11_gemv_KU)
        ]
    ).contiguous()
    return {"wp": wp, "blob": blob.contiguous(), "blob_bytes": blob.shape[1] * 4, "t0": c11_table(base)}


def pooler_c11_gemv_run(state, x, out):
    rc = pooler_c11_gemv_ext.pooler_c11_gemv_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["blob"].data_ptr(),
        state["t0"],
        state["blob_bytes"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("pooler_c11_gemv launch", rc)
    return out


def pooler_c11_gemv_verify(state, w):
    """Every column as a one-hot input must reproduce W exactly; random inputs within a quarter of the tolerance."""
    n, k = w.shape
    onehot(lambda x, out: pooler_c11_gemv_run(state, x, out), w, 1, "pooler_c11_gemv")
    # not verify.random_rows: its last row is the spike, so at m = 1 it would test no random row
    gen = torch.Generator(device=w.device).manual_seed(11)
    x = torch.randn((1, k), generator=gen, device=w.device).to(torch.bfloat16)
    out = pooler_c11_gemv_run(state, x, torch.empty(1, n, dtype=torch.bfloat16, device=w.device))
    ref = x.double() @ w.double().T
    err = float((out.double() - ref).norm() / ref.norm())
    if err > REL_TOL or not bool(torch.isfinite(out.float()).all()):
        raise RuntimeError(f"pooler_c11_gemv verify: random rel err {err:.5f}")


def pooler_c11_gemv_prepare(weights):
    w = weights["pooler"]
    if w.shape != (4096, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("pooler_c11_gemv: needs the pooler weight as CUDA bf16 [4096, 8192]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = pooler_c11_gemv_pack(w)
        pooler_c11_gemv_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


def pooler_c11_gemv_kernel_fn(data, state):
    x = data["x"]
    if x.shape != (1, 8192) or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise RuntimeError("pooler_c11_gemv: needs x as contiguous bf16 [1, 8192], 16-byte aligned")
    return pooler_c11_gemv_run(state, x, torch.empty((1, 4096), device=x.device, dtype=torch.bfloat16))


# ==== pooler_c12_gemv: m=2-8 pooler ====
# m = 2-8 pooler: out bf16 [m, 4096] = x @ W.T, W bf16 [4096, 8192] held in c12, a lossless 12-bit format.
#
# c12 stores each weight as its low byte plus a 4-bit code (a 3-bit offset into the matrix's most populated 8-exponent
# window, and the sign): 48 MiB of stream instead of 64 MiB. The window base is rounded up to a multiple of 8 (bp), so
# the kernel decodes the exponent as bp | d with one LOP3 per 4 high bytes; every weight then reads as 4^(bp - base)
# times the true one, exactly, and the epilogue scales back by 4^-(bp - base). The rare weights outside the window
# (zeros, outliers) are fixed by per-warp escape lists (one entry per lane) XOR-patched into the A registers. The
# kernel: 128 CTAs x 32 warps (2 row-warps x 16 K-warps), one 16 x 512 tile per warp, 8 fully unrolled steps of one 1536
# B chunk in flight; the next chunk is issued after the step's decode, pinned between two never-taken clock branches
# (ptxas otherwise hoists or sinks the loads); x's B fragments straight from L2; two MMA accumulator chains; the 16
# K-warps' FP32 partials reduce through shared memory, one output per thread on 256 threads. The kernel is bound by
# the weight stream; prepare proves the format exact (CPU decode) and checks every one-hot column and random inputs on
# the GPU.
#
# m < 8 runs an instance for that m: x rows past m - 1 read row m - 1 and their output rows are not stored.
#
# Adapted from v18: its smallm2 c12 register-direct mma.sync GEMV.

pooler_c12_gemv_CUDA = (
    r"""// m = 2-8 pooler: out bf16 [m, 4096] = x bf16 [m, 8192] @ W.T, W bf16 [4096, 8192] in the
// lossless c12 format. Adapted from v18: its smallm2 c12 register-direct mma.sync GEMV.
"""
    + CUH_PTX
    + CUH_C12
    + r"""
// 128 CTAs x 32 warps (warp = 2 * K-warp + row-warp); a warp owns 16 rows x 512 k: 8 steps of 64 k, one 1536 B chunk
// (3 x 16 B per lane) in flight, the next chunk issued after the step's decode between two order points (fully
// unrolled); step s of all warps is contiguous. x (8 tokens) B fragments straight from global/L2 at the top of each
// step; two accumulator chains. Escapes: per-warp lists of 32 entries, one per lane, patched into the A registers.
// The 16 K-warps' FP32 partials reduce through shared memory (no atomics): one output per thread on 256 threads, a
// 4-level FP32 tree, then the exact 4^-(bp - base) scale. MV < 8 valid tokens: x rows past MV - 1 read row MV - 1,
// which reaches only output rows past it; those are not stored.
template <int MV>
__global__ void __launch_bounds__(1024)
    pooler_c12_gemv_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                           __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, uint32_t T0, float osc) {
  constexpr int KU = 8, NW = 32, K = 8192, N = 4096, G = (N / 32) * NW;
  constexpr size_t SS = (size_t)G * 96;  // int4 per step
  __shared__ __align__(16) float4 part[NW * 32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wk = warp >> 1;
  const int gw = blockIdx.x * NW + warp;

  const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);
  const int4* q = wp + (size_t)gw * 96 + lane;
  const __nv_bfloat16* xp = MV < 8 ? x + (size_t)min(lane >> 2, MV - 1) * K + wk * 512 + (lane & 3) * 16
                                   : x + (size_t)(lane >> 2) * K + wk * 512 + (lane & 3) * 16;
  int4 w0 = ldw(q), w1 = ldw(q + 32), w2 = ldw(q + 64);
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0), nseq = nxt >> 18;
  int ep = 0;
  float acc[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[h][c] = 0.f;

#pragma unroll
  for (int s = 0; s < KU; ++s) {
    const uint4 xa = ldx(xp + s * 64), xb = ldx(xp + s * 64 + 8);
    const int4 c0 = w0, c1 = w1, c2 = w2;
    uint32_t A[16];
    dec_or(c0.x, c0.y, c2.x, T0, A + 0);
    dec_or(c0.z, c0.w, c2.y, T0, A + 4);
    dec_or(c1.x, c1.y, c2.z, T0, A + 8);
    dec_or(c1.z, c1.w, c2.w, T0, A + 12);
    if (s + 1 < KU) {
      order_point(T0, out);
      const int4* p = q + (size_t)(s + 1) * SS;
      w0 = ldw(p);
      w1 = ldw(p + 32);
      w2 = ldw(p + 64);
      order_point(T0, out);
    }
    if (nseq == (uint32_t)s) {
      do {
        if (lane == (int)((nxt >> 13) & 31u)) patch(A, nxt);
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
        nseq = nxt >> 18;
      } while (nseq == (uint32_t)s);
    }
    const uint32_t b[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) mma(acc[k & 1], A + 4 * k, b[2 * k], b[2 * k + 1]);
  }
  part[warp * 32 + lane] =
      make_float4(acc[0][0] + acc[1][0], acc[0][1] + acc[1][1], acc[0][2] + acc[1][2], acc[0][3] + acc[1][3]);
  __syncthreads();
  if (tid >= 256) return;
  // thread t = (row-warp, lane, c): the sum over the 16 K-warps of one accumulator element
  const float* pf = reinterpret_cast<const float*>(part);
  float t[16];
#pragma unroll
  for (int p = 0; p < 16; ++p) t[p] = pf[p * 256 + tid];
#pragma unroll
  for (int p = 0; p < 8; ++p) t[p] += t[p + 8];
#pragma unroll
  for (int p = 0; p < 4; ++p) t[p] += t[p + 4];
  const float v = (t[0] + t[2]) + (t[1] + t[3]);
  const int c = tid & 3, ln = (tid >> 2) & 31, orw = tid >> 7;
  const int tok = 2 * (ln & 3) + (c & 1);
  const int row = blockIdx.x * 32 + orw * 16 + (ln >> 2) + 8 * (c >> 1);
  if (MV == 8 || tok < MV) out[(size_t)tok * N + row] = __float2bfloat16_rn(v * osc);  // undo the exact 4^(bp - base)
}

template <int MV>
static int launch_instance(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t0, double osc, int64_t stream) {
  pooler_c12_gemv_kernel<MV><<<128, 1024, 0, (cudaStream_t)stream>>>(
      reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), (uint32_t)t0, (float)osc);
  return (int)cudaGetLastError();
}

// m = 2-8 tokens, one instance per m.
int pooler_c12_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t m, int64_t t0, double osc,
                           int64_t stream) {
  switch (m) {
    case 2:
      return launch_instance<2>(wp, x, out, esc, t0, osc, stream);
    case 3:
      return launch_instance<3>(wp, x, out, esc, t0, osc, stream);
    case 4:
      return launch_instance<4>(wp, x, out, esc, t0, osc, stream);
    case 5:
      return launch_instance<5>(wp, x, out, esc, t0, osc, stream);
    case 6:
      return launch_instance<6>(wp, x, out, esc, t0, osc, stream);
    case 7:
      return launch_instance<7>(wp, x, out, esc, t0, osc, stream);
    case 8:
      return launch_instance<8>(wp, x, out, esc, t0, osc, stream);
    default:
      return -5;
  }
}
"""
)

pooler_c12_gemv_SHAPES = {(m, "pooler") for m in range(2, 9)}
pooler_c12_gemv_M, pooler_c12_gemv_N, pooler_c12_gemv_K = 8, 4096, 8192
pooler_c12_gemv_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int pooler_c12_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t m, int64_t t0, double osc, "
    "int64_t stream);\n"
)
pooler_c12_gemv_ext = build("pooler_c12_gemv", pooler_c12_gemv_CPP, pooler_c12_gemv_CUDA, ["pooler_c12_gemv_launch"])


def pooler_c12_gemv_pack(w):
    """c12 (OR-decode) pack, proved exact: stream-ordered units, per-warp escape lists, the decode table, the scale."""
    data, base, bp, target, esc = c12_scaled_bytes(units(w), "paired_rot", "up")
    if not torch.equal(c12_unpack(data, bp, esc, "paired_rot"), target):
        raise RuntimeError("pooler_c12_gemv: c12 packing is not exact")
    wp, lists = stream(data, esc, wr=2, wk=16, ku=8)
    return {"wp": wp, "esc": lists, "t0": decode_table(bp, "or_bytes"), "osc": 2.0 ** (-2 * (bp - base))}


def pooler_c12_gemv_run(state, x, out):
    rc = pooler_c12_gemv_ext.pooler_c12_gemv_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        x.shape[0],
        state["t0"],
        state["osc"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("pooler_c12_gemv launch", rc)
    return out


def pooler_c12_gemv_verify(state, w):
    """One-hot over every column (8 per launch, exact), then three random m = 8 inputs with a spike row against an
    FP64 reference at a quarter of the judge's tolerances, and m = 2 and 7."""
    pooler_c12_gemv_launch = lambda x, out: pooler_c12_gemv_run(state, x, out)
    onehot(pooler_c12_gemv_launch, w, 8, "pooler_c12_gemv")
    random_rows(pooler_c12_gemv_launch, w, (8, 8, 8), "pooler_c12_gemv")
    random_rows(pooler_c12_gemv_launch, w, (2, 7), "pooler_c12_gemv")


def pooler_c12_gemv_prepare(weights):
    w = weights["pooler"]
    if w.shape != (4096, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("pooler_c12_gemv: needs the pooler weight as CUDA bf16 [4096, 8192]")
    with torch.cuda.device(w.device):
        state = pooler_c12_gemv_pack(w)
        pooler_c12_gemv_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


def pooler_c12_gemv_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "pooler") not in pooler_c12_gemv_SHAPES
        or x.shape[1] != pooler_c12_gemv_K
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("pooler_c12_gemv: needs x as contiguous bf16 [2 to 8, 8192], 16-byte aligned")
    return pooler_c12_gemv_run(
        state, x, torch.empty((x.shape[0], pooler_c12_gemv_N), dtype=torch.bfloat16, device=x.device)
    )


# ==== pooler_c12_gemv_ring: m=9-16 pooler ====
# m = 1-16 pooler: out bf16 [m, 4096] = x @ W.T, W bf16 [4096, 8192] held in c12, a lossless 12-bit format.
#
# c12 stores each weight as its low byte plus a 4-bit code (sign, 3-bit offset into the matrix's most populated
# 8-exponent window); out-of-window weights are XOR patches from a per-warp escape list. The window base is rounded up
# to a multiple of 8 so the decode is one LOP3 (base | offset) per half and two byte permutes per register; every
# decoded weight is then the true one times 4^(rounded - base), exactly, undone by one FP32 multiply at the store. The
# kernel: 256 CTAs (one 16-row tile each) x 8 K-warps, each warp 16 steps of 64 k, fully unrolled; the 1536 B c12 units
# come through a 2-deep cp.async ring in shared memory (each slot refilled right after it is read), x is loaded two
# steps ahead in registers, mma.sync from registers into two accumulator sets (2-deep MMA chains), and the 8 K-warps'
# FP32 partials reduce through shared memory with one output per thread. The kernel is bound by the weight stream;
# prepare proves the format exact (CPU decode) and checks every one-hot column and random rows on the GPU.
#
# m < 16 runs the template's m-row instance: x rows past m - 1 read row m - 1 and their output rows are not stored.
#
# Adapted from v18: its c12 packing, per-warp escape lists and register-direct mma.sync GEMV.

pooler_c12_gemv_ring_CUDA = (
    r"""// m = 16 pooler: out bf16 [16, 4096] = x bf16 [16, 8192] @ W.T, W bf16 [4096, 8192] in
// the lossless c12 format. Adapted from v18: its c12 GEMV.
"""
    + CUH_PTX
    + CUH_C12
    + CUH_C12_GEMV_RING
    + CUH_LAUNCH
    + r"""
// 256 CTAs x 8 K-warps, one 16-row tile x 16 steps of 64 k per warp, x two steps ahead, a 2-deep cp.async W ring.
template <bool MB>
static int launch_instance(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t0, double osc,
                           int64_t stream) {
  constexpr int MT = 2, RT = 1, ST = 2, NTMAX = 256, CN = 4096, CK = 8192, CWR = 1, CWK = 8, CKU = 16, CP = 2;
  auto kern = MB ? c12_gemv_ring_mrows<MT, RT, ST, NTMAX, CN, CK, CWR, CWK, CKU, CP>
                 : c12_gemv_ring<MT, RT, ST, NTMAX, CN, CK, CWR, CWK, CKU, CP>;
  constexpr int NW = CWR * CWK, nt = NW * 32, RB = CWR * RT * 16;
  static_assert(nt <= NTMAX && CN % RB == 0 && CWK * CKU * 64 == CK, "geometry");
  const size_t sm = (size_t)NW * RT * MT * 512 + (size_t)CP * NW * RT * 3 * 512;
  // The dynamic shared memory limit is raised once per instance to the device maximum (more than this launch needs).
  static int max_dyn = -1;
  if (max_dyn < 0) max_dyn = raise_dyn_smem(kern);
  if ((int64_t)sm > max_dyn) return -6;
  kern<<<CN / RB, nt, sm, (cudaStream_t)stream>>>(
      reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), m, (uint32_t)t0, (float)osc);
  return (int)cudaGetLastError();
}

// m = 16 runs the 16-token instance; m < 16 the m-row one (MB).
int pooler_c12_gemv_ring_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t m, int64_t t0, double osc,
                                int64_t stream) {
  if (m == 16) return launch_instance<false>(wp, x, out, esc, 16, t0, osc, stream);
  return launch_instance<true>(wp, x, out, esc, (int)m, t0, osc, stream);
}
"""
)

pooler_c12_gemv_ring_SHAPES = {(m, "pooler") for m in range(1, 17)}
pooler_c12_gemv_ring_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int pooler_c12_gemv_ring_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t m, "
    "int64_t t0, double osc, int64_t stream);\n"
)
pooler_c12_gemv_ring_ext = build(
    "pooler_c12_gemv_ring", pooler_c12_gemv_ring_CPP, pooler_c12_gemv_ring_CUDA, ["pooler_c12_gemv_ring_launch"]
)

# one 16-row tile per CTA, WK warps per CTA, KU steps per warp
pooler_c12_gemv_ring_M, pooler_c12_gemv_ring_N, pooler_c12_gemv_ring_K = 16, 4096, 8192
pooler_c12_gemv_ring_WK, pooler_c12_gemv_ring_KU = 8, 16


def pooler_c12_gemv_ring_pack(w):
    """c12 with the OR-decode's rounded window, proved exact, in the kernel's stream order and escape lists."""
    data, base, bp, target, esc = c12_scaled_bytes(units(w), "paired_rot", "up")
    if not torch.equal(c12_unpack(data, bp, esc, "paired_rot"), target):
        raise RuntimeError("pooler_c12_gemv_ring: c12 packing is not exact")
    wp, lists = stream(data, esc, rt=1, wr=1, wk=pooler_c12_gemv_ring_WK, ku=pooler_c12_gemv_ring_KU)
    return {"wp": wp, "esc": lists, "t0": decode_table(bp, "or_bytes"), "osc": 2.0 ** (-2 * (bp - base))}


def pooler_c12_gemv_ring_run(state, x, out):
    rc = pooler_c12_gemv_ring_ext.pooler_c12_gemv_ring_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        x.shape[0],
        state["t0"],
        state["osc"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("pooler_c12_gemv_ring launch", rc)
    return out


def pooler_c12_gemv_ring_verify(state, w):
    """One-hot over every column (16 per launch, exact), then three random inputs with a spike row against an FP64
    reference at a quarter of the judge's tolerances, and m = 9 and 15."""
    launch = lambda x, out: pooler_c12_gemv_ring_run(state, x, out)
    onehot(launch, w, 16, "pooler_c12_gemv_ring")
    random_rows(launch, w, (16, 16, 16), "pooler_c12_gemv_ring")
    random_rows(launch, w, (9, 15), "pooler_c12_gemv_ring")


def pooler_c12_gemv_ring_prepare(weights):
    w = weights["pooler"]
    if w.shape != (pooler_c12_gemv_ring_N, pooler_c12_gemv_ring_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("pooler_c12_gemv_ring: needs the pooler weight as CUDA bf16 [4096, 8192]")
    with torch.cuda.device(w.device):
        state = pooler_c12_gemv_ring_pack(w)
        pooler_c12_gemv_ring_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


def pooler_c12_gemv_ring_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "pooler") not in pooler_c12_gemv_ring_SHAPES
        or x.shape[1] != pooler_c12_gemv_ring_K
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise RuntimeError("pooler_c12_gemv_ring: needs x as contiguous bf16 [1 to 16, 8192]")
    return pooler_c12_gemv_ring_run(
        state, x, torch.empty((x.shape[0], pooler_c12_gemv_ring_N), dtype=torch.bfloat16, device=x.device)
    )


# ==== pooler_c12_gemv_2tile: m=17-32 pooler ====
# m = 1-32 pooler: out bf16 [m, 4096] = x @ W.T, W bf16 [4096, 8192] held in c12, a lossless 12-bit format.
#
# c12 stores each weight as its low byte plus a 4-bit code (sign, 3-bit offset into the matrix's most populated
# 8-exponent window); out-of-window weights are XOR patches from a per-warp escape list. The kernel: 128 CTAs (32 rows
# each, one per SM) x 16 K-warps of 8 steps of 64 k; each warp holds two 16-row tiles, so every x fragment it loads
# feeds two row tiles from registers (per-SM x reads halved), and moves 3 KB of W per step through a cp.async slot (48
# KB in flight per SM). Decode by byte permutes into mma.sync A fragments, escape patches, then the 16 K-warps' FP32
# partials reduce through shared memory into a bf16 tile written with 16-byte coalesced stores. The kernel is bound by
# the weight stream; prepare proves the format exact (CPU decode) and checks every one-hot column and random rows on
# the GPU.
#
# Adapted from v18: its c12 packing, per-warp escape lists and m32x register-direct GEMV.

pooler_c12_gemv_2tile_CUDA = (
    r"""// m = 32 pooler: out bf16 [32, 4096] = x bf16 [32, 8192] @ W.T, W bf16 [4096, 8192] in
// the lossless c12 format. Adapted from v18: its m32x c12 GEMV.
"""
    + CUH_PTX
    + CUH_C12
    + CUH_LAUNCH
    + r"""

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C; T0 = the window base
// in every byte (base + 3-bit offset never carries).
MUSE_DEV void dec_add(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = prmt(L0, low_high, 0x5140u);
  a[1] = prmt(L0, low_high, 0x7362u);
  a[2] = prmt(L1, high_high, 0x5140u);
  a[3] = prmt(L1, high_high, 0x7362u);
}

// One 1536 B c12 unit (3 int4 per lane) -> the 16 A-fragment registers of 4 k16 steps.
MUSE_DEV void decode_add(const int4 (&u)[3], uint32_t (&A)[16], uint32_t T0) {
  dec_add(u[0].x, u[0].y, u[2].x, T0, A + 0);
  dec_add(u[0].z, u[0].w, u[2].y, T0, A + 4);
  dec_add(u[1].x, u[1].y, u[2].z, T0, A + 8);
  dec_add(u[1].z, u[1].w, u[2].w, T0, A + 12);
}

// 128 CTAs x 16 K-warps; warp (CTA b, k-warp wk) holds RT = 2 row tiles (rows 32 b .. 32 b + 31) x KU = 8 steps of 64 k
// starting at chunk 8 wk, for MT = 4 n8 token tiles (m <= 32). Each step: x B fragments by LDG (rows clamped to m - 1),
// the W unit pair through a 1-deep cp.async ring (deeper rings measured slower on H200), decode, escape patches,
// 2 x 4 x 4 mma.sync. The 16 K-warps' FP32 partials reduce through shared memory; 256 threads write a bf16
// [32 tok][32 row] tile, 128 store it 16 B each.
// The scalar arguments after m are fixed by this geometry (N, K, WR, WK, KU; T1, U0, U1 unused).
__global__ void __launch_bounds__(512, 1)
    pooler_c12_gemv_2tile_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                 void* __restrict__ outp, const uint32_t* __restrict__ esc, int m, int N_arg, int K_arg,
                                 int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1, uint32_t U0,
                                 uint32_t U1) {
  constexpr int N = 4096, K = 8192, WK = 16, KU = 8, MT = 4, RT = 2, NL = 3, CP = 1, NW = WK;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int rawbytes = CP * NW * RT * NL * 512;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wk = warp;
  constexpr int GX = N / (RT * 16);
  constexpr int G = GX * NW;
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  const uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);

  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  const size_t sstride = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

  int4* rawring = reinterpret_cast<int4*>(smem);
  auto stage_weights = [&](int slot, int si) {
    if (si < KU) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) {
          const uint32_t dst = smem_u32(rawring + (((slot * NW + warp) * RT + j) * NL + l) * 32 + lane);
          const int4* src = wq + (size_t)si * sstride + (j * NL + l) * 32;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage_weights(q, q);
  // x B fragments of n8 token tile n at step si (token rows clamped to m - 1). A lambda on purpose: the same loads
  // written inline in the loop compile to different SASS.
  auto load_x = [&](uint32_t(&bn)[8], int n, int si) {
    const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
    const uint4 z0 = ldx(xp), z1 = ldx(xp + 8);
    bn[0] = z0.x;
    bn[1] = z0.y;
    bn[2] = z0.z;
    bn[3] = z0.w;
    bn[4] = z1.x;
    bn[5] = z1.y;
    bn[6] = z1.z;
    bn[7] = z1.w;
  };
  int4 w[RT][NL];
  order_point(m, outp);

  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][n][c] = 0.f;
  uint32_t nxt = 0xFFFFFFFFu;
  int ep = 0;

#pragma unroll 1
  for (int si = 0; si < KU; ++si) {
    uint32_t b[MT][8];
#pragma unroll
    for (int n = 0; n < MT; ++n) load_x(b[n], n, si);
    order_point(m, outp);
    asm volatile("cp.async.wait_group %0;" ::"n"(CP - 1) : "memory");
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int l = 0; l < NL; ++l) {
        const uint32_t src = smem_u32(rawring + ((((si % CP) * NW + warp) * RT + j) * NL + l) * 32 + lane);
        int4& v = w[j][l];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "r"(src)
                     : "memory");
      }
    stage_weights(si % CP, si + CP);
    uint32_t A[RT][16];
#pragma unroll
    for (int j = 0; j < RT; ++j) decode_add(w[j], A[j], T0);
    order_point(m, outp);
    // The first escape entry is read here, after the W(0) wait, so the step-0 x loads do not wait on it.
    if (si == 0) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll
    for (int j = 0; j < RT; ++j) {
      const uint32_t useq = (uint32_t)(si * RT + j);
      if ((nxt >> 18) == useq) {
        do {
          if (lane == (int)((nxt >> 13) & 31u)) patch(A[j], nxt);
          ++ep;
          nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
        } while ((nxt >> 18) == useq);
      }
    }
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) mma(acc[j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
  }

  asm volatile("cp.async.wait_group 0;" ::: "memory");
  const int row0 = blockIdx.x * RT * 16;
  float4* part = reinterpret_cast<float4*>(smem + rawbytes);
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
      part[(((size_t)warp * RT + j) * MT + n) * 32 + lane] =
          make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
  __syncthreads();
  // The 256 reducing threads write bf16 results into a [32 tok][32 row] smem tile (80 B token stride: conflict-free),
  // sync among themselves (named barrier 1), then 128 threads store 16 B each: 64 contiguous bytes per token row.
  constexpr int NIC = RT * MT * 32;                            // 256 slots, one per thread of warps 0-7
  __nv_bfloat16* ot = reinterpret_cast<__nv_bfloat16*>(smem);  // W ring: idle after the loop
  if (tid < NIC) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int p = 0; p < WK; ++p) add4(v, part[(size_t)p * NIC + tid]);
    const int ln = tid & 31, rest = tid >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c)
      ot[(n * 8 + 2 * (ln & 3) + (c & 1)) * 40 + tile * 16 + (ln >> 2) + 8 * (c >> 1)] = __float2bfloat16_rn(vv[c]);
    asm volatile("bar.sync 1, %0;" ::"n"(NIC) : "memory");
    if (tid < 128) {
      const int tok = tid >> 2, ch = tid & 3;
      if (tok < m)
        *reinterpret_cast<uint4*>(out + (size_t)tok * N + row0 + ch * 8) =
            *reinterpret_cast<const uint4*>(ot + tok * 40 + ch * 8);
    }
  }
}

// m in 1..32 (x rows past m are clamped loads, never stored). t01: the decode table (window base in every byte).
int pooler_c12_gemv_2tile_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, int64_t stream) {
  constexpr int N = 4096, K = 8192, WR = 1, WK = 16, KU = 8, RT = 2, MT = 4, NW = WR * WK, nt = NW * 32,
                RB = WR * RT * 16;
  if (m < 1 || m > MT * 8) return -5;
  // partials (NW x RT x MT x 512 B) + the W ring (NW x RT x 1536 B per slot)
  const size_t sm = (size_t)NW * RT * MT * 512 + (size_t)NW * RT * 3 * 512;
  // The dynamic shared memory limit is raised once to the device maximum (more than this launch needs).
  static int max_dyn = -1;
  if (max_dyn < 0) max_dyn = raise_dyn_smem(pooler_c12_gemv_2tile_kernel);
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(N / RB, 1, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  cudaLaunchKernelEx(&lc, pooler_c12_gemv_2tile_kernel, reinterpret_cast<const int4*>(wp),
                     reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<void*>(out),
                     reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU, (uint32_t)(t01 & 0xffffffff),
                     (uint32_t)((uint64_t)t01 >> 32), 0u, 0u);
  return (int)cudaGetLastError();
}
"""
)

pooler_c12_gemv_2tile_SHAPES = {(m, "pooler") for m in range(1, 33)}
pooler_c12_gemv_2tile_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int pooler_c12_gemv_2tile_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t01, "
    "int64_t stream);\n"
)
pooler_c12_gemv_2tile_ext = build(
    "pooler_c12_gemv_2tile", pooler_c12_gemv_2tile_CPP, pooler_c12_gemv_2tile_CUDA, ["pooler_c12_gemv_2tile_launch"]
)

pooler_c12_gemv_2tile_N, pooler_c12_gemv_2tile_K = 4096, 8192
# row tiles per warp, warps across rows and along k per CTA, steps per warp
pooler_c12_gemv_2tile_RT, pooler_c12_gemv_2tile_WR, pooler_c12_gemv_2tile_WK, pooler_c12_gemv_2tile_KU = 2, 1, 16, 8


def pooler_c12_gemv_2tile_pack(w):
    """c12 (unit layout 0, decode by window base + offset), proved exact, in the kernel's stream order and escape
    lists (32 entries per warp)."""
    pk = pack_format(w, 1, 0, "paired_rot", "or_bytes")
    wp, lists = stream(
        pk["data"],
        pk["esc"],
        rt=pooler_c12_gemv_2tile_RT,
        wr=pooler_c12_gemv_2tile_WR,
        wk=pooler_c12_gemv_2tile_WK,
        ku=pooler_c12_gemv_2tile_KU,
        s=1,
    )
    return {"wp": wp, "esc": lists, "t01": pk["t01"]}


def pooler_c12_gemv_2tile_run(state, x, out):
    rc = state["ext"].pooler_c12_gemv_2tile_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        x.shape[0],
        state["t01"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("pooler_c12_gemv_2tile launch", rc)
    return out


def pooler_c12_gemv_2tile_verify(state, w):
    """One-hot over every column (32 per launch, exact), then random inputs (m = 9, 16, 17, 24, 32) with a spike row
    against an FP64 reference at a quarter of the judge's tolerances."""
    launch = lambda x, out: pooler_c12_gemv_2tile_run(state, x, out)
    onehot(launch, w, 32, "pooler_c12_gemv_2tile")
    random_rows(launch, w, (9, 16, 17, 24, 32), "pooler_c12_gemv_2tile")


def pooler_c12_gemv_2tile_prepare(weights):
    w = weights["pooler"]
    if w.shape != (pooler_c12_gemv_2tile_N, pooler_c12_gemv_2tile_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("pooler_c12_gemv_2tile: needs the pooler weight as CUDA bf16 [4096, 8192]")
    with torch.cuda.device(w.device):
        state = pooler_c12_gemv_2tile_pack(w)
        state["ext"] = pooler_c12_gemv_2tile_ext
        pooler_c12_gemv_2tile_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


def pooler_c12_gemv_2tile_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "pooler") not in pooler_c12_gemv_2tile_SHAPES
        or x.shape[1] != pooler_c12_gemv_2tile_K
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("pooler_c12_gemv_2tile: needs x as contiguous bf16 [1 to 32, 8192], 16-byte aligned")
    return pooler_c12_gemv_2tile_run(
        state, x, torch.empty((x.shape[0], pooler_c12_gemv_2tile_N), device=x.device, dtype=torch.bfloat16)
    )


# ==== pooler_c12_gemm_tile: m=33-224 pooler ====
# Pooler for m = 1-224 tokens: out bf16 [m, 4096] = x @ W.T, W bf16 [4096, 8192] held losslessly in 12 bits per value.
#
# W is packed once in c12 (muse_kernels.formats.c12, layout 5, 'paired_rot'): low byte, sign and a 3-bit offset in an
# 8-wide exponent window [B, B + 8), with XOR escapes from per-thread lists. The decode ORs the offset onto a code base
# C
# (a multiple of 8 near B), one LOP3 per 4 values, so it multiplies w * 4^(C - B) exactly and the epilogue scales the
# FP32
# sums by 4^(B - C). Prepare proves the packing bit-exact on the CPU and the kernel on the GPU (one-hot rows over every
# k
# at m = 128, random rows at both ends of every other build). Bound by the W stream, read once for all tokens and stored
# stage-major, so all CTAs read one contiguous span at a time.
#
# One template over the token tile NT (wgmma N 32 .. 224; VARIANTS picks the smallest holding m). 64 row blocks of 64
# rows x K split 2 = 128 CTAs (one wave), each K pair a cluster of 2. A k128 stage is one 12 KB W copy and two
# NT x 64 x tiles; warpgroup g takes k64 chunk g of every stage, so both share the ring slots in lockstep
# (4 W + 4 x up to 160 tokens, 3 + 3 above). One producer lane issues the first ring in consumption order, then a W lane
# and an x lane refill it. The math warpgroups decode W into wgmma A registers (LOP3 + PRMT, escape XORs from a
# per-thread
# cursor) and run swap-AB m64nNTk16 register-A wgmma, x the SW128 smem B operand; nothing that can wait sits between a
# stage's wgmma issue and the next decode, and the unrolled mainloop makes ring slots, barrier addresses and descriptor
# offsets compile-time. The 4 FP32 partials of a row block (2 warpgroups x 2 CTAs) combine on chip: each warpgroup owns
# a
# token quarter, sibling parts go through shared memory and the partner CTA's by st.async, and each owner stores BF16
# from
# registers in a fixed addition order (deterministic). Above 128 tokens the combine buffers alias the x ring, behind a
# cluster barrier. x's TMA box has m rows (out-of-bounds rows are slow; m = 128 uses a full box); tile rows past m feed
# only output rows that are not returned.
#
# Adapted from chenwainuo/okc: its RS128 kernel (12-bit format, decode, register-A swap-AB mainloop, producer).

pooler_c12_gemm_tile_CUDA = (
    r"""// pooler, m <= 224: out bf16 [m, 4096] = x bf16 [m, 8192] @ W.T, W in the lossless
// 12-bit c12 format, K split 2 over a cluster pair, one template over the token tile. Adapted from chenwainuo/okc:
// its RS128 kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <utility>
"""
    + CUH_PTX
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + r"""
"""
    + CUH_C12_RS
    + CUH_WGMMA_RS
    + CUH_WGMMA_ACC
    + r"""
constexpr int N = 4096, K = 8192, NB = 64, KC = 128, KS = 2, KCS = KC / KS / 2, WB = 12288;
// NT = wgmma N (4 quarters of 8-token groups); chunk g of a k128 stage goes to math WG g. AL (NT > 128): the combine
// buffers alias the x ring.
template <int NT>
struct TileCfg {
  static constexpr int STX = NT <= 160 ? 4 : 3, STW = STX;
  static constexpr int U = STX == 4 ? 4 : 6;  // the mainloop's unroll: a multiple of the ring depths and of 2
  static constexpr bool AL = NT > 128;
  static constexpr int XB = NT * 256, XH = XB / 2;  // x: one warpgroup's tile of a stage
  static constexpr int JG = NT / 32;                // 8-token groups per quarter
  static constexpr int RR = NT * 128, RL = NT * 256, QB = RR / 2;
  static constexpr int SMEM = 1024 + STX * XB + STW * WB + (AL ? 0 : RR + RL) + 8 * (2 * STW + 2 * STX) + 16;
  static_assert(NT % 32 == 0 && NT <= 224, "token tile");
  static_assert(U % STX == 0 && U % STW == 0 && U % 2 == 0 && KCS % 2 == 0, "the mainloop is unrolled by U");
  static_assert(RR + RL <= STX * XB && SMEM <= 232448, "smem");
};

struct GemmParams {
  const uint8_t* W;     // packed, stage-major [KCS][KS][NB][2 chunks][4 tiles][1536]
  const uint32_t* esc;  // per-thread escape lists [KS][NB][8 warps][32 lanes][cap], sentinel ~0 terminated
  __nv_bfloat16* out;   // [NT][N]
  int cap;
  uint32_t Tb;   // code base byte C x 0x01010101 (C a multiple of 8: OR = add)
  float sc;      // 2^(-2 (C - B)): undoes the exponent offset of the decoded weights
  uint32_t xtx;  // bytes of one x stage when the x box has m rows (2 m 128)
};

// Combine: token quarter 2 ks + g is owned by WG g of CTA ks. A thread sends to the same thread index of the owner
// (identical fragment layout), so each owner thread reads back exactly its own entries.
template <int JQ, int JG, int R>
MUSE_DEV void acc_st_async(const float (&D)[R], uint32_t rdst, uint32_t rbar, int t) {
#pragma unroll
  for (int jj = 0; jj < JG; jj++)
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(
                     rdst + (jj * 128 + t) * 16),
                 "f"(D[4 * (JQ + jj)]), "f"(D[4 * (JQ + jj) + 1]), "f"(D[4 * (JQ + jj) + 2]), "f"(D[4 * (JQ + jj) + 3]),
                 "r"(rbar)
                 : "memory");
}
// Own quarter QO, help quarter QH (the partner's WG g owns it), sibling's SO / SH. Help: + sibling part, CTA sum to the
// partner by st.async; own: + sibling part, + partner's sum. Fixed order: (P(ks,g) + P(ks,1-g)) + (P(1-ks,g) + ...).
template <int QO, int QH, int SO, int SH, int NT, int R>
MUSE_DEV void splitk_combine(float (&D)[R], uint32_t lsib, uint32_t lme, uint32_t rme, uint32_t rbme, uint32_t rr,
                             uint32_t rb, __nv_bfloat16* out, int t, int lane, float sc) {
  constexpr int JG = TileCfg<NT>::JG, QB = TileCfg<NT>::QB;
  acc_st_shared<JG * SH, JG>(D, lsib + QB, t);
  asm volatile("bar.sync 1, 256;\n" ::: "memory");  // both warpgroups' help-quarter parts are in smem
  cluster_wait();                                   // the partner's receive barriers are initialised
  acc_add_shared<JG * QH, JG>(D, lme + QB, t);
  acc_st_async<JG * QH, JG>(D, rr, rb, t);
  acc_st_shared<JG * SO, JG>(D, lsib, t);  // own-quarter parts off the send path
  asm volatile("bar.sync 2, 256;\n" ::: "memory");
  acc_add_shared<JG * QO, JG>(D, lme, t);
  mbarrier_wait_parity(rbme, 0);
  acc_add_shared<JG * QO, JG>(D, rme, t);
  acc_store_bf16<JG * QO, JG, N>(D, out, lane, sc);
}

// Both math WGs share each stage's W and x slot (lockstep). RB: an x box of m rows; tile rows past m keep stale smem,
// which reaches only output rows past m.
template <int NT, bool RB>
__global__ void __cluster_dims__(1, KS, 1) __launch_bounds__(384, 1)
    pooler_c12_gemm_tile_kernel(const GemmParams p, const __grid_constant__ CUtensorMap tx) {
  using T = TileCfg<NT>;
  constexpr int STX = T::STX, STW = T::STW, U = T::U, XB = T::XB, XH = T::XH, RR = T::RR, RL = T::RL;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STX * XB, rrem = T::AL ? xring : wring + STW * WB, rloc = rrem + RR,
                 bars = T::AL ? wring + STW * WB : rloc + RL;
  const uint32_t wfull = bars, wempty = wfull + 8 * STW, xfull = wempty + 8 * STW, xempty = xfull + 8 * STX,
                 rbar = xempty + 8 * STX;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y, c0k = ks * KCS * 2;  // first k64 chunk of this CTA
  const uint32_t* el = p.esc + (size_t)((((ks * NB + nb) * 8 + (warp & 7)) * 32 + lane)) * p.cap;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < 8) E = lde4(el);
  // First ring before the CTA barrier, W / x interleaved by stage.
  const uint8_t* const wsrc = p.W + ((size_t)ks * NB + nb) * WB;  // stage-major W: [stage][ks][nb][12 KB]
  uint64_t pol = 0;
  const bool wlane = tid == 8 * 32, xlane = tid == 9 * 32;
  if (wlane) {
    for (int i = 0; i < STW; i++) {
      mbarrier_init(wfull + 8 * i, 1);
      mbarrier_init(wempty + 8 * i, 8);
    }
    for (int i = 0; i < STX; i++) {
      mbarrier_init(xfull + 8 * i, 1);
      mbarrier_init(xempty + 8 * i, 8);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    uint64_t xp;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xp));
    static_assert(STW == STX, "the first ring is issued in (W, x) stage pairs");
    for (int s = 0; s < STX; s++) {
      mbarrier_arrive_expect_tx(wfull + 8 * s, WB);
      bulk_load(wring + s * WB, wsrc + (size_t)s * KS * NB * WB, WB, wfull + 8 * s, pol);
      mbarrier_arrive_expect_tx(xfull + 8 * s, RB ? p.xtx : XB);
      tma_2d(xring + s * XB, &tx, (c0k + 2 * s) * 64, 0, xfull + 8 * s, xp);
      tma_2d(xring + s * XB + XH, &tx, (c0k + 2 * s + 1) * 64, 0, xfull + 8 * s, xp);
    }
  } else if (xlane) {
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  } else if (tid == 0) {
    for (int i = 0; i < 2; i++) {
      mbarrier_init(rbar + 8 * i, 1);
      // the partner WG i's st.async bytes complete this phase
      mbarrier_arrive_expect_tx(rbar + 8 * i, RR / 2);
    }
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();  // waited on before the st.async
  if (warp >= 8) {           // producer WG: W lane (warp 8), x lane (warp 9)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (wlane || xlane) {
      const int n = wlane ? STW : STX;
      int slot = 0, r = 1;
      for (int s = n; s < KCS; s++) {
        if (wlane) {
          mbar_wait_cta(wempty + 8 * slot, (r & 1) ^ 1);
          mbarrier_arrive_expect_tx(wfull + 8 * slot, WB);
          bulk_load(wring + slot * WB, wsrc + (size_t)s * KS * NB * WB, WB, wfull + 8 * slot, pol);
        } else {
          mbar_wait_cta(xempty + 8 * slot, (r & 1) ^ 1);
          mbarrier_arrive_expect_tx(xfull + 8 * slot, RB ? p.xtx : XB);
          tma_2d(xring + slot * XB, &tx, (c0k + 2 * s) * 64, 0, xfull + 8 * slot, pol);
          tma_2d(xring + slot * XB + XH, &tx, (c0k + 2 * s + 1) * 64, 0, xfull + 8 * slot, pol);
        }
        if (++slot == n) {
          slot = 0;
          r++;
        }
      }
    }
    if constexpr (T::AL) {  // the second cluster phase (below the mainloop): arrive before exiting
      __syncwarp();
      cluster_wait();
      cluster_arrive_relaxed();
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = __shfl_sync(0xffffffffu, warp >> 2, 0);  // provably warp-uniform
  uint32_t hs = E.x >> 17;
  int ek = 0;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;  // [g][tile][1536]: warp = 4 g + tile
  const uint32_t wf = wfull, we = wempty, xf = xfull, xe = xempty;
  const uint64_t xd0 = sw128_desc_lbo1(xring + g * XH);
  float D[NT / 2];
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Qa[3], Qb[3];
  auto ldq = [&](int slot, uint32_t ph, uint4(&Q)[3], bool wait) {
    if (wait) mbar_wait_cta(wf + 8 * slot, ph);
    const uint32_t a = wl + slot * WB;
    Q[0] = lds128(a);
    Q[1] = lds128(a + 512);
    Q[2] = lds128(a + 1024);
    // the generic W reads before the slot's async refill
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(we + 8 * slot);
  };
  auto dec = [&](int s, const uint4(&Q)[3], uint32_t(&A)[16]) {
    uint32_t H[8];
    hi8_or(Q[2], Tb, H);
    while (__any_sync(0xffffffffu, hs == (uint32_t)s)) {
      if (hs == (uint32_t)s) {
        xor8(H, E.x);
        E.x = E.y;
        E.y = E.z;
        E.z = E.w;
        E.w = ~0u;
        if ((++ek & 3) == 0) E = lde4(el + ek);  // rare: a 5th+ escape in this thread's range
        hs = E.x >> 17;
      }
    }
    prmt_a(Q[0], Q[1], H, A);
  };
  auto mma = [&](int slot, uint32_t ph, bool first, uint32_t(&A)[16], uint32_t xok) {
    if (!xok) mbar_wait_cta(xf + 8 * slot, ph);
    fence_acc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++)
      wgmma_rs_m64n<NT>(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, !first || q != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    fence_acc(D);
  };
  auto xrel = [&](int slot) {
    __syncwarp();
    if (lane == 0) mbar_arrive_relaxed(xe + 8 * slot);
  };
  // Nothing waits between a wgmma issue and the next decode: barriers are tested, not waited.
  uint32_t wok = 0;
  // stage U r + i + k: slot (i + k) % S, phase (U / S r + (i + k) / S) & 1 (U a multiple of S)
  auto ph = [&](int S, int r, int ik) { return (uint32_t)(U / S * r + ik / S) & 1u; };
  auto step = [&](int r, int i, uint4(&Qt)[3], uint4(&Qo)[3], uint32_t(&At)[16], uint32_t(&Ao)[16]) {
    const int t = U * r + i;
    const uint32_t p0 = ph(STX, r, i), p1 = ph(STW, r, i + 1), p2 = ph(STW, r, i + 2);
    const uint32_t xok = mbar_test(xf + 8 * (i % STX), p0);
    dec(t, Qt, At);
    const bool ldn = t >= 1 && t + 1 < KCS;
    if (ldn && wok != 0) ldq((i + 1) % STW, p1, Qo, false);
    mma(i % STX, p0, t == 0, At, xok);
    if (ldn && wok == 0) ldq((i + 1) % STW, p1, Qo, true);
    wok = (t + 2 < KCS) ? mbar_test(wf + 8 * ((i + 2) % STW), p2) : 1u;
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fence_a(Ao);
    if (t > 0) xrel((i + STX - 1) % STX);
  };
  auto steps = [&]<int... I>(int r, std::integer_sequence<int, I...>) {
    ((step(r, 2 * I, Qa, Qb, A0, A1), step(r, 2 * I + 1, Qb, Qa, A1, A0)), ...);
  };
  ldq(0, 0, Qa, true);
  ldq(1, 0, Qb, true);
#pragma unroll 1
  for (int r = 0; r < KCS / U; r++) steps(r, std::make_integer_sequence<int, U / 2>{});
  if constexpr (KCS % U != 0) steps(KCS / U, std::make_integer_sequence<int, KCS % U / 2>{});  // the last 2 stages
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_acc(D);
  fence_a(A0);
  fence_a(A1);
  if constexpr (T::AL) {
    // Buffers alias the x ring: the cluster phase tells the partner (before its st.async), bar 3 the sibling WG, that
    // this WG's math is past it.
    cluster_wait();
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("bar.sync 3, 256;\n" ::: "memory");
  }
  {
    const int t = tid & 127;
    const uint32_t rr = mapa(rrem + g * T::QB, (uint32_t)(ks ^ 1)), rb = mapa(rbar + 8 * g, (uint32_t)(ks ^ 1));
    __nv_bfloat16* const ob = p.out + nb * 64 + 16 * (warp & 3) + ((lane >> 2) & ~1);
    const uint32_t lsib = rloc + (1 - g) * (RL / 2), lme = rloc + g * (RL / 2), rme = rrem + g * T::QB,
                   rbme = rbar + 8 * g;
    switch (2 * ks + g) {
      case 0:
        splitk_combine<0, 2, 1, 3, NT>(D, lsib, lme, rme, rbme, rr, rb, ob, t, lane, p.sc);
        break;
      case 1:
        splitk_combine<1, 3, 0, 2, NT>(D, lsib, lme, rme, rbme, rr, rb, ob, t, lane, p.sc);
        break;
      case 2:
        splitk_combine<2, 0, 3, 1, NT>(D, lsib, lme, rme, rbme, rr, rb, ob, t, lane, p.sc);
        break;
      default:
        splitk_combine<3, 1, 2, 0, NT>(D, lsib, lme, rme, rbme, rr, rb, ob, t, lane, p.sc);
    }
  }
}

template <int NT, bool RB>
void launch_instance(const GemmParams& p, const CUtensorMap& tx) {
  pooler_c12_gemm_tile_kernel<NT, RB>
      <<<dim3(NB, KS), dim3(384), TileCfg<NT>::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx);
}
template <int NT, bool RB>
void set_smem_attr() {
  TORCH_CHECK(cudaFuncSetAttribute(pooler_c12_gemm_tile_kernel<NT, RB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   TileCfg<NT>::SMEM) == cudaSuccess,
              "smem attr");
}
#define TILE_INSTANCES(X) \
  X(32, true) X(64, true) X(96, true) X(128, false) X(128, true) X(160, true) X(192, true) X(224, true)

void pooler_c12_gemm_tile_setup(){
#define SET_SMEM_ATTR(nt, rb) set_smem_attr<nt, rb>();
    TILE_INSTANCES(SET_SMEM_ATTR)
#undef SET_SMEM_ATTR
}

torch::Tensor pooler_c12_gemm_tile_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, int64_t cap, int64_t Tb,
                                          double sc, int64_t nt, bool rb) {
  const int64_t m = x.size(0);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && m >= 1 && m <= nt &&
                  (rb || m == nt) && x.size(1) == K && x.is_contiguous(),
              "x");
  TORCH_CHECK(W.numel() == (int64_t)NB * KC * WB / 2 && W.scalar_type() == torch::kUInt8 && W.is_contiguous(), "W");
  TORCH_CHECK(
      cap >= 4 && cap % 4 == 0 && esc.numel() == (int64_t)KS * NB * 8 * 32 * cap && esc.scalar_type() == torch::kInt32,
      "esc");
  TORCH_CHECK(((uintptr_t)x.data_ptr()) % 16 == 0 && ((uintptr_t)W.data_ptr()) % 16 == 0 &&
                  ((uintptr_t)esc.data_ptr()) % 16 == 0,
              "align");
  // rows past m (stale smem with an m-row box) are not returned
  auto out = torch::empty({nt, N}, x.options());
  CUtensorMap tx;
  TORCH_CHECK(tensor_map_2d(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, m, 64, rb ? m : nt,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B) == 0,
              "tensor map encode failed");
  GemmParams p;
  p.W = (const uint8_t*)W.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.cap = (int)cap;
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  p.sc = (float)sc;
  p.xtx = (uint32_t)(m * 256);
  bool done = false;
#define LAUNCH_CASE(n, b)         \
  if (nt == n && rb == b) {       \
    launch_instance<n, b>(p, tx); \
    done = true;                  \
  }
  TILE_INSTANCES(LAUNCH_CASE)
#undef LAUNCH_CASE
  TORCH_CHECK(done, "no instance for this token tile");
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
  return out.narrow(0, 0, m);
}
"""
)

pooler_c12_gemm_tile_SHAPES = {(m, "pooler") for m in range(1, 225)}
# (m_lo, m_hi, token tile NT, x box of m rows)
pooler_c12_gemm_tile_VARIANTS = [
    (1, 32, 32, True),
    (33, 64, 64, True),
    (65, 96, 96, True),
    (97, 127, 128, True),
    (128, 128, 128, False),
    (129, 160, 160, True),
    (161, 192, 192, True),
    (193, 224, 224, True),
]
pooler_c12_gemm_tile_N, pooler_c12_gemm_tile_K, pooler_c12_gemm_tile_M = 4096, 8192, 128
# 64-row blocks, k64 chunks, K split 2; k64 chunks per CTA (stage u // 2, warpgroup u % 2)
pooler_c12_gemm_tile_NB = pooler_c12_gemm_tile_N // 64
pooler_c12_gemm_tile_KC, pooler_c12_gemm_tile_KS = pooler_c12_gemm_tile_K // 64, 2
pooler_c12_gemm_tile_KCC = pooler_c12_gemm_tile_KC // pooler_c12_gemm_tile_KS
pooler_c12_gemm_tile_CPP = (
    "torch::Tensor pooler_c12_gemm_tile_launch(torch::Tensor x, torch::Tensor W, "
    "torch::Tensor esc, int64_t cap, int64_t Tb, double sc, int64_t nt, bool rb);\n"
    "void pooler_c12_gemm_tile_setup();"
)
pooler_c12_gemm_tile_ext = build(
    "pooler_c12_gemm_tile",
    pooler_c12_gemm_tile_CPP,
    pooler_c12_gemm_tile_CUDA,
    ["pooler_c12_gemm_tile_launch", "pooler_c12_gemm_tile_setup"],
    torch_headers=True,
)


def pooler_c12_gemm_tile_thread_of(tile, chunk, lane):
    """(thread slot, stage, sort key = the chunk within the CTA) of the math thread decoding
    (16-row tile, k64 chunk, lane): warp 4 * g + tile % 4 of CTA (tile // 4, chunk // KCC), g = the chunk's
    warpgroup."""
    u = chunk % pooler_c12_gemm_tile_KCC
    return (
        ((chunk // pooler_c12_gemm_tile_KCC * pooler_c12_gemm_tile_NB + tile // 4) * 8 + 4 * (u % 2) + tile % 4) * 32
        + lane,
        u // 2,
        u,
    )


def pooler_c12_gemm_tile_origin(slot, stage):
    """(tile, chunk) of a thread slot's escape at a stage: the inverse of thread_of."""
    warp, nb, ks = slot // 32 % 8, slot // 256 % pooler_c12_gemm_tile_NB, slot // (256 * pooler_c12_gemm_tile_NB)
    return nb * 4 + warp % 4, ks * pooler_c12_gemm_tile_KCC + 2 * stage + warp // 4


def pooler_c12_gemm_tile_code_base(v):
    """(window base B, code base C): C is the multiple of 8 nearest B (lower on a tie) keeping every nonzero exponent in
    1 .. 254 after the shift by 2 (C - B); raises on Inf / NaN / subnormal weights or if none."""
    base = window_base(v >> 8 & 127)
    ex, nz = v >> 7 & 255, (v & 0x7FFF) != 0
    if bool(((ex == 255) | ((ex == 0) & nz)).any()):
        raise RuntimeError(
            "pooler_c12_gemm_tile: Inf / NaN / subnormal weights: the exponent offset cannot represent " "them"
        )
    emin, emax = int(ex[nz].min()), int(ex[nz].max())
    kl, kh = -((emin - 1) // 2), (254 - emax) // 2
    cand = [c for c in range(0, 121, 8) if kl <= c - base <= kh]
    if not cand:
        raise RuntimeError("pooler_c12_gemm_tile: exponent range too wide for a code base")
    return base, min(cand, key=lambda c: abs(c - base))


def pooler_c12_gemm_tile_pack(w):
    """W bf16 [N, K] -> state: W c12 stage-major uint8 [KCC / 2][KS][NB][2 chunks][4 tiles][1536], escape lists, cap, Tb
    (C in every byte), sc = 4^(B - C)."""
    v = units(w, 5)
    base, cb = pooler_c12_gemm_tile_code_base(v)
    data, base, cb2, target, esc = c12_scaled_bytes(v, "paired_rot", "up" if cb > base else "down")
    if cb2 != cb or not torch.equal(c12_unpack(data, cb, esc, "paired_rot"), target):
        raise RuntimeError("pooler_c12_gemm_tile: c12 packing is not exact")
    lists, cap = esc_lists(
        esc,
        pooler_c12_gemm_tile_thread_of,
        pooler_c12_gemm_tile_KS * pooler_c12_gemm_tile_NB * 8 * 32,
        pooler_c12_gemm_tile_KC,
    )
    check_lists(lists, cap, esc, pooler_c12_gemm_tile_origin, pooler_c12_gemm_tile_KC, "pooler_c12_gemm_tile")
    W = (
        data.view(pooler_c12_gemm_tile_NB, 4, pooler_c12_gemm_tile_KS, pooler_c12_gemm_tile_KCC // 2, 2, 1536)
        .permute(3, 2, 0, 4, 1, 5)
        .contiguous()
    )
    return {"W": W, "esc": lists, "cap": cap, "Tb": decode_table(cb, "or_bytes"), "sc": 2.0 ** (-2 * (cb - base))}


def pooler_c12_gemm_tile_variant(m):
    """(token tile, x box of m rows) of the build that serves m tokens."""
    for lo, hi, nt, rb in pooler_c12_gemm_tile_VARIANTS:
        if lo <= m <= hi:
            return nt, rb
    raise RuntimeError(f"pooler_c12_gemm_tile: no build for m = {m}")


def pooler_c12_gemm_tile_run(x, state):
    nt, rb = pooler_c12_gemm_tile_variant(x.shape[0])
    return state["ext"].pooler_c12_gemm_tile_launch(
        x, state["W"], state["esc"], state["cap"], state["Tb"], state["sc"], nt, rb
    )


def pooler_c12_gemm_tile_check(state, w):
    """At m = 128 one-hot rows over every k (exact) and random rows (plain, with outliers) against FP64
    (check_c12_kernel); then random rows at both ends of every other build; raises on failure."""
    check_c12_kernel(lambda x: pooler_c12_gemm_tile_run(x, state), w, pooler_c12_gemm_tile_M, "pooler_c12_gemm_tile")
    ms = [m for lo, hi, nt, rb in pooler_c12_gemm_tile_VARIANTS if rb for m in (lo, hi)]
    random_rows(lambda x, out: out.copy_(pooler_c12_gemm_tile_run(x, state)), w, ms, "pooler_c12_gemm_tile")


def pooler_c12_gemm_tile_prepare(weights):
    w = weights["pooler"]
    if w.shape != (pooler_c12_gemm_tile_N, pooler_c12_gemm_tile_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("pooler_c12_gemm_tile: needs the pooler weight as CUDA bf16 [4096, 8192]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = pooler_c12_gemm_tile_pack(w)
        state["ext"] = pooler_c12_gemm_tile_ext
        pooler_c12_gemm_tile_ext.pooler_c12_gemm_tile_setup()
        pooler_c12_gemm_tile_check(state, w)
        torch.cuda.synchronize(w.device)
    return state


def pooler_c12_gemm_tile_kernel_fn(data, state):
    if (data["x"].shape[0], "pooler") not in pooler_c12_gemm_tile_SHAPES:
        raise RuntimeError("pooler_c12_gemm_tile: needs m = 1 to 224")
    # pooler_c12_gemm_tile_launch checks x: contiguous CUDA bf16 [m, 8192], 16-byte aligned
    return pooler_c12_gemm_tile_run(data["x"], state)


# ==== unpooler_bf16_gemv: m=1 unpooler ====
# m = 1 unpooler: out bf16 [1, 1024] = x @ W[:1024].T, W bf16 [8192, 4096] (at m <= 8 the judge computes this GPU's
# slice, the first 1024 rows).
#
# W is the mma.sync *B* operand (k16 x n8) and x the A operand (only row 0 of A and C is used), so an 8-row output tile
# carries a whole k128 unit per lane (16 registers, 8 k16 steps): 1024 rows are 128 CTAs (one per SM) x 32 warps, each
# CTA owning 8 rows over all of K. No split-K across CTAs, no cluster or DSMEM exchange: each warp issues its x loads,
# then its one 2 KB unit of plain BF16 (repacked in B-fragment order, no decode, no escapes), runs 8 mma, and one smem
# round plus a warp-0 shuffle sums the 32 warp partials.
#
# Adapted from v18: its smtrace m = 1 GEMV and device helpers.

unpooler_bf16_gemv_CUDA = (
    r"""// m = 1 unpooler: out bf16 [1, 1024] = x bf16 [1, 4096] @ W[:1024].T, W plain BF16 in mma
// B-fragment order. Adapted from v18: its smtrace m = 1 GEMV.
"""
    + CUH_PTX
    + r"""
// x is the A operand (only row 0 of A and C is used: a1 = a3 = 0), W the B operand.
MUSE_DEV void mma_row0(float (&c)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}

// CTA b = output rows 8b..8b+7 over all of K; warp w = unit KU*w..KU*w+KU-1 (k128 each: 16 registers per lane = 8
// k16 steps). Lane 4g + t holds W row g, k = 32t + 4q + 2hk + e of each unit, and x at the same k as A fragment
// a0 (hk 0) / a2 (hk 1). esc, T0 and T1 are unused (plain BF16: no decode, no escapes).
template <int NW, int KU>
__global__ void __launch_bounds__(NW * 32)
    unpooler_bf16_gemv_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                              __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, uint32_t T0,
                              uint32_t T1) {
  static_assert(NW % 8 == 0 && NW * KU * 128 == 4096, "geometry");
  constexpr int NL = 4, G = 128 * NW;  // 4 int4 (2048 B) per lane-unit; G warps in all
  __shared__ __align__(16) float2 part[NW * 4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gw = blockIdx.x * NW + warp;
  const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
  int4 w[KU][NL];
  uint4 xv[KU][4];
  // x first: its lines are shared by all CTAs and needed by every warp's first mma.
  const __nv_bfloat16* x0 = x + warp * KU * 128 + (lane & 3) * 32;
#pragma unroll
  for (int s = 0; s < KU; ++s)
#pragma unroll
    for (int i = 0; i < 4; ++i) xv[s][i] = ldx(x0 + s * 128 + i * 8);
#pragma unroll
  for (int s = 0; s < KU; ++s)
#pragma unroll
    for (int l = 0; l < NL; ++l) w[s][l] = ldw(wq + (size_t)s * G * NL * 32 + l * 32);
  order_point(1, out);

  constexpr int NACC = 1;  // one dependent mma chain: measured on H200, faster than more chains
  float acc[NACC][4];
#pragma unroll
  for (int q = 0; q < NACC; ++q)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[q][c] = 0.f;
#pragma unroll
  for (int s = 0; s < KU; ++s) {
    uint32_t A[16];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      A[4 * l + 0] = (uint32_t)w[s][l].x;
      A[4 * l + 1] = (uint32_t)w[s][l].y;
      A[4 * l + 2] = (uint32_t)w[s][l].z;
      A[4 * l + 3] = (uint32_t)w[s][l].w;
    }
    const uint32_t xr[16] = {xv[s][0].x, xv[s][0].y, xv[s][0].z, xv[s][0].w, xv[s][1].x, xv[s][1].y,
                             xv[s][1].z, xv[s][1].w, xv[s][2].x, xv[s][2].y, xv[s][2].z, xv[s][2].w,
                             xv[s][3].x, xv[s][3].y, xv[s][3].z, xv[s][3].w};
#pragma unroll
    for (int q = 0; q < 8; ++q) mma_row0(acc[q % NACC], xr[2 * q], xr[2 * q + 1], A[2 * q], A[2 * q + 1]);
  }
  float2 v = make_float2(0.f, 0.f);
#pragma unroll
  for (int q = 0; q < NACC; ++q) {
    v.x += acc[q][0];
    v.y += acc[q][1];
  }
  if (lane < 4) part[warp * 4 + lane] = v;
  __syncthreads();
  if (warp != 0) return;
  // lane: output pair o = lane & 3, partial p = lane >> 2 (+ 8 i)
  float2 sum = part[lane];
#pragma unroll
  for (int i = 1; i < NW / 8; ++i) {
    const float2 u = part[i * 32 + lane];
    sum.x += u.x;
    sum.y += u.y;
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    sum.x += __shfl_xor_sync(0xffffffffu, sum.x, o);
    sum.y += __shfl_xor_sync(0xffffffffu, sum.y, o);
  }
  if (lane < 4) reinterpret_cast<__nv_bfloat162*>(out)[blockIdx.x * 4 + lane] = __floats2bfloat162_rn(sum.x, sum.y);
}

int unpooler_bf16_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t stream) {
  unpooler_bf16_gemv_kernel<32, 1><<<128, 32 * 32, 0, (cudaStream_t)stream>>>(
      reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), 0u, 0u);
  return (int)cudaGetLastError();
}
"""
)

unpooler_bf16_gemv_SHAPES = {(1, "unpooler")}
unpooler_bf16_gemv_ROWS, unpooler_bf16_gemv_K = 1024, 4096
unpooler_bf16_gemv_NW, unpooler_bf16_gemv_KU = 32, 1  # warps per CTA, k128 units per warp (NW * KU * 128 = K)
unpooler_bf16_gemv_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int unpooler_bf16_gemv_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t stream);\n"
)
unpooler_bf16_gemv_ext = build(
    "unpooler_bf16_gemv", unpooler_bf16_gemv_CPP, unpooler_bf16_gemv_CUDA, ["unpooler_bf16_gemv_launch"]
)


def unpooler_bf16_gemv_units_b(w):
    """BF16 [n, k] -> int32 [n/8, k/128, 32 lanes, 32 values] of 16-bit patterns in B-fragment order: lane 4g + t,
    value v = 4q + 2hk + e holds W[8 tile + g][128 unit + 32t + v] (x gets the same permutation of k)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    return bits.view(n // 8, 8, k // 128, 4, 8, 2, 2).permute(0, 2, 1, 3, 4, 5, 6).reshape(n // 8, k // 128, 32, 32)


def unpooler_bf16_gemv_pack(w_rows):
    """W[:1024] -> state: the units in stream order (wp) and the per-warp escape lists the kernel takes (esc, empty:
    plain BF16 has no escapes)."""
    wp, lists = stream(
        bf16_bytes(unpooler_bf16_gemv_units_b(w_rows)), None, wk=unpooler_bf16_gemv_NW, ku=unpooler_bf16_gemv_KU
    )
    return {"wp": wp, "esc": lists}


def unpooler_bf16_gemv_run(state, x, out):
    rc = unpooler_bf16_gemv_ext.unpooler_bf16_gemv_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("unpooler_bf16_gemv launch", rc)
    return out


def unpooler_bf16_gemv_verify(state, w_rows):
    """One-hot over every column (each output must be that weight column exactly), then 4 random inputs against an
    FP64 reference (relative error <= REL_TOL, a quarter of the judge's tolerance)."""
    onehot(lambda x, out: unpooler_bf16_gemv_run(state, x, out), w_rows, 1, "unpooler_bf16_gemv")
    # Own random check: verify.random_rows makes the last row a spike, so at m = 1 no random row would be tested.
    n, k = w_rows.shape
    gen = torch.Generator(device=w_rows.device).manual_seed(11)
    for _ in range(4):
        x = torch.randn((1, k), generator=gen, device=w_rows.device).to(torch.bfloat16)
        ref = x.double() @ w_rows.double().T
        out = unpooler_bf16_gemv_run(state, x, torch.empty((1, n), dtype=torch.bfloat16, device=w_rows.device))
        if not bool(torch.isfinite(out).all()) or float((out.double() - ref).norm() / ref.norm()) > REL_TOL:
            raise RuntimeError("unpooler_bf16_gemv: random verification failed")


def unpooler_bf16_gemv_prepare(weights):
    w = weights["unpooler"]
    if not (
        w.is_cuda
        and w.dtype == torch.bfloat16
        and w.ndim == 2
        and w.shape[1] == unpooler_bf16_gemv_K
        and w.shape[0] >= unpooler_bf16_gemv_ROWS
    ):
        raise RuntimeError("unpooler_bf16_gemv: needs the unpooler weight as CUDA bf16 [>= 1024, 4096]")
    with torch.cuda.device(w.device):
        w_rows = w[:unpooler_bf16_gemv_ROWS].contiguous()
        state = unpooler_bf16_gemv_pack(w_rows)
        unpooler_bf16_gemv_verify(state, w_rows)
        torch.cuda.synchronize(w.device)
    return state


def unpooler_bf16_gemv_kernel_fn(data, state):
    x = data["x"]
    if x.shape != (1, unpooler_bf16_gemv_K) or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise RuntimeError("unpooler_bf16_gemv: needs x as contiguous bf16 [1, 4096], 16-byte aligned")
    return unpooler_bf16_gemv_run(
        state, x, torch.empty((1, unpooler_bf16_gemv_ROWS), dtype=torch.bfloat16, device=x.device)
    )


# ==== unpooler_c12_gemv_splitk: m=2-8 unpooler ====
# m = 2-8 unpooler: out bf16 [m, 1024] = x @ W[:1024].T, W bf16 [8192, 4096] (at m <= 8 the judge computes this GPU's
# slice, the first 1024 rows).
#
# W streams in c12, a lossless 12-bit BF16 format (low byte + a 3-bit exponent-window code + sign per weight,
# decoded by byte permutes against a 64-bit window table; the rare out-of-window weights are patched from a per-warp
# escape list): 25% fewer bytes than BF16 for a DRAM-bound GEMV. W is the mma.sync A operand (16-row tiles), x the B
# operand. 64 x 2 CTAs of 16 warps in clusters of 2 split K: each warp loads both of its 64-k units up front, keeps
# four independent mma chains, and the tail sums the 16 warps of a CTA in smem (one thread per output slot), then CTA 1
# pushes its sums into CTA 0 with st.async on an mbarrier, and CTA 0 stores.
#
# m < 8 runs an instance for that m: x rows past m - 1 read row m - 1 and their output rows are not stored.
#
# Adapted from v18: its smtrace c12 GEMV.

unpooler_c12_gemv_splitk_CUDA = (
    r"""// m = 8 unpooler: out bf16 [8, 1024] = x bf16 [8, 4096] @ W[:1024].T, W in c12
// (12-bit lossless BF16). Adapted from v18: its smtrace c12 GEMV.
"""
    + CUH_PTX
    + CUH_C12
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + CUH_LAUNCH
    + r"""
namespace {
// m tokens, N rows, K; WR x WK warps per CTA (WK split K), KU 64-k units per warp, S CTAs per cluster (split K),
// ST units in flight (ST = KU: every weight load issues at kernel entry). v18's geometry for this shape; measured on
// H200, 2-tile CTAs or clusters of 4 are slower.
constexpr int M = 8, N = 1024, K = 4096, WR = 1, WK = 16, KU = 2, S = 2, ST = 2, NL = 3;
constexpr int NW = WR * WK, NT = NW * 32, GX = N / (WR * 16), G = GX * S * NW;
constexpr int SMEM = (S + WK) * WR * 32 * 16;  // float4 slots: per-warp partials + the cluster's per-CTA sums
}  // namespace

// Grid (GX, S) in clusters of (1, S): CTA (bx, rank) = rows 16 bx..16 bx+15 x K half `rank`; warp wk of it = KU
// units of 64 k, both loaded up front. Per warp one 16-row x 8-token mma tile (RT = MT = 1), 4 accumulators (one per
// k16 step). Tail: each warp's partials to smem, one thread per output slot sums the WK warps; rank 1 pushes its sums
// to rank 0 with st.async (mbarrier transaction count), rank 0 adds them and stores. m_arg .. KU_arg, U0, U1 are
// unused (the geometry is fixed above). MV: the token count m (2-8); x rows past m - 1 read row m - 1 and the output
// rows past m are not stored.
template <int MV>
__global__ void __launch_bounds__(NT)
    unpooler_c12_gemv_splitk_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                    void* __restrict__ outp, const uint32_t* __restrict__ esc, int m_arg, int N_arg,
                                    int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
                                    uint32_t U0, uint32_t U1) {
  constexpr int m = MV, RT = 1, MT = 1;
  // TV token pairs per lane quad, NIc output slots per CTA (16 rows x TV pairs, one float4 each). min() at run time,
  // not constexpr: constexpr values change the tail's instruction order.
  const int TV = min(4 * MT, (m + 1) >> 1), NIc = WR * RT * TV * 8;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  const uint32_t bar = smem_u32(&s_bar);
  uint32_t my_e = lde(esc + (size_t)gw * 32 + lane);

  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  const size_t sstride = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

  int4 w[ST][RT][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int l = 0; l < NL; ++l) w[slot][j][l] = ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
      xv[slot][n][0] = ldx(xp);
      xv[slot][n][1] = ldx(xp + 8);
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  uint32_t rank = cluster_ctarank();
  // Issued after the loads; the single arrival (tid 0) sets the tx count itself, so no CTA-wide sync here.
  if (rank == 0 && tid == 0) {
    const uint32_t parts = (uint32_t)((S - 1) * WR);
    mbarrier_init(bar, 1);
    fence_mbarrier_init();
    mbarrier_arrive_expect_tx(bar, parts * RT * TV * 128u);
  }
  cluster_arrive_relaxed();
  order_point(m, outp);

  // One accumulator per k16 step q: four independent MMA chains.
  float acc[RT][MT][4][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][n][q][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;

#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      uint32_t A[RT][16];
#pragma unroll
      for (int j = 0; j < RT; ++j) decode_lut(w[s][j], A[j], T0, T1);
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        b[n][0] = xv[s][n][0].x;
        b[n][1] = xv[s][n][0].y;
        b[n][2] = xv[s][n][0].z;
        b[n][3] = xv[s][n][0].w;
        b[n][4] = xv[s][n][1].x;
        b[n][5] = xv[s][n][1].y;
        b[n][6] = xv[s][n][1].z;
        b[n][7] = xv[s][n][1].w;
      }
      if (si + ST < KU) load(s, si + ST);
      order_point(m, outp);
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        const uint32_t useq = (uint32_t)(si * RT + j);
        if ((nxt >> 18) == useq) {
          do {
            if (lane == (int)((nxt >> 13) & 31u)) patch(A[j], nxt);
            ++ep;
            nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
          } while ((nxt >> 18) == useq);
        }
      }
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int q = 0; q < 4; ++q) mma(acc[j][n][q], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }

  float r[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        r[j][n][c] = (acc[j][n][0][c] + acc[j][n][1][c]) + (acc[j][n][2][c] + acc[j][n][3][c]);

  const int RB = WR * RT * 16;
  const int row0 = blockIdx.x * RB;
  // Compact slots: idx = (tile * TV + t) * 8 + g (lane 4g + t holds tokens 2t, 2t+1 of rows g, g + 8).
  auto emit_compact = [&](int idx, float4 v) {
    const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = 2 * t + (c & 1);
      const int row = row0 + tile * 16 + g + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * N + row] = __float2bfloat16_rn(vv[c]);
    }
  };
  const int t = lane & 3, g = lane >> 2;
  float4* recv = reinterpret_cast<float4*>(smem);
  float4* part = recv + (size_t)S * NIc;
  if (t < TV) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
        if (n * 4 + t < TV)
          part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
              make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
  }
  __syncthreads();
  // One thread per slot (NIc, a multiple of 32 <= NT): the rest of the CTA is done. The slot owner keeps its local
  // sum in registers; only the non-leader's sums cross the cluster.
  if (tid >= NIc) return;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int p = 0; p < WK; ++p) add4(v, part[(size_t)p * NIc + tid]);
  if (rank != 0) {
    cluster_wait();
    st_async4(mapa(smem_u32(recv + (size_t)rank * NIc + tid), 0), v, mapa(bar, 0));
    return;
  }
  mbarrier_wait_bounded(bar);
#pragma unroll
  for (int q = 1; q < S; ++q) add4(v, recv[(size_t)q * NIc + tid]);
  emit_compact(tid, v);
}

template <int MV>
static int launch_instance(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t01, int64_t stream) {
  static int max_dyn = -1;
  if (max_dyn < 0) {
    max_dyn = raise_dyn_smem(unpooler_c12_gemv_splitk_kernel<MV>);
    cudaFuncSetAttribute(unpooler_c12_gemv_splitk_kernel<MV>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if (SMEM > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(GX, S, 1);
  lc.blockDim = dim3(NT, 1, 1);
  lc.dynamicSmemBytes = SMEM;
  lc.stream = (cudaStream_t)stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = S;
  at[0].val.clusterDim.z = 1;
  lc.attrs = at;
  lc.numAttrs = 1;
  cudaLaunchKernelEx(&lc, unpooler_c12_gemv_splitk_kernel<MV>, reinterpret_cast<const int4*>(wp),
                     reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<void*>(out),
                     reinterpret_cast<const uint32_t*>(esc), M, N, K, WR, WK, KU, (uint32_t)(t01 & 0xffffffff),
                     (uint32_t)((uint64_t)t01 >> 32), 0u, 0u);
  return (int)cudaGetLastError();
}

// m = 2-8 tokens, one instance per m.
int unpooler_c12_gemv_splitk_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t m, int64_t t01,
                                    int64_t stream) {
  switch (m) {
    case 2:
      return launch_instance<2>(wp, x, out, esc, t01, stream);
    case 3:
      return launch_instance<3>(wp, x, out, esc, t01, stream);
    case 4:
      return launch_instance<4>(wp, x, out, esc, t01, stream);
    case 5:
      return launch_instance<5>(wp, x, out, esc, t01, stream);
    case 6:
      return launch_instance<6>(wp, x, out, esc, t01, stream);
    case 7:
      return launch_instance<7>(wp, x, out, esc, t01, stream);
    case 8:
      return launch_instance<8>(wp, x, out, esc, t01, stream);
    default:
      return -5;
  }
}
"""
)

unpooler_c12_gemv_splitk_SHAPES = {(m, "unpooler") for m in range(2, 9)}
unpooler_c12_gemv_splitk_M, unpooler_c12_gemv_splitk_ROWS, unpooler_c12_gemv_splitk_K = 8, 1024, 4096
unpooler_c12_gemv_splitk_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int unpooler_c12_gemv_splitk_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t m, "
    "int64_t t01, int64_t stream);\n"
)
unpooler_c12_gemv_splitk_ext = build(
    "unpooler_c12_gemv_splitk",
    unpooler_c12_gemv_splitk_CPP,
    unpooler_c12_gemv_splitk_CUDA,
    ["unpooler_c12_gemv_splitk_launch"],
)


def unpooler_c12_gemv_splitk_pack(w_rows):
    """W[:1024] -> state: c12 units (proven exact by pack_format) in stream order (wp), the per-warp escape lists
    (esc) and the window table (t01). Raises FormatError if the packing is not exact or a list overflows."""
    pk = pack_format(w_rows, 1)
    wp, lists = stream(pk["data"], pk["esc"], wk=16, ku=2, s=2)
    return {"wp": wp, "esc": lists, "t01": pk["t01"]}


def unpooler_c12_gemv_splitk_run(state, x, out):
    rc = unpooler_c12_gemv_splitk_ext.unpooler_c12_gemv_splitk_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        x.shape[0],
        state["t01"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("unpooler_c12_gemv_splitk launch", rc)
    return out


def unpooler_c12_gemv_splitk_verify(state, w_rows):
    """One-hot over every column, 8 per launch (each output must be that weight column exactly), then a random m = 8
    input with a spike row against an FP64 reference at a quarter of the judge's tolerances, and m = 2 and 5."""
    launch = lambda x, out: unpooler_c12_gemv_splitk_run(state, x, out)
    onehot(launch, w_rows, unpooler_c12_gemv_splitk_M, "unpooler_c12_gemv_splitk")
    random_rows(launch, w_rows, (unpooler_c12_gemv_splitk_M,), "unpooler_c12_gemv_splitk")
    random_rows(launch, w_rows, (2, 5), "unpooler_c12_gemv_splitk")


def unpooler_c12_gemv_splitk_prepare(weights):
    w = weights["unpooler"]
    if not (
        w.is_cuda
        and w.dtype == torch.bfloat16
        and w.ndim == 2
        and w.shape[1] == unpooler_c12_gemv_splitk_K
        and w.shape[0] >= unpooler_c12_gemv_splitk_ROWS
    ):
        raise RuntimeError("unpooler_c12_gemv_splitk: needs the unpooler weight as CUDA bf16 [>= 1024, 4096]")
    with torch.cuda.device(w.device):
        w_rows = w[:unpooler_c12_gemv_splitk_ROWS].contiguous()
        state = unpooler_c12_gemv_splitk_pack(w_rows)
        unpooler_c12_gemv_splitk_verify(state, w_rows)
        unpooler_c12_gemv_splitk_run(
            state,
            torch.zeros(
                (unpooler_c12_gemv_splitk_M, unpooler_c12_gemv_splitk_K), dtype=torch.bfloat16, device=w.device
            ),
            torch.empty(
                (unpooler_c12_gemv_splitk_M, unpooler_c12_gemv_splitk_ROWS), dtype=torch.bfloat16, device=w.device
            ),
        )  # warm-up
        torch.cuda.synchronize(w.device)
    return state


def unpooler_c12_gemv_splitk_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "unpooler") not in unpooler_c12_gemv_splitk_SHAPES
        or x.shape[1] != unpooler_c12_gemv_splitk_K
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("unpooler_c12_gemv_splitk: needs x as contiguous bf16 [2 to 8, 4096], 16-byte aligned")
    return unpooler_c12_gemv_splitk_run(
        state, x, torch.empty((x.shape[0], unpooler_c12_gemv_splitk_ROWS), dtype=torch.bfloat16, device=x.device)
    )


# ==== unpooler_c12_gemv_ring: m=9-16 unpooler ====
# m = 9-16 unpooler: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 4096].
#
# W streams in c12, a lossless 12-bit BF16 format (low byte + a 3-bit exponent-window code + sign per weight; the
# rare out-of-window weights are patched from a per-warp escape list): 25% fewer bytes than BF16. The window base is
# rounded up to a multiple of 8 (B), so a weight's high byte decodes as B | d in one LOP3 per half instead of a table
# permute; every weight is then the true one times 4^(B - base), exactly, and the fp32 output is scaled back before
# the bf16 store. W is the mma.sync A operand (16-row tiles), x the B operand (2 token tiles). 256 CTAs x 8 warps (2
# row tiles x 4 K-warps of 16 steps of 64 k): W through a 2-deep per-warp cp.async ring (each slot refilled right after
# it is read), x two steps ahead in registers, everything unrolled, two accumulator sets per tile, and one smem round
# in which every thread sums one output over the 4 K-warps.
#
# m < 16 runs the template's m-row instance: x rows past m - 1 read row m - 1 and their output rows are not stored.
#
# Adapted from v18: its c12 register-direct GEMV (dd_cap2_b_cpssm_gemv).

unpooler_c12_gemv_ring_CUDA = (
    r"""// m = 16 unpooler: out bf16 [16, 8192] = x bf16 [16, 4096] @ W.T, W in c12 (12-bit
// lossless BF16), OR-decoded. Adapted from v18: its dd_cap2_b_cpssm_gemv.
"""
    + CUH_PTX
    + CUH_C12
    + CUH_C12_GEMV_RING
    + CUH_LAUNCH
    + r"""
// The one instance: 2 token tiles (m = 16), 1 row tile per warp, 2 x 4 warps per CTA (256 CTAs of 32 rows), each warp
// 16 steps of 64 k (K / 4), 2-deep ring: v18's geometry for the m = 16 unpooler.
template <bool MB>
static int launch_instance(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t0, double osc,
                           int64_t stream) {
  constexpr int MT = 2, RT = 1, ST = 2, NTMAX = 256, CN = 8192, CK = 4096, CWR = 2, CWK = 4, CKU = 16, CP = 2;
  auto kern = MB ? c12_gemv_ring_mrows<MT, RT, ST, NTMAX, CN, CK, CWR, CWK, CKU, CP>
                 : c12_gemv_ring<MT, RT, ST, NTMAX, CN, CK, CWR, CWK, CKU, CP>;
  constexpr int NW = CWR * CWK, nt = NW * 32, RB = CWR * RT * 16;
  static_assert(nt <= NTMAX && CN % RB == 0 && CWK * CKU * 64 == CK, "geometry");
  const size_t sm = (size_t)NW * RT * MT * 512 + (size_t)CP * NW * RT * 3 * 512;
  // The dynamic shared memory limit is raised once per instance to the device maximum (more than this launch needs).
  static int max_dyn = -1;
  if (max_dyn < 0) max_dyn = raise_dyn_smem(kern);
  if ((int64_t)sm > max_dyn) return -6;
  kern<<<CN / RB, nt, sm, (cudaStream_t)stream>>>(
      reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), m, (uint32_t)t0, (float)osc);
  return (int)cudaGetLastError();
}

// m = 16 runs the 16-token instance; m < 16 the m-row one (MB).
int unpooler_c12_gemv_ring_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t m, int64_t t0, double osc,
                                  int64_t stream) {
  if (m == 16) return launch_instance<false>(wp, x, out, esc, 16, t0, osc, stream);
  return launch_instance<true>(wp, x, out, esc, (int)m, t0, osc, stream);
}
"""
)

# m <= 8: the unpooler's output is this GPU's 1024-row slice (unpooler_bf16_gemv, unpooler_c12_gemv_splitk)
unpooler_c12_gemv_ring_SHAPES = {(m, "unpooler") for m in range(9, 17)}
unpooler_c12_gemv_ring_M, unpooler_c12_gemv_ring_N, unpooler_c12_gemv_ring_K = 16, 8192, 4096
unpooler_c12_gemv_ring_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int unpooler_c12_gemv_ring_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t m, "
    "int64_t t0, double osc, int64_t stream);\n"
)
unpooler_c12_gemv_ring_ext = build(
    "unpooler_c12_gemv_ring", unpooler_c12_gemv_ring_CPP, unpooler_c12_gemv_ring_CUDA, ["unpooler_c12_gemv_ring_launch"]
)


def unpooler_c12_gemv_ring_pack(w):
    """W -> state: OR-decode c12 units (proven exact) in stream order (wp), the per-warp escape lists (esc), the
    decode constant B in every byte (t0) and the output scale 4^(base - B) (osc). Raises FormatError if W has no
    exact scaled packing or a list overflows."""
    data, base, b8, target, esc = c12_scaled_bytes(units(w), "paired_rot", "up")
    if not torch.equal(c12_unpack(data, b8, esc, "paired_rot"), target):
        raise FormatError("unpooler_c12_gemv_ring: c12 packing is not exact")
    wp, lists = stream(data, esc, rt=1, wr=2, wk=4, ku=16)
    return {"wp": wp, "esc": lists, "t0": decode_table(b8, "or_bytes"), "osc": 2.0 ** (-2 * (b8 - base))}


def unpooler_c12_gemv_ring_run(state, x, out):
    rc = unpooler_c12_gemv_ring_ext.unpooler_c12_gemv_ring_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        x.shape[0],
        state["t0"],
        state["osc"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("unpooler_c12_gemv_ring launch", rc)
    return out


def unpooler_c12_gemv_ring_verify(state, w):
    """One-hot over every column, 16 per launch (exact), then three random m = 16 inputs with a spike row against an
    FP64 reference at a quarter of the judge's tolerances, and m = 9 and 15."""
    launch = lambda x, out: unpooler_c12_gemv_ring_run(state, x, out)
    onehot(launch, w, unpooler_c12_gemv_ring_M, "unpooler_c12_gemv_ring")
    random_rows(
        launch,
        w,
        (unpooler_c12_gemv_ring_M, unpooler_c12_gemv_ring_M, unpooler_c12_gemv_ring_M),
        "unpooler_c12_gemv_ring",
    )
    random_rows(launch, w, (9, 15), "unpooler_c12_gemv_ring")


def unpooler_c12_gemv_ring_prepare(weights):
    w = weights["unpooler"]
    if not (
        w.is_cuda and w.dtype == torch.bfloat16 and w.shape == (unpooler_c12_gemv_ring_N, unpooler_c12_gemv_ring_K)
    ):
        raise RuntimeError("unpooler_c12_gemv_ring: needs the unpooler weight as CUDA bf16 [8192, 4096]")
    with torch.cuda.device(w.device):
        w = w.contiguous()
        state = unpooler_c12_gemv_ring_pack(w)
        unpooler_c12_gemv_ring_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


def unpooler_c12_gemv_ring_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "unpooler") not in unpooler_c12_gemv_ring_SHAPES
        or x.shape[1] != unpooler_c12_gemv_ring_K
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("unpooler_c12_gemv_ring: needs x as contiguous bf16 [9 to 16, 4096], 16-byte aligned")
    return unpooler_c12_gemv_ring_run(
        state, x, torch.empty((x.shape[0], unpooler_c12_gemv_ring_N), dtype=torch.bfloat16, device=x.device)
    )


# ==== unpooler_c12_gemv_2tile: m=17-32 unpooler ====
# m = 9-32 unpooler: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 4096].
#
# W streams in c12, a lossless 12-bit BF16 format (low byte + a 3-bit exponent-window code + sign per weight; the
# rare out-of-window weights are patched from a per-warp escape list): 25% fewer bytes than BF16. The window base is
# rounded down to a multiple of 8 (B), so a weight's high byte decodes as B | d in one LOP3 per half; every weight is
# then the true one times 4^-(base - B), exactly, and the fp32 output is scaled back. W is the mma.sync A operand, x the
# B operand (4 token tiles). 128 CTAs x 16 warps (one CTA per SM): a CTA owns 64 rows (2 warp-rows x 2 tiles sharing
# each x fragment) over all of K (8 K-warps x 8 steps of 64 k). W goes through a one-step per-warp cp.async slot (one
# burst per step), x is read per step from L2, and the 8 K-split fp32 partials are summed in smem after one barrier
# (token-major, conflict-free, 8-byte coalesced output stores).
#
# Adapted from v18: its c12 register-direct GEMV.

unpooler_c12_gemv_2tile_CUDA = (
    r"""// m = 32 unpooler: out bf16 [32, 8192] = x bf16 [32, 4096] @ W.T, W in c12 (12-bit
// lossless BF16), OR-decoded. Adapted from v18: its c12 register-direct GEMV.
"""
    + CUH_PTX
    + CUH_C12
    + r"""
namespace {
constexpr int N = 8192, K = 4096, WR = 2, WK = 8, KU = 8, RT = 2, MT = 4, NL = 3;
constexpr int NW = WR * WK, NT = NW * 32, RB = WR * RT * 16, GX = N / RB, G = GX * NW, ESC = 64;
constexpr int RING = NW * RT * NL * 512;  // one K-step of W per warp (48 KB)
constexpr int OS = 68, PS = 32 * OS;      // FP32 partials [wk][32 tok][64 rows + 4 pad] (conflict-free)
constexpr int SMEM = RING + WK * PS * 4;
}  // namespace


// CTA = 64 rows (WR 2 warp-rows x RT 2 tiles) x all of K; warp (wr, wk) = 2 tiles x K [512 wk, 512 wk + 512) in KU
// steps of 64. W streams through a per-warp cp.async slot (1 step in flight, one commit group for both tiles;
// measured on H200, deeper rings are not faster), x by per-step LDG (L2), the 8 K-split partials are summed in FP32
// through smem.
__global__ void __launch_bounds__(NT, 1)
    unpooler_c12_gemv_2tile_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                   __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc, int m,
                                   uint32_t T0, uint32_t osc_bits) {
  extern __shared__ __align__(16) unsigned char smem[];
  int4* ring = reinterpret_cast<int4*>(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int gw = blockIdx.x * NW + warp;
  const int c0 = wk * KU;
  const uint32_t my_e = lde(esc + (size_t)gw * ESC + lane);
  const uint32_t my_e2 = lde(esc + (size_t)gw * ESC + 32 + lane);
  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  constexpr size_t SSTR = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

  auto stage = [&](int si, int j) {
    if (si < KU) {
#pragma unroll
      for (int l = 0; l < NL; ++l) {
        const uint32_t dst = smem_u32(ring + ((warp * RT + j) * NL + l) * 32 + lane);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst),
                     "l"(wq + (size_t)si * SSTR + (j * NL + l) * 32)
                     : "memory");
      }
    }
  };
  auto commit = [] { asm volatile("cp.async.commit_group;" ::: "memory"); };
  auto lds_tile = [&](int j, int4(&w)[NL]) {
#pragma unroll
    for (int l = 0; l < NL; ++l) {
      const uint32_t src = smem_u32(ring + ((warp * RT + j) * NL + l) * 32 + lane);
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(w[l].x), "=r"(w[l].y), "=r"(w[l].z), "=r"(w[l].w)
                   : "r"(src)
                   : "memory");
    }
  };

  stage(0, 0);
  stage(0, 1);
  commit();
  order_point(m, out);

  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][n][c] = 0.f;
  uint32_t nxt = 0xFFFFFFFFu;
  int ep = 0;
  // Escapes are walked in (step, tile) order; the first entry is read at step 0's patch point (lazy) so the
  // step-0 x loads do not wait on the escape list's own load.
  auto patch_tile = [&](uint32_t(&A)[16], uint32_t useq) {
    if ((nxt >> 18) == useq) {
      do {
        if (lane == (int)((nxt >> 13) & 31u)) patch(A, nxt);
        ++ep;
        nxt = ep < ESC ? __shfl_sync(0xffffffffu, ep < 32 ? my_e : my_e2, ep & 31) : 0xFFFFFFFFu;
      } while ((nxt >> 18) == useq);
    }
  };

#pragma unroll 1
  for (int si = 0; si < KU; ++si) {
    uint32_t b[MT][8];
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
      const uint4 z0 = ldx(xp), z1 = ldx(xp + 8);
      b[n][0] = z0.x;
      b[n][1] = z0.y;
      b[n][2] = z0.z;
      b[n][3] = z0.w;
      b[n][4] = z1.x;
      b[n][5] = z1.y;
      b[n][6] = z1.z;
      b[n][7] = z1.w;
    }
    order_point(m, out);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    int4 w[RT][NL];
#pragma unroll
    for (int j = 0; j < RT; ++j) lds_tile(j, w[j]);
    stage(si + 1, 0);
    stage(si + 1, 1);
    commit();
    uint32_t A[RT][16];
#pragma unroll
    for (int j = 0; j < RT; ++j) decode_or(w[j], A[j], T0);
    order_point(m, out);
    if (si == 0) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll
    for (int j = 0; j < RT; ++j) patch_tile(A[j], (uint32_t)(si * RT + j));
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int q = 0; q < 4; ++q) mma(acc[j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");

  // Partials go past the ring (no barrier before writing them), token-major, conflict-free scalar stores; after one
  // barrier each thread sums 4 consecutive rows of one token over the WK partials (8 LDS.128), rescales by 4^r (the
  // weights were decoded as w * 4^-r: exact) and stores 8 B; 16 lanes write each token row's 128 B line.
  float* pf = reinterpret_cast<float*>(smem + RING);
  {
    float* dst = pf + (size_t)wk * PS + 2 * (lane & 3) * OS + wr * RT * 16 + (lane >> 2);
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) dst[(n * 8 + (c & 1)) * OS + j * 16 + 8 * (c >> 1)] = acc[j][n][c];
  }
  __syncthreads();
  const int tok = tid >> 4, q = tid & 15;
  const float4* src = reinterpret_cast<const float4*>(pf + tok * OS + q * 4);
  float4 v = src[0];
#pragma unroll
  for (int p = 1; p < WK; ++p) add4(v, src[(size_t)p * (PS / 4)]);
  const float osc = __uint_as_float(osc_bits);
  v.x *= osc;
  v.y *= osc;
  v.z *= osc;
  v.w *= osc;
  if (tok < m) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(out + (size_t)tok * N + blockIdx.x * RB + q * 4),
                 "r"(*reinterpret_cast<uint32_t*>(&lo)), "r"(*reinterpret_cast<uint32_t*>(&hi))
                 : "memory");
  }
}

int unpooler_c12_gemv_2tile_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t0, int64_t osc,
                                   int64_t stream) {
  if (m < 1 || m > 32) return -5;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(unpooler_c12_gemv_2tile_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) !=
        cudaSuccess)
      return -6;
    init = true;
  }
  unpooler_c12_gemv_2tile_kernel<<<GX, NT, SMEM, (cudaStream_t)stream>>>(
      reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), m, (uint32_t)t0, (uint32_t)osc);
  return (int)cudaGetLastError();
}
"""
)

# m <= 8: the unpooler's output is this GPU's 1024-row slice (unpooler_bf16_gemv, unpooler_c12_gemv_splitk)
unpooler_c12_gemv_2tile_SHAPES = {(m, "unpooler") for m in range(9, 33)}
unpooler_c12_gemv_2tile_M, unpooler_c12_gemv_2tile_N, unpooler_c12_gemv_2tile_K = 32, 8192, 4096
unpooler_c12_gemv_2tile_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int unpooler_c12_gemv_2tile_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, "
    "int64_t t0, int64_t osc, int64_t stream);\n"
)
unpooler_c12_gemv_2tile_ext = build(
    "unpooler_c12_gemv_2tile",
    unpooler_c12_gemv_2tile_CPP,
    unpooler_c12_gemv_2tile_CUDA,
    ["unpooler_c12_gemv_2tile_launch"],
)


def unpooler_c12_gemv_2tile_pack(w):
    """W -> state: OR-decode c12 units (proven exact) in stream order (wp), the per-warp escape lists of 64 entries
    (esc), the decode constant B in every byte (t0) and the output scale 4^(base - B) as FP32 bits (osc). Raises
    FormatError if W has no exact scaled packing (a weight would leave the normal range) or a list overflows."""
    data, base, b8, target, esc = c12_scaled_bytes(units(w), "paired_rot", "down")
    if not torch.equal(c12_unpack(data, b8, esc, "paired_rot"), target):
        raise FormatError("unpooler_c12_gemv_2tile: c12 packing is not exact")
    wp, lists = stream(data, esc, rt=2, wr=2, wk=8, ku=8, esc_cap=64)
    osc = struct.unpack("<i", struct.pack("<f", 4.0 ** (base - b8)))[0]
    return {"wp": wp, "esc": lists, "t0": decode_table(b8, "or_bytes"), "osc": osc}


def unpooler_c12_gemv_2tile_run(state, x, out):
    rc = state["ext"].unpooler_c12_gemv_2tile_launch(
        state["wp"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        state["esc"].data_ptr(),
        x.shape[0],
        state["t0"],
        state["osc"],
        torch.cuda.current_stream().cuda_stream,
    )
    check_launch("unpooler_c12_gemv_2tile launch", rc)
    return out


def unpooler_c12_gemv_2tile_verify(state, w):
    """One-hot over every column, 32 per launch (exact), then random inputs (m = 9, 16, 17, 24, 32) with a spike row
    against an FP64 reference at a quarter of the judge's tolerances."""
    launch = lambda x, out: unpooler_c12_gemv_2tile_run(state, x, out)
    onehot(launch, w, unpooler_c12_gemv_2tile_M, "unpooler_c12_gemv_2tile")
    random_rows(launch, w, (9, 16, 17, 24, 32), "unpooler_c12_gemv_2tile")


def unpooler_c12_gemv_2tile_prepare(weights):
    w = weights["unpooler"]
    if not (
        w.is_cuda and w.dtype == torch.bfloat16 and w.shape == (unpooler_c12_gemv_2tile_N, unpooler_c12_gemv_2tile_K)
    ):
        raise RuntimeError("unpooler_c12_gemv_2tile: needs the unpooler weight as CUDA bf16 [8192, 4096]")
    with torch.cuda.device(w.device):
        w = w.contiguous()
        state = unpooler_c12_gemv_2tile_pack(w)
        state["ext"] = unpooler_c12_gemv_2tile_ext
        unpooler_c12_gemv_2tile_verify(state, w)
        torch.cuda.synchronize(w.device)
    return state


def unpooler_c12_gemv_2tile_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "unpooler") not in unpooler_c12_gemv_2tile_SHAPES
        or x.shape[1] != unpooler_c12_gemv_2tile_K
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("unpooler_c12_gemv_2tile: needs x as contiguous bf16 [9 to 32, 4096], 16-byte aligned")
    return unpooler_c12_gemv_2tile_run(
        state, x, torch.empty((x.shape[0], unpooler_c12_gemv_2tile_N), dtype=torch.bfloat16, device=x.device)
    )


# ==== unpooler_c12_gemm_tile: m=33-96 unpooler, m=129-160 unpooler ====
# Unpooler for m = 9-160 tokens: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 4096] held losslessly in 12 bits per
# value (m <= 8 runs unpooler_bf16_gemv / unpooler_c12_gemv_splitk: there the output is this GPU's 1024-row slice).
#
# W is packed once in c12 (muse_kernels.formats.c12, layout 5, 'paired_rot'): low byte, sign and a 3-bit offset in an
# 8-wide exponent window [B, B + 8), with XOR escapes from per-thread lists. The decode ORs the offset onto a code base
# C
# (a multiple of 8 near B), one LOP3 per 4 values, so it multiplies w * 4^(C - B) exactly and the epilogue scales the
# FP32
# sums by 4^(B - C). Prepare proves the packing bit-exact on the CPU and the kernel on the GPU (one-hot rows over every
# k
# at m = 128, random rows at both ends of every build). Bound by the W stream, read once for all tokens and stored
# stage-major, so all CTAs read one contiguous span at a time.
#
# One template over the token tile NT (wgmma N 64 .. 160; VARIANTS picks the smallest holding m). 128 row blocks of 64
# rows = 128 CTAs (one wave), each over the whole K. A k128 stage is one 12 KB W copy and two NT x 64 x tiles; warpgroup
# g
# takes k64 chunk g of every stage, so both share the ring slots in lockstep (4 W + 4 x). One producer lane issues the
# first ring in consumption order, then a W lane and an x lane refill it. The math warpgroups decode W into wgmma A
# registers (LOP3 + PRMT, escape XORs from a per-thread cursor) and run swap-AB m64nNTk16 register-A wgmma, x the SW128
# smem B operand; nothing that can wait sits between a stage's wgmma issue and the next decode, and the unrolled
# mainloop
# makes ring slots, barrier addresses and descriptor offsets compile-time. The 2 FP32 partials of a row block
# (one per warpgroup) combine through the x ring once both are past the mainloop: each warpgroup owns a token half and
# stores BF16 from registers in a fixed addition order (deterministic). x's TMA box has m rows
# (out-of-bounds rows are slow); tile rows past m feed only output rows that are not returned.
#
# Adapted from chenwainuo/okc: its RS128 kernel (12-bit format, decode, register-A swap-AB mainloop, producer).

unpooler_c12_gemm_tile_CUDA = (
    r"""// unpooler, m <= 160: out bf16 [m, 8192] = x bf16 [m, 4096] @ W.T, W in the lossless
// 12-bit c12 format, one template over the token tile. Adapted from chenwainuo/okc: its RS128 kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <utility>
"""
    + CUH_PTX
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_C12_RS
    + CUH_WGMMA_RS
    + CUH_WGMMA_ACC
    + r"""
constexpr int N = 8192, K = 4096, NB = 128, KC = 64, KCS = KC / 2, WB = 12288;
// NT = wgmma N (2 halves of 8-token groups); chunk g of a k128 stage goes to math WG g.
template <int NT>
struct TileCfg {
  static constexpr int STX = 4, STW = 4;
  static constexpr int U = 4;                       // the mainloop's unroll: a multiple of the ring depths and of 2
  static constexpr int XB = NT * 256, XH = XB / 2;  // x: one warpgroup's tile of a stage
  static constexpr int JG = NT / 16;                // 8-token groups per half
  static constexpr int RL = NT * 256;               // receive: [owner g][JG][128 thr] float4
  static constexpr int SMEM = 1024 + STX * XB + STW * WB + 8 * (2 * STW + 2 * STX) + 16;
  static_assert(NT % 32 == 0 && NT <= 160, "token tile");
  static_assert(KCS % U == 0, "the mainloop is unrolled by U");
  static_assert(RL <= STX * XB && SMEM <= 232448, "smem");
};

struct GemmParams {
  const uint8_t* W;     // packed, stage-major [KCS][NB][2 chunks][4 tiles][1536]
  const uint32_t* esc;  // per-thread escape lists [NB][8 warps][32 lanes][cap], sentinel ~0 terminated
  __nv_bfloat16* out;   // [NT][N]
  int cap;
  uint32_t Tb;   // code base byte C x 0x01010101 (C a multiple of 8: OR = add)
  float sc;      // 2^(-2 (C - B)): undoes the exponent offset of the decoded weights
  uint32_t xtx;  // bytes of one x stage (the x box has m rows: 2 m 128)
};

// Fixed order per element: P(g) + P(1 - g).
template <int HO, int NT, int R>
MUSE_DEV void splitk_combine(float (&D)[R], uint32_t lsib, uint32_t lme, __nv_bfloat16* out, int t, int lane,
                             float sc) {
  constexpr int JG = TileCfg<NT>::JG;
  acc_st_shared<JG * (1 - HO), JG>(D, lsib, t);
  asm volatile("bar.sync 1, 256;\n" ::: "memory");  // both warpgroups' parts are in smem
  acc_add_shared<JG * HO, JG>(D, lme, t);
  acc_store_bf16<JG * HO, JG, N>(D, out, lane, sc);
}

// Both math WGs share each stage's W and x slot (lockstep). The x box has m rows; tile rows past m keep stale smem,
// which reaches only output rows past m.
template <int NT>
__global__ void __launch_bounds__(384, 1)
    unpooler_c12_gemm_tile_kernel(const GemmParams p, const __grid_constant__ CUtensorMap tx) {
  using T = TileCfg<NT>;
  constexpr int STX = T::STX, STW = T::STW, U = T::U, XB = T::XB, XH = T::XH, RL = T::RL;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STX * XB, rloc = xring, bars = wring + STW * WB;
  const uint32_t wfull = bars, wempty = wfull + 8 * STW, xfull = wempty + 8 * STW, xempty = xfull + 8 * STX;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x;
  const uint32_t* el = p.esc + (size_t)(((nb * 8 + (warp & 7)) * 32 + lane)) * p.cap;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < 8) E = lde4(el);
  // First ring before the CTA barrier, W / x interleaved by stage.
  const uint8_t* const wsrc = p.W + (size_t)nb * WB;  // stage-major W: [stage][nb][12 KB]
  uint64_t pol = 0;
  const bool wlane = tid == 8 * 32, xlane = tid == 9 * 32;
  if (wlane) {
    for (int i = 0; i < STW; i++) {
      mbarrier_init(wfull + 8 * i, 1);
      mbarrier_init(wempty + 8 * i, 8);
    }
    for (int i = 0; i < STX; i++) {
      mbarrier_init(xfull + 8 * i, 1);
      mbarrier_init(xempty + 8 * i, 8);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    uint64_t xp;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xp));
    static_assert(STW == STX, "the first ring is issued in (W, x) stage pairs");
    for (int s = 0; s < STX; s++) {
      mbarrier_arrive_expect_tx(wfull + 8 * s, WB);
      bulk_load(wring + s * WB, wsrc + (size_t)s * NB * WB, WB, wfull + 8 * s, pol);
      mbarrier_arrive_expect_tx(xfull + 8 * s, p.xtx);
      tma_2d(xring + s * XB, &tx, 2 * s * 64, 0, xfull + 8 * s, xp);
      tma_2d(xring + s * XB + XH, &tx, (2 * s + 1) * 64, 0, xfull + 8 * s, xp);
    }
  } else if (xlane) {
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  }
  __syncthreads();
  if (warp >= 8) {  // producer WG: W lane (warp 8), x lane (warp 9)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (wlane || xlane) {
      const int n = wlane ? STW : STX;
      int slot = 0, r = 1;
      for (int s = n; s < KCS; s++) {
        if (wlane) {
          mbar_wait_cta(wempty + 8 * slot, (r & 1) ^ 1);
          mbarrier_arrive_expect_tx(wfull + 8 * slot, WB);
          bulk_load(wring + slot * WB, wsrc + (size_t)s * NB * WB, WB, wfull + 8 * slot, pol);
        } else {
          mbar_wait_cta(xempty + 8 * slot, (r & 1) ^ 1);
          mbarrier_arrive_expect_tx(xfull + 8 * slot, p.xtx);
          tma_2d(xring + slot * XB, &tx, 2 * s * 64, 0, xfull + 8 * slot, pol);
          tma_2d(xring + slot * XB + XH, &tx, (2 * s + 1) * 64, 0, xfull + 8 * slot, pol);
        }
        if (++slot == n) {
          slot = 0;
          r++;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = __shfl_sync(0xffffffffu, warp >> 2, 0);  // provably warp-uniform
  uint32_t hs = E.x >> 17;
  int ek = 0;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;  // [g][tile][1536]: warp = 4 g + tile
  const uint32_t wf = wfull, we = wempty, xf = xfull, xe = xempty;
  const uint64_t xd0 = sw128_desc_lbo1(xring + g * XH);
  float D[NT / 2];
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Qa[3], Qb[3];
  auto ldq = [&](int slot, uint32_t ph, uint4(&Q)[3], bool wait) {
    if (wait) mbar_wait_cta(wf + 8 * slot, ph);
    const uint32_t a = wl + slot * WB;
    Q[0] = lds128(a);
    Q[1] = lds128(a + 512);
    Q[2] = lds128(a + 1024);
    // the generic W reads before the slot's async refill
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(we + 8 * slot);
  };
  auto dec = [&](int s, const uint4(&Q)[3], uint32_t(&A)[16]) {
    uint32_t H[8];
    hi8_or(Q[2], Tb, H);
    while (__any_sync(0xffffffffu, hs == (uint32_t)s)) {
      if (hs == (uint32_t)s) {
        xor8(H, E.x);
        E.x = E.y;
        E.y = E.z;
        E.z = E.w;
        E.w = ~0u;
        if ((++ek & 3) == 0) E = lde4(el + ek);  // rare: a 5th+ escape in this thread's range
        hs = E.x >> 17;
      }
    }
    prmt_a(Q[0], Q[1], H, A);
  };
  auto mma = [&](int slot, uint32_t ph, bool first, uint32_t(&A)[16], uint32_t xok) {
    if (!xok) mbar_wait_cta(xf + 8 * slot, ph);
    fence_acc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++)
      wgmma_rs_m64n<NT>(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, !first || q != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    fence_acc(D);
  };
  auto xrel = [&](int slot) {
    __syncwarp();
    if (lane == 0) mbar_arrive_relaxed(xe + 8 * slot);
  };
  // Nothing waits between a wgmma issue and the next decode (barriers tested). Stage U r + i + k: slot (i + k) % S,
  // phase (U / S r + (i + k) / S) & 1.
  uint32_t wok = 0;
  auto ph = [&](int S, int r, int ik) { return (uint32_t)(U / S * r + ik / S) & 1u; };
  auto step = [&](int r, int i, uint4(&Qt)[3], uint4(&Qo)[3], uint32_t(&At)[16], uint32_t(&Ao)[16]) {
    const int t = U * r + i;
    const uint32_t p0 = ph(STX, r, i), p1 = ph(STW, r, i + 1), p2 = ph(STW, r, i + 2);
    const uint32_t xok = mbar_test(xf + 8 * (i % STX), p0);
    dec(t, Qt, At);
    const bool ldn = t >= 1 && t + 1 < KCS;
    if (ldn && wok != 0) ldq((i + 1) % STW, p1, Qo, false);
    mma(i % STX, p0, t == 0, At, xok);
    if (ldn && wok == 0) ldq((i + 1) % STW, p1, Qo, true);
    wok = (t + 2 < KCS) ? mbar_test(wf + 8 * ((i + 2) % STW), p2) : 1u;
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fence_a(Ao);
    if (t > 0) xrel((i + STX - 1) % STX);
  };
  auto steps = [&]<int... I>(int r, std::integer_sequence<int, I...>) {
    ((step(r, 2 * I, Qa, Qb, A0, A1), step(r, 2 * I + 1, Qb, Qa, A1, A0)), ...);
  };
  ldq(0, 0, Qa, true);
  ldq(1, 0, Qb, true);
#pragma unroll 1
  for (int r = 0; r < KCS / U; r++) steps(r, std::make_integer_sequence<int, U / 2>{});
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_acc(D);
  fence_a(A0);
  fence_a(A1);
  // The combine reuses the x ring: bar 2 = the sibling WG is past its mainloop.
  asm volatile("bar.sync 2, 256;\n" ::: "memory");
  {
    const int t = tid & 127;
    __nv_bfloat16* const ob = p.out + nb * 64 + 16 * (warp & 3) + ((lane >> 2) & ~1);
    const uint32_t lsib = rloc + (1 - g) * (RL / 2), lme = rloc + g * (RL / 2);
    if (g == 0)
      splitk_combine<0, NT>(D, lsib, lme, ob, t, lane, p.sc);
    else
      splitk_combine<1, NT>(D, lsib, lme, ob, t, lane, p.sc);
  }
}

template <int NT>
void launch_instance(const GemmParams& p, const CUtensorMap& tx) {
  unpooler_c12_gemm_tile_kernel<NT>
      <<<dim3(NB), dim3(384), TileCfg<NT>::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx);
}
template <int NT>
void set_smem_attr() {
  TORCH_CHECK(cudaFuncSetAttribute(unpooler_c12_gemm_tile_kernel<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   TileCfg<NT>::SMEM) == cudaSuccess,
              "smem attr");
}
#define TILE_INSTANCES(X) X(64) X(96) X(128) X(160)

void unpooler_c12_gemm_tile_setup(){
#define SET_SMEM_ATTR(nt) set_smem_attr<nt>();
    TILE_INSTANCES(SET_SMEM_ATTR)
#undef SET_SMEM_ATTR
}

torch::Tensor unpooler_c12_gemm_tile_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, int64_t cap,
                                            int64_t Tb, double sc, int64_t nt) {
  const int64_t m = x.size(0);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && m >= 1 && m <= nt &&
                  x.size(1) == K && x.is_contiguous(),
              "x");
  TORCH_CHECK(W.numel() == (int64_t)NB * KC * WB / 2 && W.scalar_type() == torch::kUInt8 && W.is_contiguous(), "W");
  TORCH_CHECK(
      cap >= 4 && cap % 4 == 0 && esc.numel() == (int64_t)NB * 8 * 32 * cap && esc.scalar_type() == torch::kInt32,
      "esc");
  TORCH_CHECK(((uintptr_t)x.data_ptr()) % 16 == 0 && ((uintptr_t)W.data_ptr()) % 16 == 0 &&
                  ((uintptr_t)esc.data_ptr()) % 16 == 0,
              "align");
  // rows past m (stale smem) are not returned
  auto out = torch::empty({nt, N}, x.options());
  CUtensorMap tx;
  TORCH_CHECK(tensor_map_2d(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, m, 64, m,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B) == 0,
              "tensor map encode failed");
  GemmParams p;
  p.W = (const uint8_t*)W.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.cap = (int)cap;
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  p.sc = (float)sc;
  p.xtx = (uint32_t)(m * 256);
  bool done = false;
#define LAUNCH_CASE(n)         \
  if (nt == n) {               \
    launch_instance<n>(p, tx); \
    done = true;               \
  }
  TILE_INSTANCES(LAUNCH_CASE)
#undef LAUNCH_CASE
  TORCH_CHECK(done, "no instance for this token tile");
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
  return out.narrow(0, 0, m);
}
"""
)

unpooler_c12_gemm_tile_SHAPES = {(m, "unpooler") for m in range(9, 161)}
# (m_lo, m_hi, token tile NT)
unpooler_c12_gemm_tile_VARIANTS = [(9, 64, 64), (65, 96, 96), (97, 128, 128), (129, 160, 160)]
unpooler_c12_gemm_tile_N, unpooler_c12_gemm_tile_K, unpooler_c12_gemm_tile_M = 8192, 4096, 128
# 64-row blocks, k64 chunks (stage u // 2, warpgroup u % 2)
unpooler_c12_gemm_tile_NB, unpooler_c12_gemm_tile_KC = unpooler_c12_gemm_tile_N // 64, unpooler_c12_gemm_tile_K // 64
unpooler_c12_gemm_tile_CPP = (
    "torch::Tensor unpooler_c12_gemm_tile_launch(torch::Tensor x, torch::Tensor W, "
    "torch::Tensor esc, int64_t cap, int64_t Tb, double sc, int64_t nt);\nvoid unpooler_c12_gemm_tile_setup();"
)
unpooler_c12_gemm_tile_ext = build(
    "unpooler_c12_gemm_tile",
    unpooler_c12_gemm_tile_CPP,
    unpooler_c12_gemm_tile_CUDA,
    ["unpooler_c12_gemm_tile_launch", "unpooler_c12_gemm_tile_setup"],
    torch_headers=True,
)


def unpooler_c12_gemm_tile_thread_of(unpooler_c12_gemm_tile_tile, chunk, lane):
    """(thread slot, stage, sort key = the chunk) of the math thread decoding (16-row tile, k64 chunk, lane): warp
    4 * g + tile % 4 of CTA tile // 4, g = the chunk's warpgroup."""
    return (
        ((unpooler_c12_gemm_tile_tile // 4) * 8 + 4 * (chunk % 2) + unpooler_c12_gemm_tile_tile % 4) * 32 + lane,
        chunk // 2,
        chunk,
    )


def unpooler_c12_gemm_tile_origin(slot, stage):
    """(tile, chunk) of a thread slot's escape at a stage: the inverse of thread_of."""
    warp, nb = slot // 32 % 8, slot // 256
    return nb * 4 + warp % 4, 2 * stage + warp // 4


def unpooler_c12_gemm_tile_code_base(v):
    """(window base B, code base C): C is the multiple of 8 nearest B (lower on a tie) keeping every nonzero exponent in
    1 .. 254 after the shift by 2 (C - B); raises on Inf / NaN / subnormal weights or if none."""
    base = window_base(v >> 8 & 127)
    ex, nz = v >> 7 & 255, (v & 0x7FFF) != 0
    if bool(((ex == 255) | ((ex == 0) & nz)).any()):
        raise RuntimeError(
            "unpooler_c12_gemm_tile: Inf / NaN / subnormal weights: the exponent offset cannot " "represent them"
        )
    emin, emax = int(ex[nz].min()), int(ex[nz].max())
    kl, kh = -((emin - 1) // 2), (254 - emax) // 2
    cand = [c for c in range(0, 121, 8) if kl <= c - base <= kh]
    if not cand:
        raise RuntimeError("unpooler_c12_gemm_tile: exponent range too wide for a code base")
    return base, min(cand, key=lambda c: abs(c - base))


def unpooler_c12_gemm_tile_pack(w):
    """W bf16 [N, K] -> state: W c12 stage-major uint8 [KC / 2][NB][2 chunks][4 tiles][1536], escape lists, cap, Tb
    (C in every byte), sc = 4^(B - C)."""
    v = units(w, 5)
    base, cb = unpooler_c12_gemm_tile_code_base(v)
    data, base, cb2, target, esc = c12_scaled_bytes(v, "paired_rot", "up" if cb > base else "down")
    if cb2 != cb or not torch.equal(c12_unpack(data, cb, esc, "paired_rot"), target):
        raise RuntimeError("unpooler_c12_gemm_tile: c12 packing is not exact")
    lists, cap = esc_lists(
        esc, unpooler_c12_gemm_tile_thread_of, unpooler_c12_gemm_tile_NB * 8 * 32, unpooler_c12_gemm_tile_KC
    )
    check_lists(lists, cap, esc, unpooler_c12_gemm_tile_origin, unpooler_c12_gemm_tile_KC, "unpooler_c12_gemm_tile")
    W = (
        data.view(unpooler_c12_gemm_tile_NB, 4, unpooler_c12_gemm_tile_KC // 2, 2, 1536)
        .permute(2, 0, 3, 1, 4)
        .contiguous()
    )
    return {"W": W, "esc": lists, "cap": cap, "Tb": decode_table(cb, "or_bytes"), "sc": 2.0 ** (-2 * (cb - base))}


def unpooler_c12_gemm_tile_tile(m):
    """The token tile of the build that serves m tokens."""
    for lo, hi, nt in unpooler_c12_gemm_tile_VARIANTS:
        if lo <= m <= hi:
            return nt
    raise RuntimeError(f"unpooler_c12_gemm_tile: no build for m = {m}")


def unpooler_c12_gemm_tile_run(x, state):
    nt = unpooler_c12_gemm_tile_tile(x.shape[0])
    return state["ext"].unpooler_c12_gemm_tile_launch(
        x, state["W"], state["esc"], state["cap"], state["Tb"], state["sc"], nt
    )


def unpooler_c12_gemm_tile_check(state, w):
    """At m = 128 one-hot rows over every k (exact) and random rows (plain, with outliers) against FP64
    (check_c12_kernel); then random rows at both ends of every build; raises on failure."""
    check_c12_kernel(
        lambda x: unpooler_c12_gemm_tile_run(x, state), w, unpooler_c12_gemm_tile_M, "unpooler_c12_gemm_tile"
    )
    ms = [m for lo, hi, nt in unpooler_c12_gemm_tile_VARIANTS for m in (lo, hi)]
    random_rows(lambda x, out: out.copy_(unpooler_c12_gemm_tile_run(x, state)), w, ms, "unpooler_c12_gemm_tile")


def unpooler_c12_gemm_tile_prepare(weights):
    w = weights["unpooler"]
    if w.shape != (unpooler_c12_gemm_tile_N, unpooler_c12_gemm_tile_K) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError("unpooler_c12_gemm_tile: needs the unpooler weight as CUDA bf16 [8192, 4096]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = unpooler_c12_gemm_tile_pack(w)
        state["ext"] = unpooler_c12_gemm_tile_ext
        unpooler_c12_gemm_tile_ext.unpooler_c12_gemm_tile_setup()
        unpooler_c12_gemm_tile_check(state, w)
        torch.cuda.synchronize(w.device)
    return state


def unpooler_c12_gemm_tile_kernel_fn(data, state):
    if (data["x"].shape[0], "unpooler") not in unpooler_c12_gemm_tile_SHAPES:
        raise RuntimeError("unpooler_c12_gemm_tile: needs m = 9 to 160")
    # unpooler_c12_gemm_tile_launch checks x: contiguous CUDA bf16 [m, 4096], 16-byte aligned
    return unpooler_c12_gemm_tile_run(data["x"], state)


# ==== unpooler_c12_gemm_splitk: m=97-128 unpooler ====
# m = 9-128 unpooler: out bf16 [m, 8192] = x @ W.T, W bf16 [8192, 4096] held losslessly in 12 bits per value.
#
# W is packed once in c12 (muse_kernels.formats.c12, layout 5, 'paired_rot'): low byte, sign and a 3-bit offset in an
# 8-wide exponent window [B, B + 8), with XOR escapes from per-thread lists. The decode ORs the offset onto a code base
# C
# (a multiple of 8 near B), one LOP3 per 4 values (no IADD), so it multiplies w * 4^(C - B) exactly and the epilogue
# scales the FP32 sums by 4^(B - C). Prepare proves the packing bit-exact on the CPU and the kernel on the GPU
# (one-hot rows over every k). Bound by the W stream, 25% smaller than BF16.
#
# 64 row blocks of 128 rows x K split 2 = 128 CTAs (one wave), each K pair a cluster of 2. A producer warpgroup streams
# W
# blocks (bulk copies) and x tiles (2D TMA) through 4 + 4 ring slots, one lane issuing the first ring in consumption
# order. The math warpgroups decode W into wgmma A registers (LOP3 + PRMT, escape XORs from a per-thread cursor) and run
# swap-AB m64n128k16 register-A wgmma, x the SW128 smem B operand; nothing that can wait sits between a stage's wgmma
# issue and the next decode (barriers are tested, not waited, where data may be in flight), and the unrolled mainloop
# makes ring slots, barrier addresses and descriptor offsets compile-time. Token split: CTA 0 takes k64 chunks 0 .. 30
# for
# all 128 tokens, CTA 1 chunks 63 .. 33, and both take the 2 middle chunks for their own 64 tokens only (m64n64 wgmma;
# the
# second W read is an L2 hit). The partner's token half is final before the middle chunks, so it crosses DSMEM
# (st.async from the accumulators) while they run; each CTA then adds the half it received in FP32 and stores BF16
# through
# a swizzled smem tile as 16 B coalesced stores. W is stored block-major in CTA read order. m < 128: x's tensor map has
# m
# rows (TMA zero-fills the rest).
#
# Adapted from chenwainuo/okc: its RS128 kernel (12-bit format, decode, register-A swap-AB mainloop, producer).

unpooler_c12_gemm_splitk_CUDA = (
    r"""// m = 128 unpooler: out bf16 [128, 8192] = x bf16 [128, 4096] @ W.T, W in the
// lossless 12-bit c12 format, K split 2 over a cluster pair. Adapted from chenwainuo/okc: its RS128 kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <utility>
"""
    + CUH_PTX
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + CUH_C12_RS
    + r"""
constexpr int N = 8192, K = 4096, M = 128, NB = 64, KC = 64, KS = 2, STW = 4, STX = 4;
constexpr int TS = 2, F = (KC - TS) / 2, NS = F + TS;  // token split: F full + TS boundary stages (TS: fewest allowed)
constexpr int HT = M / KS;                             // tokens per K-split owner (64)
constexpr int XB = 16384, WB = 12288;  // per k64 stage: x tile 128 tok x 64 k (SW128), W 128 rows x 64 k c12
constexpr int RB = HT * 128 * 4;
constexpr int SMEM = 1024 + STX * XB + STW * WB + RB + 16384 + 16 * (STW + STX) + 32;  // + BF16 output staging
static_assert(RB == 2 * 16384, "receive buffer: one 16 KB part per warpgroup");
static_assert(TS >= 2 && TS % 2 == 0 && STW == STX, "token split: even boundary chunks");

struct GemmParams {
  const uint8_t* W;     // packed, block-major [F * KS + TS][NB][8 tiles][1536] (the pack's block order)
  const uint32_t* esc;  // per-thread escape lists [KS][NB][8 warps][32 lanes][cap], sentinel ~0 terminated
  __nv_bfloat16* out;   // [M][N]
  int cap;
  uint32_t Tb;  // code base byte C x 0x01010101 (C a multiple of 8: OR = add)
  float sc;     // 2^(-2 (C - B)): undoes the exponent offset of the decoded weights
};
MUSE_DEV void mbar_arrive_n(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(n) : "memory");
}
MUSE_DEV void mbar_arrive_relaxed_n(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(n) : "memory");
}

// Receive layout [g][jj][thread]: each thread reads back exactly its own entries.
template <int JP>
MUSE_DEV void send_partials(const float (&D)[64], uint32_t rrecv, uint32_t rbar, int tid) {
#pragma unroll
  for (int jj = 0; jj < 8; jj++)
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(
                     rrecv + (tid >> 7) * 16384 + (jj * 128 + (tid & 127)) * 16),
                 "f"(D[4 * (JP + jj)]), "f"(D[4 * (JP + jj) + 1]), "f"(D[4 * (JP + jj) + 2]), "f"(D[4 * (JP + jj) + 3]),
                 "r"(rbar)
                 : "memory");
}
// Staging: 16 B chunk c of token row tok at c ^ (tok & 7), conflict-free writes and reads.
MUSE_DEV void combine_store(float (&D)[64], uint32_t recv, uint32_t stg, __nv_bfloat16* out, int tid, int lane, int g,
                            uint32_t rbar, float sc) {
  const int t = lane & 3, w = (tid >> 5) & 3;
  const bool odd = ((lane >> 2) & 1) != 0;
  mbarrier_wait_parity(rbar, 0);
#pragma unroll
  for (int jj = 0; jj < 8; jj++) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"(recv + g * 16384 + (jj * 128 + (tid & 127)) * 16)
                 : "memory");
    D[4 * jj] += v.x;
    D[4 * jj + 1] += v.y;
    D[4 * jj + 2] += v.z;
    D[4 * jj + 3] += v.w;
  }
  const uint32_t tile = stg + g * 8192;
#pragma unroll
  for (int jj = 0; jj < 8; jj++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float e0 = D[4 * jj + 2 * h] * sc, e1 = D[4 * jj + 2 * h + 1] * sc;  // exact (power of 2)
      const float r = __shfl_xor_sync(0xffffffffu, odd ? e0 : e1, 4);
      const uint32_t pk = odd ? pack_bf16x2(r, e1) : pack_bf16x2(e0, r);
      const int tok = 8 * jj + 2 * t + (odd ? 1 : 0);
      const int wd = (8 * w + ((lane >> 3) & 3) + 4 * h) ^ ((tok & 7) << 2);
      asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(tile + tok * 128 + wd * 4), "r"(pk) : "memory");
    }
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(1 + g) : "memory");
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int i = (tid & 127) + 128 * k, tok = i >> 3, c = i & 7;
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(tile + tok * 128 + ((c ^ (tok & 7)) << 4))
                 : "memory");
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(out + (size_t)tok * N + 8 * c), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w)
                 : "memory");
  }
}

// Token split: CTA 0 takes chunks 0 .. F - 1, CTA 1 the last F; both compute the TS boundary chunks for their own 64
// tokens, while the partner-half partials (final after stage F - 1) cross DSMEM.
__global__ void __cluster_dims__(1, KS, 1) __launch_bounds__(384, 1)
    unpooler_c12_gemm_splitk_kernel(const GemmParams p, const __grid_constant__ CUtensorMap tx) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + STX * XB, bars = wring + STW * WB;
  const uint32_t recv = bars, stg = bars + RB, wfull = stg + 16384, wempty = wfull + 8 * STW, xempty = wfull + 16 * STW,
                 xfull = xempty + 8 * STX, rbar = xfull + 8 * STX;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = blockIdx.x, ks = blockIdx.y;
  const uint32_t* el = p.esc + (size_t)((((ks * NB + nb) * 8 + (warp & 7)) * 32 + lane)) * p.cap;
  uint4 E = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < 8) E = lde4(el);
  const uint8_t* const wsrc = p.W + (size_t)nb * WB;                    // + block * NB * WB
  auto kx = [&](int st) { return (ks && st < F) ? KC - 1 - st : st; };  // k64 chunk of stage st
  auto wiss = [&](int st, int slot, uint64_t pol) {
    const int blk = st < F ? st * KS + ks : F * KS + (st - F);
    mbarrier_arrive_expect_tx(wfull + 8 * slot, WB);
    bulk_load(wring + slot * WB, wsrc + (size_t)blk * NB * WB, WB, wfull + 8 * slot, pol);
  };
  auto xiss = [&](int st, int slot, uint64_t pol) {
    if (st < F) {
      mbarrier_arrive_expect_tx(xfull + 8 * slot, XB);
      tma_2d(xring + slot * XB, &tx, kx(st) * 64, 64 * ks, xfull + 8 * slot, pol);
      tma_2d(xring + slot * XB + XB / 2, &tx, kx(st) * 64, 64 * (ks ^ 1), xfull + 8 * slot, pol);
    } else {
      mbarrier_arrive_expect_tx(xfull + 8 * slot, XB / 2);
      tma_2d(xring + slot * XB, &tx, kx(st) * 64, 64 * ks, xfull + 8 * slot, pol);
    }
  };
  // First ring before the CTA barrier, W / x interleaved by stage.
  uint64_t wpol = 0, xpol = 0;
  if (tid == 8 * 32) {
    for (int i = 0; i < STW; i++) {
      mbarrier_init(wfull + 8 * i, 1);
      mbarrier_init(wempty + 8 * i, 8);
    }
    for (int i = 0; i < STX; i++) {
      mbarrier_init(xfull + 8 * i, 1);
      mbarrier_init(xempty + 8 * i, 8);
    }
    fence_mbarrier_init();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(wpol));
    uint64_t xp;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xp));
    for (int st = 0; st < STW; st++) {
      wiss(st, st, wpol);
      xiss(st, st, xp);
    }
  } else if (tid == 9 * 32) {
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(xpol));
  } else if (tid == 0) {
    for (int i = 0; i < 2; i++) {  // one receive barrier per warpgroup: the partner's WG i sends 16 KB
      mbarrier_init(rbar + 8 * i, 1);
      mbarrier_arrive_expect_tx(rbar + 8 * i, RB / 2);
    }
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();  // waited on before the st.async
  if (warp >= 8) {           // producer WG: W lane (warp 8), x lane (warp 9)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 8 && lane == 0) {
      int slot = 0, r = 1;
      for (int s = STW; s < NS; s++) {
        mbar_wait_cta(wempty + 8 * slot, (r & 1) ^ 1);
        wiss(s, slot, wpol);
        if (++slot == STW) {
          slot = 0;
          r++;
        }
      }
    } else if (warp == 9 && lane == 0) {
      int slot = 0, r = 1;
      for (int s = STX; s < NS; s++) {
        mbar_wait_cta(xempty + 8 * slot, (r & 1) ^ 1);
        xiss(s, slot, xpol);
        if (++slot == STX) {
          slot = 0;
          r++;
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = __shfl_sync(0xffffffffu, warp >> 2, 0);  // provably warp-uniform
  uint32_t hs = E.x >> 17;
  int ek = 0;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = sw128_desc_lbo1(xring);
  float D[64];
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Qa[3], Qb[3];
  auto ldq = [&](int slot, uint32_t ph, uint4(&Q)[3], bool wait) {
    if (wait) mbar_wait_cta(wfull + 8 * slot, ph);
    const uint32_t a = wl + slot * WB;
    Q[0] = lds128(a);
    Q[1] = lds128(a + 512);
    Q[2] = lds128(a + 1024);
    // the generic W reads before the slot's async refill
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive_n(wempty + 8 * slot, 1u);
  };
  auto dec = [&](int s, const uint4(&Q)[3], uint32_t(&A)[16]) {
    uint32_t H[8];
    hi8_or(Q[2], Tb, H);
    while (__any_sync(0xffffffffu, hs == (uint32_t)s)) {
      if (hs == (uint32_t)s) {
        xor8(H, E.x);
        E.x = E.y;
        E.y = E.z;
        E.z = E.w;
        E.w = ~0u;
        if ((++ek & 3) == 0) E = lde4(el + ek);  // rare: a 5th+ escape in this thread's range
        hs = E.x >> 17;
      }
    }
    prmt_a(Q[0], Q[1], H, A);
  };
  auto mma = [&](int slot, uint32_t ph, bool first, uint32_t(&A)[16], uint32_t xok, bool half) {
    if (!xok) mbar_wait_cta(xfull + 8 * slot, ph);
    fence_acc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
    if (half) {  // boundary stage: own 64 tokens only (the n64 D fragment is D[0..31], columns 0..63 of the n128 one)
#pragma unroll
      for (int q = 0; q < 4; q++) wgmma_rs_m64n64(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, 1);
    } else {
#pragma unroll
      for (int q = 0; q < 4; q++)
        wgmma_rs_m64n128(D, A[4 * q], A[4 * q + 1], A[4 * q + 2], A[4 * q + 3], d + 2 * q, !first || q != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    fence_acc(D);
  };
  auto xrel = [&](int slot) {
    __syncwarp();
    if (lane == 0) mbar_arrive_relaxed_n(xempty + 8 * slot, 1u);
  };
  // Nothing waits between wgmma issues and the decode (barriers tested). Stage 4 r + C + k: slot (C + k) & 3, phase
  // (r + (C + k) / 4) & 1.
  uint32_t wf = 0;
  auto step = [&]<int C, bool LOOP>(uint32_t r, uint4(&Qt)[3], uint4(&Qo)[3], uint32_t(&At)[16], uint32_t(&Ao)[16],
                                    bool half) {
    const int t = 4 * (int)r + C;
    const uint32_t p0 = (r + (C >> 2)) & 1u, p1 = (r + ((C + 1) >> 2)) & 1u, p2 = (r + ((C + 2) >> 2)) & 1u;
    const uint32_t xf = mbar_test(xfull + 8 * (C & 3), p0);
    dec(t, Qt, At);
    const bool ldn = LOOP || (C >= 1 && C + 1 < NS);
    if (ldn && wf != 0) ldq((C + 1) & 3, p1, Qo, false);
    mma(C & 3, p0, !LOOP && C == 0, At, xf, half);
    if (ldn && wf == 0) ldq((C + 1) & 3, p1, Qo, true);
    wf = (LOOP || C + 2 < NS) ? mbar_test(wfull + 8 * ((C + 2) & 3), p2) : 1u;
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fence_a(Ao);
    if (LOOP || C > 0) xrel((C + 3) & 3);
  };
  ldq(0, 0, Qa, true);
  ldq(1, 0, Qb, true);
  static_assert(F == 31 && STW == 4 && STX == 4, "the unrolled schedule: stage 0, 7 x 4 stages (1 .. 28), 29, 30");
  step.template operator()<0, false>(0u, Qa, Qb, A0, A1, false);
#pragma unroll 1
  for (uint32_t r = 0; r < 7; r++) {  // stages 4 r + 1 .. 4 r + 4
    step.template operator()<1, true>(r, Qb, Qa, A1, A0, false);
    step.template operator()<2, true>(r, Qa, Qb, A0, A1, false);
    step.template operator()<3, true>(r, Qb, Qa, A1, A0, false);
    step.template operator()<4, true>(r, Qa, Qb, A0, A1, false);
  }
  step.template operator()<29, false>(0u, Qb, Qa, A1, A0, false);
  step.template operator()<30, false>(0u, Qa, Qb, A0, A1, false);
  // The partner's half (D[32..63]) is final once stage F - 1 retires: sent during the boundary stages.
  __nv_bfloat16* const ob = p.out + (size_t)(64 * ks) * N + nb * 128 + 64 * g;
  cluster_wait();  // the partner's receive barrier is initialised
  const uint32_t rrecv = mapa(recv, ks ^ 1), rrbar = mapa(rbar + 8 * g, ks ^ 1);
  auto bstep = [&]<int B>() {
    constexpr int s = F + B;
    if constexpr (s % 2 == 0)
      step.template operator()<s, false>(0u, Qa, Qb, A0, A1, true);
    else
      step.template operator()<s, false>(0u, Qb, Qa, A1, A0, true);
    if constexpr (B == 0) send_partials<8>(D, rrecv, rrbar, tid);  // all 32 KB at once
  };
  [&]<int... Bs>(std::integer_sequence<int, Bs...>) {
    (bstep.template operator()<Bs>(), ...);
  }(std::make_integer_sequence<int, TS>{});
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  fence_acc(D);
  fence_a(A0);
  fence_a(A1);
  combine_store(D, recv, stg, ob, tid, lane, g, rbar + 8 * g, p.sc);
}

torch::Tensor unpooler_c12_gemm_splitk_launch(torch::Tensor x, torch::Tensor W, torch::Tensor esc, int64_t cap,
                                              int64_t Tb, double sc) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= M &&
                  x.size(1) == K && x.is_contiguous(),
              "x");
  TORCH_CHECK(W.numel() == (int64_t)(F * KS + TS) * NB * WB && W.scalar_type() == torch::kUInt8 && W.is_contiguous(),
              "W");
  TORCH_CHECK(
      cap >= 4 && cap % 4 == 0 && esc.numel() == (int64_t)KS * NB * 8 * 32 * cap && esc.scalar_type() == torch::kInt32,
      "esc");
  TORCH_CHECK(((uintptr_t)x.data_ptr()) % 16 == 0 && ((uintptr_t)W.data_ptr()) % 16 == 0 &&
                  ((uintptr_t)esc.data_ptr()) % 16 == 0,
              "align");
  auto out = torch::empty({M, N}, x.options());
  // Box rows past m read as zeros (TMA out-of-bounds fill); the first m rows are returned.
  CUtensorMap tx;
  TORCH_CHECK(tensor_map_2d(&tx, x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, K, x.size(0), 64, M / 2,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B) == 0,
              "tensor map encode failed");
  GemmParams p;
  p.W = (const uint8_t*)W.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.cap = (int)cap;
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  p.sc = (float)sc;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(unpooler_c12_gemm_splitk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     SMEM) == cudaSuccess,
                "smem attr");
    attr = true;
  }
  unpooler_c12_gemm_splitk_kernel<<<dim3(NB, KS), dim3(384), SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx);
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
  return out.narrow(0, 0, x.size(0));
}
"""
)

# m <= 8: the output is this GPU's 1024-row slice
unpooler_c12_gemm_splitk_SHAPES = {(m, "unpooler") for m in range(9, 129)}
unpooler_c12_gemm_splitk_N, unpooler_c12_gemm_splitk_K, unpooler_c12_gemm_splitk_M = 8192, 4096, 128
unpooler_c12_gemm_splitk_NB = unpooler_c12_gemm_splitk_N // 128
unpooler_c12_gemm_splitk_KC = unpooler_c12_gemm_splitk_K // 64
unpooler_c12_gemm_splitk_KS, unpooler_c12_gemm_splitk_TS = 2, 2
# full stages per CTA, then TS boundary stages
unpooler_c12_gemm_splitk_F = (unpooler_c12_gemm_splitk_KC - unpooler_c12_gemm_splitk_TS) // 2
unpooler_c12_gemm_splitk_CPP = (
    "torch::Tensor unpooler_c12_gemm_splitk_launch(torch::Tensor x, torch::Tensor W, "
    "torch::Tensor esc, int64_t cap, int64_t Tb, double sc);"
)
unpooler_c12_gemm_splitk_ext = build(
    "unpooler_c12_gemm_splitk",
    unpooler_c12_gemm_splitk_CPP,
    unpooler_c12_gemm_splitk_CUDA,
    ["unpooler_c12_gemm_splitk_launch"],
    torch_headers=True,
)


def unpooler_c12_gemm_splitk_blocks():
    """k64 chunk of each W block in kernel order: [F][KS] full stages (CTA 0 reads chunk s at stage s, CTA 1 chunk
    KC - 1 - s), then the TS boundary chunks F .. KC - 1 - F (both CTAs, stage = chunk)."""
    full = [
        s if ks == 0 else unpooler_c12_gemm_splitk_KC - 1 - s
        for s in range(unpooler_c12_gemm_splitk_F)
        for ks in range(unpooler_c12_gemm_splitk_KS)
    ]
    return full + list(range(unpooler_c12_gemm_splitk_F, unpooler_c12_gemm_splitk_F + unpooler_c12_gemm_splitk_TS))


# A boundary chunk's escapes are listed in both CTAs; an entry carries tile + T ks (ks: the CTA decoding it).
unpooler_c12_gemm_splitk_T = unpooler_c12_gemm_splitk_N // 16


def unpooler_c12_gemm_splitk_thread_of(tile, chunk, lane):
    """(thread slot, stage, sort key = the stage) of the math thread decoding (listed 16-row tile, k64 chunk, lane):
    warp tile % 8 of CTA (tile % T // 8, ks); CTA 1 runs its full chunks downward."""
    u = torch.where(
        (tile >= unpooler_c12_gemm_splitk_T) & (chunk >= unpooler_c12_gemm_splitk_F + unpooler_c12_gemm_splitk_TS),
        unpooler_c12_gemm_splitk_KC - 1 - chunk,
        chunk,
    )
    return tile * 32 + lane, u, u


def unpooler_c12_gemm_splitk_origin(slot, st):
    """(listed tile, chunk) of a thread slot's escape at a stage: the inverse of thread_of."""
    tile = slot // 32
    return tile, torch.where(
        (tile >= unpooler_c12_gemm_splitk_T) & (st < unpooler_c12_gemm_splitk_F),
        unpooler_c12_gemm_splitk_KC - 1 - st,
        st,
    )


def unpooler_c12_gemm_splitk_code_base(v):
    """(window base B, code base C): C is the multiple of 8 nearest B (lower on a tie) keeping every nonzero exponent in
    1 .. 254 after the shift by 2 (C - B); raises on Inf / NaN / subnormal weights or if none."""
    base = window_base(v >> 8 & 127)
    ex, nz = v >> 7 & 255, (v & 0x7FFF) != 0
    if bool(((ex == 255) | ((ex == 0) & nz)).any()):
        raise RuntimeError(
            "unpooler_c12_gemm_splitk: Inf / NaN / subnormal weights: the exponent offset cannot " "represent them"
        )
    emin, emax = int(ex[nz].min()), int(ex[nz].max())
    kl, kh = -((emin - 1) // 2), (254 - emax) // 2
    cand = [c for c in range(0, 121, 8) if kl <= c - base <= kh]
    if not cand:
        raise RuntimeError("unpooler_c12_gemm_splitk: exponent range too wide for a code base")
    return base, min(cand, key=lambda c: abs(c - base))


def unpooler_c12_gemm_splitk_pack(w):
    """W bf16 [N, K] -> state: W c12 block-major uint8 [F * KS + TS][NB][8 tiles][1536] (blocks()), escape lists, cap,
    Tb (C in every byte), sc = 4^(B - C)."""
    v = units(w, 5)
    base, cb = unpooler_c12_gemm_splitk_code_base(v)
    data, base, cb2, target, esc = c12_scaled_bytes(v, "paired_rot", "up" if cb > base else "down")
    if cb2 != cb or not torch.equal(c12_unpack(data, cb, esc, "paired_rot"), target):
        raise RuntimeError("unpooler_c12_gemm_splitk: c12 packing is not exact")
    tile, chunk, lane, value, xor7 = esc
    cov = (
        chunk < unpooler_c12_gemm_splitk_F + unpooler_c12_gemm_splitk_TS,
        chunk >= unpooler_c12_gemm_splitk_F,
    )  # the chunks CTA 0 / CTA 1 decode
    listed = (
        torch.cat([tile[c] + unpooler_c12_gemm_splitk_T * ks for ks, c in enumerate(cov)]),
        torch.cat([chunk[c] for c in cov]),
        torch.cat([lane[c] for c in cov]),
        torch.cat([value[c] for c in cov]),
        torch.cat([xor7[c] for c in cov]),
    )
    lists, cap = esc_lists(
        listed,
        unpooler_c12_gemm_splitk_thread_of,
        unpooler_c12_gemm_splitk_KS * unpooler_c12_gemm_splitk_NB * 8 * 32,
        unpooler_c12_gemm_splitk_KC,
    )
    check_lists(
        lists, cap, listed, unpooler_c12_gemm_splitk_origin, unpooler_c12_gemm_splitk_KC, "unpooler_c12_gemm_splitk"
    )
    W = (
        data.view(unpooler_c12_gemm_splitk_NB, 8, unpooler_c12_gemm_splitk_KC, 1536)
        .permute(2, 0, 1, 3)[torch.tensor(unpooler_c12_gemm_splitk_blocks(), device=data.device)]
        .contiguous()
    )
    return {"W": W, "esc": lists, "cap": cap, "Tb": decode_table(cb, "or_bytes"), "sc": 2.0 ** (-2 * (cb - base))}


def unpooler_c12_gemm_splitk_run(x, state):
    return state["ext"].unpooler_c12_gemm_splitk_launch(
        x, state["W"], state["esc"], state["cap"], state["Tb"], state["sc"]
    )


def unpooler_c12_gemm_splitk_check(state, w):
    """One-hot rows over every k (exact) and random rows (plain, with outliers) against FP64 (check_c12_kernel), then at
    m = 89 and 110; raises on failure."""
    check_c12_kernel(
        lambda x: unpooler_c12_gemm_splitk_run(x, state), w, unpooler_c12_gemm_splitk_M, "unpooler_c12_gemm_splitk"
    )
    random_rows(
        lambda x, out: out.copy_(unpooler_c12_gemm_splitk_run(x, state)), w, (89, 110), "unpooler_c12_gemm_splitk"
    )


def unpooler_c12_gemm_splitk_prepare(weights):
    w = weights["unpooler"]
    if (
        w.shape != (unpooler_c12_gemm_splitk_N, unpooler_c12_gemm_splitk_K)
        or w.dtype != torch.bfloat16
        or not w.is_cuda
    ):
        raise RuntimeError("unpooler_c12_gemm_splitk: needs the unpooler weight as CUDA bf16 [8192, 4096]")
    w = w.contiguous()
    with torch.cuda.device(w.device):
        state = unpooler_c12_gemm_splitk_pack(w)
        state["ext"] = unpooler_c12_gemm_splitk_ext
        unpooler_c12_gemm_splitk_check(state, w)
        torch.cuda.synchronize(w.device)
    return state


def unpooler_c12_gemm_splitk_kernel_fn(data, state):
    if (data["x"].shape[0], "unpooler") not in unpooler_c12_gemm_splitk_SHAPES:
        raise RuntimeError("unpooler_c12_gemm_splitk: needs m = 9 to 128")
    # unpooler_c12_gemm_splitk_launch checks x: contiguous CUDA bf16 [<= 128, 4096], 16-byte aligned
    return unpooler_c12_gemm_splitk_run(data["x"], state)


# ==== router_fp32_gemv: m=1 router ====
# m = 1 router: out fp32 [1, 256] = x @ W.T on the original FP32 weight W [256, 8192] (FP32 FMA, no reformat).
#
# One CTA per output row, 256 CTAs x 1024 threads (2 per SM: every SM's whole share of W in flight at once). Thread t
# owns k = 8t..8t+7 and issues its one x load and two W loads up front; the tail is a 5-step warp shuffle, one shared
# store per warp and one thread's balanced add tree over the 32 warp partials. The time follows that serial tail, not
# DRAM bytes, so W stays in its FP32 form (a smaller lossless format would not shorten the tail).
#
# Adapted from v18: its rr_scalar_kernel.

router_fp32_gemv_CUDA = r"""// m = 1 router: out fp32 [1, 256] = x bf16 [1, 8192] @ W.T, W the original FP32 weight
// [256, 8192]. Adapted from v18: its rr_scalar_kernel.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// One CTA per output row; every thread issues all of its W loads up front (no prefetch ring).
template <int NT>
__global__ void __launch_bounds__(NT)
    router_fp32_gemv_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x, float* __restrict__ y) {
  constexpr int K = 8192, V = K / 4 / NT;
  int tid = threadIdx.x, row = blockIdx.x, lane = tid & 31, warp = tid >> 5;
  static_assert(V == 2, "8 consecutive weights per thread");
  // Thread t owns k = 8t..8t+7: one 16-B x load (8 bf16), then two adjacent float4 of W (32 B).
  const float4* wr = reinterpret_cast<const float4*>(w + (size_t)row * K) + 2 * tid;
  uint4 xv = reinterpret_cast<const uint4*>(x)[tid];
  float4 w0 = wr[0], w1 = wr[1];
  float a0, a1, a2, a3;
  {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.w));
    a0 = w0.x * f0.x;
    a1 = w0.y * f0.y;
    a2 = w0.z * f1.x;
    a3 = w0.w * f1.y;
    a0 = fmaf(w1.x, f2.x, a0);
    a1 = fmaf(w1.y, f2.y, a1);
    a2 = fmaf(w1.z, f3.x, a2);
    a3 = fmaf(w1.w, f3.y, a3);
  }
  float s = (a0 + a1) + (a2 + a3);
#pragma unroll
  for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffff, s, d);
  __shared__ __align__(16) float sums[NT / 32];
  if (lane == 0) sums[warp] = s;
  __syncthreads();
  if (tid == 0) {
    // One thread sums the NT/32 warp partials: vector smem loads + a balanced tree (no shuffle chain).
    float4 q[NT / 128];
#pragma unroll
    for (int i = 0; i < NT / 128; i++) q[i] = reinterpret_cast<const float4*>(sums)[i];
    float t[NT / 128];
#pragma unroll
    for (int i = 0; i < NT / 128; i++) t[i] = (q[i].x + q[i].y) + (q[i].z + q[i].w);
#pragma unroll
    for (int n = NT / 128; n > 1; n >>= 1) {
#pragma unroll
      for (int i = 0; i < n / 2; i++) t[i] = t[i] + t[i + n / 2];
    }
    y[row] = t[0];
  }
}

int router_fp32_gemv_launch(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  constexpr int NT = 1024;
  auto kern = router_fp32_gemv_kernel<NT>;
  if (m != 1) return -5;
  kern<<<256, NT, 0, (cudaStream_t)stream>>>((const float*)w, (const __nv_bfloat16*)x, (float*)out);
  return (int)cudaGetLastError();
}
"""

router_fp32_gemv_SHAPES = {(1, "router")}
router_fp32_gemv_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int router_fp32_gemv_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
router_fp32_gemv_ext = build(
    "router_fp32_gemv", router_fp32_gemv_CPP, router_fp32_gemv_CUDA, ["router_fp32_gemv_launch"]
)


def router_fp32_gemv_run(x, weight):
    out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
    rc = router_fp32_gemv_ext.router_fp32_gemv_launch(
        weight.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    check_launch("router_fp32_gemv launch", rc)
    return out


def router_fp32_gemv_prepare(weights):
    w = weights["router"]
    if w.shape != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        raise RuntimeError("router_fp32_gemv: needs the router weight as CUDA fp32 [256, 8192]")
    with torch.cuda.device(w.device):
        state = {"weight": w.contiguous()}
        router_fp32_gemv_run(torch.zeros((1, 8192), dtype=torch.bfloat16, device=w.device), state["weight"])  # warm-up
        torch.cuda.synchronize(w.device)
    return state


def router_fp32_gemv_kernel_fn(data, state):
    x = data["x"]
    if x.shape != (1, 8192) or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise RuntimeError("router_fp32_gemv: needs x as contiguous bf16 [1, 8192], 16-byte aligned")
    return router_fp32_gemv_run(x, state["weight"])


# ==== router_hilo_gemv: m=2-16 router ====
# m = 1-16 router: out fp32 [m, 256] = x @ W.T on W fp32 [256, 8192] held as SGLang's BF16 hi + lo split
# (hi = bf16(W), lo = bf16(W - hi)), FP32 accumulate.
#
# 256 CTAs x 8 warps in 16-CTA clusters: CTA (row tile, rank) owns 16 output rows and the 512-k slice `rank`; each warp
# streams one 4 KB unit (its 16 x 64 hi and lo A-fragments, stored in the order the lane loads them) straight into
# registers with 16-byte non-allocating loads and runs mma.sync m16n8k16 for 8 (m = 8) or 16 (m = 16) tokens. The whole
# weight is in flight at once and no smem staging sits between DRAM and the tensor cores; the split-K partials are
# reduced through smem, then pushed with st.async into 4 owner CTAs of the cluster.
#
# Adapted from v18: its routertail_small_kernel.

router_hilo_gemv_CUDA = (
    r"""// m = 8 and 16 router: out fp32 [m, 256] = x bf16 [m, 8192] @ W.T, W fp32 [256, 8192] as
// BF16 hi + lo (mma.sync). Adapted from v18: its routertail_small_kernel.
"""
    + CUH_PTX
    + CUH_TMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + r"""
// CTA = (16-row tile, cluster rank = K slice of 512); warp = 64 k of that slice. Each lane loads its hi + lo
// A-fragments (8 x 16 B) and x B-fragments straight into registers (no smem staging) and runs 4 k16 steps x
// {hi, lo} x MT n8 tiles of mma.sync m16n8k16 (FP32 accumulate); the 8 warps reduce through smem and the 16
// cluster ranks push their partials with st.async to 4 owner CTAs, which write out.
template <int MT, int S, int WK>
__global__ __launch_bounds__(WK * 32) void router_hilo_gemv_kernel(const int4* wp, const __nv_bfloat16* x, float* out,
                                                                   int m) {
  constexpr int KU = 128 / S / WK, NI = MT * 32, P = 4, OWN = NI / P, PARTS = S * 1;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rank = blockIdx.x % S, row = blockIdx.x / S * 16;
  const int gw = (rank * 16 + row / 16) * WK + warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv = (float4*)sm;
  float4* part = recv + PARTS * OWN;
  const uint32_t rb = smem_u32(sm + (PARTS * OWN + WK * NI) * 16);
  int4 w[KU][8];
  uint4 xx[KU][MT][2];
#pragma unroll
  for (int k = 0; k < KU; k++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int4* p = wp + ((k * (16 * S * WK) + gw) * 8 + j) * 32 + lane;
      w[k][j] = ldw(p);
    }
#pragma unroll
    for (int n = 0; n < MT; n++) {
      const __nv_bfloat16* p =
          x + min(n * 8 + (lane >> 2), m - 1) * 8192 + ((rank * WK + warp) * KU + k) * 64 + (lane & 3) * 16;
#pragma unroll
      for (int h = 0; h < 2; h++) xx[k][n][h] = ldx(p + h * 8);
    }
  }
  if (rank < P && tid == 0) {
    mbarrier_init(rb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (rank < P && tid == 0) {
    mbarrier_arrive_expect_tx(rb, PARTS * OWN * 16);
    fence_mbarrier_init();
  }
  cluster_arrive_relaxed();
  float c[2][MT][4] = {};
#pragma unroll
  for (int k = 0; k < KU; k++) {
#pragma unroll
    for (int n = 0; n < MT; n++) {
      uint32_t b[8] = {xx[k][n][0].x, xx[k][n][0].y, xx[k][n][0].z, xx[k][n][0].w,
                       xx[k][n][1].x, xx[k][n][1].y, xx[k][n][1].z, xx[k][n][1].w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int4 a = w[k][q + h * 4];
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
              "{%0,%1,%2,%3};"
              : "+f"(c[h][n][0]), "+f"(c[h][n][1]), "+f"(c[h][n][2]), "+f"(c[h][n][3])
              : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b[2 * q]), "r"(b[2 * q + 1]));
        }
      }
    }
  }
#pragma unroll
  for (int n = 0; n < MT; n++)
    part[warp * NI + n * 32 + lane] =
        make_float4(c[0][n][0] + c[1][n][0], c[0][n][1] + c[1][n][1], c[0][n][2] + c[1][n][2], c[0][n][3] + c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < NI) {
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < WK; k++) add4(sum, part[k * NI + tid]);
    const int dst = tid / OWN, local = tid % OWN;
    st_async4(mapa_nonvolatile(smem_u32(recv + rank * OWN + local), dst), sum, mapa_nonvolatile(rb, dst));
  }

  if (rank < P && tid < OWN) {
    mbarrier_wait_parity(rb, 0);
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < PARTS; k++) add4(sum, recv[k * OWN + tid]);
    const int v = rank * OWN + tid, ln = v % 32, tok = (v / 32) * 8 + (ln & 3) * 2, wr = row + (ln >> 2);
    if (tok < m) {
      out[tok * 256 + wr] = sum.x;
      out[tok * 256 + wr + 8] = sum.z;
    }
    if (tok + 1 < m) {
      out[(tok + 1) * 256 + wr] = sum.y;
      out[(tok + 1) * 256 + wr + 8] = sum.w;
    }
  }
}

template <int MT, int S, int WK>
int launch_instance(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  auto fn = router_hilo_gemv_kernel<MT, S, WK>;
  constexpr int bytes = (S * 1 / 4 + WK) * MT * 512 + 16;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 * S);
  cfg.blockDim = dim3(WK * 32);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeClusterDimension;
  at.val.clusterDim = {S, 1, 1};
  cfg.attrs = &at;
  cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, fn, (const int4*)w, (const __nv_bfloat16*)x, (float*)out, m);
}
// MT = 1 token tile (8 tokens) for m <= 8, 2 for m <= 16; K split over a 16-CTA cluster, 8 warps per CTA.
int router_hilo_gemv_launch(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  if (m <= 8) return launch_instance<1, 16, 8>(w, x, out, m, stream);
  if (m <= 16) return launch_instance<2, 16, 8>(w, x, out, m, stream);
  return -99;
}
"""
)

router_hilo_gemv_SHAPES = {(m, "router") for m in range(1, 17)}
router_hilo_gemv_CPP = (
    "#include <stdint.h>\n#include <pybind11/pybind11.h>\n"
    "int router_hilo_gemv_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
router_hilo_gemv_ext = build(
    "router_hilo_gemv", router_hilo_gemv_CPP, router_hilo_gemv_CUDA, ["router_hilo_gemv_launch"]
)


def router_hilo_gemv_pack(w):
    """W fp32 [256, 8192] -> hi + lo fragment units (format 2: layout 0, 2048 B each) in the kernel's stream order:
    [cluster rank 16][row tile 16][warp 8] x (hi unit | lo unit), uint8."""
    data = pack_format(w, 2)["data"]  # [row tile 16, k chunk 128, 4096]
    return data.view(16, 16, 8, 4096).transpose(0, 1).contiguous()


def router_hilo_gemv_run(x, packed):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    rc = router_hilo_gemv_ext.router_hilo_gemv_launch(
        packed.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    check_launch("router_hilo_gemv launch", rc)
    return out


def router_hilo_gemv_prepare(weights):
    w = weights["router"]
    if w.shape != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        raise RuntimeError("router_hilo_gemv: needs the router weight as CUDA fp32 [256, 8192]")
    with torch.cuda.device(w.device):
        state = {"packed": router_hilo_gemv_pack(w)}
        for m in (8, 16):  # warm-up: configures each instance
            router_hilo_gemv_run(torch.zeros((m, 8192), dtype=torch.bfloat16, device=w.device), state["packed"])
        torch.cuda.synchronize(w.device)
    return state


def router_hilo_gemv_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "router") not in router_hilo_gemv_SHAPES
        or x.shape[1] != 8192
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("router_hilo_gemv: needs x as contiguous bf16 [1 to 16, 8192], 16-byte aligned")
    return router_hilo_gemv_run(x, state["packed"])


# ==== router_hilo_gemm_cluster: m=17-32 router ====
# m = 1-32 router: out fp32 [m, 256] = x @ W.T on W fp32 [256, 8192] held as SGLang's BF16 hi + lo split
# (hi = bf16(W), lo = bf16(W - hi)), FP32 accumulate.
#
# 64 CTAs x 128 threads (one warpgroup) in 16-CTA clusters: CTA (row block, rank) owns 64 output rows and the 512-k
# slice `rank`. One thread drives a 6-stage TMA ring (128B-swizzled 64 x 64 hi and lo tiles, stored adjacent, plus the
# 32 x 64 x tile); the warpgroup runs two wgmma m64n32k16 per k16 step (hi, lo) into one FP32 accumulator, so the lo
# correction costs tensor-core time only. Split-K partials go to their owner CTA with st.async (no global atomics, no
# second launch).
#
# Adapted from v18: its rr_kernel.

router_hilo_gemm_cluster_CUDA = (
    r"""// m = 32 router: out fp32 [32, 256] = x bf16 [32, 8192] @ W.T, W fp32 [256, 8192]
// as BF16 hi + lo (TMA + wgmma). Adapted from v18: its rr_kernel.
"""
    + CUH_PTX
    + CUH_TMA
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + r"""
// CTA = (64-row block, cluster rank = K slice of 512); ST-stage TMA ring of {hi 64x64, lo 64x64, x 32x64} tiles
// (128B swizzle); per 64-k tile, 4 k16 steps x {hi, lo} of wgmma m64n32k16 (FP32 accumulate). Each rank owns
// 1/16 of the block's outputs: the ranks push partials with st.async to their owners, which sum and write out.
template <int BN, int S, int ST>
__global__ __launch_bounds__(128) void router_hilo_gemm_cluster_kernel(const __grid_constant__ CUtensorMap tw,
                                                                       const __grid_constant__ CUtensorMap tx,
                                                                       float* out, int m) {
  constexpr int NR = 64, TM = BN;
  constexpr int WB = NR * 128, XB = TM * 128, SB = WB * 2 + XB;
  constexpr int NF = 64 * BN, NV = NF / 4, OWN = NV / S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, rank = blockIdx.x % S;
  const int row = blockIdx.x / S * NR, tok = blockIdx.y * TM;
  const uint32_t base = smem_u32(sm), bars = base + ST * SB, empty = bars + ST * 8, rb = (empty + 15) & ~15u;
  const uint32_t recv = rb + 16;
  const int kb = rank * (128 / S);
  auto load = [&](int i) {
    const int st = i % ST;
    const uint32_t b = bars + st * 8, d = base + st * SB;
    mbarrier_arrive_expect_tx(b, SB);
    tma_load(d, &tw, 0, ((row / NR) * 128 + kb + i) * NR * 2, b);
    tma_load(d + 2 * WB, &tx, (kb + i) * 64, tok, b);
  };
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < ST; i++) {
      mbarrier_init(bars + i * 8, 1);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int i = 0; i < ST && i < 128 / S; i++) load(i);
    mbarrier_init(rb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbarrier_arrive_expect_tx(rb, (S - 1) * OWN * 16);
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();
  float acc[BN / 2];
#pragma unroll
  for (int j = 0; j < BN / 2; j++) asm volatile("mov.b32 %0, 0;" : "=f"(acc[j]));
  int prev = 0;
#pragma unroll 1
  for (int i = 0; i < 128 / S; i++) {
    const int st = i % ST;
    mbarrier_wait_parity(bars + st * 8, (i / ST) & 1);
    const uint32_t w = base + st * SB, x = w + 2 * WB;
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint64_t dx = wgmma_desc(x + q * 32), dh = wgmma_desc(w + q * 32), dl = wgmma_desc(w + WB + q * 32);
      wgmma_ss_m64n32(acc, dh, dx);
      wgmma_ss_m64n32(acc, dl, dx);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    if (i > 0 && prev + ST < 128 / S && tid == 0) load(prev + ST);
    prev = i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  auto emit = [&](int v, float4 z) {
    const int t = v % 128, j = v / 128, ln = t & 31, wr = t >> 5;
    const int ar = wr * 16 + (ln >> 2), bc = j * 8 + (ln & 3) * 2;
    const float vv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int a = ar + (c / 2) * 8, b = bc + (c & 1);
      const int tr = tok + b, wc = row + a;
      if (tr < m) out[tr * 256 + wc] = vv[c];
    }
  };
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < BN / 8; j++) {
    const int v = j * 128 + tid, dst = v / OWN, local = v % OWN;
    const float4 val = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    const uint32_t addr = recv + (rank * OWN + local) * 16;
    if (dst == rank)
      *(float4*)(sm + (addr - base)) = val;
    else
      st_async4(mapa_nonvolatile(addr, dst), val, mapa_nonvolatile(rb, dst));
  }
  __syncthreads();
  mbarrier_wait_parity(rb, 0);
  for (int t = tid; t < OWN; t += 128) {
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < S; r++) add4(sum, *(float4*)(sm + recv - base + (r * OWN + t) * 16));
    emit(rank * OWN + t, sum);
  }
}

template <int BN, int S, int ST>
int launch_instance(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  constexpr int NR = 64, TM = BN;
  constexpr int bytes = ST * (2 * NR + TM) * 128 + ST * 8 + 48 + 64 * BN * 4;
  auto fn = router_hilo_gemm_cluster_kernel<BN, S, ST>;
  static bool configured = false;
  if (!configured) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return (int)e;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return (int)e;
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(256 / NR * S, (m + TM - 1) / TM, 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {S, 1, 1};
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  CUtensorMap tw, tx;
  int e = tensor_map(&tw, w, 64, 256 * 128 * 2, NR * 2, 256);
  if (e) return e;
  e = tensor_map(&tx, x, 8192, m, TM, 256);
  if (e) return e;
  cudaError_t err = cudaLaunchKernelEx(&cfg, fn, tw, tx, (float*)out, m);
  return err == cudaSuccess ? 0 : (int)err;
}
// 32 tokens, 16-CTA clusters, 6 ring stages: the fastest ring depth of 4 to 7 measured on H200.
int router_hilo_gemm_cluster_launch(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  return launch_instance<32, 16, 6>(w, x, out, m, stream);
}
"""
)

router_hilo_gemm_cluster_SHAPES = {(m, "router") for m in range(1, 33)}
router_hilo_gemm_cluster_CPP = (
    "#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
    "int router_hilo_gemm_cluster_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
router_hilo_gemm_cluster_ext = build(
    "router_hilo_gemm_cluster",
    router_hilo_gemm_cluster_CPP,
    router_hilo_gemm_cluster_CUDA,
    ["router_hilo_gemm_cluster_launch"],
)


def router_hilo_gemm_cluster_run(x, packed):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    rc = router_hilo_gemm_cluster_ext.router_hilo_gemm_cluster_launch(
        packed.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    check_launch("router_hilo_gemm_cluster launch", rc)
    return out


def router_hilo_gemm_cluster_prepare(weights):
    w = weights["router"]
    if w.shape != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        raise RuntimeError("router_hilo_gemm_cluster: needs the router weight as CUDA fp32 [256, 8192]")
    with torch.cuda.device(w.device):
        state = {"packed": hilo_tiles(w.contiguous())}
        router_hilo_gemm_cluster_run(
            torch.zeros((32, 8192), dtype=torch.bfloat16, device=w.device), state["packed"]
        )  # warm-up
        torch.cuda.synchronize(w.device)
    return state


def router_hilo_gemm_cluster_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "router") not in router_hilo_gemm_cluster_SHAPES
        or x.shape[1] != 8192
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("router_hilo_gemm_cluster: needs x as contiguous bf16 [1 to 32, 8192], 16-byte aligned")
    return router_hilo_gemm_cluster_run(x, state["packed"])


# ==== router_hilo_gemm_cluster_tokentile: m=33-128 router ====
# m = 1-128 router: out fp32 [m, 256] = x @ W.T on W fp32 [256, 8192] held as SGLang's BF16 hi + lo split
# (hi = bf16(W), lo = bf16(W - hi)), FP32 accumulate.
#
# 32 x 2 CTAs x 128 threads in 8-CTA clusters: CTA (row block, rank, token tile) owns 64 rows x 64 tokens and the 1024-k
# slice `rank`. One thread drives an 8-stage TMA ring (128B-swizzled 64 x 64 hi, lo and x tiles); the warpgroup runs two
# wgmma m64n64k16 per k16 step (hi, lo) into one FP32 accumulator. Split-K partials go to their owner CTA by st.async
# (no global atomics, no second launch).
#
# Adapted from v18: its routerwide kernel.

router_hilo_gemm_cluster_tokentile_CUDA = (
    r"""// m = 128 router: out fp32 [128, 256] = x bf16 [128, 8192] @ W.T, W fp32
// [256, 8192] as BF16 hi + lo (TMA + wgmma). Adapted from v18: its routerwide kernel.
"""
    + CUH_PTX
    + CUH_TMA
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + CUH_CLUSTER
    + r"""
// out = x (hi + lo), FP32 accumulators; cluster rank = K slice, each rank owns 1/8 of the outputs (st.async partials).
template <int BN, int S, int ST, int SW, int RED, int PIPE>
__global__ __launch_bounds__(128) void router_hilo_gemm_cluster_tokentile_kernel(const __grid_constant__ CUtensorMap tw,
                                                                                 const __grid_constant__ CUtensorMap tx,
                                                                                 float* out, int m) {
  constexpr int NR = SW ? 64 : BN, TM = SW ? BN : 64;
  constexpr int WB = NR * 128, XB = TM * 128, SB = WB * 2 + XB;
  constexpr int NF = 64 * BN, NV = NF / 4, OWN = NV / S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, rank = blockIdx.x % S;
  const int row = blockIdx.x / S * NR, tok = blockIdx.y * TM;
  const uint32_t base = smem_u32(sm), bars = base + ST * SB, rb = (bars + ST * 8 + 15) & ~15u;
  const uint32_t recv = rb + 16;
  const int kb = rank * (128 / S);
  auto load = [&](int i) {
    const int st = i % ST;
    const uint32_t b = bars + st * 8, d = base + st * SB;
    mbarrier_arrive_expect_tx(b, SB);
    tma_load(d, &tw, 0, ((row / NR) * 128 + kb + i) * NR * 2, b);
    tma_load(d + 2 * WB, &tx, (kb + i) * 64, tok, b);
  };
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < ST; i++) mbarrier_init(bars + i * 8, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int i = 0; i < ST && i < 128 / S; i++) load(i);
    mbarrier_init(rb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbarrier_arrive_expect_tx(rb, (S - 1) * OWN * 16);
    fence_mbarrier_init();
  }
  __syncthreads();
  cluster_arrive_relaxed();
  float acc[BN / 2];
#pragma unroll
  for (int j = 0; j < BN / 2; j++) asm volatile("mov.b32 %0, 0;" : "=f"(acc[j]));
  int prev = 0;
#pragma unroll 1
  for (int i = 0; i < 128 / S; i++) {
    const int st = i % ST;
    mbarrier_wait_parity(bars + st * 8, (i / ST) & 1);
    const uint32_t w = base + st * SB, x = w + 2 * WB;
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint64_t dx = wgmma_desc(x + q * 32), dh = wgmma_desc(w + q * 32), dl = wgmma_desc(w + WB + q * 32);
      wgmma_ss_m64n64(acc, dh, dx);
      wgmma_ss_m64n64(acc, dl, dx);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    if (i > 0 && prev + ST < 128 / S && tid == 0) load(prev + ST);
    prev = i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  auto emit = [&](int v, float4 z) {
    const int t = v % 128, j = v / 128, ln = t & 31, wr = t >> 5;
    const int ar = wr * 16 + (ln >> 2), bc = j * 8 + (ln & 3) * 2;
    const float vv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int a = ar + (c / 2) * 8, b = bc + (c & 1);
      const int tr = tok + b, wc = row + a;
      if (tr < m) out[tr * 256 + wc] = vv[c];
    }
  };
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < BN / 8; j++) {
    const int v = j * 128 + tid, dst = v / OWN, local = v % OWN;
    const float4 val = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    const uint32_t addr = recv + (rank * OWN + local) * 16;
    if (dst == rank)
      *(float4*)(sm + (addr - base)) = val;
    else
      st_async4(mapa_nonvolatile(addr, dst), val, mapa_nonvolatile(rb, dst));
  }
  __syncthreads();
  mbarrier_wait_parity(rb, 0);
  for (int t = tid; t < OWN; t += 128) {
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < S; r++) add4(sum, *(float4*)(sm + recv - base + (r * OWN + t) * 16));
    emit(rank * OWN + t, sum);
  }
}

template <int BN, int S, int ST, int SW, int RED, int PIPE, int WP = 256, int XP = 256>
int launch_instance(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  constexpr int NR = SW ? 64 : BN, TM = SW ? BN : 64;
  constexpr int bytes = ST * (2 * NR + TM) * 128 + ST * 8 * ((PIPE & 2) ? 2 : 1) + 48 + (RED >= 1 ? 64 * BN * 4 : 0);
  auto fn = router_hilo_gemm_cluster_tokentile_kernel<BN, S, ST, SW, RED, PIPE>;
  static bool configured = false;
  if (!configured) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return (int)e;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return (int)e;
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(256 / NR * S, (m + TM - 1) / TM, 1);
  cfg.blockDim = dim3((PIPE & 2) ? 256 : 128);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {S, 1, 1};
  if (S > 1) {
    cfg.attrs = attr;
    cfg.numAttrs = sizeof(attr) / sizeof(attr[0]);
  }
  CUtensorMap tw, tx;
  int e = tensor_map(&tw, w, 64, 256 * 128 * 2, NR * 2, WP);
  if (e) return e;
  e = tensor_map(&tx, x, 8192, m, TM, XP);
  if (e) return e;
  cudaError_t err = cudaLaunchKernelEx(&cfg, fn, tw, tx, (float*)out, m);
  return err == cudaSuccess ? 0 : (int)err;
}
// 8 ring stages: the most 24 KiB stages that fit the 227 KiB opt-in.
int router_hilo_gemm_cluster_tokentile_launch(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  return launch_instance<64, 8, 8, 1, 2, 1, 64, 64>(w, x, out, m, stream);
}
"""
)

router_hilo_gemm_cluster_tokentile_SHAPES = {(m, "router") for m in range(1, 129)}
router_hilo_gemm_cluster_tokentile_CPP = (
    "#include <stdint.h>\n#include <pybind11/pybind11.h>\n"
    "int router_hilo_gemm_cluster_tokentile_launch(int64_t,int64_t,int64_t,int,int64_t);\n"
)
router_hilo_gemm_cluster_tokentile_ext = build(
    "router_hilo_gemm_cluster_tokentile",
    router_hilo_gemm_cluster_tokentile_CPP,
    router_hilo_gemm_cluster_tokentile_CUDA,
    ["router_hilo_gemm_cluster_tokentile_launch"],
)


def router_hilo_gemm_cluster_tokentile_run(x, packed, e):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    rc = e.router_hilo_gemm_cluster_tokentile_launch(
        packed.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream(x.device).cuda_stream
    )
    check_launch("router_hilo_gemm_cluster_tokentile launch", rc)
    return out


def router_hilo_gemm_cluster_tokentile_prepare(weights):
    w = weights["router"]
    if w.shape != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        raise RuntimeError("router_hilo_gemm_cluster_tokentile: needs the router weight as CUDA fp32 [256, 8192]")
    with torch.cuda.device(w.device):
        state = {"packed": hilo_tiles(w), "ext": router_hilo_gemm_cluster_tokentile_ext}
        x0 = torch.zeros((128, 8192), dtype=torch.bfloat16, device=w.device)
        router_hilo_gemm_cluster_tokentile_run(x0, state["packed"], router_hilo_gemm_cluster_tokentile_ext)  # warm-up
        torch.cuda.synchronize(w.device)
    return state


def router_hilo_gemm_cluster_tokentile_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "router") not in router_hilo_gemm_cluster_tokentile_SHAPES
        or x.shape[1] != 8192
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError(
            "router_hilo_gemm_cluster_tokentile: needs x as contiguous bf16 [1 to 128, 8192], 16-byte " "aligned"
        )
    return router_hilo_gemm_cluster_tokentile_run(x, state["packed"], state["ext"])


# ==== router_hilo_gemm_splitk: m=129-256 router ====
# m = 1-256 router, the fast form: out fp32 [m, 256] = x @ W.T on W fp32 [256, 8192] held as SGLang's BF16 hi + lo
# split (hi = bf16(W), lo = bf16(W - hi)), FP32 accumulate.
#
# 128 CTAs x 192 threads, one per SM: CTA (row block of 64, token tile of 64, K split of 1024) runs one TMA producer
# warp (6-stage ring of 128B-swizzled hi, lo and x tiles), one consumer warpgroup (SS-wgmma m64n64k16, hi then lo per
# 64-k block) and one helper warp. The helper clears this CTA's slice of out and counts it on a grid-wide counter; once
# every slice is clear, the consumers add their FP32 partial tile into out with red.add.v4.f32. No second launch and no
# combine pass: the adds are posted and nothing waits for them.
#
# DETERMINISTIC = False: the order of the FP32 adds into out varies between launches (replays differ by <= ~1e-7
# relative L2). Co-residency: the clear barrier waits for every CTA, so all CTAs must be resident at once; prepare
# asserts it (occupancy x SMs >= grid). In a layer: no PDL successor before this kernel ends and no concurrent kernel on
# the GPU. The grid counter is persistent scratch in the state, so a state is not reentrant across concurrent streams.
#
# Adapted from vjeux/okc-2026: its rk router kernel.

router_hilo_gemm_splitk_CUDA = (
    r"""// m = 256 router: out fp32 [256, 256] = x bf16 [256, 8192] @ W.T, W fp32 [256, 8192]
// as BF16 hi + lo; split-K with FP32 red.add into out (order-dependent sums). Adapted from vjeux/okc-2026: its rk
// router kernel.
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
"""
    + CUH_PTX
    + CUH_WGMMA
    + CUH_MEMORY_ORDER
    + CUH_MBARRIER
    + r"""constexpr int QS = 6;  // TMA ring stages
MUSE_DEV void tma_load_2d_tile(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], "
      "[%2];" ::"r"(dst),
      "l"(map), "r"(bar), "r"(c0), "r"(c1)
      : "memory");
}

__global__ void __launch_bounds__(192, 1)
    router_hilo_gemm_splitk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                   float* __restrict__ out, int M, int S, int ntt,
                                   unsigned long long* __restrict__ zcnt) {
  constexpr int BM = 64, BN = 64, NJ = 4;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) {
      mbarrier_init(fullb + 8 * i, 1);
      mbarrier_init(emptyb + 8 * i, 1);
    }
    mbarrier_init(zbar, 1);
    fence_mbarrier_init();
  }
  __syncthreads();
  if (warp == 5) {  // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    unsigned long long target = 0;
    const unsigned long long g = gridDim.x;
    if (lane == 0) {
      unsigned long long v;
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zcnt) : "memory");
      target = (v / g + 1) * g;  // earlier launches' counts are complete; this CTA has not counted yet
    }
    const int n4 = M * 64;  // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.u64 [%0], 1;" ::"l"(zcnt) : "memory");
      unsigned long long t0, t1;
      t0 = globaltimer();
      for (;;) {
        unsigned long long v;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zcnt) : "memory");
        if (v >= target) break;
        t1 = globaltimer();
        if (t1 - t0 > 2000000000ull) __trap();  // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {  // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) mbar_wait_cta(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        mbarrier_arrive_expect_tx(fb, ST);
        const int kb = kb0 + i;
        tma_load_2d_tile(st, &mapW, fb, kb * 64, rt * BM);
        tma_load_2d_tile(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        tma_load_2d_tile(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroup
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    mbar_wait_cta(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      wgmma_ss_m64n64(&d[0][0], sw128_desc_lbo1(a + 32 * k16), sw128_desc_lbo1(b + 32 * k16));
      wgmma_ss_m64n64(&d[0][0], sw128_desc_lbo1(a + BM * 128 + 32 * k16), sw128_desc_lbo1(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) mbar_arrive(emptyb + 8 * ((i - 1) % QS));  // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e])::"memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h];
      T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1];
      T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  mbar_wait_cta(zbar, 0);  // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile(
          "red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(out + (size_t)c * 256 + rt * BM + qd * 4),
          "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
          : "memory");
    }
  }
}
static constexpr int SMEM = 1024 + QS * 24576 + 8 * (2 * QS + 1) + 64;
// For prepare, on the current device: sets the kernel's shared memory attribute and returns how many CTAs can be
// resident at once (occupancy x SMs), or a negative error.
int router_hilo_gemm_splitk_setup() {
  int dev = 0, nsm = 0, occ = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
    return -2;
  if (cudaFuncSetAttribute(router_hilo_gemm_splitk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) !=
      cudaSuccess)
    return -6;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, router_hilo_gemm_splitk_kernel, 192, SMEM) != cudaSuccess)
    return -7;
  return occ * nsm;
}
int router_hilo_gemm_splitk_launch(int64_t wc, int64_t x, int64_t out, int M, int S, int64_t zc, int64_t stream) {
  if (M < 1 || M > 256 || S < 1) return -5;
  const int ntt = (M + 63) / 64;
  CUtensorMap mw, mx;
  int e = tensor_map_2d(&mw, (const void*)wc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 16384, 256, 64, 64,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  if (e) return e;
  e = tensor_map_2d(&mx, (const void*)x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, 8192, M, 64, 64,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  if (e) return e;
  router_hilo_gemm_splitk_kernel<<<4 * ntt * S, 192, SMEM, (cudaStream_t)stream>>>(mw, mx, (float*)out, M, S, ntt,
                                                                                   (unsigned long long*)zc + ntt);
  return (int)cudaGetLastError();
}
"""
)

router_hilo_gemm_splitk_SHAPES = {(m, "router") for m in range(1, 257)}
router_hilo_gemm_splitk_DETERMINISTIC = False
# token tiles of 64 -> K splits, the adapted rk kernel's table unchanged: grid = 4 row blocks x tiles x splits <= 128,
# one wave of one CTA per SM
router_hilo_gemm_splitk_SPLITS = {1: 16, 2: 12, 3: 10, 4: 8}
router_hilo_gemm_splitk_CPP = (
    "#include <stdint.h>\n#include <pybind11/pybind11.h>\n"
    "int router_hilo_gemm_splitk_setup();\n"
    "int router_hilo_gemm_splitk_launch(int64_t,int64_t,int64_t,int,int,int64_t,int64_t);\n"
)


def router_hilo_gemm_splitk_run(state, x, out):
    m = x.shape[0]
    rc = state["ext"].router_hilo_gemm_splitk_launch(
        state["cat"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        m,
        router_hilo_gemm_splitk_SPLITS[(m + 63) // 64],
        state["zc"].data_ptr(),
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    check_launch("router_hilo_gemm_splitk launch", rc)


def router_hilo_gemm_splitk_bf16_rtn_bits(w):
    """RTN-even FP32 -> BF16 on the integer bits (finite inputs), independent of torch's conversion."""
    b = w.contiguous().view(torch.int32).to(torch.int64) & 4294967295
    return (((b + 32767 + ((b >> 16) & 1)) >> 16) & 65535).to(torch.int32)


def router_hilo_gemm_splitk_prepare(weights):
    w = weights["router"]
    if w.shape != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        raise RuntimeError("router_hilo_gemm_splitk: needs the router weight as CUDA fp32 [256, 8192]")
    if not bool(torch.isfinite(w).all()):
        raise RuntimeError("router_hilo_gemm_splitk: the router weight has non-finite values")
    ext = build(
        "router_hilo_gemm_splitk",
        router_hilo_gemm_splitk_CPP,
        router_hilo_gemm_splitk_CUDA,
        ["router_hilo_gemm_splitk_setup", "router_hilo_gemm_splitk_launch"],
    )
    with torch.cuda.device(w.device):
        resident = ext.router_hilo_gemm_splitk_setup()
        check_launch("router_hilo_gemm_splitk configure", min(resident, 0))
        if resident < 4 * max(t * s for t, s in router_hilo_gemm_splitk_SPLITS.items()):
            raise RuntimeError(f"router_hilo_gemm_splitk: only {resident} CTAs can be co-resident")
        hi = w.to(torch.bfloat16)
        cat = torch.cat([hi, (w - hi.float()).to(torch.bfloat16)], dim=1).contiguous()
        # The split, proven independently of the pack's arithmetic: hi = RTN-even on the bits, lo = FP64 (W - hi)
        # rounded to BF16 the same way.
        hi_ref = router_hilo_gemm_splitk_bf16_rtn_bits(w)
        lo_ref = router_hilo_gemm_splitk_bf16_rtn_bits(
            (w.double() - (hi_ref.to(torch.int64) << 16).to(torch.int32).view(torch.float32).double()).float()
        )
        bits = cat.view(torch.int16).to(torch.int32) & 65535
        if not (torch.equal(bits[:, :8192], hi_ref) and torch.equal(bits[:, 8192:], lo_ref)):
            raise RuntimeError("router_hilo_gemm_splitk: the hi / lo split does not match the independent computation")
        state = {"ext": ext, "cat": cat, "zc": torch.zeros(8, dtype=torch.int64, device=w.device)}
        g = torch.Generator(device=w.device).manual_seed(1234)
        x = torch.randn((256, 8192), device=w.device, dtype=torch.float32, generator=g).to(torch.bfloat16)
        ref = x.double() @ w.double().T
        out = torch.empty((256, 256), dtype=torch.float32, device=w.device)
        for _ in range(3):
            router_hilo_gemm_splitk_run(state, x, out)
        torch.cuda.synchronize(w.device)
        err = float((out.double() - ref).norm() / ref.norm())
        # a fifth of the judge's 0.01% router tolerance; the FP32 sums of the hi + lo split err by a few 1e-6
        if not err < 2e-5:
            raise RuntimeError(f"router_hilo_gemm_splitk: self-check failed, rel L2 {err}")
    return state


def router_hilo_gemm_splitk_kernel_fn(data, state):
    x = data["x"]
    if (
        (x.shape[0], "router") not in router_hilo_gemm_splitk_SHAPES
        or x.shape[1] != 8192
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        raise RuntimeError("router_hilo_gemm_splitk: needs x as contiguous bf16 [1 to 256, 8192], 16-byte aligned")
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    router_hilo_gemm_splitk_run(state, x, out)
    return out


# ==== SGLang (shapes no module claims) ====
class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor  # bfloat16 [8192, 1024]
    pooler: torch.Tensor  # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]; up to 8 tokens, only rows 0-1023 (this GPU's slice)
    router: torch.Tensor  # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int  # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [M, K]
    config: Config


# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
sglang_ROUTER_FP32_MAX_TOKENS = 8


def sglang_prepare(weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    return state


def sglang_kernel_fn(data, state):
    x, layer = data["x"], data["config"]["layer"]
    if layer != "router":
        # The unpooler's slice is its first N rows (all of them above 8 tokens).
        return _bf16_gemm_dispatch_impl(x, state[layer][: data["config"]["n"]], None)
    if x.shape[0] <= sglang_ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


# ==== dispatch ====
# (m, layer) -> (prepare, kernel_fn) of the module serving that band of m
MODULES = {
    (m, layer): fns
    for layer, lo, hi, fns in [
        ("qkv_gate", 1, 1, (qkv_c11_gemv_prepare, qkv_c11_gemv_kernel_fn)),
        ("qkv_gate", 2, 8, (qkv_c12_gemv_prepare, qkv_c12_gemv_kernel_fn)),
        ("qkv_gate", 9, 16, (qkv_c12_gemv_or_regring_prepare, qkv_c12_gemv_or_regring_kernel_fn)),
        ("qkv_gate", 17, 32, (qkv_c12_gemm_prepare, qkv_c12_gemm_kernel_fn)),
        ("qkv_gate", 33, 128, (qkv_bf16_gemm_prepare, qkv_bf16_gemm_kernel_fn)),
        ("qkv_gate", 256, 256, (bf16_cublaslt_gemm_prepare, bf16_cublaslt_gemm_kernel_fn)),
        ("o", 1, 8, (o_c12_gemv_prepare, o_c12_gemv_kernel_fn)),
        ("o", 9, 16, (o_c12_gemv_ahead_prepare, o_c12_gemv_ahead_kernel_fn)),
        ("o", 17, 32, (o_bf16_gemm_preload_prepare, o_bf16_gemm_preload_kernel_fn)),
        ("o", 33, 128, (o_bf16_gemm_halfstage_prepare, o_bf16_gemm_halfstage_kernel_fn)),
        ("o", 256, 256, (o_bf16_gemm_prepare, o_bf16_gemm_kernel_fn)),
        ("pooler", 1, 1, (pooler_c11_gemv_prepare, pooler_c11_gemv_kernel_fn)),
        ("pooler", 2, 8, (pooler_c12_gemv_prepare, pooler_c12_gemv_kernel_fn)),
        ("pooler", 9, 16, (pooler_c12_gemv_ring_prepare, pooler_c12_gemv_ring_kernel_fn)),
        ("pooler", 17, 32, (pooler_c12_gemv_2tile_prepare, pooler_c12_gemv_2tile_kernel_fn)),
        ("pooler", 33, 224, (pooler_c12_gemm_tile_prepare, pooler_c12_gemm_tile_kernel_fn)),
        ("pooler", 225, 256, (bf16_cublaslt_gemm_prepare, bf16_cublaslt_gemm_kernel_fn)),
        ("unpooler", 1, 1, (unpooler_bf16_gemv_prepare, unpooler_bf16_gemv_kernel_fn)),
        ("unpooler", 2, 8, (unpooler_c12_gemv_splitk_prepare, unpooler_c12_gemv_splitk_kernel_fn)),
        ("unpooler", 9, 16, (unpooler_c12_gemv_ring_prepare, unpooler_c12_gemv_ring_kernel_fn)),
        ("unpooler", 17, 32, (unpooler_c12_gemv_2tile_prepare, unpooler_c12_gemv_2tile_kernel_fn)),
        ("unpooler", 33, 96, (unpooler_c12_gemm_tile_prepare, unpooler_c12_gemm_tile_kernel_fn)),
        ("unpooler", 97, 128, (unpooler_c12_gemm_splitk_prepare, unpooler_c12_gemm_splitk_kernel_fn)),
        ("unpooler", 129, 160, (unpooler_c12_gemm_tile_prepare, unpooler_c12_gemm_tile_kernel_fn)),
        ("unpooler", 256, 256, (bf16_cublaslt_gemm_prepare, bf16_cublaslt_gemm_kernel_fn)),
        ("router", 1, 1, (router_fp32_gemv_prepare, router_fp32_gemv_kernel_fn)),
        ("router", 2, 16, (router_hilo_gemv_prepare, router_hilo_gemv_kernel_fn)),
        ("router", 17, 32, (router_hilo_gemm_cluster_prepare, router_hilo_gemm_cluster_kernel_fn)),
        ("router", 33, 128, (router_hilo_gemm_cluster_tokentile_prepare, router_hilo_gemm_cluster_tokentile_kernel_fn)),
        ("router", 129, 256, (router_hilo_gemm_splitk_prepare, router_hilo_gemm_splitk_kernel_fn)),
    ]
    for m in range(lo, hi + 1)
}


def prepare(weights):
    return {
        "sglang": sglang_prepare(weights),
        "modules": {fns: fns[0](weights) for fns in dict.fromkeys(MODULES.values())},
    }


def kernel_fn(data, state):
    fns = MODULES.get((data["config"]["m"], data["config"]["layer"]))
    if fns is None:
        return sglang_kernel_fn(data, state["sglang"])
    return fns[1](data, state["modules"][fns])
