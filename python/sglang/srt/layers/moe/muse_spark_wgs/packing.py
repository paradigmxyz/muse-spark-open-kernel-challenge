# Derived from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0); see __init__.py for the
# retained NOTICE and the list of changes.
"""The WGS weight bank: lossless repack of the NVFP4 checkpoint layout, and its independent inverse.

The repack only moves bits and bytes (codes and block scales are never requantized). The inverse
(`verify_banks`) rebuilds the checkpoint bytes from a bank without calling the packers. It proves that
the bank holds every native code and scale byte of each local expert exactly once at the documented
position; it does not prove that the kernel reads that layout correctly (the arithmetic self-test does).
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

_INTER = 4096
_HIDDEN = 4096
_LOCAL_EXPERTS = 32
# Bytes per (256-row unit, stage, warpgroup): 8 KB of codes, then 1 KB of scales (768 B with SC6).
_UNIT_CODE_BYTES = 8192
_UNIT_SCALE_BYTES = 1024
_UNIT_SCALE_BYTES_SC6 = 768


def scales_prmt_exact(*sfs) -> bool:
    """Every block-scale byte is a positive normal e4m3 value (0x08..0x7E): the PRMT decode is exact."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def scales_sc6_exact(*sfs) -> bool:
    """Every block-scale byte is in 0x40..0x7F, so byte - 0x40 is a lossless 6-bit value (SC6)."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True


# ---------------------------------------------------------------------------------------------- repack
def _stored_pos() -> dict:
    """(register, upper half, code bit) -> bit of the packed word; the kernel's dq4() rotates them back.

    Register R reads source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6
    except the e1 bits (output 8 / 24), which come from rotl 14.
    """
    pos = {}
    for reg in range(4):
        for up in range(2):
            out_bit = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in out_bit.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[reg]
                pos[(reg, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _split_nibbles(codes, rows):
    """Packed uint8 codes (two per byte, low nibble first) of the given rows -> ([R, K] nibbles, R)."""
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up):
    """OR one code's 4 bits into `word` at the positions for (reg, up)."""
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word


def _pack_codes_nat(codes, rows):
    """Codes -> int32 words in the natural mma k order inside each 16-k step.

    Word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1).
    """
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(
        torch.int64
    )  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            word = _scatter_code_bits(word, n[..., h, q, up], reg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src():
    """K permutation: stage position p -> stage column k (lane t's columns of step j in all four load groups are
    exactly scale block 4 t + j)."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    """Codes uint8 [R, K/2] -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rows_a):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, the
    column phase B reads at K position P."""
    r = rows_a.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rows_a.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rows_a.device)[P & 255]
    return torch.stack(
        (gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1
    ).reshape(-1)


def _sc6_wgs(s):
    """SC6 piece scales: [..., 1024] bytes (thread t = 8 bytes s0..s7 = [j][h]) -> [..., 768]: plane W (t x 4 B:
    4 v_n | piece_n, n = 0..3) then plane H (t x 2 B: 4 v_(4+n) | piece_(4+n)); v6 = pieces 0..2, v7 = 3..5."""
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [
        (v6 >> 0) & 3,
        (v6 >> 2) & 3,
        (v6 >> 4) & 3,
        v7 & 3,
        (v7 >> 2) & 3,
        (v7 >> 4) & 3,
    ]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(
        torch.uint8
    )
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(
        torch.uint8
    )
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()


def _wgs_copy(codes, sf, rows, sc6=False):
    """One expert: [256-row unit][stage (16)][warpgroup q (4)][codes 8 KB, scales 1 KB (768 B with SC6)].

    Warpgroup q owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes
    [grp (4)][warp (4)][lane (32)][4 words], then scales [warp (4)][g (8)][t (4)][j (4)][h (2)] (the layout wgs_seg reads).
    """
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)  # rb16, w8, c8, g, t, s
    w = (
        w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    )  # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)  # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(
        0, rows
    )  # [R, 256]: one byte per row per 16 K
    s = s.view(
        nub, 4, 4, 2, 8, 16, 4, 4
    )  # ub, q, warp, h, g, st, t, j (block 16 st + 4 t + j)
    s = (
        s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    )  # ub, st, q, warp, g, t, j, h
    if sc6:
        s = _sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _gate_up_rows(dev):
    rb, g = torch.arange(_INTER // 8, device=dev), torch.arange(8, device=dev)
    return _kperm_rows(
        torch.stack(
            (8 * rb[:, None] + g[None, :], _INTER + 8 * rb[:, None] + g[None, :]), 1
        ).reshape(-1)
    )


def _expert_bytes(codes: torch.Tensor, sc6: bool) -> int:
    """Bytes of one local expert in a bank: its codes, then its block scales (768 per 1,024 bytes with SC6)."""
    rows, code_bytes = codes.shape[1], codes.shape[2]
    scale_bytes = _UNIT_SCALE_BYTES_SC6 if sc6 else _UNIT_SCALE_BYTES
    scales = rows * (code_bytes // 8) * scale_bytes // _UNIT_SCALE_BYTES
    return rows * code_bytes + scales


def _fill_bank(
    bank: torch.Tensor, pack, on_expert: Optional[Callable[[], None]]
) -> torch.Tensor:
    """Pack local experts 0..31 into the preallocated bank (no list + cat transient)."""
    per = bank.numel() // _LOCAL_EXPERTS
    for e in range(_LOCAL_EXPERTS):
        if e and on_expert is not None:
            on_expert()
        part = pack(e)
        assert part.numel() == per, (part.numel(), per)
        bank[e * per : (e + 1) * per] = part
        del part
    return bank


def build_banks(
    layer, *, sc6: bool, on_expert: Optional[Callable[[], None]] = None
) -> tuple:
    """(gate/up bank, down bank) from the layer's checkpoint-layout tensors."""
    dev = layer.gate_up_proj.device
    w13, s13 = layer.gate_up_proj, layer.gate_up_proj_weight_scale
    w2, s2 = layer.down_proj, layer.down_proj_weight_scale
    # Both banks before any packing temporary: each then gets a cached block of its own size, never the
    # rest of a larger one (see admission._prepare).
    wa = torch.empty(
        _LOCAL_EXPERTS * _expert_bytes(w13, sc6), dtype=torch.uint8, device=dev
    )
    wb = torch.empty(
        _LOCAL_EXPERTS * _expert_bytes(w2, sc6), dtype=torch.uint8, device=dev
    )
    rows_a, rows_b = _gate_up_rows(dev), torch.arange(_HIDDEN, device=dev)
    _fill_bank(wa, lambda e: _wgs_copy(w13[e], s13[e], rows_a, sc6), on_expert)
    _fill_bank(wb, lambda e: _wgs_copy(w2[e], s2[e], rows_b, sc6), on_expert)
    return wa, wb


# --------------------------------------------------------------------------------------------- inverse
# Independent of the packers above: written from the documented layout, with its own copies of the
# bit-position table and of the K and row permutations (CPU tests check that both sides agree).
# _CODE_BIT[reg][upper half][code bit] -> bit of the packed word.
_CODE_BIT = (
    ((6, 7, 8, 15), (22, 23, 24, 31)),
    ((2, 3, 4, 11), (18, 19, 20, 27)),
    ((28, 29, 30, 5), (12, 13, 14, 21)),
    ((0, 1, 26, 9), (16, 17, 10, 25)),
)


def _stage_columns() -> torch.Tensor:
    """Stage position p = 16 s + c -> stage column 16 (4 t + j) + 4 lg + i (s = 4 lg + j, t = (c >> 1) & 3)."""
    out = []
    for p in range(256):
        s, c = p // 16, p % 16
        t, i = (c // 2) % 4, (c % 2) + 2 * (c // 8)
        out.append(16 * (4 * t + s % 4) + 4 * (s // 4) + i)
    return torch.tensor(out)


def _gate_up_order(dev) -> torch.Tensor:
    """Bank row r of the gate/up bank -> native row: 16-row block b holds gate then up at columns
    colmap(8 b .. 8 b + 7), colmap(P) = 256 (P // 256) + stage column of (P % 256)."""
    cols = _stage_columns().to(dev)
    P = torch.arange(_INTER, device=dev)
    cm = (P // 256) * 256 + cols[P % 256]
    return torch.stack((cm.view(-1, 8), _INTER + cm.view(-1, 8)), 1).reshape(-1)


def _unpack_expert(part: torch.Tensor, rows: torch.Tensor, sc6: bool) -> tuple:
    """One expert's bank bytes -> (codes [R, K/2], scale bytes [R, K/16]) in native row order."""
    R = rows.numel()
    nub, nb = R // 256, R // 16
    unit = part.view(
        nub,
        16,
        4,
        _UNIT_CODE_BYTES + (_UNIT_SCALE_BYTES_SC6 if sc6 else _UNIT_SCALE_BYTES),
    )
    words = (
        unit[..., :_UNIT_CODE_BYTES]
        .contiguous()
        .view(torch.int32)
        .view(nub, 16, 4, 4, 4, 32, 4)
    )
    words = words.permute(0, 2, 4, 1, 3, 6, 5).reshape(
        nb, 8, 8, 4, 8, 4
    )  # rb, w, c, s, g, t
    words = words.permute(0, 1, 2, 4, 5, 3)  # rb, w, c, g, t, s
    nib = torch.empty(
        (*words.shape, 2, 2, 2), dtype=torch.uint8, device=part.device
    )  # ..., h, q, e
    for h in range(2):
        for q in range(2):
            for e in range(2):
                bits = _CODE_BIT[h + 2 * q][e]
                code = sum(((words >> bits[b]) & 1) << b for b in range(4))
                nib[..., h, q, e] = code.to(torch.uint8)
    K = 2 * _UNIT_CODE_BYTES * 16 * nub * 4 // R  # nibbles per row
    nib = nib.permute(0, 6, 3, 1, 2, 5, 7, 4, 8).reshape(
        R, K // 256, 256
    )  # rows (rb, h, g); K (w, c, s, q, t, e)
    native_k = torch.empty_like(nib)
    native_k[..., _stage_columns().to(part.device)] = nib
    native_k = native_k.reshape(R, K)
    codes = native_k[:, 0::2] | (native_k[:, 1::2] << 4)
    scales = unit[..., _UNIT_CODE_BYTES:]
    if sc6:
        scales = _unpack_sc6(scales)
    scales = (
        scales.reshape(nub, 16, 4, 4, 8, 4, 4, 2)
        .permute(0, 2, 3, 7, 4, 1, 5, 6)
        .reshape(R, K // 16)
    )
    out_codes = torch.empty_like(codes)
    out_scales = torch.empty_like(scales)
    out_codes[rows] = codes
    out_scales[rows] = scales
    return out_codes, out_scales


def _unpack_sc6(planes: torch.Tensor) -> torch.Tensor:
    """[..., 768] SC6 planes -> [..., 1024] scale bytes."""
    lead = planes.shape[:-1]
    wb = planes[..., :512].reshape(*lead, 128, 4).to(torch.int32)
    hb = planes[..., 512:].reshape(*lead, 128, 2).to(torch.int32)
    v = [wb[..., n] >> 2 for n in range(4)] + [hb[..., n] >> 2 for n in range(2)]
    piece = [wb[..., n] & 3 for n in range(4)] + [hb[..., n] & 3 for n in range(2)]
    v.append(piece[0] | (piece[1] << 2) | (piece[2] << 4))
    v.append(piece[3] | (piece[4] << 2) | (piece[5] << 4))
    return (torch.stack(v, -1) + 0x40).to(torch.uint8).reshape(*lead, 1024)


def verify_banks(layer, *, banks: tuple, sc6: bool) -> Optional[str]:
    """None if both banks reproduce the layer's checkpoint codes and scale bytes exactly, else the first mismatch."""
    dev = layer.gate_up_proj.device
    sides = (
        (
            "gate_up",
            banks[0],
            layer.gate_up_proj,
            layer.gate_up_proj_weight_scale,
            _gate_up_order(dev),
        ),
        (
            "down",
            banks[1],
            layer.down_proj,
            layer.down_proj_weight_scale,
            torch.arange(_HIDDEN, device=dev),
        ),
    )
    for name, bank, codes, scales, rows in sides:
        R, kb = codes.shape[1], codes.shape[2]
        per = (
            R * kb
            + R
            * (kb // 8)
            * (_UNIT_SCALE_BYTES_SC6 if sc6 else _UNIT_SCALE_BYTES)
            // _UNIT_SCALE_BYTES
        )
        if bank.dtype != torch.uint8 or bank.numel() != per * _LOCAL_EXPERTS:
            return f"{name} bank: {bank.numel()} bytes, want {per * _LOCAL_EXPERTS}"
        for e in range(_LOCAL_EXPERTS):
            got_codes, got_scales = _unpack_expert(
                bank[e * per : (e + 1) * per], rows, sc6
            )
            if not torch.equal(got_codes, codes[e].view(torch.uint8)):
                return (
                    f"{name} bank, local expert {e}: codes differ from the checkpoint"
                )
            if not torch.equal(got_scales, scales[e].view(torch.uint8)):
                return f"{name} bank, local expert {e}: block scales differ from the checkpoint"
    return None
