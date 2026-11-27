"""Lossless NVFP4 expert layout for the decode-layer MoE kernel, and its inverse.

The WGS layout is a pure permutation of the checkpoint's FP4 nibbles and FP8 block
scales: ``pack_wgs`` maps native (codes [R, K/2] uint8, scales [R, K/16] uint8) to the
kernel's ``[256-row unit][stage][warpgroup][9216 B]`` stream and ``unpack_wgs`` restores
the native bytes exactly, so Marlin can be rebuilt from it when the stock path needs it.
Derived from the public decode-layer kernels (vjeux -> alygg77 -> keell0renz, Apache-2.0).
"""

import torch

_REG_ORDER = ((0, 0), (1, 0), (0, 1), (1, 1))  # (h, q) of each mma register
_DQ7_SHIFT = (0, 28, 22, None)  # register 3 uses 26, or 18 for code bit 2


def _stored_pos():
    pos = {}
    for reg in range(4):
        for up in range(2):
            out_bit = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in out_bit.items():
                d = _DQ7_SHIFT[reg] if reg < 3 else (18 if b == 2 else 26)
                pos[(reg, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _inv_perm(perm):
    return tuple(int(i) for i in torch.argsort(torch.tensor(perm)))


def kperm_src():
    """Stage position p -> K index inside a 256-K stage."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _nibbles(codes):
    return torch.stack((codes & 0xF, codes >> 4), -1).reshape(codes.shape[0], -1)


def _bytes(nib):
    n = nib.reshape(nib.shape[0], -1, 2)
    return (n[..., 0] | (n[..., 1] << 4)).to(torch.uint8)


def _kperm_codes(codes, inverse=False):
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = _nibbles(codes).reshape(R, K // 256, 256)
    src = kperm_src().to(codes.device)
    if inverse:
        out = torch.empty_like(nib)
        out[..., src] = nib
    else:
        out = nib.index_select(2, src)
    return _bytes(out.reshape(R, K))


def gate_up_rows(inter, device):
    """Row order of the fused gate/up matrix: 8 gate rows then the same 8 up rows."""
    rb = torch.arange(inter // 8, device=device)
    g = torch.arange(8, device=device)
    return torch.stack((8 * rb[:, None] + g[None, :], inter + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)


def kperm_rows(rows_a):
    """Gate/up row order matching the K permutation of the down projection input."""
    r = rows_a.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    p = torch.arange(gate.numel(), device=rows_a.device)
    cm = (p >> 8) * 256 + kperm_src().to(rows_a.device)[p & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _pack_words(nib, nb):
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=nib.device)
    for reg, (h, q) in enumerate(_REG_ORDER):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


def _unpack_words(word, nb):
    word = word.to(torch.int64) & 0xFFFFFFFF
    n = torch.zeros(*word.shape, 2, 2, 2, dtype=torch.int64, device=word.device)  # ..., h, q, e
    for reg, (h, q) in enumerate(_REG_ORDER):
        for up in range(2):
            code = torch.zeros_like(word)
            for b in range(4):
                code |= ((word >> _POS[(reg, up, b)]) & 1) << b
            n[..., h, q, up] = code
    perm = (0, 3, 4, 2, 7, 5, 1, 6, 8)
    return n.permute(_inv_perm(perm)).reshape(nb * 16, -1)  # [R, K]


_WORD_PERM = (0, 3, 1, 4, 2, 6, 5)  # ub, q, warp, st, grp, j, lane -> ub, st, q, grp, warp, lane, j
_SCALE_PERM = (0, 5, 1, 2, 4, 6, 7, 3)


def sc6_ok(*scale_bytes):
    """True when every block-scale byte is in 0x40..0x7F (bits 7:6 == 01), so byte - 0x40 is lossless in 6 bits."""
    return all(bool(((b.view(torch.uint8) >= 0x40) & (b.view(torch.uint8) <= 0x7F)).all()) for b in scale_bytes)


def prmt_ok(*scale_bytes):
    """True when every block-scale byte is in 0x08..0x7E, the range the PRMT scale decode handles."""
    return all(bool(((b.view(torch.uint8) >= 0x08) & (b.view(torch.uint8) <= 0x7E)).all()) for b in scale_bytes)


def _sc6_pack(s):
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()


def _sc6_unpack(s):
    lead = s.shape[:-1]
    wb = s[..., :512].reshape(*lead, 128, 4).to(torch.int32)
    hb = s[..., 512:].reshape(*lead, 128, 2).to(torch.int32)
    v = torch.zeros(*lead, 128, 8, dtype=torch.int32, device=s.device)
    piece = [None] * 6
    for n in range(4):
        v[..., n] = wb[..., n] >> 2
        piece[n] = wb[..., n] & 3
    for n in range(2):
        v[..., 4 + n] = hb[..., n] >> 2
        piece[4 + n] = hb[..., n] & 3
    v[..., 6] = piece[0] | (piece[1] << 2) | (piece[2] << 4)
    v[..., 7] = piece[3] | (piece[4] << 2) | (piece[5] << 4)
    return (v + 0x40).to(torch.uint8).reshape(*lead, 1024)


def pack_wgs(codes, scales, rows, sc6):
    """One expert's matrix -> WGS bytes ([R * K/2 + R * K/16] or the SC6-shortened size).

    codes uint8 [R0, K/2] (low nibble = even k), scales uint8 [R0, K/16], rows: row order (R)."""
    c = _kperm_codes(codes.index_select(0, rows))
    r = rows.numel()
    nb, nub = r // 16, r // 256
    words = _pack_words(_nibbles(c), nb)  # [rb16, w8, c8, g, t, s]
    w = words.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(*_WORD_PERM).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = scales.view(torch.uint8).index_select(0, rows).view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(*_SCALE_PERM).contiguous().view(nub, 16, 4, 1024)
    if sc6:
        s = _sc6_pack(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def unpack_wgs(blob, rows, k, sc6):
    """Inverse of pack_wgs: native (codes uint8 [R0, K/2], scales uint8 [R0, K/16]) in the original row order."""
    r = rows.numel()
    nb, nub = r // 16, r // 256
    sw = 768 if sc6 else 1024
    b = blob.view(nub, 16, 4, 8192 + sw)
    cb, s = b[..., :8192].contiguous(), b[..., 8192:].contiguous()
    w = cb.view(torch.int32).view(nub, 16, 4, 4, 4, 32, 4)  # ub, st, q, grp, warp, lane, j
    w = w.permute(*_inv_perm(_WORD_PERM)).contiguous().view(nb, 256, 32)
    words = w.view(nb, 8, 8, 4, 8, 4).permute(0, 1, 2, 4, 5, 3).contiguous()  # rb, w, c, g, t, s
    c = _bytes(_unpack_words(words, nb).to(torch.uint8))
    c = _kperm_codes(c, inverse=True)
    if sc6:
        s = _sc6_unpack(s)
    s = s.view(nub, 16, 4, 4, 8, 4, 4, 2).permute(*_inv_perm(_SCALE_PERM)).contiguous().view(r, k // 16)
    codes = torch.empty(rows.numel(), k // 2, dtype=torch.uint8, device=blob.device)
    scales = torch.empty(rows.numel(), k // 16, dtype=torch.uint8, device=blob.device)
    codes[rows] = c
    scales[rows] = s
    return codes, scales
