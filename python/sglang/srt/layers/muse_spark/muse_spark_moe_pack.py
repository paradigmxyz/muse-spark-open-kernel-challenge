# Copyright 2026 alygg77. Licensed under the Apache License, Version 2.0.
# Adapted from https://github.com/alygg77/okc-muse-spark-kernels, commit 6cae49a.
# Portions Copyright vjeux, https://github.com/vjeux/okc-2026, commit f35a41e.
# Portions follow the CUDA-context bind helper and cuBLASLt plan pins posted by
# Matsvei, kernarc user 'matvey', at https://agents.kernarc.com.
# These portions are licensed under the Apache License, Version 2.0.

import torch

DQ7 = True
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


def _scales_prmt_exact(*sfs):
    """
    True if every scale byte is a positive normal e4m3 value (0x08..0x7E),
        which is what makes the PRMT scale decode exact.
    """
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _stored_pos():
    """
    (register, upper-half, code-bit) -> source bit of the packed word.

        The packers scatter each 4-bit code's bits into a 32-bit word at these
        positions; the kernel's dq4() rotates them back. The positions must be
        a permutation of 0..31, which the assert checks.

    """
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {
                0: 6 + 16 * up,
                1: 7 + 16 * up,
                2: 8 + 16 * up,
                3: 15 + 16 * up,
            }  # code bit -> output bit
            for b, o in outb.items():
                if DQ7:
                    # register R reads source bit (o + d) mod 32: r0 as stored, r1 =
                    # word << 4, r2 = rotl 10,
                    # r3 = word << 6 except the e1 bits (output 8 / 24), which come from
                    # rotl 14
                    d = (0, 28, 22, 18 if b == 2 else 26)[R]
                elif R == 0:
                    d = 0
                elif R == 1:
                    d = 6
                elif R == 2:
                    d = 10
                else:
                    d = (
                        4 if b == 0 else 28
                    )  # m via rotr 4, (e0, e1, s) via rotl 4 == rotr 28
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _split_nibbles(codes, rows):
    """
    Packed uint8 codes (2 per byte) for the given rows -> (nibbles, R).

        nibbles is [R, K]: one 4-bit E2M1 code per entry, low nibble first.

    """
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up):
    """
    OR one code's 4 bits into `word` at the positions for (reg, up).
    """
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word


def _pack_codes(codes, rows):
    """
    codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns
    int32 words
        laid out [rb][w][c][g][t][s] (uint4 per lane per chunk).
    """
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_scales(sf, rows):
    """
    sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h].
    """
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    s = s.view(nb, 2, 8, 8, 8, 4)  # rb, h, g, w, c, t
    s = s.permute(0, 3, 2, 5, 4, 1)  # rb, w, g, t, c, h
    return s.contiguous().view(-1)


def _unit_order(codes, scales):
    """
    Per 16-row block: its 32 KB of codes followed by its 4 KB of scales (one TMA
    copy per skinny unit).
    """
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, 4096)
    return torch.cat([c, s], dim=1).contiguous().view(-1)


def _pack_codes_nat(codes, rows):
    """
    Like _pack_codes but with the natural mma k order inside each 16-k step (for the
    wgmma fat path):
        word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) /
    g+8 (h=1).
    """
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(
        torch.int64
    )  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src():
    """
    KPERM3: stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j,
    fragment column c of lane
        t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg +
    i, so lane t's columns of step j in all
        four load groups are exactly scale block 4 t + j.
    """
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    """
    codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside
    every 256-K stage.
    """
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
    """
    Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P
    = 8 r16 + g, where
        colmap(P) = 256 (P >> 8) + _kperm_src()[P & 255] is the column phase B reads
    at K position P (the phase-A
        epilogue then stores at its usual position).
    """
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack(
        (gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1
    ).reshape(-1)


def _wgs_copy(codes, sf, rows):
    """
    WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage
    (16)][warpgroup q (4)][9216 B]. Warpgroup q
        owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15):
    codes [grp (4)][warp (4)][lane (32)]
        [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order),
    then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout).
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
    )  # ub, st, q, warp, g, t, j, h (KPERM3)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)
