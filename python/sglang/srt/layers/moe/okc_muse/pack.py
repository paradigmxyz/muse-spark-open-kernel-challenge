"""Lossless NVFP4 repack for the CUDA kernel (inlined into v4.py by build_v4.py; = final_pack.py + layout 1).

Packed matrix = uint8 [R/16 m-tiles, K/64 k64 blocks, 576]: per (m-tile, k64 block) 512 bytes of
codes (lane L = 4g + t holds 16 bytes = 4 words; word s holds the 8 codes of mma.sync step s for
rows g and g+8) followed by 64 bytes of the E4M3 block scales (thread (g, t) reads 4 bytes at
(2g + t//2) * 4). W13 rows are interleaved per m-tile: rows 0-7 = gate rows 8q..8q+7, rows 8-15 =
up rows I+8q..I+8q+7, so each MMA tile holds a gate row and its up row in one thread.

K order inside a k64 block (shared by weights and activations, so the dot product is unchanged):
mma step s, thread t, A register r (0: row g k+0,1; 1: row g+8 k+0,1; 2: row g k+2,3;
3: row g+8 k+2,3), half h -> actual k = 32*(s//2) + 8*t + 4*(s%2) + 2*(r//2) + h. Thread t's
B fragments for the 4 steps are then the two contiguous 16-byte runs k = 8t..8t+7 and
32+8t..32+8t+7 of each token row. Every 16-K scale block of a step's row is one scale per thread.

Bits inside each word (code bits sign, e1, e0, m): register r takes field A/B/C/D, and its low
(h=0) / high (h=1) bf16 takes the positions below + 16h. Decode = (w & M), ((w<<3) & M),
((w<<6) & M), ((w>>6) & 0x01800180) | ((w>>5) & 0x00400040) | ((w<<5) & 0x80008000), M = 0x81C081C0.
"""

import torch  # BUILD:STRIP

FIELD_POS = (  # (sign, e1, e0, m) per register r
    (15, 8, 7, 6),
    (12, 5, 4, 3),
    (9, 2, 1, 0),
    (10, 14, 13, 11),
)
# Layout 1 (kernel DEC = 2): two fields come from 32-bit rotations, so a field's low/high bf16 may take its bits
# from the other half of the word. Decode = (w & M), ((w << 4) & M), (rotl(w, 10) & M),
# ((w << 6) & 0x80C080C0) | (rotl(w, 14) & 0x01000100): 5 LOP3 + 2 ALU shifts + 2 IMAD.SHL per word instead of
# 6 + 2 + 3. Positions: source bit = (target bit - rotation) mod 32, target bits (15, 8, 7, 6) + 16h.
FIELD_POS_L1 = [[tuple((p + 16 * h - rot[i]) % 32 for i, p in enumerate((15, 8, 7, 6))) for h in range(2)]
                for rot in ((0, 0, 0, 0), (4, 4, 4, 4), (10, 10, 10, 10), (6, 14, 6, 6))]


def _code_index(device):
    """For each (lane, word s, register r, half h): (row within the m-tile, k within the k64 block)."""
    lane = torch.arange(32, device=device).view(32, 1, 1, 1)
    s = torch.arange(4, device=device).view(1, 4, 1, 1)
    r = torch.arange(4, device=device).view(1, 1, 4, 1)
    h = torch.arange(2, device=device).view(1, 1, 1, 2)
    g, t = lane // 4, lane % 4
    row = g + 8 * (r % 2)
    k = 32 * (s // 2) + 8 * t + 4 * (s % 2) + 2 * (r // 2) + h
    return (row + 0 * k).reshape(-1), (k + 0 * row).reshape(-1)


def _scale_index(device):
    """For each of the 64 scale bytes: (row within m-tile, 16-K block within the k64 block)."""
    q = torch.arange(16, device=device).view(16, 1)     # word = 2g + t//2
    b = torch.arange(4, device=device).view(1, 4)
    g, tq = q // 2, q % 2
    row = g + 8 * (b // 2)
    blk = tq + 2 * (b % 2)
    return (row + 0 * blk).reshape(-1), (blk + 0 * row).reshape(-1)


def _field_pos(layout=0):
    """[r][h] -> (sign, e1, e0, m) bit positions in the word."""
    if layout == 1:
        return [[list(FIELD_POS_L1[r][h]) for h in range(2)] for r in range(4)]
    return [[[p + 16 * h for p in FIELD_POS[r]] for h in range(2)] for r in range(4)]


def row_order(rows, gate_up):
    """Packed row i -> original row."""
    i = torch.arange(rows)
    if not gate_up:
        return i
    q, rr = i // 16, i % 16
    half = rows // 2
    return torch.where(rr < 8, 8 * q + rr, half + 8 * q + rr - 8)


def pack_matrix(codes, sf, gate_up, chunk=64, out=None, layout=0):
    """codes uint8 [R, K/2] (NVFP4: element 2i low nibble), sf float8_e4m3fn [R, K/16] ->
    uint8 [R/16, K/64, 576]. Lossless (a byte/bit permutation). Processes `chunk` m-tiles at a
    time to bound temporary memory."""
    R, kh = codes.shape
    K = 2 * kh
    dev = codes.device
    order = row_order(R, gate_up).to(dev)
    ri, ki = _code_index(dev)
    sr, sb = _scale_index(dev)
    pos = _field_pos(layout)
    if out is None:
        out = torch.empty((R // 16, K // 64, 576), dtype=torch.uint8, device=dev)
    s8_all = sf.contiguous().view(torch.uint8)
    for m0 in range(0, R // 16, chunk):
        m1 = min(R // 16, m0 + chunk)
        rows = order[m0 * 16:m1 * 16]
        c = codes.index_select(0, rows).to(torch.int32)
        nib = torch.stack((c & 15, c >> 4), dim=-1).reshape(m1 - m0, 16, K // 64, 64).permute(0, 2, 1, 3)
        sel = nib[:, :, ri, ki].reshape(m1 - m0, K // 64, 32, 4, 4, 2).to(torch.int64)   # [mt, j, lane, s, r, h]
        word = torch.zeros((m1 - m0, K // 64, 32, 4), dtype=torch.int64, device=dev)
        for r in range(4):
            for h in range(2):
                v = sel[..., r, h]
                ps, pe1, pe0, pm = pos[r][h]
                word |= (((v >> 3) & 1) << ps) | (((v >> 2) & 1) << pe1) | (((v >> 1) & 1) << pe0) | ((v & 1) << pm)
        by = torch.stack([(word >> (8 * b)) & 255 for b in range(4)], dim=-1).to(torch.uint8)
        out[m0:m1, :, :512] = by.reshape(m1 - m0, K // 64, 512)
        s8 = s8_all.index_select(0, rows).reshape(m1 - m0, 16, K // 64, 4).permute(0, 2, 1, 3)
        out[m0:m1, :, 512:] = s8[:, :, sr, sb]
    return out


def unpack_matrix(packed, gate_up, chunk=64, layout=0):
    """Inverse of pack_matrix -> (codes uint8 [R, K/2], sf uint8 [R, K/16]), `chunk` m-tiles at a time."""
    mtn, kb, _ = packed.shape
    R, K = mtn * 16, kb * 64
    dev = packed.device
    ri, ki = _code_index(dev)
    sr, sb = _scale_index(dev)
    pos = _field_pos(layout)
    order = row_order(R, gate_up).to(dev)
    out_c = torch.empty((R, K // 2), dtype=torch.uint8, device=dev)
    out_s = torch.empty((R, K // 16), dtype=torch.uint8, device=dev)
    for m0 in range(0, mtn, chunk):
        m1 = min(mtn, m0 + chunk)
        n = m1 - m0
        by = packed[m0:m1, :, :512].reshape(n, kb, 32, 4, 4).to(torch.int64)
        word = by[..., 0] | (by[..., 1] << 8) | (by[..., 2] << 16) | (by[..., 3] << 24)   # [mt, j, lane, s]
        code = torch.empty((n, kb, 32, 4, 4, 2), dtype=torch.int64, device=dev)          # [mt, j, lane, s, r, h]
        for r in range(4):
            for h in range(2):
                ps, pe1, pe0, pm = pos[r][h]
                code[..., r, h] = (((word >> ps) & 1) << 3) | (((word >> pe1) & 1) << 2) | \
                    (((word >> pe0) & 1) << 1) | ((word >> pm) & 1)
        nib = torch.empty((n, kb, 16, 64), dtype=torch.int64, device=dev)
        nib[:, :, ri, ki] = code.reshape(n, kb, -1)
        nib = nib.permute(0, 2, 1, 3).reshape(n * 16, K)                                 # packed row order
        s8 = torch.empty((n, kb, 16, 4), dtype=torch.uint8, device=dev)
        s8[:, :, sr, sb] = packed[m0:m1, :, 512:]
        rows = order[m0 * 16:m1 * 16]
        out_c[rows] = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
        out_s[rows] = s8.permute(0, 2, 1, 3).reshape(n * 16, K // 16)
    return out_c, out_s


def scales_fast_ok(sf):
    """The kernel's scale decode (bf16 bits = (b << 4) + 0x7780) is exact for E4M3 bytes with
    sign 0 and exponent >= 1, other than the NaN byte 0x7F. Zero bytes are allowed only for
    all-zero code blocks (checked by the caller via zero_scale_blocks_ok)."""
    b = sf.contiguous().view(torch.uint8)
    bad_sign = (b & 0x80) != 0
    sub = ((b & 0x78) == 0) & (b != 0)
    nan = (b & 0x7F) == 0x7F
    return not bool((bad_sign | sub | nan).any())


def zero_scale_blocks_ok(codes, sf):
    """Blocks whose scale byte is 0 must have only +-0 codes (the kernel would scale them by
    2^-14 instead of 0)."""
    b = sf.contiguous().view(torch.uint8)
    z = b == 0
    if not bool(z.any()):
        return True
    c = codes.to(torch.int32)
    nib = torch.stack((c & 15, c >> 4), dim=-1).reshape(*b.shape, 16)
    nz = ((nib & 7) != 0).any(dim=-1)
    return not bool((z & nz).any())
