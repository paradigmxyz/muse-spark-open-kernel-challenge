# SPDX-License-Identifier: Apache-2.0
# Derived from vjeux, alygg77, trxphxle; see okc_moe_license.py.
import torch

def _stored_pos():
    """(register, upper-half, code-bit) -> source bit of the packed word.

    The packers scatter each 4-bit code's bits into a 32-bit word at these
    positions; the kernel's dq4() rotates them back. The positions must be
    a permutation of 0..31, which the assert checks.
    """
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  # code bit -> output bit
            for b, o in outb.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos

_POS = _stored_pos()

def _split_nibbles(codes, rows):
    """Packed uint8 codes (2 per byte) for the given rows -> (nibbles, R).

    nibbles is [R, K]: one 4-bit E2M1 code per entry, low nibble first.
    """
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]

def _scatter_code_bits(word, code, reg, up):
    """OR one code's 4 bits into `word` at the positions for (reg, up)."""
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word

def _pack_codes_nat(codes, rows):
    """Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)

def _wgs_split_copy(codes, sf, rows):
    """One expert's WGS codes/scales, separately, in original 2-D shapes/dtypes."""
    wn = _pack_codes_nat(codes, rows)
    R = rows.numel()
    nb, nub = (R // 16, R // 256)
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    code_bytes = w.view(torch.uint8).view(nub, 16, 4, 8192)
    scale_bytes = sf.view(torch.uint8).index_select(0, rows)
    scale_bytes = scale_bytes.view(nub, 4, 4, 2, 8, 16, 4, 4)
    scale_bytes = scale_bytes.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous()
    packed_codes = code_bytes.view(R, codes.shape[-1])
    packed_scales = scale_bytes.view(sf.dtype).view(R, sf.shape[-1])
    return (packed_codes, packed_scales)


def unpack_expert(codes, scales, gate_up):
    """Inverse byte permutation for transient stock fallback, never dequantization."""
    rows = codes.shape[0]
    nb, nub = rows // 16, rows // 256
    words = codes.view(torch.int32).view(nub, 16, 4, 4, 4, 32, 4)
    words = words.permute(0, 2, 4, 1, 3, 6, 5).contiguous()
    words = words.view(nb, 8, 8, 4, 8, 4).permute(0, 1, 2, 4, 5, 3)
    nib = torch.empty((*words.shape, 2, 2, 2), dtype=torch.uint8, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for upper in range(2):
            value = torch.zeros_like(words)
            for bit in range(4):
                value |= ((words >> _POS[(reg, upper, bit)]) & 1) << bit
            nib[..., h, q, upper] = value.to(torch.uint8)
    nib = nib.permute(0, 6, 3, 1, 2, 5, 7, 4, 8).contiguous().view(rows, 4096)
    raw_codes = nib[:, 0::2] | (nib[:, 1::2] << 4)
    raw_scales = scales.view(torch.uint8).view(nub, 16, 4, 4, 4, 8, 4, 2)
    raw_scales = raw_scales.permute(0, 2, 4, 7, 5, 1, 3, 6).contiguous().view(rows, 256)
    if gate_up:
        raw_codes = raw_codes.view(512, 2, 8, 2048).permute(1, 0, 2, 3).contiguous().view(rows, 2048)
        raw_scales = raw_scales.view(512, 2, 8, 256).permute(1, 0, 2, 3).contiguous().view(rows, 256)
    return raw_codes, raw_scales.view(scales.dtype)
