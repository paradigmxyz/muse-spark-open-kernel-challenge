"""Lossless NVFP4 repack into mma.sync A-fragment order (copied from the kernel board submission)."""
import torch


def _code_tables(device):
    """[4, 16] int64: 16-bit pattern of an E2M1 code for A-fragment register i (see dq4 in the CUDA source)."""
    c = torch.arange(16, dtype=torch.int64)
    s, m2, m1, m0 = (c >> 3) & 1, (c >> 2) & 1, (c >> 1) & 1, c & 1
    t = torch.stack((s << 15 | m2 << 8 | m1 << 7 | m0 << 6,
                     s << 12 | m2 << 5 | m1 << 4 | m0 << 3,
                     s << 9 | m2 << 2 | m1 << 1 | m0,
                     s << 10 | m2 << 14 | m1 << 13 | m0 << 11))
    return t.to(device)


def _pack_codes(packed):
    """[E, R, K/2] uint8 (byte j: element 2j low nibble, 2j+1 high) -> int32 [E, R/16, K/64, 32, 4].
    Word [rb, kc, lane = 4g + t, s] holds the 8 codes of A-fragment registers i = 2*khalf + hr (rows
    rb*16 + g + 8*hr) at natural k = kc*64 + 16t + 4s + 2*khalf + kp, kp selecting the 16-bit half."""
    e_, r_, kb = packed.shape
    k_ = kb * 2
    tab = _code_tables(packed.device)
    reg = (2 * torch.arange(2, device=packed.device).view(2, 1) + torch.arange(2, device=packed.device).view(1, 2))
    half = (16 * torch.arange(2, dtype=torch.int64, device=packed.device)).view(2, 1, 1)
    out = torch.empty((e_, r_ // 16, k_ // 64, 32, 4), dtype=torch.int32, device=packed.device)
    for e in range(e_):
        p = packed[e]
        codes = torch.stack((p & 0xF, p >> 4), dim=-1).reshape(r_, k_).to(torch.int64)
        c = codes.view(r_ // 16, 2, 8, k_ // 64, 4, 4, 2, 2)  # [rb, hr, g, kc, t, s, khalf, kp]
        c = c.permute(0, 3, 2, 4, 5, 7, 6, 1)                  # [rb, kc, g, t, s, kp, khalf, hr]
        w = (tab[reg, c] << half).sum(dim=(-1, -2, -3))         # [rb, kc, g, t, s], < 2^32
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w)
        out[e] = w.to(torch.int32).view(r_ // 16, k_ // 64, 32, 4)
    return out


def _pack_scales(sf):
    """[E, R, K/16] e4m3 -> uint8 [E, R/16, K/128, 32 lanes, 2 chunks, 2 rows]: lane 4g + t gets the
    scales of rows g and g+8 for group 4*kc + t of each chunk kc of a chunk pair."""
    e_, r_, kg = sf.shape
    s = sf.view(torch.uint8).view(e_, r_ // 16, 2, 8, kg // 8, 2, 4)  # [E, rb, hr, g, cp, u, t]
    return s.permute(0, 1, 4, 3, 6, 5, 2).contiguous()                  # [E, rb, cp, g, t, u, hr]


def _normal_scales(*sfs):
    """True if every block scale is a positive normal E4M3 number (the fast scale conversion)."""
    for sf in sfs:
        b = sf.view(torch.uint8)
        e = (b >> 3) & 0xF
        if not bool(((b < 0x80) & (e >= 1) & (b != 0x7F)).all()):
            return False
    return True
