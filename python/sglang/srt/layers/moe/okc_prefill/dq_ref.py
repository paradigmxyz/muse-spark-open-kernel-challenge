"""CPU mirror of okc_dq.cu: the kernel's per-thread index math written out literally (for tests; not used at runtime)."""
from __future__ import annotations

import struct

import torch

KT, KB, NB, PITCH = 8, 128, 64, 136


def e2m1_mag(c: int) -> float:
    e, m = (c >> 1) & 3, c & 1
    return 0.5 * m if e == 0 else (1.0 + 0.5 * m) * float(1 << (e - 1))


def scale_pos(nl: int) -> int:
    p = 8 * (nl & 7) + (nl >> 3)
    r = p & 3
    return 4 * (p >> 2) + (2 if r == 1 else (1 if r == 2 else r))


def bf16_round(v: float) -> float:
    return float(torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).float())


def scale_value(b: int) -> float:
    bits = (((b & 0x80) << 7) | ((b & 0x7F) << 4)) << 16
    return struct.unpack("<f", struct.pack("<I", bits))[0] * 0.0078125


def dq_one_cta(q, s, e, bx, nt):
    """One CTA: the [64, 128] tile that phase 2 writes at rows nt*64.., cols bx*128.. of expert e."""
    tile = [[0.0] * PITCH for _ in range(NB)]
    for tid in range(KT * 32):  # phase 1
        kl, lane = tid >> 5, tid & 31
        g, t = lane >> 2, lane & 3
        kt = bx * KT + kl
        base = nt * 128 + lane * 4
        words = [int(v) & 0xFFFFFFFF for v in q[e, kt, base:base + 4]]
        for w in range(4):
            for jn in range(2):
                nl = 16 * w + g + 8 * jn
                sc = scale_value(int(s[e, kt, nt * NB + scale_pos(nl)]))
                for kb in range(2):
                    j = 2 * jn + kb
                    c0, c1 = (words[w] >> (4 * j)) & 0xF, (words[w] >> (4 * (j + 4))) & 0xF
                    v0 = (-1.0 if c0 & 8 else 1.0) * e2m1_mag(c0 & 7) * sc
                    v1 = (-1.0 if c1 & 8 else 1.0) * e2m1_mag(c1 & 7) * sc
                    col = kl * 16 + 2 * t + 8 * kb
                    tile[nl][col], tile[nl][col + 1] = bf16_round(v0), bf16_round(v1)
    return torch.tensor([r[:KB] for r in tile], dtype=torch.float32)


def dq_run(q, s, ids, out):
    """Same contract as okc_dq_run: q int32 [E,K/16,N*2], s uint8 [E,K/16,N], ids [nz], out bf16 [nz,N,K]."""
    k_total, n_total = q.shape[1] * 16, q.shape[2] // 2
    s = s.view(torch.uint8)
    for zi, e in enumerate(ids.tolist()):
        for bx in range(k_total // KB):
            for nt in range(n_total // NB):
                out[zi, nt * NB:(nt + 1) * NB, bx * KB:(bx + 1) * KB] = dq_one_cta(q, s, e, bx, nt).to(torch.bfloat16)
