"""Routed-expert kernel for Muse Spark Open's decode / DFlash-verify token counts on Hopper (one persistent
RS-wgmma kernel on the WGS weight layout) and the packers of that layout, which muse_spark_hopper_moe_grouped also reads for prefill
chunks (one weight copy).

PORTED CODE. moe_fused.cu is keell0renz/muse-open-kernel-challenge kernels/muse_moe_w4a16.py @
8e30e1be994db4310794b8d04e90d18d895deb84 (2026-11-01), its MAIN build.
Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
Copyright 2026 team keell0renz (Bohdan Agarkov). That file builds on alygg77/okc-muse-spark-kernels kernels/
muse_moe_w4a16.py (commit 6cae49a): "Submitted by alygg77 under the Apache License 2.0 with this notice retained."
"Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License
2.0." Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
'matvey') on agents.kernarc.com, licensed under the Apache License 2.0. The NOTICE of keell0renz/muse-open-kernel-challenge
is reproduced in moe_fused.cu. This MoE kernel holds none of the ZhimaoL attention / FMHA kernels that NOTICE
lists for other files.

MODIFIED by kenryu42 (Nov 2026):
  1. The kernel is pruned to the MAIN build (dead preprocessor branches under its -D flags and functions the MAIN
     build never reaches removed; SASS identical) and its error handling is added: the shared-memory attribute
     calls, the attribute query and every launch are checked (C10_CUDA_CHECK / C10_CUDA_KERNEL_LAUNCH_CHECK).
  2. Only the WGS weight copy is passed: every other layout the launcher takes is a 0-element tensor.
  3. The packers are the port's _pack_codes_nat / _kperm_src / _kperm_codes / _kperm_rows / _wgs_copy; fused_scratch is
     its _make_scratch, fused_lut its LUT. fold_check is new: zero block scales are folded into code 0 x scale 0x08
     (lossless) and any other scale byte outside 0x08..0x7E (where the PRMT scale decode is exact) raises.
  4. wgs_pack writes each expert into copies allocated up front (no list + cat), after an empty_cache.
"""

import torch

FUSED_FLAGS = [
    "-O3",
    "-gencode=arch=compute_90a,code=sm_90a",
    "-DMSH_NS=3",
    "-DMSH_NSF=3",
    "-DMSH_NW=16",
    "-DMSH_WGS=1",
    "-DMSH_PRMTSC=1",
]
HIDDEN = 4096
CHUNK_TOKENS = 384
EMAX = CHUNK_TOKENS * 8
WGS_SLOTS = 160
WGS_FIXW = 4096
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)


def fused_build():
    from sglang.kernels.jit.utils import KERNEL_PATH
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    src = KERNEL_PATH / "csrc" / "muse_spark_hopper"
    mod = load_extension_with_recovery(
        name="muse_spark_hopper_moe_fused",
        sources=[str(src / "moe_fused.cu"), str(src / "moe_fused.cpp")],
        extra_cuda_cflags=FUSED_FLAGS,
    )
    at = list(mod.moe_fused_attrs())
    if at[1] != 0 or at[4] != 0:
        raise RuntimeError(
            f"Muse Spark Hopper fused MoE: MAIN build spills (regs, local, smem x2) {at}"
        )
    return mod


def fused_scratch(dev):
    inter = torch.zeros(
        (EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev
    )
    inter[128 * HIDDEN : 256 * HIDDEN].view(torch.int16).fill_(-1)
    return [
        torch.zeros(8 + 1024 + EMAX + 4096, dtype=torch.int32, device=dev),
        torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),
        inter,
    ]


def fused_lut(dev):
    lut = (
        torch.arange(256, dtype=torch.int32, device=dev)
        .to(torch.uint8)
        .view(torch.float8_e4m3fn)
        .float()
        * 2.0**64
    ).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return (lut | (lut << 16)).to(torch.int32).contiguous()


def fused_run(mod, w, scratch, x, ids, tw, out, lo, grid):
    for m0 in range(0, x.shape[0], CHUNK_TOKENS):
        m1 = min(x.shape[0], m0 + CHUNK_TOKENS)
        mod.moe_fused_run(
            w, scratch, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1], lo, 32, grid
        )
    return out


def _stored_pos():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _pack_codes_nat(codes, rows):
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    nb = nib.shape[0] // 16
    n = (
        nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
        .permute(0, 3, 4, 2, 7, 5, 1, 6, 8)
        .to(torch.int64)
    )
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def kperm_src():
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def rows_a(dev):
    I = 4096
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    return torch.stack(
        (8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1
    ).reshape(-1)


def kperm_rows(rowsA):
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + kperm_src().to(rowsA.device)[P & 255]
    return torch.stack(
        (gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1
    ).reshape(-1)


def wgs_copy(codes, sf, rows):
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = (
        wn.view(nb, 8, 8, 8, 4, 4)
        .permute(0, 1, 2, 5, 3, 4)
        .contiguous()
        .view(nb, 256, 32)
    )
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = (
        s.view(nub, 4, 4, 2, 8, 16, 4, 4)
        .permute(0, 5, 1, 2, 4, 6, 7, 3)
        .contiguous()
        .view(nub, 16, 4, 1024)
    )
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def fold_check(codes, sf, what):
    b = sf.contiguous().view(torch.uint8)
    zero = (b & 0x7F) == 0
    bad = ~zero & ((b < 0x08) | (b > 0x7E))
    if bool(bad.any()):
        v = b[bad]
        raise ValueError(
            f"Muse Spark Hopper MoE: {what}: {int(bad.sum())} block-scale bytes outside 0x08..0x7E (e.g. 0x{int(v[0]):02x}); "
            "the WGS decode needs positive normal e4m3 scales"
        )
    if not bool(zero.any()):
        return codes, sf
    b = torch.where(zero, torch.full_like(b, 0x08), b)
    keep = (~zero).repeat_interleave(8, dim=-1).to(torch.uint8) * 0xFF
    return codes & keep, b.view(torch.float8_e4m3fn)


def wgs_pack(w13, w13_sf, w2, w2_sf):
    dev = w13.device
    ka = kperm_rows(rows_a(dev))
    kb = torch.arange(4096, device=dev)
    # Both copies are allocated before any temporary, and after the cached blocks the previous layer's freed experts
    # left are released: a copy carved from a larger cached block keeps that whole segment reserved, which SGLang
    # counts as weight memory and takes from the KV pool. Each expert is packed into its own slice (the same bytes as
    # concatenating the expert copies).
    torch.cuda.empty_cache()
    wa = torch.empty(
        (w13.shape[0], ka.numel() * (w13.shape[2] + w13_sf.shape[2])),
        dtype=torch.uint8,
        device=dev,
    )
    wb = torch.empty(
        (w2.shape[0], kb.numel() * (w2.shape[2] + w2_sf.shape[2])),
        dtype=torch.uint8,
        device=dev,
    )
    c13, s13 = fold_check(w13, w13_sf, "w13")
    c2, s2 = fold_check(w2, w2_sf, "w2")
    for e in range(w13.shape[0]):
        wa[e] = wgs_copy(c13[e], s13[e], ka)
    for e in range(w2.shape[0]):
        wb[e] = wgs_copy(c2[e], s2[e], kb)
    return wa.view(-1), wb.view(-1)
