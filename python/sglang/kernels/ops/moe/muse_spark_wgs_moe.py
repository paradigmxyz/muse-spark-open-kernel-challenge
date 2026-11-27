# Muse Spark Open NVFP4 routed experts on Hopper: one persistent stream-K RS-wgmma kernel (the "WGS" build).
#
# Adapted by Patrick White and Claude (Anthropic), 2026-11, from keell0renz/muse-open-kernel-challenge
# kernels/muse_moe_w4a16.py (commit 890809c), Apache-2.0, which builds on alygg77/okc-muse-spark-kernels
# kernels/muse_moe_w4a16.py (commit 6cae49a) and vjeux/okc-2026 (commit f35a41e).
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e),
# licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Licensed under the Apache License 2.0.
"""The callable half of Muse Spark Open's Hopper NVFP4 routed-expert kernel ("WGS"): the JIT build, the weight
repack into the kernel's layout, the scratch it runs on, and the launch.

For the local experts of one EP rank (experts [lo, lo + n); topk ids are global):

    out[t] = sum over local routes (e, g) of t:  g * rmsnorm_w1st(down_e(silu(gate_e(x[t])) * up_e(x[t])), post_norm_w)

Weights are repacked (bit/byte permutations, never requantized) from the checkpoint's packed E2M1 + E4M3 block
scales. The repack lives here because the layout is this kernel's ABI: the CUDA side reads exactly these bytes.
State (the weight copies, the per-device scratch, the post-norm weight) is owned by the SGLang integration in
srt/layers/muse_spark/muse_spark_wgs_moe.py and passed in.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

HIDDEN = 4096
TOP_K = 8
# The kernel runs in slices of at most this many tokens (scratch and shared-memory route tables are sized for it).
CHUNK_TOKENS = 384
EMAX = CHUNK_TOKENS * TOP_K
WGS_SLOTS = 160
WGS_FIXW = 4096
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)


@cache_once
def _jit_module(sc6: bool):
    """The WGS kernel (kernels/jit/csrc/muse_spark/wgs_moe.cuh) for one block-scale layout: 6-bit (sc6) or plain."""
    return load_jit(
        "muse_spark_wgs_moe",
        "sc6" if sc6 else "plain",
        cuda_files=["muse_spark/wgs_moe.cuh"],
        cuda_wrappers=[("run", "muse_spark_wgs_moe")],
        extra_cuda_cflags=["-DMSW_SC6W=1"] if sc6 else [],
    )


def build(sc6: bool):
    """Build the extension for one block-scale layout now (call it eagerly, never first inside a CUDA-graph capture)."""
    _jit_module(sc6)


def _scales_prmt_exact(*sfs):
    """True if every scale byte is a positive normal e4m3 value (0x08..0x7E),
    which is what makes the PRMT scale decode exact."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _stored_pos():
    """(register, upper-half, code-bit) -> source bit of the packed word.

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
                # register R reads source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10,
                # r3 = word << 6 except the e1 bits (output 8 / 24), which come from rotl 14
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
    """The E2M1 codes of `rows` packed into 32-bit words in the natural mma k order inside each 16-k step:
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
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
    """KPERM3: stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane
    t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's columns of step j in all
    four load groups are exactly scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, where
    colmap(P) = 256 (P >> 8) + _kperm_src()[P & 255] is the column phase B reads at K position P (the phase-A
    epilogue then stores at its usual position)."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack(
        (gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1
    ).reshape(-1)


def _sc6_ok(*sfs):
    """SC6: every scale byte is in 0x40..0x7F (bits 7:6 == 01), so byte - 0x40 is a lossless 6-bit value."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True


def _sc6_wgs(s):
    """SC6 WGS piece scales: [..., 1024] bytes (thread t = 8 bytes s0..s7 = [j][h]) -> [..., 768]: plane W (t * 4 B: bytes 4 v_n | piece_n,
    n = 0..3) then plane H (t * 2 B: bytes 4 v_(4+n) | piece_(4+n)); v6 = pieces 0..2, v7 = pieces 3..5."""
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
    """WGS copy (the RS-wgmma kernel's weight layout): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h]."""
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
    if sc6:
        s = _sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _fix_zero_blocks(codes, sf):
    """A block whose E4M3 scale is +0 dequantizes to a signed zero per code (code x +0). Rewrite it as scale 0x08 (the
    smallest positive normal) with each code's magnitude cleared and its sign kept: the same dequantized values, signed
    zeros included, and PRMT-exact. In place."""
    s = sf.view(torch.uint8)
    zero = s == 0
    if bool(zero.any()):
        s[zero] = 0x08
        # codes [R, K/2] hold 2 E2M1 codes per byte; a scale block is 16 codes = 8 bytes
        R, KB = codes.shape
        cv = codes.view(torch.uint8).view(R, KB // 8, 8)
        cv.copy_(torch.where(zero.view(R, KB // 8, 1), cv & 0x88, cv))


def repack(w13, w13_sf, w2, w2_sf):
    """The checkpoint's packed experts (codes [n, 2I, H/2] gate rows then up rows, [n, H, I/2]; E4M3 block scales per
    16) -> (w13_wgs, w2_wgs, sc6): one flat WGS copy per GEMM, and whether the scales took the 6-bit form. Returns None
    when a block scale is outside the range the kernel decodes exactly. +0-scale blocks are rewritten in place first."""
    dev = w13.device
    n, two_i, _ = w13.shape
    I = two_i // 2
    H = w2.shape[1]
    assert I == HIDDEN and H == HIDDEN and w13_sf.dtype == torch.float8_e4m3fn
    for e in range(n):
        _fix_zero_blocks(w13[e], w13_sf[e])
        _fix_zero_blocks(w2[e], w2_sf[e])
    if not _scales_prmt_exact(w13_sf, w2_sf):
        return None
    sc6 = _sc6_ok(w13_sf, w2_sf)
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack(
        (8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1
    ).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    rowsAk = _kperm_rows(rowsA)
    # Allocate the final copies FIRST (after releasing whatever the allocator holds free), then fill one expert
    # at a time: no per-expert list and no cat, so no transient second copy, and nothing small gets carved out of
    # a big cached block and pins it. SGLang sizes the KV cache from driver-free memory (its KV arena is outside
    # PyTorch's allocator), so memory PyTorch keeps cached after load is KV cache lost.
    torch.cuda.empty_cache()
    ua = _wgs_copy(w13[0], w13_sf[0], rowsAk, sc6)
    ub = _wgs_copy(w2[0], w2_sf[0], rowsB, sc6)
    sa, sb = ua.numel(), ub.numel()
    wA = torch.empty(n * sa, dtype=ua.dtype, device=dev)
    wB = torch.empty(n * sb, dtype=ub.dtype, device=dev)
    wA[:sa].copy_(ua)
    wB[:sb].copy_(ub)
    del ua, ub
    for e in range(1, n):
        wA[e * sa : (e + 1) * sa].copy_(_wgs_copy(w13[e], w13_sf[e], rowsAk, sc6))
        wB[e * sb : (e + 1) * sb].copy_(_wgs_copy(w2[e], w2_sf[e], rowsB, sc6))
    return wA, wB, sc6


def _inter_sentinel(inter):
    """Marks inter rows 128-255 as bf16 0xFFFF (= not yet written); every launch leaves them that way again."""
    inter[128 * HIDDEN : 256 * HIDDEN].view(torch.int16).fill_(-1)
    return inter


def make_scratch(dev):
    """Per-call scratch, sized for CHUNK_TOKENS tokens. Layout is fixed by
    the CUDA launcher (muse_spark_wgs_moe), which reads its three buffers as:
    flags, int32: 8 counters + 1024 doneA slots + the second ss copy
    (ss1, EMAX floats viewed as int32 -- the launcher takes its address
    as ib + 8 + 1024);
    sums, fp32: ss (EMAX) + ybuf (EMAX x HIDDEN) + WGS stream-K fixups;
    inter, bf16: inter (EMAX x HIDDEN) + WGS xA / xB (2 x WGS_XROWS x HIDDEN).
    Zeroed here so the first call starts from a clean grid barrier state;
    the kernel re-zeroes what it needs between launches.
    """
    return [
        torch.zeros(8 + 1024 + EMAX + 4096, dtype=torch.int32, device=dev),
        torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),
        _inter_sentinel(
            torch.zeros(
                (EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev
            )
        ),
    ]


def run(x, ids, tw, w13, w2, gs13, gs2, normw, scratch, lo, n, grid, sc6):
    """out [M, 4096] bf16 = the local experts [lo, lo + n) over x [M, 4096] bf16 (after the pre-expert norm), ids int32
    [M, 8] (global expert ids, 16-B aligned), tw fp32 [M, 8]; w13 / w2 / sc6 from repack, gs13 / gs2 fp32 [n], normw bf16
    [4096] (the post-expert norm weight w', applied as 1 + w'), scratch from make_scratch. Runs in CHUNK_TOKENS-row
    slices (each launch re-reads the weights of every expert it meets); launches sharing a scratch must be serialized."""
    M = x.shape[0]
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    module = _jit_module(sc6)
    flags, sums, inter = scratch
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(M, m0 + CHUNK_TOKENS)
        module.run(
            w13,
            w2,
            gs13,
            gs2,
            normw,
            flags,
            sums,
            inter,
            x[m0:m1],
            ids[m0:m1],
            tw[m0:m1],
            out[m0:m1],
            lo,
            n,
            grid,
        )
    return out
