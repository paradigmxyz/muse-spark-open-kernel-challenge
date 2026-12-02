"""Muse Spark's NVFP4 routed experts on SM90 for prefill-sized batches,
in Triton and Gluon, on the weights muse_spark_fused_moe_sm90 repacks.

It serves that module's shapes (hidden and expert intermediate size 4096, top-k 8,
at most 32 local experts) for batches of more than its CHUNK_TOKENS tokens (prefill),
in passes of at most MAX_TOKENS.
Against the Marlin path's separate launches,
both GEMMs run in one persistent launch on every SM,
and a block's W2 items start as soon as its own W13 items are stored.

Five launches after zeroing a histogram:
- _route_local: each pair's local expert (COUNT for another rank's) and the pairs per
  local expert;
- _sort_pairs: the pairs in slot order, an expert's slots a run of G-slot groups cut
  into blocks of up to BT slots, widest blocks first;
- _gather_rows: the token rows copied into slot order;
- _moe_fu: both expert GEMMs in one persistent warp-specialized kernel;
- _combine: per token, the post-expert norm and the weighted sum of its local pairs.
In _moe_fu a producer warp takes work items from a global counter,
W13 items first (a block of slots times 2 RW weight rows), then W2 items,
whose loads wait until every W13 item of their block is stored.
It streams the slot rows and the weight blocks into a shared-memory ring by TMA.
Consumer warp groups decode the weights in registers (the CUDA kernel's dqf) straight
into the A operand of async wgmma.
The arithmetic is the fused CUDA kernel's: exact BF16 weights (times 2^-14),
FP32 accumulation, BF16 GEMM outputs, silu(gate) * up on the rounded gate and up,
and the norm and weighted sum in FP32 in slot order.
"""

import functools

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

H = 4096  # hidden and expert intermediate size
_OUT_N = gl.constexpr(H)  # row stride of both expert GEMMs' outputs
TOP_K = 8
COUNT = (
    32  # local expert ids are 0 .. COUNT - 1; COUNT marks a pair another rank computes
)
G = 32  # slots per group: an expert's slot run is a whole number of groups
MAX_TOKENS = 16384  # most tokens per pass; larger batches run in equal chunks
# Configurations by token count, the first whose bound is at least the batch's:
# BT slots per block (the wgmma's N), STAGES K steps of 64 in the ring,
# RW weight rows per consumer warp group (decoded as 64-row halves),
# NCONS consumer warp groups (4: 64 rows each),
# CREG / PREG registers per consumer / producer thread.
_TILES = (
    (1024, dict(BT=128, STAGES=6, RW=128, NCONS=4, CREG=112, PREG=24)),
    (4096, dict(BT=128, STAGES=6, RW=128, NCONS=2, CREG=232, PREG=40)),
    (1 << 30, dict(BT=256, STAGES=5, RW=64, NCONS=2, CREG=232, PREG=40)),
)

# The CUDA kernel's dqf: $0..$7 are the BF16 weights (times 2^-14) for K offsets
# 2c, 2c+1, 2c+8, 2c+9, 16+2c, 17+2c, 24+2c, 25+2c of a K group of 32,
# $8 their code word, $9 the group's two E4M3 block scales (the first in the low byte).
_DQF_ASM = gl.constexpr(
    """
{
.reg .b32 s, slo, shi, t, r, r6;
.reg .b16 lo, hi;
cvt.rn.f16x2.e4m3x2 s, $9;
shr.b32 s, s, 3;
add.u32 s, s, 0x70007000;
mov.b32 {lo, hi}, s;
mov.b32 slo, {lo, lo};
mov.b32 shi, {hi, hi};
and.b32 t, $8, 0x81C081C0;
mul.rn.bf16x2 r, t, slo;
mov.b32 {$0, $1}, r;
shl.b32 t, $8, 3;
and.b32 t, t, 0x81C081C0;
mul.rn.bf16x2 r, t, slo;
mov.b32 {$2, $3}, r;
shf.l.wrap.b32 r6, $8, $8, 6;
and.b32 t, r6, 0x81C081C0;
mul.rn.bf16x2 r, t, shi;
mov.b32 {$4, $5}, r;
and.b32 t, r6, 0x001B001B;
mul.lo.u32 t, t, 0x4108;
and.b32 t, t, 0x81C081C0;
mul.rn.bf16x2 r, t, shi;
mov.b32 {$6, $7}, r;
}
"""
)


@triton.jit(do_not_specialize=["lstart", "P"])
def _route_local(
    ids_ptr,
    local_ptr,
    counts_ptr,
    lstart,
    lcount,
    P,
    COUNT: tl.constexpr,
    B: tl.constexpr,
):
    """local[p] = pair p's local expert (COUNT if another rank holds it);
    counts[0:COUNT] += the pairs per local expert."""
    p = tl.program_id(0) * B + tl.arange(0, B)
    e = tl.load(ids_ptr + p, mask=p < P, other=-1) - lstart
    e = tl.where((e >= 0) & (e < lcount), e, COUNT)
    tl.store(local_ptr + p, e, mask=p < P)
    j = tl.arange(0, COUNT)
    n = tl.sum((e[:, None] == j[None, :]).to(tl.int32), 0)
    tl.atomic_add(counts_ptr + j, n, mask=n > 0, sem="relaxed")


@triton.jit(do_not_specialize=["P", "MAXB"])
def _sort_pairs(
    local_ptr,
    counts_ptr,
    sorted_ptr,
    binfo_ptr,
    nblocks_ptr,
    P,
    MAXB,
    COUNT: tl.constexpr,
    BT: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
    BB: tl.constexpr,
):
    """Expert e's slots are a run of ceil(count / G) G-slot groups, in expert order,
    cut into blocks of up to BT slots.
    Blocks are ordered by width, widest first,
    so the persistent kernel hands out the long items first.
    Every program derives this plan from counts_ptr[0:COUNT],
    then sends its B pairs to their expert's next slots (counts_ptr[COUNT:2 COUNT] are
    zeroed fill counters).
    Program 0 also writes -1 into each expert's unused slots, and per block its expert,
    first slot, slot count and a zeroed W13 completion counter (binfo rows 0 .. 3,
    row stride MAXB).
    It writes the block count, the slot count and two zeroed work queue heads into
    nblocks_ptr[0:4].
    """
    pid = tl.program_id(0)
    j = tl.arange(0, COUNT)
    cnt = tl.load(counts_ptr + j)
    pc = (cnt + G - 1) // G * G
    start = tl.cumsum(pc, 0) - pc
    nblk = (pc + BT - 1) // BT
    p = pid * B + tl.arange(0, B)
    e = tl.load(local_ptr + p, mask=p < P, other=COUNT)
    ok = e < COUNT
    off = tl.atomic_add(counts_ptr + COUNT + e, 1, mask=ok, sem="relaxed")
    base = tl.sum(tl.where(e[:, None] == j[None, :], start[None, :], 0), 1)
    tl.store(sorted_ptr + base + off, p, mask=ok)
    if pid == 0:
        total = tl.sum(nblk, 0)
        tl.store(nblocks_ptr, total)
        tl.store(nblocks_ptr + 1, tl.sum(pc, 0))
        tl.store(nblocks_ptr + 2 + tl.arange(0, 2), tl.zeros([2], tl.int32))
        pad = (start + cnt)[:, None] + tl.arange(0, G)[None, :]
        tl.store(
            sorted_ptr + pad,
            tl.full([COUNT, G], -1, tl.int32),
            mask=pad < (start + pc)[:, None],
        )
        # width class of a block (0: BT, 1: BT / 2, 2: BT / 4, 3: BT / 8);
        # only an expert's last block is narrower than BT
        last = pc - (nblk - 1) * BT
        cls = (
            (last <= BT // 2).to(tl.int32)
            + (last <= BT // 4).to(tl.int32)
            + (last <= BT // 8).to(tl.int32)
        )
        has = nblk > 0
        n0 = tl.where(has, nblk - 1 + (cls == 0).to(tl.int32), 0)
        n1 = tl.where(has & (cls == 1), 1, 0)
        n2 = tl.where(has & (cls == 2), 1, 0)
        n3 = tl.where(has & (cls == 3), 1, 0)
        i0 = tl.cumsum(n0, 0)
        i1 = tl.cumsum(n1, 0)
        i2 = tl.cumsum(n2, 0)
        i3 = tl.cumsum(n3, 0)
        o1 = tl.sum(n0, 0)
        o2 = o1 + tl.sum(n1, 0)
        o3 = o2 + tl.sum(n2, 0)
        for b0 in range(0, MAXB, BB):
            b = b0 + tl.arange(0, BB)
            w0 = tl.sum((i0[None, :] <= b[:, None]).to(tl.int32), 1)
            w1 = tl.sum((i1[None, :] <= (b - o1)[:, None]).to(tl.int32), 1)
            w2 = tl.sum((i2[None, :] <= (b - o2)[:, None]).to(tl.int32), 1)
            w3 = tl.sum((i3[None, :] <= (b - o3)[:, None]).to(tl.int32), 1)
            owner = tl.where(b < o1, w0, tl.where(b < o2, w1, tl.where(b < o3, w2, w3)))
            hit = owner[:, None] == j[None, :]
            i = tl.where(
                b < o1,
                b - tl.sum(tl.where(hit, (i0 - n0)[None, :], 0), 1),
                tl.sum(tl.where(hit, nblk[None, :], 0), 1) - 1,
            )
            slot = tl.sum(tl.where(hit, start[None, :], 0), 1) + i * BT
            n = tl.minimum(tl.sum(tl.where(hit, pc[None, :], 0), 1) - i * BT, BT)
            m = b < total
            tl.store(binfo_ptr + b, owner, mask=m)
            tl.store(binfo_ptr + MAXB + b, slot, mask=m)
            tl.store(binfo_ptr + 2 * MAXB + b, n, mask=m)
            tl.store(binfo_ptr + 3 * MAXB + b, tl.zeros([BB], tl.int32), mask=m)


@triton.jit(do_not_specialize=["PROGS"])
def _gather_rows(
    x_ptr, sorted_ptr, nblocks_ptr, out_ptr, PROGS, TOPK: tl.constexpr, H: tl.constexpr
):
    """Slot s (of nblocks_ptr[1]) of the expert input is pair sorted[s]'s token row
    of x; empty slots are left unwritten (their MMA columns are never stored)."""
    c = tl.arange(0, H)
    n = tl.load(nblocks_ptr + 1)
    for s in range(tl.program_id(0), n, PROGS):
        pair = tl.load(sorted_ptr + s)
        if pair >= 0:
            tl.store(
                out_ptr + tl.cast(s, tl.int64) * H + c,
                tl.load(x_ptr + (pair // TOPK).to(tl.int64) * H + c),
            )


@triton.jit
def _combine(
    y_ptr,
    local_ptr,
    tw_ptr,
    nw_ptr,
    out_ptr,
    eps,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    COUNT: tl.constexpr,
    WFIRST: tl.constexpr,
):
    """Per token, in slot order over its local pairs:
    (x * w) * rsqrt(mean((x * w)^2) + eps) * weight (WFIRST)
    or x * rsqrt(mean(x^2) + eps) * w * weight.
    x is a pair's BF16 expert output, w the norm weight;
    a token without local pairs gets zeros.
    """
    t = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, H)
    w = tl.load(nw_ptr + h).to(tl.float32)
    out = tl.zeros([H], tl.float32)
    for s in tl.static_range(TOPK):
        if tl.load(local_ptr + t * TOPK + s) < COUNT:
            x = tl.load(y_ptr + (t * TOPK + s) * H + h).to(tl.float32)
            weight = tl.load(tw_ptr + t * TOPK + s)
            if WFIRST:
                xw = x * w
                out += xw * tl.rsqrt(tl.sum(xw * xw, 0) * (1.0 / H) + eps) * weight
            else:
                out += x * tl.rsqrt(tl.sum(x * x, 0) * (1.0 / H) + eps) * w * weight
    tl.store(out_ptr + t * H + h, out.to(tl.bfloat16))


@functools.lru_cache(maxsize=None)
def _word_layout():
    """Distributed layout of a [64, 2, 4, 1] word tile (row, K group, c, 1)
    matching the A operand of a 4-warp wgmma:
    lane 4 g + c holds rows g and g + 8 of its warp's 16."""
    return gl.DistributedLinearLayout(
        [[0, 1, 0, 0], [8, 0, 0, 0]],
        [[0, 0, 1, 0], [0, 0, 2, 0], [1, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0]],
        [[16, 0, 0, 0], [32, 0, 0, 0]],
        [],
        [64, 2, 4, 1],
    )


@gluon.jit
def _decode(words, scales, A_LAYOUT: gl.constexpr):
    """words int32 [R, 2, 4, 1], scale pairs int16 [R, 2, 1, 1]
    -> bf16 [R, 64] (the weights times 2^-14) in A_LAYOUT."""
    R: gl.constexpr = words.shape[0]
    s, words = gl.broadcast(scales, words)
    o0, o1, o2, o3, o4, o5, o6, o7 = gl.inline_asm_elementwise(
        _DQF_ASM,
        "=h,=h,=h,=h,=h,=h,=h,=h,r,h",
        [words, s],
        dtype=(gl.bfloat16,) * 8,
        is_pure=True,
        pack=1,
    )
    ev = gl.join(gl.join(o0, o4), gl.join(o2, o6))
    od = gl.join(gl.join(o1, o5), gl.join(o3, o7))
    t = gl.join(ev, od)  # [R, G, c, 1, h, s, p]: k = 32 G + 16 h + 8 s + 2 c + p
    t = gl.permute(t, (0, 3, 1, 4, 5, 2, 6))
    t = gl.reshape(t, [R, 64])
    return gl.convert_layout(t, A_LAYOUT, assert_trivial=True)


@gluon.jit
def _load_a(wh, sh, j, W_LAYOUT: gl.constexpr, a_l: gl.constexpr):
    """Decoded bf16 [64, 64] A operand of 64-row weight slot j (words wh [*, 64, 8],
    scale pairs sh [*, 128])."""
    wpl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    spl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    s_l: gl.constexpr = gl.SliceLayout(2, W_LAYOUT)
    words = (
        wh.index(j)
        ._reinterpret(gl.int32, [64, 8], wpl)
        .reshape([1, 64, 4, 2])
        .permute((1, 3, 2, 0))
        .load(W_LAYOUT)
    )
    sc = (
        sh.index(j)
        ._reinterpret(gl.int16, [128], spl)
        .reshape([1, 64, 2])
        .permute((1, 2, 0))
        .load(s_l)
    )
    return _decode(words, gl.expand_dims(sc, 2), a_l)


@gluon.jit
def _mma(a, x, acc, acc2, N: gl.constexpr, N2: gl.constexpr, a2_l: gl.constexpr):
    """acc += a @ x[:N].T, and acc2 += a @ x[N:N + N2].T when N2 > 0, as async wgmma."""
    acc = warpgroup_mma(a, x.slice(0, N).permute((1, 0)), acc, is_async=True)
    if N2 > 0:
        acc2 = warpgroup_mma(
            gl.convert_layout(a, a2_l),
            x.slice(N, N2).permute((1, 0)),
            acc2,
            is_async=True,
        )
    return acc, acc2


@gluon.jit
def _store(
    acc,
    gs,
    sorted_ptr,
    out_ptr,
    slot,
    n_ok,
    row0,
    N: gl.constexpr,
    SWIGLU: gl.constexpr,
):
    """Scales acc [64, N] (weight rows row0 .., slots slot ..;
    the first n_ok of them live) by gs and stores it in BF16.
    W13 (SWIGLU): rows interleaved by 8 (gate, up), each rounded to BF16,
    silu(gate) * up into intermediate columns row0 / 2 .. of the slot rows.
    W2: into columns row0 .. of the pair rows."""
    acc = acc * gs
    if SWIGLU:
        gg, uu = gl.split(gl.permute(gl.reshape(acc, [4, 2, 8, N]), (0, 2, 3, 1)))
        g = gg.to(gl.bfloat16).to(gl.float32)
        u = uu.to(gl.bfloat16).to(gl.float32)
        ol: gl.constexpr = gl.BlockedLayout([8, 1], [4, 8], [1, 4], [0, 1])
        hv = gl.convert_layout(
            gl.reshape(g / (1.0 + gl.exp(-g)) * u, [32, N]).to(gl.bfloat16), ol
        )
        r = gl.arange(0, 32, layout=gl.SliceLayout(1, ol))
        c = gl.arange(0, N, layout=gl.SliceLayout(0, ol))
        so = slot + c
        ok = (c < n_ok) & (gl.load(sorted_ptr + so, mask=c < n_ok, other=-1) >= 0)
        gl.store(
            out_ptr
            + gl.expand_dims(so.to(gl.int64) * _OUT_N, 0)
            + row0 // 2
            + gl.expand_dims(r, 1),
            hv,
            mask=gl.expand_dims(ok, 0),
        )
    else:
        ol: gl.constexpr = gl.BlockedLayout([8, 1], [8, 4], [1, 4], [0, 1])
        yv = gl.convert_layout(acc.to(gl.bfloat16), ol)
        r = gl.arange(0, 64, layout=gl.SliceLayout(1, ol))
        c = gl.arange(0, N, layout=gl.SliceLayout(0, ol))
        pr = gl.load(sorted_ptr + slot + c, mask=c < n_ok, other=-1)
        gl.store(
            out_ptr
            + gl.expand_dims(gl.where(pr >= 0, pr, 0).to(gl.int64) * _OUT_N, 0)
            + row0
            + gl.expand_dims(r, 1),
            yv,
            mask=gl.expand_dims(pr >= 0, 0),
        )


@gluon.jit
def _tile_quarter(
    xs,
    ws,
    ss,
    full,
    empty,
    gs_ptr,
    sorted_ptr,
    out_ptr,
    e,
    slot,
    tile,
    n_ok,
    it,
    PART: gl.constexpr,
    N: gl.constexpr,
    N2: gl.constexpr,
    SWIGLU: gl.constexpr,
    KT: gl.constexpr,
    STAGES: gl.constexpr,
    W_LAYOUT: gl.constexpr,
):
    """One item for consumer PART of four: 64-row slot 4 s + PART of each 256-row
    stage s (weight rows (4 tile + PART) * 64 ..).
    Up to 64 slot columns, step k + 1 is decoded while step k's wgmma runs
    (unrolled by 2, a wait at each step's end, so no wgmma is in flight across the back
    edge); wider items decode, issue and wait each step in turn while the other three
    consumers keep the tensor cores busy.
    """
    mma: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, N, 16]
    )
    mma2: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, N2 if N2 > 0 else 8, 16]
    )
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    a2_l: gl.constexpr = gl.DotOperandLayout(0, mma2, 2)
    wh = ws._reinterpret(
        gl.int32, [4 * STAGES, 64, 8], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    sh = ss._reinterpret(
        gl.int16, [4 * STAGES, 128], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    acc = gl.zeros([64, N], gl.float32, mma)
    if N2 > 0:
        acc2 = gl.zeros([64, N2], gl.float32, mma2)
    else:
        acc2 = 0
    if N + N2 <= 64:
        s = it % STAGES
        mbarrier.wait(full.index(s), (it // STAGES) & 1)
        a0 = _load_a(wh, sh, 4 * s + PART, W_LAYOUT, a_l)
        for k2 in range(KT // 2):
            s0 = it % STAGES
            acc, acc2 = _mma(a0, xs.index(s0), acc, acc2, N, N2, a2_l)
            s1 = (it + 1) % STAGES
            mbarrier.wait(full.index(s1), ((it + 1) // STAGES) & 1)
            a1 = _load_a(wh, sh, 4 * s1 + PART, W_LAYOUT, a_l)
            if N2 > 0:
                acc, acc2, a0 = warpgroup_mma_wait(0, deps=[acc, acc2, a0])
            else:
                acc, a0 = warpgroup_mma_wait(0, deps=[acc, a0])
            mbarrier.arrive(empty.index(s0))
            acc, acc2 = _mma(a1, xs.index(s1), acc, acc2, N, N2, a2_l)
            more = (k2 + 1 < KT // 2).to(gl.int32)
            s2 = (
                s1 + ((it + 2) % STAGES - s1) * more
            )  # the last step decodes its own slot again (unused) rather than branch
            mbarrier.wait(full.index(s2), ((it + 2) // STAGES) & 1, pred=more > 0)
            a0 = _load_a(wh, sh, 4 * s2 + PART, W_LAYOUT, a_l)
            if N2 > 0:
                acc, acc2, a1 = warpgroup_mma_wait(0, deps=[acc, acc2, a1])
            else:
                acc, a1 = warpgroup_mma_wait(0, deps=[acc, a1])
            mbarrier.arrive(empty.index(s1))
            it += 2
    else:
        for k in range(KT):
            s = it % STAGES
            mbarrier.wait(full.index(s), (it // STAGES) & 1)
            a = _load_a(wh, sh, 4 * s + PART, W_LAYOUT, a_l)
            acc, acc2 = _mma(a, xs.index(s), acc, acc2, N, N2, a2_l)
            if N2 > 0:
                acc, acc2, a = warpgroup_mma_wait(0, deps=[acc, acc2, a])
            else:
                acc, a = warpgroup_mma_wait(0, deps=[acc, a])
            mbarrier.arrive(empty.index(s))
            it += 1
    gs = (
        gl.load(gs_ptr + e) * 16384.0
    )  # 2^14: the decoded weights are 2^-14 times the weights
    row0 = (4 * tile + PART) * 64
    _store(acc, gs, sorted_ptr, out_ptr, slot, n_ok, row0, N, SWIGLU)
    if N2 > 0:
        _store(acc2, gs, sorted_ptr, out_ptr, slot + N, n_ok - N, row0, N2, SWIGLU)
    return it


@gluon.jit
def _tile_halves(
    xs,
    ws,
    ss,
    full,
    empty,
    gs_ptr,
    sorted_ptr,
    out_ptr,
    e,
    slot,
    tile,
    n_ok,
    it,
    PART: gl.constexpr,
    N: gl.constexpr,
    N2: gl.constexpr,
    SWIGLU: gl.constexpr,
    KT: gl.constexpr,
    STAGES: gl.constexpr,
    W_LAYOUT: gl.constexpr,
):
    """One item for consumer PART of two with RW 128:
    weight rows (2 tile + PART) * 128 .. as two 64-row halves,
    each with its own accumulators.
    Per K step: decode half 0, issue it, decode half 1 (while half 0 runs), issue it,
    wait for both.
    So no wgmma is in flight across the loop's back edge,
    and the other consumer keeps the tensor cores busy during the next half 0 decode.
    """
    mma: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, N, 16]
    )
    mma2: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, N2 if N2 > 0 else 8, 16]
    )
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    a2_l: gl.constexpr = gl.DotOperandLayout(0, mma2, 2)
    # the rings as 64-row half slots:
    # half h of stage s for consumer PART is slot 2 (2 s + PART) + h
    wh = ws._reinterpret(
        gl.int32, [4 * STAGES, 64, 8], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    sh = ss._reinterpret(
        gl.int16, [4 * STAGES, 128], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    acc0 = gl.zeros([64, N], gl.float32, mma)
    acc1 = gl.zeros([64, N], gl.float32, mma)
    if N2 > 0:
        acc20 = gl.zeros([64, N2], gl.float32, mma2)
        acc21 = gl.zeros([64, N2], gl.float32, mma2)
    else:
        acc20 = 0
        acc21 = 0
    for k in range(KT):
        s = it % STAGES
        mbarrier.wait(full.index(s), (it // STAGES) & 1)
        j = 2 * (2 * s + PART)
        x = xs.index(s)
        acc0, acc20 = _mma(
            _load_a(wh, sh, j, W_LAYOUT, a_l), x, acc0, acc20, N, N2, a2_l
        )
        acc1, acc21 = _mma(
            _load_a(wh, sh, j + 1, W_LAYOUT, a_l), x, acc1, acc21, N, N2, a2_l
        )
        if N2 > 0:
            acc0, acc20, acc1, acc21 = warpgroup_mma_wait(
                0, deps=[acc0, acc20, acc1, acc21]
            )
        else:
            acc0, acc1 = warpgroup_mma_wait(0, deps=[acc0, acc1])
        mbarrier.arrive(empty.index(s))
        it += 1
    gs = (
        gl.load(gs_ptr + e) * 16384.0
    )  # 2^14: the decoded weights are 2^-14 times the weights
    row0 = (2 * tile + PART) * 128
    _store(acc0, gs, sorted_ptr, out_ptr, slot, n_ok, row0, N, SWIGLU)
    _store(acc1, gs, sorted_ptr, out_ptr, slot, n_ok, row0 + 64, N, SWIGLU)
    if N2 > 0:
        _store(acc20, gs, sorted_ptr, out_ptr, slot + N, n_ok - N, row0, N2, SWIGLU)
        _store(
            acc21, gs, sorted_ptr, out_ptr, slot + N, n_ok - N, row0 + 64, N2, SWIGLU
        )
    return it


@gluon.jit
def _tile_half(
    xs,
    ws,
    ss,
    full,
    empty,
    gs_ptr,
    sorted_ptr,
    out_ptr,
    e,
    slot,
    tile,
    n_ok,
    it,
    PART: gl.constexpr,
    N: gl.constexpr,
    N2: gl.constexpr,
    SWIGLU: gl.constexpr,
    KT: gl.constexpr,
    STAGES: gl.constexpr,
    W_LAYOUT: gl.constexpr,
):
    """One item for consumer PART of two with RW 64: 64-row slot 2 s + PART of each
    128-row stage s (weight rows (2 tile + PART) * 64 ..),
    pipelined as in _tile_quarter: step k + 1 is decoded while step k's wgmma runs."""
    mma: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, N, 16]
    )
    mma2: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, N2 if N2 > 0 else 8, 16]
    )
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 2)
    a2_l: gl.constexpr = gl.DotOperandLayout(0, mma2, 2)
    wh = ws._reinterpret(
        gl.int32, [2 * STAGES, 64, 8], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    sh = ss._reinterpret(
        gl.int16, [2 * STAGES, 128], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    acc = gl.zeros([64, N], gl.float32, mma)
    if N2 > 0:
        acc2 = gl.zeros([64, N2], gl.float32, mma2)
    else:
        acc2 = 0
    s = it % STAGES
    mbarrier.wait(full.index(s), (it // STAGES) & 1)
    a0 = _load_a(wh, sh, 2 * s + PART, W_LAYOUT, a_l)
    for k2 in range(KT // 2):
        s0 = it % STAGES
        acc, acc2 = _mma(a0, xs.index(s0), acc, acc2, N, N2, a2_l)
        s1 = (it + 1) % STAGES
        mbarrier.wait(full.index(s1), ((it + 1) // STAGES) & 1)
        a1 = _load_a(wh, sh, 2 * s1 + PART, W_LAYOUT, a_l)
        if N2 > 0:
            acc, acc2, a0 = warpgroup_mma_wait(0, deps=[acc, acc2, a0])
        else:
            acc, a0 = warpgroup_mma_wait(0, deps=[acc, a0])
        mbarrier.arrive(empty.index(s0))
        acc, acc2 = _mma(a1, xs.index(s1), acc, acc2, N, N2, a2_l)
        more = (k2 + 1 < KT // 2).to(gl.int32)
        s2 = s1 + ((it + 2) % STAGES - s1) * more
        mbarrier.wait(full.index(s2), ((it + 2) // STAGES) & 1, pred=more > 0)
        a0 = _load_a(wh, sh, 2 * s2 + PART, W_LAYOUT, a_l)
        if N2 > 0:
            acc, acc2, a1 = warpgroup_mma_wait(0, deps=[acc, acc2, a1])
        else:
            acc, a1 = warpgroup_mma_wait(0, deps=[acc, a1])
        mbarrier.arrive(empty.index(s1))
        it += 2
    gs = (
        gl.load(gs_ptr + e) * 16384.0
    )  # 2^14: the decoded weights are 2^-14 times the weights
    row0 = (2 * tile + PART) * 64
    _store(acc, gs, sorted_ptr, out_ptr, slot, n_ok, row0, N, SWIGLU)
    if N2 > 0:
        _store(acc2, gs, sorted_ptr, out_ptr, slot + N, n_ok - N, row0, N2, SWIGLU)
    return it


@gluon.jit
def _tile(
    xs,
    ws,
    ss,
    full,
    empty,
    gs_ptr,
    sorted_ptr,
    out_ptr,
    e,
    slot,
    tile,
    n_ok,
    it,
    PART: gl.constexpr,
    N: gl.constexpr,
    N2: gl.constexpr,
    SWIGLU: gl.constexpr,
    KT: gl.constexpr,
    STAGES: gl.constexpr,
    W_LAYOUT: gl.constexpr,
    RW: gl.constexpr,
    NCONS: gl.constexpr,
):
    if NCONS == 4:
        it = _tile_quarter(
            xs,
            ws,
            ss,
            full,
            empty,
            gs_ptr,
            sorted_ptr,
            out_ptr,
            e,
            slot,
            tile,
            n_ok,
            it,
            PART,
            N,
            N2,
            SWIGLU,
            KT,
            STAGES,
            W_LAYOUT,
        )
    elif RW == 128:
        it = _tile_halves(
            xs,
            ws,
            ss,
            full,
            empty,
            gs_ptr,
            sorted_ptr,
            out_ptr,
            e,
            slot,
            tile,
            n_ok,
            it,
            PART,
            N,
            N2,
            SWIGLU,
            KT,
            STAGES,
            W_LAYOUT,
        )
    else:
        it = _tile_half(
            xs,
            ws,
            ss,
            full,
            empty,
            gs_ptr,
            sorted_ptr,
            out_ptr,
            e,
            slot,
            tile,
            n_ok,
            it,
            PART,
            N,
            N2,
            SWIGLU,
            KT,
            STAGES,
            W_LAYOUT,
        )
    return it


@gluon.jit
def _item(
    xs,
    ws,
    ss,
    full,
    empty,
    gs_ptr,
    sorted_ptr,
    binfo_ptr,
    out_ptr,
    blk,
    tile,
    it,
    MAXB,
    PART: gl.constexpr,
    SWIGLU: gl.constexpr,
    BT: gl.constexpr,
    G: gl.constexpr,
    KT: gl.constexpr,
    STAGES: gl.constexpr,
    W_LAYOUT: gl.constexpr,
    RW: gl.constexpr,
    NCONS: gl.constexpr,
):
    """One item at the narrowest MMA width (N, or N + N2 as two MMAs) that covers its
    block's slots."""
    e = gl.load(binfo_ptr + blk)
    slot = gl.load(binfo_ptr + MAXB + blk)
    n = gl.load(binfo_ptr + 2 * MAXB + blk)
    if n > BT // 2 + BT // 4:
        it = _tile(
            xs,
            ws,
            ss,
            full,
            empty,
            gs_ptr,
            sorted_ptr,
            out_ptr,
            e,
            slot,
            tile,
            n,
            it,
            PART,
            BT,
            0,
            SWIGLU,
            KT,
            STAGES,
            W_LAYOUT,
            RW,
            NCONS,
        )
    elif n > BT // 2:
        it = _tile(
            xs,
            ws,
            ss,
            full,
            empty,
            gs_ptr,
            sorted_ptr,
            out_ptr,
            e,
            slot,
            tile,
            n,
            it,
            PART,
            BT // 2,
            BT // 4,
            SWIGLU,
            KT,
            STAGES,
            W_LAYOUT,
            RW,
            NCONS,
        )
    elif n > BT // 4:
        it = _tile(
            xs,
            ws,
            ss,
            full,
            empty,
            gs_ptr,
            sorted_ptr,
            out_ptr,
            e,
            slot,
            tile,
            n,
            it,
            PART,
            BT // 2,
            0,
            SWIGLU,
            KT,
            STAGES,
            W_LAYOUT,
            RW,
            NCONS,
        )
    elif BT // 4 == G:
        it = _tile(
            xs,
            ws,
            ss,
            full,
            empty,
            gs_ptr,
            sorted_ptr,
            out_ptr,
            e,
            slot,
            tile,
            n,
            it,
            PART,
            BT // 4,
            0,
            SWIGLU,
            KT,
            STAGES,
            W_LAYOUT,
            RW,
            NCONS,
        )
    elif n > BT // 8:
        it = _tile(
            xs,
            ws,
            ss,
            full,
            empty,
            gs_ptr,
            sorted_ptr,
            out_ptr,
            e,
            slot,
            tile,
            n,
            it,
            PART,
            BT // 4,
            0,
            SWIGLU,
            KT,
            STAGES,
            W_LAYOUT,
            RW,
            NCONS,
        )
    else:
        it = _tile(
            xs,
            ws,
            ss,
            full,
            empty,
            gs_ptr,
            sorted_ptr,
            out_ptr,
            e,
            slot,
            tile,
            n,
            it,
            PART,
            BT // 8,
            0,
            SWIGLU,
            KT,
            STAGES,
            W_LAYOUT,
            RW,
            NCONS,
        )
    return it


@gluon.jit
def _fence(v):
    """fence.proxy.async.global in every thread: orders its generic-proxy accesses
    (stores, acquired data) with its async-proxy (TMA) ones;
    returns v to tie later work to it."""
    return gl.inline_asm_elementwise(
        "fence.proxy.async.global;\n\tmov.b32 $0, $1;",
        "=r,r",
        [v],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _load_item(
    x_desc,
    w_desc,
    s_desc,
    xs,
    ws,
    ss,
    sched,
    full,
    empty,
    item,
    e,
    row,
    nx,
    tile,
    it,
    NROWS: gl.constexpr,
    BT: gl.constexpr,
    KT: gl.constexpr,
    STAGES: gl.constexpr,
    RW: gl.constexpr,
):
    """The producer's loads of one item, its id into the first stage's sched slot:
    per K step, the block's nx groups of slot rows and 2 RW weight rows
    (codes and scale pairs)."""
    q_l: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    # weight bytes per K step of 64:
    # 2 RW rows of 32 bytes of codes and 4 of scales (4.5 bits per weight)
    WB: gl.constexpr = 2 * RW * 36
    XB: gl.constexpr = x_desc.block_shape[0]
    for k in range(KT):
        s = it % STAGES
        mbarrier.wait(empty.index(s), ((it // STAGES) & 1) ^ 1, pred=it >= STAGES)
        if k == 0:
            sched.index(s).store(gl.full([1], item, gl.int32, q_l))
        for i in gl.static_range(BT // XB):
            mbarrier.expect(
                full.index(s), (i + 1) * (XB * 128) + WB, pred=nx == i + 1
            )  # nx boxes of XB slot rows of 64 BF16 (128 bytes)
        for i in gl.static_range(BT // XB):
            tma.async_load(
                x_desc,
                [row + i * XB, k * 64],
                full.index(s),
                xs.index(s).slice(i * XB, XB),
                pred=i < nx,
            )
        for h in gl.static_range(2):
            if RW == 64:
                chunk = (e * (NROWS // 128) + tile) * KT + k
                tma.async_load(
                    w_desc,
                    [chunk * 128 + h * 64, 0],
                    full.index(s),
                    ws.index(2 * s + h),
                )
                tma.async_load(
                    s_desc, [chunk, h * 128], full.index(s), ss.index(2 * s + h)
                )
            else:
                chunk = (e * (NROWS // 128) + 2 * tile + h) * KT + k
                tma.async_load(
                    w_desc, [chunk * 128, 0], full.index(s), ws.index(2 * s + h)
                )
                tma.async_load(s_desc, [chunk, 0], full.index(s), ss.index(2 * s + h))
        it += 1
    return it


@gluon.jit
def _producer(
    x13_desc,
    w13_desc,
    s13_desc,
    x2_desc,
    w2_desc,
    s2_desc,
    xs,
    ws,
    ss,
    sched,
    full,
    empty,
    binfo_ptr,
    nblocks_ptr,
    MAXB,
    H: gl.constexpr,
    BT: gl.constexpr,
    KT: gl.constexpr,
    STAGES: gl.constexpr,
    RW: gl.constexpr,
    NCONS: gl.constexpr,
):
    """Items 0 .. W13 items - 1 are W13 items (2 RW of the 2 H weight rows),
    the rest W2 items (2 RW of the H rows), from one queue;
    -1 in sched ends the consumers."""
    NWT13: gl.constexpr = H // RW
    NWT2: gl.constexpr = H // (2 * RW)
    XB: gl.constexpr = x13_desc.block_shape[0]
    nblk = gl.load(nblocks_ptr)
    i13 = nblk * NWT13
    items = i13 + nblk * NWT2
    it = 0
    q_l: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    lane = gl.arange(0, 32, q_l)
    qptr = nblocks_ptr + 2 + lane * 0
    item = gl.max(
        gl.where(lane == 0, gl.atomic_add(qptr, 1, mask=lane == 0, sem="relaxed"), 0), 0
    )
    while item < items:
        w13 = item < i13
        j = gl.where(w13, item, item - i13)
        nwt = gl.where(w13, NWT13, NWT2)
        blk = j // nwt
        tile = j % nwt
        e = gl.load(binfo_ptr + blk)
        row = gl.load(binfo_ptr + MAXB + blk)
        nx = (gl.load(binfo_ptr + 2 * MAXB + blk) + XB - 1) // XB
        if w13:
            it = _load_item(
                x13_desc,
                w13_desc,
                s13_desc,
                xs,
                ws,
                ss,
                sched,
                full,
                empty,
                item,
                e,
                row,
                nx,
                tile,
                it,
                2 * H,
                BT,
                KT,
                STAGES,
                RW,
            )
        else:
            # the block's intermediate rows must be stored:
            # wait for every consumer's arrival on each of its W13 items
            cptr = binfo_ptr + 3 * MAXB + blk + lane * 0
            c = gl.max(
                gl.where(
                    lane == 0, gl.atomic_add(cptr, 0, mask=lane == 0, sem="acquire"), 0
                ),
                0,
            )
            while c < NCONS * NWT13:
                c = gl.max(
                    gl.where(
                        lane == 0,
                        gl.atomic_add(cptr, 0, mask=lane == 0, sem="acquire"),
                        0,
                    ),
                    0,
                )
            c2 = gl.atomic_add(
                cptr, 0, sem="acquire"
            )  # every lane acquires, then fences before its TMA loads
            row = row + gl.max(_fence(c2) - c2, 0)
            it = _load_item(
                x2_desc,
                w2_desc,
                s2_desc,
                xs,
                ws,
                ss,
                sched,
                full,
                empty,
                item,
                e,
                row,
                nx,
                tile,
                it,
                H,
                BT,
                KT,
                STAGES,
                RW,
            )
        item = gl.max(
            gl.where(
                lane == 0, gl.atomic_add(qptr, 1, mask=lane == 0, sem="relaxed"), 0
            ),
            0,
        )
    s = it % STAGES
    mbarrier.wait(empty.index(s), ((it // STAGES) & 1) ^ 1, pred=it >= STAGES)
    sched.index(s).store(gl.full([1], -1, gl.int32, q_l))
    mbarrier.arrive(full.index(s))


@gluon.jit
def _consumer(
    xs,
    ws,
    ss,
    sched,
    full,
    empty,
    gs13_ptr,
    gs2_ptr,
    sorted_ptr,
    binfo_ptr,
    nblocks_ptr,
    a_ptr,
    y_ptr,
    MAXB,
    PART: gl.constexpr,
    H: gl.constexpr,
    BT: gl.constexpr,
    G: gl.constexpr,
    KT: gl.constexpr,
    STAGES: gl.constexpr,
    W_LAYOUT: gl.constexpr,
    RW: gl.constexpr,
    NCONS: gl.constexpr,
):
    """W13 items store the intermediate and then count themselves done in binfo row 3
    (release); W2 items store y."""
    NWT13: gl.constexpr = H // RW
    NWT2: gl.constexpr = H // (2 * RW)
    nblk = gl.load(nblocks_ptr)
    i13 = nblk * NWT13
    items = i13 + nblk * NWT2
    it = 0
    q_l: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    lane = gl.arange(0, 128, q_l)
    mbarrier.wait(full.index(0), 0)
    item = gl.max(sched.index(0).load(q_l), 0)
    while (item >= 0) & (item < items):
        if item < i13:
            blk = item // NWT13
            it = _item(
                xs,
                ws,
                ss,
                full,
                empty,
                gs13_ptr,
                sorted_ptr,
                binfo_ptr,
                a_ptr,
                blk,
                item % NWT13,
                it,
                MAXB,
                PART,
                True,
                BT,
                G,
                KT,
                STAGES,
                W_LAYOUT,
                RW,
                NCONS,
            )
            fz = _fence(lane)
            gl.barrier()  # this warp group's stores of the item precede the release
            gl.atomic_add(
                binfo_ptr + 3 * MAXB + blk + lane * 0,
                1,
                mask=(lane == 0) & (fz == lane),
                sem="release",
            )
        else:
            blk = (item - i13) // NWT2
            it = _item(
                xs,
                ws,
                ss,
                full,
                empty,
                gs2_ptr,
                sorted_ptr,
                binfo_ptr,
                y_ptr,
                blk,
                (item - i13) % NWT2,
                it,
                MAXB,
                PART,
                False,
                BT,
                G,
                KT,
                STAGES,
                W_LAYOUT,
                RW,
                NCONS,
            )
        s = it % STAGES
        mbarrier.wait(full.index(s), (it // STAGES) & 1)
        item = gl.max(sched.index(s).load(q_l), 0)


@gluon.jit(do_not_specialize=["MAXB"])
def _moe_fu(
    x13_desc,
    w13_desc,
    s13_desc,
    x2_desc,
    w2_desc,
    s2_desc,
    gs13_ptr,
    gs2_ptr,
    sorted_ptr,
    binfo_ptr,
    nblocks_ptr,
    a_ptr,
    y_ptr,
    MAXB,
    H: gl.constexpr,
    BT: gl.constexpr,
    G: gl.constexpr,
    STAGES: gl.constexpr,
    W_LAYOUT: gl.constexpr,
    CREG: gl.constexpr,
    PREG: gl.constexpr,
    RW: gl.constexpr,
    NCONS: gl.constexpr,
):
    """Both expert GEMMs, persistent:
    NCONS consumer warp groups and one producer warp per CTA."""
    KT: gl.constexpr = H // 64
    xs = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BT, 64], x13_desc.layout)
    ws = gl.allocate_shared_memory(gl.int32, [2 * STAGES, RW, 8], w13_desc.layout)
    ss = gl.allocate_shared_memory(gl.int16, [2 * STAGES, 1, 2 * RW], s13_desc.layout)
    sched = gl.allocate_shared_memory(
        gl.int32, [STAGES, 1], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    full = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(full.index(i), count=1)
        mbarrier.init(empty.index(i), count=NCONS)
    fence_async_shared()
    gl.barrier()
    if NCONS == 4:
        gl.warp_specialize(
            [
                (
                    _consumer,
                    (
                        xs,
                        ws,
                        ss,
                        sched,
                        full,
                        empty,
                        gs13_ptr,
                        gs2_ptr,
                        sorted_ptr,
                        binfo_ptr,
                        nblocks_ptr,
                        a_ptr,
                        y_ptr,
                        MAXB,
                        0,
                        H,
                        BT,
                        G,
                        KT,
                        STAGES,
                        W_LAYOUT,
                        RW,
                        NCONS,
                    ),
                ),
                (
                    _consumer,
                    (
                        xs,
                        ws,
                        ss,
                        sched,
                        full,
                        empty,
                        gs13_ptr,
                        gs2_ptr,
                        sorted_ptr,
                        binfo_ptr,
                        nblocks_ptr,
                        a_ptr,
                        y_ptr,
                        MAXB,
                        1,
                        H,
                        BT,
                        G,
                        KT,
                        STAGES,
                        W_LAYOUT,
                        RW,
                        NCONS,
                    ),
                ),
                (
                    _consumer,
                    (
                        xs,
                        ws,
                        ss,
                        sched,
                        full,
                        empty,
                        gs13_ptr,
                        gs2_ptr,
                        sorted_ptr,
                        binfo_ptr,
                        nblocks_ptr,
                        a_ptr,
                        y_ptr,
                        MAXB,
                        2,
                        H,
                        BT,
                        G,
                        KT,
                        STAGES,
                        W_LAYOUT,
                        RW,
                        NCONS,
                    ),
                ),
                (
                    _consumer,
                    (
                        xs,
                        ws,
                        ss,
                        sched,
                        full,
                        empty,
                        gs13_ptr,
                        gs2_ptr,
                        sorted_ptr,
                        binfo_ptr,
                        nblocks_ptr,
                        a_ptr,
                        y_ptr,
                        MAXB,
                        3,
                        H,
                        BT,
                        G,
                        KT,
                        STAGES,
                        W_LAYOUT,
                        RW,
                        NCONS,
                    ),
                ),
                (
                    _producer,
                    (
                        x13_desc,
                        w13_desc,
                        s13_desc,
                        x2_desc,
                        w2_desc,
                        s2_desc,
                        xs,
                        ws,
                        ss,
                        sched,
                        full,
                        empty,
                        binfo_ptr,
                        nblocks_ptr,
                        MAXB,
                        H,
                        BT,
                        KT,
                        STAGES,
                        RW,
                        NCONS,
                    ),
                ),
            ],
            [4, 4, 4, 1],
            [CREG, CREG, CREG, PREG],
        )
    else:
        gl.warp_specialize(
            [
                (
                    _consumer,
                    (
                        xs,
                        ws,
                        ss,
                        sched,
                        full,
                        empty,
                        gs13_ptr,
                        gs2_ptr,
                        sorted_ptr,
                        binfo_ptr,
                        nblocks_ptr,
                        a_ptr,
                        y_ptr,
                        MAXB,
                        0,
                        H,
                        BT,
                        G,
                        KT,
                        STAGES,
                        W_LAYOUT,
                        RW,
                        NCONS,
                    ),
                ),
                (
                    _consumer,
                    (
                        xs,
                        ws,
                        ss,
                        sched,
                        full,
                        empty,
                        gs13_ptr,
                        gs2_ptr,
                        sorted_ptr,
                        binfo_ptr,
                        nblocks_ptr,
                        a_ptr,
                        y_ptr,
                        MAXB,
                        1,
                        H,
                        BT,
                        G,
                        KT,
                        STAGES,
                        W_LAYOUT,
                        RW,
                        NCONS,
                    ),
                ),
                (
                    _producer,
                    (
                        x13_desc,
                        w13_desc,
                        s13_desc,
                        x2_desc,
                        w2_desc,
                        s2_desc,
                        xs,
                        ws,
                        ss,
                        sched,
                        full,
                        empty,
                        binfo_ptr,
                        nblocks_ptr,
                        MAXB,
                        H,
                        BT,
                        KT,
                        STAGES,
                        RW,
                        NCONS,
                    ),
                ),
            ],
            [4, 1],
            [CREG, PREG],
        )


@functools.lru_cache(maxsize=None)
def _num_sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def experts(x, ids, tw, nw, eps, wfirst, w13, w2, gs13, gs2, lstart, lcount, out):
    """out [T, H] BF16 = sum over each token's local pairs of rms_norm(expert(x))
    * weight, for x [T, H] BF16, ids [T, 8] int32 (global expert ids), tw [T, 8] FP32,
    nw [H] BF16, w13 and w2 the (code words, scale pairs) of
    muse_spark_fused_moe_sm90.packed_shapes, gs13 / gs2 [E] FP32 global scales.
    """
    chunks = -(-x.shape[0] // MAX_TOKENS)
    for i in range(chunks):
        a, b = x.shape[0] * i // chunks, x.shape[0] * (i + 1) // chunks
        _experts(
            x[a:b],
            ids[a:b],
            tw[a:b],
            nw,
            eps,
            wfirst,
            w13,
            w2,
            gs13,
            gs2,
            lstart,
            lcount,
            out[a:b],
        )


def _experts(x, ids, tw, nw, eps, wfirst, w13, w2, gs13, gs2, lstart, lcount, out):
    t = x.shape[0]
    cfg = next(c for bound, c in _TILES if t <= bound)
    bt, rw = cfg["BT"], cfg["RW"]
    pairs = t * TOP_K
    ex = min(lcount, pairs)
    slots = pairs + ex * (G - 1)  # at most this many slots
    nb = ex + slots // bt  # at most this many blocks
    dev = x.device
    sms = _num_sms(dev.index if dev.index is not None else torch.cuda.current_device())
    i32 = functools.partial(torch.empty, dtype=torch.int32, device=dev)
    local = i32(pairs)
    counts = torch.zeros(
        2 * COUNT, dtype=torch.int32, device=dev
    )  # pairs per local expert, then the sort's fill counters
    _route_local[(triton.cdiv(pairs, 1024),)](
        ids, local, counts, lstart, lcount, pairs, COUNT=COUNT, B=1024, num_warps=4
    )
    sorted_pairs, binfo, nblocks = i32(slots), i32(4, nb), i32(4)
    _sort_pairs[(triton.cdiv(pairs, 256),)](
        local,
        counts,
        sorted_pairs,
        binfo,
        nblocks,
        pairs,
        nb,
        COUNT=COUNT,
        BT=bt,
        G=G,
        B=256,
        BB=64,
        num_warps=4,
    )
    xg = torch.empty((slots, H), dtype=torch.bfloat16, device=dev)
    progs = min(16 * sms, slots)
    _gather_rows[(progs,)](
        x, sorted_pairs, nblocks, xg, progs, TOPK=TOP_K, H=H, num_warps=4
    )
    inter = torch.empty((slots, H), dtype=torch.bfloat16, device=dev)
    y = torch.empty((pairs, H), dtype=torch.bfloat16, device=dev)
    x_l = gl.NVMMASharedLayout.get_default_for([bt, 64], gl.bfloat16)
    w_l = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)
    s_l = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=16, rank=2)
    descs = []
    for rows, (words, scale_pairs) in ((xg, w13), (inter, w2)):
        descs += [
            TensorDescriptor.from_tensor(rows, [G, 64], x_l),
            TensorDescriptor.from_tensor(words.view(-1, 8), [rw, 8], w_l),
            TensorDescriptor.from_tensor(scale_pairs.view(-1, 256), [1, 2 * rw], s_l),
        ]
    progs = min(
        sms, nb * (3 * H // (2 * rw))
    )  # items per block: H / RW of W13 and H / (2 RW) of W2
    _moe_fu[(progs,)](
        *descs,
        gs13,
        gs2,
        sorted_pairs,
        binfo,
        nblocks,
        inter,
        y,
        nb,
        H=H,
        BT=bt,
        G=G,
        STAGES=cfg["STAGES"],
        W_LAYOUT=_word_layout(),
        CREG=cfg["CREG"],
        PREG=cfg["PREG"],
        RW=rw,
        NCONS=cfg["NCONS"],
        num_warps=4
    )
    _combine[(t,)](
        y,
        local,
        tw,
        nw,
        out,
        eps,
        H=H,
        TOPK=TOP_K,
        COUNT=COUNT,
        WFIRST=bool(wfirst),
        num_warps=8,
    )


def warm_up(w13, w2, gs13, gs2, lstart, lcount):
    """Compiles every kernel by one pass per configuration on zero rows,
    so that no batch compiles one while serving."""
    dev = gs13.device
    nw = torch.ones(H, dtype=torch.bfloat16, device=dev)
    for bound, _ in _TILES:
        t = min(bound, 2 * _TILES[-2][0]) // 2 + 1
        x = torch.zeros((t, H), dtype=torch.bfloat16, device=dev)
        ids = (
            (lstart + torch.arange(t * TOP_K, device=dev) % lcount)
            .to(torch.int32)
            .view(t, TOP_K)
        )
        tw = torch.full((t, TOP_K), 0.125, dtype=torch.float32, device=dev)
        out = torch.empty((t, H), dtype=torch.bfloat16, device=dev)
        for wfirst in (False, True):
            experts(
                x, ids, tw, nw, 1e-6, wfirst, w13, w2, gs13, gs2, lstart, lcount, out
            )
    torch.cuda.synchronize(dev)
