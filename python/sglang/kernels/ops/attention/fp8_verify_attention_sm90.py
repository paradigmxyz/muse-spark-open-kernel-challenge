# Adapted from tech-cosmos/okc-muse-kernels (muse_attention_decode/submission.py @ 93f783d:
# _gw_verify, _gw_producer_bal, _gw_consumer_bal, _gw_bal, _combine_bal), under the MIT License:
#
# Copyright (c) 2026 Shivam Raj
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Causal speculative-verify attention over a paged FP8 E4M3 KV cache on Hopper.

Every request has the same number of query tokens (``q_len``), already in the
cache, and ``q_len * (num_q_heads // num_kv_heads) == 64`` packed query rows per
KV head, which fill one wgmma M tile exactly (FA3's SM90 FP8 kernels use 192-row
tiles for head dim 64, a third of them useful here).

One Gluon program per (key-tile range, KV head pair). The batch's key tiles are
shared out evenly over ``2 * num_SMs / pairs`` programs, so uneven context lengths
and small batches still fill the GPU in one wave. In each program a producer warp
group gathers the pair's K/V rows through the page table into a shared ring and
converts V to FP16 (exact); one consumer warp group per KV head runs QK^T as FP8
wgmma into FP32, an exact online softmax in FP32 (``ex2.approx``, as FA3), and
P@V with FP16 P (finer than FA3's E4M3 P) into FP32, storing FP32 partials. A
Triton kernel then merges each row's partials in FP32.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.language.extra.cuda import gdc_wait

_HEAD_DIM = 64
_ROWS = 64  # q_len * GQA group: one wgmma M tile per KV head
_BLOCK_N = 64
_STAGES = 3
_PRODUCER_WARPS = 4
_LOG2E = 1.4426950408889634


def _lazy_softmax_asm() -> str:
    """Exact online softmax for one [64, 64] score tile of a consumer warp group.

    In S_L, register j of a thread holds row r + 8 * ((j >> 1) & 1) of its quad.
    Operands: out p[32], m_new[32]; in s[32], m[32] (row maxima), scale[32]. If no
    thread of the warp would raise a row's running maximum by more than 15 binades
    (so every P <= 2^15, FP16-safe), P is exponentiated against the old maxima;
    otherwise the warp takes the usual update (row max over the quad). Exact either way.
    """
    a = ["{", ".reg .f32 q<32>, na, nb, xa, xb, t;", ".reg .pred ok, all;"]
    ra = [j for j in range(32) if not j & 2]
    rb = [j for j in range(32) if j & 2]
    a += [
        f"max.f32 xa, ${64 + ra[0]}, ${64 + ra[1]};",
        f"max.f32 xb, ${64 + rb[0]}, ${64 + rb[1]};",
    ]
    a += [f"max.f32 xa, xa, ${64 + j};" for j in ra[2:]]
    a += [f"max.f32 xb, xb, ${64 + j};" for j in rb[2:]]
    a += [
        "fma.rn.f32 t, xa, $128, 0fC1700000;",
        "setp.le.f32 ok, t, $96;",
        "fma.rn.f32 t, xb, $128, 0fC1700000;",
        "setp.le.and.f32 ok, t, $98, ok;",
        "vote.sync.all.pred all, ok, 0xffffffff;",
        "@all bra LZ_FAST;",
    ]
    for o in (1, 2):
        a += [
            f"shfl.sync.bfly.b32 t, xa, {o}, 0x1f, 0xffffffff;",
            "max.f32 xa, xa, t;",
            f"shfl.sync.bfly.b32 t, xb, {o}, 0x1f, 0xffffffff;",
            "max.f32 xb, xb, t;",
        ]
    a += [
        "mul.f32 xa, xa, $128;",
        "mul.f32 xb, xb, $128;",
        "max.f32 xa, xa, $96;",
        "max.f32 xb, xb, $98;",
        "bra LZ_EXP;",
        "LZ_FAST:",
        "mov.f32 xa, $96;",
        "mov.f32 xb, $98;",
        "LZ_EXP:",
        "neg.f32 na, xa;",
        "neg.f32 nb, xb;",
    ]
    for j in range(32):
        n = "nb" if j & 2 else "na"
        a += [
            f"fma.rn.f32 q{j}, ${64 + j}, $128, {n};",
            f"ex2.approx.ftz.f32 q{j}, q{j};",
        ]
    a += [f"mov.f32 ${j}, q{j};" for j in range(32)]
    a += [f"mov.f32 ${32 + j}, {'xb' if j & 2 else 'xa'};" for j in range(32)] + ["}"]
    return "\n".join(a)


def _rescale_acc_asm() -> str:
    """acc *= alpha per row, skipped when every row of the warp has alpha == 1."""
    a = [
        "{",
        ".reg .pred p, any;",
        "setp.neu.f32 p, $128, 0f3F800000;",
        "setp.neu.or.f32 p, $130, 0f3F800000, p;",
        "vote.sync.any.pred any, p, 0xffffffff;",
    ]
    a += [f"mov.f32 ${j}, ${64 + j};" for j in range(64)] + ["@!any bra LZ_SKIP;"]
    a += [f"mul.f32 ${j}, ${j}, {'$130' if j & 2 else '$128'};" for j in range(64)]
    return "\n".join(a + ["LZ_SKIP:", "}"])


_SOFTMAX_ASM = gl.constexpr(_lazy_softmax_asm())
_SOFTMAX_CON = gl.constexpr(",".join(["=f"] * 64 + ["f"] * 96))
_RESCALE_ASM = gl.constexpr(_rescale_acc_asm())
_RESCALE_CON = gl.constexpr(",".join(["=f"] * 64 + ["f"] * 128))


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit
def _first(a, b):
    return a


@gluon.jit
def _balance(
    seq_ptr,
    p,
    num_progs,
    batch,
    B_PAD: gl.constexpr,
    BN: gl.constexpr,
    NW: gl.constexpr,
):
    """Program p's share [start, end) of the batch's key tiles, and the requests it meets."""
    LY: gl.constexpr = gl.BlockedLayout([max(1, B_PAD // 32)], [32], [NW], [0])
    idx = gl.arange(0, B_PAD, layout=LY)
    seqv = gl.load(seq_ptr + idx, mask=idx < batch, other=0).to(gl.int32)
    tiles = (seqv + (BN - 1)) // BN
    incl = gl.associative_scan(tiles, 0, _add)
    tt = gl.maximum(gl.sum(tiles, 0), 1)
    start = p * tt // num_progs
    end = (p + 1) * tt // num_progs
    b_first = gl.sum((incl <= start).to(gl.int32), 0)
    b_end = gl.sum(((incl - tiles < end) & (idx < batch)).to(gl.int32), 0)
    nseg = gl.where(end > start, b_end - b_first, 0)
    return idx, seqv, tiles, start, end, b_first, nseg


@gluon.jit
def _segment(idx, seqv, tiles, start, end, b, BN: gl.constexpr):
    """Request b's keys [lo, hi) inside tile range [start, end), its tile count and its length."""
    excl = gl.sum(gl.where(idx < b, tiles, 0), 0)
    nb = gl.sum(gl.where(idx == b, tiles, 0), 0)
    sb = gl.sum(gl.where(idx == b, seqv, 0), 0)
    t0 = gl.maximum(start, excl) - excl
    t1 = gl.minimum(end, excl + nb) - excl
    return t0 * BN, gl.minimum(t1 * BN, sb), gl.maximum(t1 - t0, 0), sb


@gluon.jit
def _producer(
    seq_ptr,
    pt_ptr,
    pt_stride,
    kbase,
    vbase,
    k_ring,
    v_ring,
    vh0,
    vh1,
    ready,
    empty,
    p,
    num_progs,
    batch,
    B_PAD: gl.constexpr,
    PAGE: gl.constexpr,
    ROW_W: gl.constexpr,
    BN: gl.constexpr,
    C: gl.constexpr,
    D: gl.constexpr,
    NS: gl.constexpr,
    PW: gl.constexpr,
):
    """Gathers the pair's K/V rows into the ring (cp.async), converting each V tile to FP16 one tile behind."""
    GLY: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [PW, 1], [1, 0])
    VL: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [PW, 1], [1, 0])
    n_g = gl.arange(0, BN, layout=gl.SliceLayout(1, GLY))
    c_g = gl.arange(0, C, layout=gl.SliceLayout(0, GLY))
    idx, seqv, tiles, start, end, b_first, nseg = _balance(
        seq_ptr, p, num_progs, batch, B_PAD, BN, PW
    )
    it = 0
    for sg in range(nseg):
        b = b_first + sg
        lo, hi, ntiles, _ = _segment(idx, seqv, tiles, start, end, b, BN)
        pt_row = pt_ptr + b.to(gl.int64) * pt_stride
        t = gl.maximum(gl.minimum(lo + n_g, hi - 1), 0)
        pg = gl.load(pt_row + t // PAGE)
        for i in range(ntiles + 1):
            if i < ntiles:
                s = (it + i) % NS
                off = ((pg.to(gl.int64) * PAGE + t % PAGE) * ROW_W)[:, None] + c_g[
                    None, :
                ]
                t = gl.maximum(gl.minimum(lo + (i + 1) * BN + n_g, hi - 1), 0)
                pg = gl.load(pt_row + t // PAGE)
                mbarrier.wait(empty.index(s), (((it + i) // NS) & 1) ^ 1)
                cp.async_copy_global_to_shared(k_ring.index(s), kbase + off)
                cp.async_copy_global_to_shared(v_ring.index(s), vbase + off)
            cp.commit_group()
            if i >= 1:
                sj = (it + i - 1) % NS
                cp.wait_group(1)
                gl.barrier()
                vt = v_ring.index(sj)
                vh0.index(sj).store(vt.slice(0, D, 1).load(VL).to(gl.float16))
                vh1.index(sj).store(vt.slice(D, D, 1).load(VL).to(gl.float16))
                fence_async_shared()
                mbarrier.arrive(ready.index(sj))
        it += ntiles


@gluon.jit
def _consumer(
    q_ptr,
    q_s,
    k_ring,
    vh,
    ready,
    empty,
    seq_ptr,
    p,
    num_progs,
    batch,
    num_ids,
    h,
    scale,
    pacc_ptr,
    pml_ptr,
    HEAD: gl.constexpr,
    HQ: gl.constexpr,
    G: gl.constexpr,
    L: gl.constexpr,
    B_PAD: gl.constexpr,
    M: gl.constexpr,
    D: gl.constexpr,
    BN: gl.constexpr,
    NS: gl.constexpr,
    EXACT_MAX: gl.constexpr,
):
    """One KV head's attention over the program's segments; request b's partial goes to id p + b."""
    S_L: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32]
    )
    O_L: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 16]
    )
    P_L: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=O_L, k_width=2)
    QL: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    R_L: gl.constexpr = gl.SliceLayout(1, S_L)
    r = gl.arange(0, M, layout=gl.SliceLayout(1, QL))
    cq = gl.arange(0, D, layout=gl.SliceLayout(0, QL))
    n_s = gl.arange(0, BN, layout=gl.SliceLayout(0, S_L))
    tok_s = gl.arange(0, M, layout=R_L) // G
    idx, seqv, tiles, start, end, b_first, nseg = _balance(
        seq_ptr, p, num_progs, batch, B_PAD, BN, 4
    )
    it = 0
    for sg in range(nseg):
        b = b_first + sg
        lo, hi, ntiles, seq = _segment(idx, seqv, tiles, start, end, b, BN)
        x = gl.load(
            q_ptr
            + (b * L + r // G).to(gl.int64)[:, None] * (HQ * D)
            + ((h + HEAD) * G + r % G)[:, None] * D
            + cq[None, :]
        )
        q_s.store(x)
        fence_async_shared()
        gl.barrier()
        # Query token j sits at position seq - L + j and sees keys up to it (causal inside the block).
        last = seq - L + tok_s
        mask_from = gl.minimum(hi, seq - L + 1)
        m_i = gl.full([M], -1.0e30, gl.float32, layout=R_L)
        acc = gl.zeros([M, D], gl.float32, layout=O_L)
        l8 = gl.sum(gl.reshape(gl.zeros([M, BN], gl.float32, S_L), [M, BN // 8, 8]), 1)
        for i in range(ntiles):
            s = (it + i) % NS
            mbarrier.wait(ready.index(s), ((it + i) // NS) & 1)
            s_tok = warpgroup_mma(
                q_s,
                k_ring.index(s).slice(HEAD * D, D, 1).permute((1, 0)),
                gl.zeros([M, BN], gl.float32, S_L),
                use_acc=False,
                is_async=True,
            )
            sc = warpgroup_mma_wait(0, deps=[s_tok])
            k0 = lo + i * BN
            if k0 + BN > mask_from:
                key = k0 + n_s
                sc = gl.where(
                    (key[None, :] < hi) & (key[None, :] <= last[:, None]),
                    sc,
                    float("-inf"),
                )
            if EXACT_MAX:
                m_new = gl.maximum(m_i, gl.max(sc, 1) * scale)
                pr = gl.exp2(gl.fma(sc, scale, -m_new[:, None]))
            else:
                pr, me = gl.inline_asm_elementwise(
                    _SOFTMAX_ASM,
                    _SOFTMAX_CON,
                    [
                        sc,
                        gl.zeros([M, BN], gl.float32, S_L) + m_i[:, None],
                        gl.zeros([M, BN], gl.float32, S_L) + scale,
                    ],
                    dtype=(gl.float32, gl.float32),
                    is_pure=True,
                    pack=32,
                )
                m_new = gl.reduce(me, 1, _first)
            alpha = gl.exp2(m_i - m_new)
            l8 = l8 * gl.convert_layout(alpha, gl.SliceLayout(1, l8.type.layout))[
                :, None
            ] + gl.sum(gl.reshape(pr, [M, BN // 8, 8]), 1)
            m_i = m_new
            if EXACT_MAX:
                acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, O_L))[:, None]
            else:
                acc = gl.inline_asm_elementwise(
                    _RESCALE_ASM,
                    _RESCALE_CON,
                    [
                        acc,
                        gl.zeros([M, D], gl.float32, O_L)
                        + gl.convert_layout(alpha, gl.SliceLayout(1, O_L))[:, None],
                    ],
                    dtype=gl.float32,
                    is_pure=True,
                    pack=64,
                )
            p16 = gl.convert_layout(pr.to(gl.float16), P_L)
            a_tok = warpgroup_mma(p16, vh.index(s), acc, is_async=True)
            acc, p16 = warpgroup_mma_wait(0, deps=[a_tok, p16])
            mbarrier.arrive(empty.index(s))
        it += ntiles
        l_i = gl.convert_layout(gl.sum(l8, 1), R_L)
        part = (h + HEAD) * num_ids + p + b
        ro = gl.arange(0, M, layout=gl.SliceLayout(1, O_L))
        co = gl.arange(0, D, layout=gl.SliceLayout(0, O_L))
        gl.store(
            pacc_ptr + (part * M + ro).to(gl.int64)[:, None] * D + co[None, :], acc
        )
        rs = gl.arange(0, M, layout=R_L)
        gl.store(pml_ptr + (part * M + rs) * 2, m_i)
        gl.store(pml_ptr + (part * M + rs) * 2 + 1, l_i)


@gluon.jit
def _verify_attn_kernel(
    q_ptr,
    kc_ptr,
    vc_ptr,
    pt_ptr,
    pt_stride,
    seq_ptr,
    batch,
    num_ids,
    pacc_ptr,
    pml_ptr,
    scale,
    HQ: gl.constexpr,
    HKV: gl.constexpr,
    G: gl.constexpr,
    L: gl.constexpr,
    D: gl.constexpr,
    PAGE: gl.constexpr,
    B_PAD: gl.constexpr,
    BN: gl.constexpr,
    NS: gl.constexpr,
    PW: gl.constexpr,
    PREGS: gl.constexpr,
    CREGS: gl.constexpr,
    EXACT_MAX: gl.constexpr,
):
    M: gl.constexpr = L * G
    C: gl.constexpr = 2 * D
    ROW_W: gl.constexpr = HKV * D
    p = gl.program_id(0)
    num_progs = gl.num_programs(0)
    h = gl.program_id(1) * 2
    # The merge kernel may launch now (programmatic dependent launch); it waits for this grid to finish.
    gl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents;",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )
    SH8: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=8, rank=2
    )
    SH16: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=16, rank=2
    )
    VSH: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    SQ: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=64, element_bitwidth=8, rank=2
    )
    k_ring = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, C], SH8)
    v_ring = gl.allocate_shared_memory(gl.float8e4nv, [NS, BN, C], VSH)
    vh0 = gl.allocate_shared_memory(gl.float16, [NS, BN, D], SH16)
    vh1 = gl.allocate_shared_memory(gl.float16, [NS, BN, D], SH16)
    ready = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NS, 1], mbarrier.MBarrierLayout())
    for j in gl.static_range(NS):
        mbarrier.init(ready.index(j), count=1)
        mbarrier.init(empty.index(j), count=2)
    q0 = gl.allocate_shared_memory(gl.float8e4nv, [M, D], SQ)
    q1 = gl.allocate_shared_memory(gl.float8e4nv, [M, D], SQ)
    fence_async_shared()
    gl.barrier()
    gl.warp_specialize(
        [
            (
                _consumer,
                (
                    q_ptr,
                    q0,
                    k_ring,
                    vh0,
                    ready,
                    empty,
                    seq_ptr,
                    p,
                    num_progs,
                    batch,
                    num_ids,
                    h,
                    scale,
                    pacc_ptr,
                    pml_ptr,
                    0,
                    HQ,
                    G,
                    L,
                    B_PAD,
                    M,
                    D,
                    BN,
                    NS,
                    EXACT_MAX,
                ),
            ),
            (
                _consumer,
                (
                    q_ptr,
                    q1,
                    k_ring,
                    vh1,
                    ready,
                    empty,
                    seq_ptr,
                    p,
                    num_progs,
                    batch,
                    num_ids,
                    h,
                    scale,
                    pacc_ptr,
                    pml_ptr,
                    1,
                    HQ,
                    G,
                    L,
                    B_PAD,
                    M,
                    D,
                    BN,
                    NS,
                    EXACT_MAX,
                ),
            ),
            (
                _producer,
                (
                    seq_ptr,
                    pt_ptr,
                    pt_stride,
                    kc_ptr + h * D,
                    vc_ptr + h * D,
                    k_ring,
                    v_ring,
                    vh0,
                    vh1,
                    ready,
                    empty,
                    p,
                    num_progs,
                    batch,
                    B_PAD,
                    PAGE,
                    ROW_W,
                    BN,
                    C,
                    D,
                    NS,
                    PW,
                ),
            ),
        ],
        [4, PW],
        [CREGS, PREGS],
    )


@triton.jit
def _verify_merge_kernel(
    seq_ptr,
    pacc_ptr,
    pml_ptr,
    out_ptr,
    out_stride,
    batch,
    num_progs,
    num_ids,
    HQ: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    B_PAD: tl.constexpr,
    BN: tl.constexpr,
    SB: tl.constexpr,
    HB: tl.constexpr,
):
    """Merges the partials of HB query heads of one token: request b's are at ids p + b for the programs p
    whose tile range meets b's tiles."""
    tok = tl.program_id(0)
    head0 = tl.program_id(1) * HB
    b = tok // L
    h = head0 // G
    d = tl.arange(0, D)
    hb = tl.arange(0, HB)
    idx = tl.arange(0, B_PAD)
    tiles = (
        tl.load(seq_ptr + idx, mask=idx < batch, other=0).to(tl.int32) + (BN - 1)
    ) // BN
    tt = tl.maximum(tl.sum(tiles, 0), 1)
    excl = tl.sum(tl.where(idx < b, tiles, 0), 0)
    incl = excl + tl.sum(tl.where(idx == b, tiles, 0), 0)
    # A superset of the programs p with start(p) < incl, end(p) > excl, end(p) > start(p); tested below.
    p_lo = tl.maximum((excl + 1) * num_progs // tt - 1, 0)
    p_hi = tl.minimum((incl * num_progs) // tt + 1, num_progs - 1)
    gdc_wait()
    row = (h * num_ids + b) * M + (tok % L) * G + head0 % G + hb
    sb = tl.arange(0, SB)
    m_max = tl.full([HB], -1.0e30, tl.float32)
    denom = tl.zeros([HB], tl.float32)
    acc = tl.zeros([HB, D], tl.float32)
    for i in range(p_lo, p_hi + 1, SB):
        pp = i + sb
        st = pp * tt // num_progs
        en = (pp + 1) * tt // num_progs
        ok = ((pp <= p_hi) & (st < incl) & (en > excl) & (en > st))[:, None]
        at = row[None, :] + (pp * M)[:, None]
        m = tl.load(pml_ptr + at * 2, mask=ok, other=-1.0e30)
        lw = tl.load(pml_ptr + at * 2 + 1, mask=ok, other=0.0)
        a = tl.load(
            pacc_ptr + at.to(tl.int64)[:, :, None] * D + d[None, None, :],
            mask=ok[:, :, None],
            other=0.0,
        )
        m_new = tl.maximum(m_max, tl.max(m, 0))
        alpha = tl.exp2(m_max - m_new)
        w = tl.exp2(m - m_new[None, :])
        denom = denom * alpha + tl.sum(w * lw, 0)
        acc = acc * alpha[:, None] + tl.sum(w[:, :, None] * a, 0)
        m_max = m_new
    # Rows with no visible key (CUDA-graph padding) come out as zeros, not NaN.
    o = acc / tl.where(denom > 0.0, denom, 1.0)[:, None]
    tl.store(
        out_ptr + tok * out_stride + (head0 + hb)[:, None] * D + d[None, :],
        o.to(out_ptr.dtype.element_ty),
    )


def num_verify_programs(num_kv_heads: int, device: torch.device) -> int:
    """Attention programs per KV head pair: two per SM."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return 2 * sms // (num_kv_heads // 2)


def verify_workspace(
    max_batch: int, num_kv_heads: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 split partials (accumulators, then max/sum pairs) for up to ``max_batch`` requests."""
    num_ids = num_verify_programs(num_kv_heads, device) + max_batch
    return (
        torch.empty(
            (num_kv_heads, num_ids, _ROWS, _HEAD_DIM),
            dtype=torch.float32,
            device=device,
        ),
        torch.empty(
            (num_kv_heads, num_ids, _ROWS, 2), dtype=torch.float32, device=device
        ),
    )


def supports_fp8_verify_attention(
    *,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    q_len: int,
) -> bool:
    """Static shape/dtype predicate; the caller checks the device (SM90) and the call's causal full attention."""
    return (
        q_dtype == torch.float8_e4m3fn
        and kv_dtype == torch.float8_e4m3fn
        and head_dim == _HEAD_DIM
        and num_kv_heads % 2 == 0
        and num_q_heads % num_kv_heads == 0
        and q_len * (num_q_heads // num_kv_heads) == _ROWS
    )


def fp8_verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    q_len: int,
    softmax_scale: float,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    exact_max: bool = False,
) -> torch.Tensor:
    """Causal attention of each request's last ``q_len`` cached tokens over all its cached keys.

    :param q: ``[batch * q_len, num_q_heads, 64]`` FP8 E4M3, token-major per request.
    :param k_cache: ``[num_pages, page_size, num_kv_heads, 64]`` FP8 E4M3, contiguous; same for ``v_cache``.
    :param page_table: ``[batch, >= max pages]`` int32 page ids.
    :param cache_seqlens: ``[batch]`` int32 cached lengths, including the ``q_len`` new tokens.
    :param out: optional ``[batch * q_len, num_q_heads, 64]`` BF16 output (the last dim contiguous).
    :param workspace: from ``verify_workspace`` for at least ``batch`` requests; allocated per call if absent
                      or smaller (so it must be given under CUDA graph capture).
    :param exact_max: per-tile row max instead of the warp-lazy one; both are exact (for testing).
    """
    batch = page_table.shape[0]
    num_q_heads = q.shape[1]
    num_kv_heads, page_size = k_cache.shape[2], k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    assert (
        q.shape[0] == batch * q_len
        and q.is_contiguous()
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
    )
    assert page_table.stride(1) == 1 and cache_seqlens.dtype == torch.int32
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    num_progs = num_verify_programs(num_kv_heads, q.device)
    if workspace is None or workspace[0].shape[1] < num_progs + batch:
        workspace = verify_workspace(batch, num_kv_heads, q.device)
    pacc, pml = workspace
    num_ids = pacc.shape[1]
    b_pad = max(32, triton.next_power_of_2(batch))
    scale = softmax_scale * _LOG2E
    _verify_attn_kernel[(num_progs, num_kv_heads // 2)](
        q,
        k_cache,
        v_cache,
        page_table,
        page_table.stride(0),
        cache_seqlens,
        batch,
        num_ids,
        pacc,
        pml,
        scale,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        G=group,
        L=q_len,
        D=_HEAD_DIM,
        PAGE=page_size,
        B_PAD=b_pad,
        BN=_BLOCK_N,
        NS=_STAGES,
        PW=_PRODUCER_WARPS,
        PREGS=40,
        CREGS=96,
        EXACT_MAX=exact_max,
        num_warps=4,
        maxnreg=80,
    )
    heads_per_prog = 2
    _verify_merge_kernel[(batch * q_len, num_q_heads // heads_per_prog)](
        cache_seqlens,
        pacc,
        pml,
        out,
        out.stride(0),
        batch,
        num_progs,
        num_ids,
        HQ=num_q_heads,
        G=group,
        L=q_len,
        M=_ROWS,
        D=_HEAD_DIM,
        B_PAD=b_pad,
        BN=_BLOCK_N,
        SB=min(64, triton.next_power_of_2(num_progs // batch + 3)),
        HB=heads_per_prog,
        num_warps=1,
        launch_pdl=True,
    )
    return out
