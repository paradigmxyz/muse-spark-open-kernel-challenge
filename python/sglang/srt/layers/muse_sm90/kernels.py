"""Muse Spark q_len=8 verify attention; FP8 KV/QK/PV, BF16 output.

Derived in part from team bigboateng (MIT):
https://github.com/operatorstack/open-kernel-challenge-solutions
    MIT License

    Copyright (c) 2026 bigboateng

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

"""

import torch
import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon.language.nvidia.ampere import async_copy as gcp, mbarrier as gmbar
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma, warpgroup_mma_wait

from sglang.kernels.jit.utils import nvrtc as _nv
from sglang.srt.layers.muse_sm90.common import RMS_EPS, _PDL_KW

# Launch tables for 8 draft tokens per request, from a sweep on H200 (132 SMs) over verify batches 1..32. A split
# count sets how a request's keys are grouped into partial softmax sums, so changing one changes the rounding of the
# result, not only the speed. verify_hook.py dispatches to these kernels on SM90 only.
SV7_M = (1, 2, 3, 4, 5, 6, 7, 8)  # batches served by the clustered sliding kernel
SV7_CFG = dict(bn=128, split=16, nrb=2)
FUSED_CFG = dict(block_n=64, max_split=8, per_sm=4, big=dict(max_split=4), big_min_batch=32)
FUSED_BATCH = {18: {"max_split": 16}, **{b: {"per_sm": 2} for b in (19, 20, 26, 28, 30)}}  # (swept; see verify_hook.py)
AV_CFG = dict(hpc=2, split=8, stages=4, vst=1, lr=104, cr=168, p_shift=8, qreg=False, eq=0,
              kf=4, lean=0)  # two KV heads per CTA (batches AV_H1_MAX_BATCH + 1 and up; see verify_config)
AV_B1_CFG = dict(hpc=1, split=96, stages=2, vst=2, lr=80, cr=168, mreg=128, p_shift=8, qreg=True, eq=1, kf=1,
                 lean=0)  # batch 1: 96 splits of one KV head, 2 CTAs per SM
AV_SMS = 132  # SMs of the H200 the full-verify split counts were swept on
AV_H1_MAX_BATCH = 7


BN_AV = 128


def _tkw(data):
    """Launch arguments of the verify tree table (`tree`: None builds the kernels without it)."""
    t = data.get("tree")
    return dict(tree_ptr=data["seq_lens"] if t is None else t, TREE=int(t is not None))

_AV_VLOAD = gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [8, 0]],
                                       lane_bases=[[2, 0], [4, 0], [1, 0], [32, 0], [64, 0]],
                                       warp_bases=[[0, 16], [0, 32]], block_bases=[], shape=[BN_AV, 64])

_AV_VT_ALIAS = gl.SharedLinearLayout(offset_bases=[[16, 0], [8, 0], [2, 0], [4, 0], [1, 0], [32, 0], [64, 0], [1, 1],
                                                   [32, 2], [64, 4], [0, 8], [0, 16], [0, 32]])

_AV_RHO = {2: gl.SharedLinearLayout(offset_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [16, 16],
                                                  [2, 32], [4, 64], [8, 0], [1, 0], [32, 0], [64, 0]]),
           1: gl.SharedLinearLayout(offset_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [2, 16],
                                                  [4, 32], [8, 0], [1, 0], [32, 0], [64, 0]])}

@gluon.jit
def _av_rows(pt_row, start, end, tn, kn, BN: gl.constexpr):
    """Page-table rows of tile tn in key order (0 past the end): one load per row, offsets and bounds from the tile
    base. K's and V's copies both use them."""
    base = start + tn * BN
    return gl.load(pt_row + base + kn, mask=kn < end - base, other=0)

@gluon.jit
def _av_issue(start, end, k_cache, v_cache, k_ring, v_ring, kv_full, h0, tn, slot, rk, kn, dq, BN: gl.constexpr,
              HPC: gl.constexpr, D: gl.constexpr, ROW: gl.constexpr, RHO: gl.constexpr):
    """cp.async gather of tile tn (rows rk) into ring slot `slot`: one copy per 16 bytes of the CTA's K and V rows."""
    base = start + tn * BN
    mk = (kn < end - base)[:, None] & (dq[None, :] < HPC * D)
    off = rk.to(gl.int64)[:, None] * ROW + h0 * D + dq[None, :]
    gcp.async_copy_global_to_shared(k_ring.index(slot), k_cache + off, mask=mk)
    gcp.async_copy_global_to_shared(v_ring.index(slot)._reinterpret(gl.float8e4nv, [BN, HPC * D], RHO), v_cache + off,
                                    mask=mk)
    gcp.mbarrier_arrive(kv_full.index(slot), increment_count=False)

@gluon.jit
def _av_ltrans(m, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN: gl.constexpr, STAGES: gl.constexpr,
               VST: gl.constexpr, HPC: gl.constexpr, D: gl.constexpr, VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr):
    """Ring tile m: once landed, its V into the V^T ring (as _av_loader), then release its K/V slot."""
    slot = m % STAGES
    gmbar.wait(kv_full.index(slot), (m // STAGES) & 1)
    j = m % VST
    gmbar.wait(vt_empty.index(j), ((m // VST) & 1) ^ 1)
    for i in gl.static_range(HPC):
        vt_ring.index(j * HPC + i)._reinterpret(gl.float8e4nv, [BN, D], VT_ALIAS).store(
            v_ring.index(slot).slice(i * D, D, dim=1).load(VLOAD))
    fence_async_shared()
    gl.barrier()
    gmbar.arrive(vt_full.index(j))
    gmbar.arrive(kv_empty.index(slot))

@gluon.jit
def _av_loader(pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full, kv_empty, vt_full,
               vt_empty, h0, BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr,
               D: gl.constexpr, ROW: gl.constexpr, VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr, RHO: gl.constexpr):
    """Loader warp group: keeps STAGES tiles of K/V in flight and transposes each landed V tile into the V^T ring."""
    ld: gl.constexpr = gl.BlockedLayout([1, 16], [32 // (HPC * D // 16), HPC * D // 16], [4, 1], [1, 0])
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, ld))
    dq = gl.arange(0, HPC * D, layout=gl.SliceLayout(0, ld))
    for t in range(0, gl.minimum(ntiles, STAGES)):
        rk = _av_rows(pt_row, start, end, t, kn, BN)
        _av_issue(start, end, k_cache, v_cache, k_ring, v_ring, kv_full, h0, t, t, rk, kn, dq, BN, HPC, D, ROW, RHO)
    # The rows of the next tile to issue load one iteration ahead: their DRAM round trip overlaps the waits and
    # the transpose instead of stalling the issue.
    rk_nx = _av_rows(pt_row, start, end, STAGES, kn, BN)
    for t in range(0, ntiles):
        rk = rk_nx
        rk_nx = _av_rows(pt_row, start, end, t + STAGES + 1, kn, BN)
        _av_ltrans(t, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD, VT_ALIAS)
        slot = t % STAGES
        tn = t + STAGES
        if tn < ntiles:
            gmbar.wait(kv_empty.index(slot), (t // STAGES) & 1)
            _av_issue(start, end, k_cache, v_cache, k_ring, v_ring, kv_full, h0, tn, slot, rk, kn, dq, BN, HPC, D,
                      ROW, RHO)

@gluon.jit
def _av_softmax(sc, m, l, scale, shift, base, end, MASK: gl.constexpr, BNS: gl.constexpr, R: gl.constexpr,
                D: gl.constexpr):
    """Online-softmax step on S [R, BNS] (key base + n in column n, valid below `end`): new max and sum, E4M3 P, alpha."""
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BNS, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    if MASK:  # (a runtime branch here crashes ptxas 13)
        sn = gl.arange(0, BNS, layout=gl.SliceLayout(0, mma_s))
        sc = gl.where(((base + sn) < end)[None, :], sc, -float("inf"))
    mn = gl.maximum(m, gl.max(sc, axis=1))
    alpha = gl.exp2((m - mn) * scale)
    p = gl.exp2(sc * scale - (mn * scale - shift)[:, None])
    l = l * alpha + gl.sum(p.to(gl.float32), axis=1)
    # n = 32c + 16h + 8j + 2q + b (the accumulator's column) -> k = 32c + 16h + 4q + 2j + b (the A operand's)
    p8 = gl.reshape(gl.permute(gl.reshape(p.to(gl.float8e4nv), [R, BNS // 32, 2, 2, 4, 2]), [0, 1, 2, 4, 3, 5]),
                    [R, BNS])
    p8 = gl.convert_layout(p8, gl.DotOperandLayout(0, mma_o, 4), assert_trivial=True)
    return mn, l, p8, gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))

@gluon.jit
def _av_kslice(k_ring, slot, hh, x, BNS: gl.constexpr, D: gl.constexpr):
    """K rows x*BNS .. of head hh in ring slot `slot`, as the K-major B operand [D, BNS] of S = Q K^T."""
    return k_ring.index(slot).slice(hh * D, D, dim=1).slice(x * BNS, BNS, dim=0).permute([1, 0])

@gluon.jit
def _av_vslice(vt_ring, j, hh, x, BNS: gl.constexpr, HPC: gl.constexpr):
    """V^T columns x*BNS .. of head hh in V^T slot j, as the K-major B operand [BNS, D] of O += P V."""
    return vt_ring.index(j * HPC + hh).slice(x * BNS, BNS, dim=1).permute([1, 0])

@gluon.jit
def _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, t, m, l, o, sc, scale, shift, start, end,
              hh, NEXT: gl.constexpr, MASK: gl.constexpr, BN: gl.constexpr, R: gl.constexpr, D: gl.constexpr,
              STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr, KF: gl.constexpr):
    """Half-pipelined step: softmax of tile t, then P V of tile t and S of tile t + 1 issued together."""
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    m, l, p8, alpha = _av_softmax(sc, m, l, scale, shift, start + t * BN, end, MASK, BN, R, D)
    o = o * alpha[:, None]
    j = t % VST
    gmbar.wait(vt_full.index(j), (t // VST) & 1)
    t1 = t + 1
    slot = t1 % STAGES
    o_tok = warpgroup_mma(p8, _av_vslice(vt_ring, j, hh, 0, BN, HPC), o, is_async=True)
    if NEXT:
        if KF != 4:  # (kf 4: acquired and fenced a step ahead, with no wgmma in flight)
            gmbar.wait(kv_full.index(slot), (t1 // STAGES) & 1)
        if KF == 1:
            fence_async_shared()  # K landed by cp.async (generic proxy); wgmma reads it (async proxy)
        s_tok = warpgroup_mma(qs, _av_kslice(k_ring, slot, hh, 0, BN, D),
                              gl.zeros([R, BN], gl.float32, layout=mma_s),
                              use_acc=False, is_async=True)
        o, sc = warpgroup_mma_wait(0, deps=[o_tok, s_tok])
        gmbar.arrive(kv_empty.index(slot))
    else:
        o = warpgroup_mma_wait(0, deps=[o_tok])
    gmbar.arrive(vt_empty.index(j))
    return m, l, o, sc

@gluon.jit
def _av_anc(tree_ptr, row, cc):
    """[rows, new keys] mask of a DFlash tree block (verify_hook.tree_table): a row sees itself and its ancestors."""
    amask = gl.load(tree_ptr + row * 2 + 1).to(gl.int32)
    return ((amask[:, None] >> cc[None, :]) & 1) != 0

@gluon.jit
def _av_build_q(qkv_ptr, q_s, b, h, hh, qkv_stride, eps, HQ: gl.constexpr, D: gl.constexpr, L: gl.constexpr):
    """Q of KV head h into q_s[hh] (E4M3 [L x 8 rows, D]): RMSNorm, BF16, E4M3."""
    G: gl.constexpr = HQ // 2
    R: gl.constexpr = L * G
    blk: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    rq = gl.arange(0, R, layout=gl.SliceLayout(1, blk))
    dq = gl.arange(0, D, layout=gl.SliceLayout(0, blk))
    tok = b * L + rq // G
    qrow = qkv_ptr + tok.to(gl.int64)[:, None] * qkv_stride + (h * G + rq % G)[:, None] * D
    qx = gl.load(qrow + dq[None, :]).to(gl.float32)
    qinv = gl.rsqrt(gl.sum(qx * qx, axis=1) / D + eps)
    qn = (qx * qinv[:, None]).to(gl.bfloat16).to(gl.float32)
    q_s.index(hh).store(qn.to(gl.float8e4nv))

@gluon.jit
def _av_lown(qkv_ptr, loc_ptr, k_cache, v_cache, qsm, kn_s, vnt_s, m, l, o, b, h, hh, qkv_stride, scale, shift,
             k_scale, v_scale, eps, HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr,
             BN: gl.constexpr, tree_ptr=None, TREE: gl.constexpr = 0):
    """The block's own keys: normalize, store to the FP8 cache, attend causally."""
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    ROW: gl.constexpr = HKV * D
    NP: gl.constexpr = 32
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    mma_n: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NP, 32])
    nl: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    jn = gl.arange(0, NP, layout=gl.SliceLayout(1, nl))
    dn = gl.arange(0, D, layout=gl.SliceLayout(0, nl))
    jm = jn < L
    m2 = jm[:, None] & (dn[None, :] < D)
    ntok = b * L + jn
    nrow = qkv_ptr + ntok.to(gl.int64)[:, None] * qkv_stride
    kx = gl.load(nrow + (HQ + h) * D + dn[None, :], mask=m2, other=0.0).to(gl.float32)
    kinv = gl.rsqrt(gl.sum(kx * kx, axis=1) / D + eps)
    kn2 = (kx * kinv[:, None]).to(gl.bfloat16).to(gl.float32)
    k8 = (kn2 / k_scale).to(gl.float8e4nv)
    vx = gl.load(nrow + (HQ + HKV + h) * D + dn[None, :], mask=m2, other=0.0).to(gl.float32)
    v8 = (vx / v_scale).to(gl.float8e4nv)
    loc = gl.load(loc_ptr + ntok, mask=jm, other=0).to(gl.int64)
    coff = loc[:, None] * ROW + h * D + dn[None, :]
    gl.store(k_cache + coff, k8, mask=m2)
    gl.store(v_cache + coff, v8, mask=m2)
    kn = kn_s.index(hh)
    vn = vnt_s.index(hh)
    kn.store(k8)
    vn.permute([1, 0]).store(v8)
    fence_async_shared()
    gl.barrier()
    sn = warpgroup_mma(qsm, kn.permute([1, 0]), gl.zeros([R, NP], gl.float32, layout=mma_n), use_acc=False)
    rr = gl.arange(0, R, layout=gl.SliceLayout(1, mma_n))
    cc = gl.arange(0, NP, layout=gl.SliceLayout(0, mma_n))
    okn = (cc[None, :] < L) & (cc[None, :] <= (rr // G)[:, None])
    if TREE:
        okn = _av_anc(tree_ptr, b * L + rr // G, cc)
    sn = gl.where(okn, sn, -float("inf"))
    mq = gl.convert_layout(m, gl.SliceLayout(1, mma_n))
    mn = gl.maximum(mq, gl.max(sn, axis=1))
    alpha = gl.exp2((mq - mn) * scale)
    p = gl.exp2(sn * scale - (mn * scale - shift)[:, None])
    l = l * gl.convert_layout(alpha, gl.SliceLayout(1, mma_s)) + gl.convert_layout(gl.sum(p, axis=1),
                                                                                   gl.SliceLayout(1, mma_s))
    o = o * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
    p8 = gl.convert_layout(p.to(gl.float8e4nv), gl.DotOperandLayout(0, mma_o, 4))
    o = warpgroup_mma(p8, vn.permute([1, 0]), o)
    return gl.convert_layout(mn, gl.SliceLayout(1, mma_s)), l, o

@gluon.jit
def _av_loop(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, m, l, o, scale, shift, start, end,
             tb, ntu, hh, BN: gl.constexpr, R: gl.constexpr, D: gl.constexpr, STAGES: gl.constexpr,
             VST: gl.constexpr, HPC: gl.constexpr, KF: gl.constexpr):
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    s0 = tb % STAGES
    gmbar.wait(kv_full.index(s0), (tb // STAGES) & 1)
    if KF == 4 and ntu > 1:
        gmbar.wait(kv_full.index((tb + 1) % STAGES), ((tb + 1) // STAGES) & 1)
    if KF == 1 or KF == 4:
        fence_async_shared()
    sc = warpgroup_mma(qs, _av_kslice(k_ring, s0, hh, 0, BN, D), gl.zeros([R, BN], gl.float32, layout=mma_s),
                       use_acc=False)
    gmbar.arrive(kv_empty.index(s0))
    if ntu == 1:
        m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, tb, m, l, o, sc,
                                scale, shift, start, end, hh, False, True, BN, R, D, STAGES, VST, HPC, KF)
    else:
        m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, tb, m, l, o, sc,
                                scale, shift, start, end, hh, True, False, BN, R, D, STAGES, VST, HPC, KF)
        if KF == 4 and ntu > 2:
            gmbar.wait(kv_full.index((tb + 2) % STAGES), ((tb + 2) // STAGES) & 1)
            fence_async_shared()
        for t in range(tb + 1, tb + ntu - 1):
            m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, t, m, l, o, sc,
                                    scale, shift, start, end, hh, True, False, BN, R, D, STAGES, VST, HPC, KF)
            if KF == 4 and t + 2 < tb + ntu:
                gmbar.wait(kv_full.index((t + 2) % STAGES), ((t + 2) // STAGES) & 1)
                fence_async_shared()
        m, l, o, sc = _av_hstep(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, tb + ntu - 1, m, l, o,
                                sc, scale, shift, start, end, hh, False, True, BN, R, D, STAGES, VST, HPC, KF)
    return m, l, o


@gluon.jit
def _av_store(part_o, part_ml, pbase, m, l, o, scale, R: gl.constexpr, D: gl.constexpr,
              mma_s: gl.constexpr, mma_o: gl.constexpr):
    ro = gl.arange(0, R, layout=gl.SliceLayout(1, mma_o))
    do = gl.arange(0, D, layout=gl.SliceLayout(0, mma_o))
    gl.store(part_o + (pbase + ro[:, None]) * D + do[None, :], o)
    r2 = gl.arange(0, R, layout=gl.SliceLayout(1, mma_s))
    gl.store(part_ml + (pbase + r2) * 2, m * scale)
    gl.store(part_ml + (pbase + r2) * 2 + 1, l)

@gluon.jit
def _av_consumer(qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
                 kn_s, vnt_s, part_o, part_ml, b, s, h, hh, start, end, ntiles, qkv_stride, scale, shift, k_scale,
                 v_scale, eps, HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr,
                 NPT: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr,
                 QREG: gl.constexpr, EQ: gl.constexpr, KF: gl.constexpr, tree_ptr=None, TREE: gl.constexpr = 0):
    """Consumer warp group of head h (hh in the CTA) over every tile of the split: online softmax, then its partial."""
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    if EQ:  # eq=1: this warp group waits for the projection and builds its head's Q (the loader never waits)
        gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
        _av_build_q(qkv_ptr, q_s, b, h, hh, qkv_stride, eps, HQ, D, L)
        fence_async_shared()
        gl.barrier()
    qsm = q_s.index(hh)
    qs = qsm.load(gl.DotOperandLayout(0, mma_s, 4)) if QREG else qsm
    m = gl.full([R], -float("inf"), gl.float32, layout=gl.SliceLayout(1, mma_s))
    l = gl.zeros([R], gl.float32, layout=gl.SliceLayout(1, mma_s))
    o = gl.zeros([R, D], gl.float32, layout=mma_o)
    if ntiles > 0:
        m, l, o = _av_loop(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, m, l, o, scale, shift, start,
                           end, 0, ntiles, hh, BN, R, D, STAGES, VST, HPC, KF)
    if s == 0:
        m, l, o = _av_lown(qkv_ptr, loc_ptr, k_cache, v_cache, qsm, kn_s, vnt_s, m, l, o, b, h, hh, qkv_stride,
                           scale, shift, k_scale, v_scale, eps, HQ, HKV, D, L, BN, tree_ptr, TREE)
    pbase = ((b * HKV + h) * NPT + s) * R
    _av_store(part_o, part_ml, pbase, m, l, o, scale, R, D, mma_s, mma_o)
    return ntiles  # the default partition must yield a value

@gluon.jit
def _av_buffers(HPC: gl.constexpr, R: gl.constexpr, D: gl.constexpr, NP: gl.constexpr,
                STAGES: gl.constexpr, BN: gl.constexpr, VST: gl.constexpr):
    k_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
    vt_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
    vn_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=NP, element_bitwidth=8, rank=2)
    q_s = gl.allocate_shared_memory(gl.float8e4nv, [HPC, R, D], k_sl)
    kn_s = gl.allocate_shared_memory(gl.float8e4nv, [HPC, NP, D], k_sl)
    vnt_s = gl.allocate_shared_memory(gl.float8e4nv, [HPC, D, NP], vn_sl)
    ring_sl: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=HPC * D, element_bitwidth=8, rank=2)
    k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, HPC * D], ring_sl)
    v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, HPC * D], ring_sl)
    vt_ring = gl.allocate_shared_memory(gl.float8e4nv, [VST * HPC, D, BN], vt_sl)
    return q_s, kn_s, vnt_s, k_ring, v_ring, vt_ring

@gluon.jit
def _av_barriers(STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr):
    kv_full = gmbar.allocate_mbarrier(batch=STAGES)
    kv_empty = gmbar.allocate_mbarrier(batch=STAGES)
    vt_full = gmbar.allocate_mbarrier(batch=VST)
    vt_empty = gmbar.allocate_mbarrier(batch=VST)
    for i in gl.static_range(STAGES):
        gmbar.init(kv_full.index(i), count=128)
        gmbar.init(kv_empty.index(i), count=HPC + 1)
    for i in gl.static_range(VST):
        gmbar.init(vt_full.index(i), count=1)
        gmbar.init(vt_empty.index(i), count=HPC)
    fence_async_shared()
    gl.barrier()
    return kv_full, kv_empty, vt_full, vt_empty

@gluon.jit
def _av_verify_kernel(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr, part_o, part_ml,
                      qkv_stride, pt_stride, sm_scale, eps, shift,
                      HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr,
                      NSPLIT: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr,
                      HPC: gl.constexpr, LR: gl.constexpr, CR: gl.constexpr, VLOAD: gl.constexpr,
                      VT_ALIAS: gl.constexpr, QREG: gl.constexpr, EQ: gl.constexpr, KF: gl.constexpr,
                      RHO: gl.constexpr = None, TRIG: gl.constexpr = 0, tree_ptr=None, TREE: gl.constexpr = 0):
    """Full verify, split kernel: one CTA per (request, block of HPC KV heads, split) attends its split's key tiles."""
    # PDL: TRIG 1 lets the merge launch when the splits end (it then starts about 2 us sooner than when it is parked
    # behind this grid from the start); TRIG 0 lets it launch now (its own wait covers this grid)
    if not TRIG:
        gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                                  is_pure=False, pack=1)
    if not EQ:  # (eq=1: the consumers wait, the loader starts at once)
        gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False,
                                  pack=1)
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    ROW: gl.constexpr = HKV * D
    NP: gl.constexpr = 32
    NPT: gl.constexpr = NSPLIT
    LOG2E_C: gl.constexpr = 1.4426950408889634
    b = gl.program_id(0)
    hg = gl.program_id(1)
    s = gl.program_id(2)
    h0 = hg * HPC
    seq = gl.load(seq_ptr + b)
    k_scale = gl.load(ks_ptr)
    v_scale = gl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E_C
    lo = seq * 0  # full layers attend from key 0
    chunk = gl.cdiv(gl.cdiv(seq - lo, NSPLIT), BN) * BN
    start = lo + s * chunk
    end = gl.minimum(start + chunk, seq)
    ntiles = gl.maximum(gl.cdiv(end - start, BN), 0)

    blk: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    q_s, kn_s, vnt_s, k_ring, v_ring, vt_ring = _av_buffers(HPC, R, D, NP, STAGES, BN, VST)

    rq = gl.arange(0, R, layout=gl.SliceLayout(1, blk))
    dq = gl.arange(0, D, layout=gl.SliceLayout(0, blk))
    tok = b * L + rq // G
    qrow = qkv_ptr + tok.to(gl.int64)[:, None] * qkv_stride
    for i in gl.static_range(HPC * (1 - EQ)):
        qx = gl.load(qrow + ((h0 + i) * G + rq % G)[:, None] * D + dq[None, :]).to(gl.float32)
        qinv = gl.rsqrt(gl.sum(qx * qx, axis=1) / D + eps)
        qn = (qx * qinv[:, None]).to(gl.bfloat16).to(gl.float32)
        q_s.index(i).store(qn.to(gl.float8e4nv))
    kv_full, kv_empty, vt_full, vt_empty = _av_barriers(STAGES, VST, HPC)
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    # (partition argument tuples are written out: Gluon cannot keep the constexpr layouts in a tuple variable)
    if HPC == 2:
        gl.warp_specialize([
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0, 0, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, tree_ptr, TREE)),
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0 + 1, 1, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale,
            eps, HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, tree_ptr, TREE)),
            (_av_loader, (
            pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full, kv_empty, vt_full,
            vt_empty, h0, BN, STAGES, VST, HPC, D, ROW, VLOAD, VT_ALIAS, RHO))], [4, 4], [CR, LR])
    else:
        gl.warp_specialize([
            (_av_consumer, (
            qkv_ptr, loc_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s, kn_s,
            vnt_s, part_o, part_ml, b, s, h0, 0, start, end, ntiles, qkv_stride, scale, shift, k_scale, v_scale, eps,
            HQ, HKV, D, L, NPT, BN, STAGES, VST, HPC, QREG, EQ, KF, tree_ptr, TREE)),
            (_av_loader, (
            pt_row, start, ntiles, end, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full, kv_empty, vt_full,
            vt_empty, h0, BN, STAGES, VST, HPC, D, ROW, VLOAD, VT_ALIAS, RHO))], [4], [LR])

@triton.jit
def _av_merge_gate(part_o, part_ml, qkv_ptr, vs_ptr, out_ptr, qkv_stride, eps, HQ: tl.constexpr, HKV: tl.constexpr,
                   D: tl.constexpr, L: tl.constexpr, NPT: tl.constexpr, NPT2: tl.constexpr, USE_PDL: tl.constexpr):
    """Program (token, KV head, query head g) merges its row of every split exactly, then RMSNorm x sigmoid(gate)."""
    if USE_PDL:  # let the next kernel launch now (its own wait covers this grid), then wait for the splits
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    tok = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.program_id(2)
    G: tl.constexpr = HQ // HKV
    R: tl.constexpr = L * G
    b = tok // L
    r = (tok % L) * G + g
    k = tl.arange(0, NPT2)
    km = k < NPT
    idx = ((b * HKV + h) * NPT + k) * R + r
    ms = tl.load(part_ml + idx * 2, mask=km, other=-float("inf"))
    ls = tl.load(part_ml + idx * 2 + 1, mask=km, other=0.0)
    mx = tl.max(ms, axis=0)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    w = tl.exp2(ms - mx)
    d = tl.arange(0, D)
    o = tl.load(part_o + idx[:, None] * D + d[None, :], mask=km[:, None], other=0.0)
    acc = tl.sum(o * w[:, None], axis=0) / tl.sum(w * ls, axis=0) * tl.load(vs_ptr)
    acc = acc.to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, axis=0) / D + eps)
    qh = h * G + g
    gate = tl.load(qkv_ptr + tok.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + qh * D + d).to(tl.float32)
    acc = acc * tl.sigmoid(gate)
    tl.store(out_ptr + (tok.to(tl.int64) * HQ + qh) * D + d, acc.to(tl.bfloat16))

@gluon.jit
def _av_lloader(pt_ptr, pt_stride, seq_ptr, b0, lt0, NT, nunits, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full,
                kv_empty, vt_full, vt_empty, BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr,
                HPC: gl.constexpr, D: gl.constexpr, ROW: gl.constexpr, VLOAD: gl.constexpr, VT_ALIAS: gl.constexpr,
                RHO: gl.constexpr):
    """_av_loader over the CTA's units: ring tile n is issued after tile n - STAGES is transposed and released."""
    ld: gl.constexpr = gl.BlockedLayout([1, 16], [32 // (HPC * D // 16), HPC * D // 16], [4, 1], [1, 0])
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, ld))
    dq = gl.arange(0, HPC * D, layout=gl.SliceLayout(0, ld))
    n = NT * 0
    for u in range(0, nunits):
        b = b0 + u
        lo = lt0 - lt0 * gl.minimum(u, 1)  # (the first unit may start mid-request)
        seq = gl.load(seq_ptr + b)
        ntu = gl.minimum(gl.cdiv(seq, BN) - lo, NT - n)
        start = lo * BN
        pt_row = pt_ptr + b.to(gl.int64) * pt_stride
        rk = _av_rows(pt_row, start, seq, 0, kn, BN)
        for t in range(0, ntu):
            rk_nx = _av_rows(pt_row, start, seq, t + 1, kn, BN)
            if n >= STAGES:
                _av_ltrans(n - STAGES, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D,
                           VLOAD, VT_ALIAS)
                gmbar.wait(kv_empty.index(n % STAGES), ((n - STAGES) // STAGES) & 1)
            _av_issue(start, seq, k_cache, v_cache, k_ring, v_ring, kv_full, 0, t, n % STAGES, rk, kn, dq, BN, HPC, D,
                      ROW, RHO)
            rk = rk_nx
            n = n + 1
    for m in range(gl.maximum(n - STAGES, 0), n):
        _av_ltrans(m, v_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, VLOAD, VT_ALIAS)

@gluon.jit
def _av_lconsumer(qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty,
                  q_s, kn_s, vnt_s, part_o, part_ml, p, h, hh, b0, lt0, NT, nunits, qkv_stride, scale, shift, k_scale,
                  v_scale, eps, HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr,
                  BN: gl.constexpr, STAGES: gl.constexpr, VST: gl.constexpr, HPC: gl.constexpr, KF: gl.constexpr,
                  tree_ptr=None, TREE: gl.constexpr = 0):
    """Consumer warp group of head h over the CTA's units: per unit its request's Q and the half-pipelined tile loop."""
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 32])
    qsm = q_s.index(hh)
    tb = NT * 0
    for u in range(0, nunits):
        b = b0 + u
        lo = lt0 - lt0 * gl.minimum(u, 1)  # (the first unit may start mid-request)
        seq = gl.load(seq_ptr + b)
        ntu = gl.minimum(gl.cdiv(seq, BN) - lo, NT - tb)
        end = seq
        start = (lo - tb) * BN  # ring tile t holds keys start + t * BN ..
        _av_build_q(qkv_ptr, q_s, b, h, hh, qkv_stride, eps, HQ, D, L)
        fence_async_shared()
        gl.barrier()
        qs = qsm.load(gl.DotOperandLayout(0, mma_s, 4))
        m = gl.full([R], -float("inf"), gl.float32, layout=gl.SliceLayout(1, mma_s))
        l = gl.zeros([R], gl.float32, layout=gl.SliceLayout(1, mma_s))
        o = gl.zeros([R, D], gl.float32, layout=mma_o)
        m, l, o = _av_loop(qs, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, m, l, o, scale, shift, start,
                           end, tb, ntu, hh, BN, R, D, STAGES, VST, HPC, KF)
        if lo == 0:
            m, l, o = _av_lown(qkv_ptr, loc_ptr, k_cache, v_cache, qsm, kn_s, vnt_s, m, l, o, b, h, hh, qkv_stride,
                               scale, shift, k_scale, v_scale, eps, HQ, HKV, D, L, BN, tree_ptr, TREE)
        pbase = ((p + b) * HKV + h) * R
        _av_store(part_o, part_ml, pbase, m, l, o, scale, R, D, mma_s, mma_o)
        tb = tb + ntu
    return nunits  # the default partition must yield a value

@gluon.jit
def _av_lean_kernel(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr, part_o, part_ml, batch,
                    qkv_stride, pt_stride, sm_scale, eps, shift, P, HQ: gl.constexpr, HKV: gl.constexpr,
                    D: gl.constexpr, L: gl.constexpr, BP: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr,
                    VST: gl.constexpr, LR: gl.constexpr, CR: gl.constexpr, VLOAD: gl.constexpr,
                    VT_ALIAS: gl.constexpr, KF: gl.constexpr, RHO: gl.constexpr = None, tree_ptr=None,
                    TREE: gl.constexpr = 0):
    """Full verify over P balanced CTAs (lean=P); both KV heads per CTA (whole 128-byte cache rows)."""
    # PDL: let the merge launch now (its own wait covers this grid), then wait for the projection
    gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                              is_pure=False, pack=1)
    gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False,
                              pack=1)
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G
    ROW: gl.constexpr = HKV * D
    NP: gl.constexpr = 32
    HPC: gl.constexpr = 2
    LOG2E_C: gl.constexpr = 1.4426950408889634
    p = gl.program_id(0)
    k_scale = gl.load(ks_ptr)
    v_scale = gl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E_C
    # The CTA's tile range and the request / tile it starts at, from the requests' tile counts. Scalar loads and
    # adds, not tensor reductions: ptxas must see these as uniform, or the ring arithmetic of every partition leaves
    # the uniform datapath (R2UR, convergence barriers: +13% per tile).
    total = p * 0
    for i in gl.static_range(BP):
        total = total + gl.cdiv(gl.load(seq_ptr + i, mask=i < batch, other=0), BN)
    pe = gl.minimum(P, total)
    g0 = gl.minimum((p * total) // pe, total)  # (CTAs from pe on: g0 = g1 = total, no units)
    g1 = gl.minimum(((p + 1) * total) // pe, total)
    nt = g1 - g0
    cend = p * 0
    b0 = p * 0
    c0 = p * 0
    b1 = p * 0
    for i in gl.static_range(BP):
        ni = gl.cdiv(gl.load(seq_ptr + i, mask=i < batch, other=0), BN)
        cend = cend + ni
        d0 = ((cend <= g0) & (i < batch)).to(gl.int32)
        b0 = b0 + d0
        c0 = c0 + ni * d0
        b1 = b1 + ((cend <= g1 - 1) & (i < batch)).to(gl.int32)
    lt0 = g0 - c0
    nunits = b1 - b0 + 1  # (0 when nt = 0)

    q_s, kn_s, vnt_s, k_ring, v_ring, vt_ring = _av_buffers(HPC, R, D, NP, STAGES, BN, VST)
    kv_full, kv_empty, vt_full, vt_empty = _av_barriers(STAGES, VST, HPC)
    gl.warp_specialize([
        (_av_lconsumer, (
        qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
        kn_s, vnt_s, part_o, part_ml, p, 0, 0, b0, lt0, nt, nunits, qkv_stride, scale, shift, k_scale, v_scale, eps,
        HQ, HKV, D, L, BN, STAGES, VST, HPC, KF, tree_ptr, TREE)),
        (_av_lconsumer, (
        qkv_ptr, loc_ptr, seq_ptr, k_cache, v_cache, k_ring, vt_ring, kv_full, kv_empty, vt_full, vt_empty, q_s,
        kn_s, vnt_s, part_o, part_ml, p, 1, 1, b0, lt0, nt, nunits, qkv_stride, scale, shift, k_scale, v_scale, eps,
        HQ, HKV, D, L, BN, STAGES, VST, HPC, KF, tree_ptr, TREE)),
        (_av_lloader, (
        pt_ptr, pt_stride, seq_ptr, b0, lt0, nt, nunits, k_cache, v_cache, k_ring, v_ring, vt_ring, kv_full,
        kv_empty, vt_full, vt_empty, BN, STAGES, VST, HPC, D, ROW, VLOAD, VT_ALIAS, RHO))],
        [4, 4], [CR, LR])

@triton.jit
def _av_lmerge_gate(part_o, part_ml, qkv_ptr, vs_ptr, seq_ptr, out_ptr, qkv_stride, eps, batch, P, HQ: tl.constexpr,
                HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, BP: tl.constexpr, BN: tl.constexpr,
                NK: tl.constexpr, USE_PDL: tl.constexpr):
    """_av_merge_gate for lean=P: program (token, KV head) merges its G query heads' rows of request b's partials."""
    if USE_PDL:  # let the next kernel launch now (its own wait covers this grid)
        tl.extra.cuda.gdc_launch_dependents()
    tok = tl.program_id(0)
    h = tl.program_id(1)
    G: tl.constexpr = HQ // HKV
    R: tl.constexpr = L * G
    b = tok // L
    r0 = (tok % L) * G
    i = tl.arange(0, BP)
    nt = tl.cdiv(tl.load(seq_ptr + i, mask=i < batch, other=0), BN)
    total = tl.sum(nt, axis=0)
    pe = tl.minimum(P, total)
    cb = tl.sum(tl.where(i < b, nt, 0), axis=0)
    ntb = tl.sum(tl.where(i == b, nt, 0), axis=0)
    pf = ((cb + 1) * pe - 1) // total
    n = ((cb + ntb) * pe - 1) // total - pf + 1
    if USE_PDL:  # wait for the splits
        tl.extra.cuda.gdc_wait()
    g = tl.arange(0, G)
    d = tl.arange(0, D)
    mx = tl.full([G], -float("inf"), tl.float32)
    den = tl.zeros([G], tl.float32)
    acc = tl.zeros([G, D], tl.float32)
    for k0 in range(0, n, NK):
        k = k0 + tl.arange(0, NK)
        km = k < n
        idx = (((pf + b + k) * HKV + h) * R + r0)[:, None] + g[None, :]
        ms = tl.load(part_ml + idx * 2, mask=km[:, None], other=-float("inf"))
        ls = tl.load(part_ml + idx * 2 + 1, mask=km[:, None], other=0.0)
        mn = tl.maximum(mx, tl.max(ms, axis=0))
        mn = tl.where(mn == -float("inf"), 0.0, mn)
        c = tl.exp2(mx - mn)
        w = tl.exp2(ms - mn[None, :])
        o = tl.load(part_o + idx[:, :, None] * D + d[None, None, :], mask=km[:, None, None], other=0.0)
        acc = acc * c[:, None] + tl.sum(o * w[:, :, None], axis=0)
        den = den * c + tl.sum(w * ls, axis=0)
        mx = mn
    acc = acc / den[:, None] * tl.load(vs_ptr)
    acc = acc.to(tl.bfloat16).to(tl.float32)
    acc = acc * tl.rsqrt(tl.sum(acc * acc, axis=1) / D + eps)[:, None]
    qh = h * G + g
    gate = tl.load(qkv_ptr + tok.to(tl.int64) * qkv_stride + (HQ + 2 * HKV) * D + qh[:, None] * D + d[None, :])
    acc = acc * tl.sigmoid(gate.to(tl.float32))
    tl.store(out_ptr + (tok.to(tl.int64) * HQ + qh[:, None]) * D + d[None, :], acc.to(tl.bfloat16))

def verify_config(batch):
    """Full-verify schedule of a batch: per-request splits, or past AV_H1_MAX_BATCH the balanced lean schedule."""
    if batch <= AV_H1_MAX_BATCH:  # (trig from 3 requests: 1 and 2 measured neutral or worse)
        return {**AV_B1_CFG, "split": max(1, AV_SMS * 2 // (2 * batch)), "trig": int(batch >= 3)}
    return {**AV_CFG, "lean": AV_SMS}

def verify_attention(data, cfg, qkv, tokens, fc):
    """Full verify: store FP8 KV, attend, merge, normalize and gate."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    hpc = fc["hpc"]
    # kf 4 holds K of tiles t+1 and t+2 while step t runs: the ring needs a third slot for the loader
    assert fc["kf"] in (0, 1, 4) and (fc["kf"] != 4 or fc["stages"] >= 3), (fc["kf"], fc["stages"])
    page_table = data["page_table"]
    rows = length * (hq // hkv)
    nsplit, lean = fc["split"], fc["lean"]
    if lean:  # (hpc 2)
        part_o = torch.empty(((lean + batch) * hkv, rows, d), dtype=torch.float32, device=qkv.device)
        part_ml = torch.empty(((lean + batch) * hkv, rows, 2), dtype=torch.float32, device=qkv.device)
        out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
        bp = triton.next_power_of_2(batch)
        _av_lean_kernel[(lean,)](
            qkv, data["cache_loc"], data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"], page_table,
            data["seq_lens"], part_o, part_ml, batch, qkv.stride(0), page_table.stride(0),
            cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS, float(fc["p_shift"]), lean, HQ=hq, HKV=hkv, D=d,
            L=length, BP=bp, BN=BN_AV, STAGES=fc["stages"], VST=fc["vst"], LR=fc["lr"], CR=fc["cr"], VLOAD=_AV_VLOAD,
            VT_ALIAS=_AV_VT_ALIAS, KF=fc["kf"], RHO=_AV_RHO[2], num_warps=4,
            maxnreg=min(fc["cr"], (65536 // (32 * 12)) // 8 * 8),
            launch_pdl=True, **_tkw(data))
        _av_lmerge_gate[(tokens, hkv)](part_o, part_ml, qkv, data["v_scale"], data["seq_lens"], out, qkv.stride(0),
                                       RMS_EPS, batch, lean, HQ=hq, HKV=hkv, D=d, L=length, BP=bp, BN=BN_AV, NK=16,
                                       num_warps=4, **_PDL_KW)
        return out.view(batch, length, hq * d)
    part_o = torch.empty((batch * hkv, nsplit, rows, d), dtype=torch.float32, device=qkv.device)
    part_ml = torch.empty((batch * hkv, nsplit, rows, 2), dtype=torch.float32, device=qkv.device)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    nw = 4 + 4 * hpc
    maxnreg = fc.get("mreg") or min(fc["cr"], (65536 // (32 * nw)) // 8 * 8)  # mreg: the launch cap (2 CTAs / SM)
    _av_verify_kernel[(batch, hkv // hpc, nsplit)](
        qkv, data["cache_loc"], data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"], page_table,
        data["seq_lens"], part_o, part_ml, qkv.stride(0),
        page_table.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS, float(fc["p_shift"]),
        HQ=hq, HKV=hkv, D=d, L=length, NSPLIT=nsplit, BN=BN_AV, STAGES=fc["stages"], VST=fc["vst"], HPC=hpc,
        LR=fc["lr"], CR=fc["cr"], VLOAD=_AV_VLOAD, VT_ALIAS=_AV_VT_ALIAS, QREG=fc["qreg"], EQ=int(fc["eq"]),
        KF=fc["kf"], RHO=_AV_RHO[hpc], TRIG=int(fc.get("trig", 0)), num_warps=4,
        maxnreg=maxnreg, launch_pdl=True, **_tkw(data))
    _av_merge_gate[(tokens, hkv, hq // hkv)](part_o, part_ml, qkv, data["v_scale"], out, qkv.stride(0), RMS_EPS,
                                             HQ=hq, HKV=hkv, D=d, L=length, NPT=nsplit,
                                             NPT2=triton.next_power_of_2(nsplit), num_warps=4, **_PDL_KW)
    return out.view(batch, length, hq * d)

@gluon.jit
def _sb_pdl(t, LAUNCH: gl.constexpr):
    if LAUNCH:
        r = gl.inline_asm_elementwise("griddepcontrol.launch_dependents;\n\tmov.u32 $0, 0;", "=r,r", [t],
                                      dtype=gl.int32, is_pure=False, pack=1)
    else:
        r = gl.inline_asm_elementwise("griddepcontrol.wait;\n\tmov.u32 $0, 0;", "=r,r", [t], dtype=gl.int32,
                                      is_pure=False, pack=1)
    return gl.max(r, axis=0)

@gluon.jit
def _sb_cl(t, OP: gl.constexpr):
    """Cluster barrier wait (OP 1, the one step its callers use), every thread. Returns 0 (to thread a dependency
    into later addresses)."""
    gl.static_assert(OP == 1)
    r = gl.inline_asm_elementwise("barrier.cluster.wait.aligned;\n\tmov.u32 $0, 0;", "=r,r", [t],
                                  dtype=gl.int32, is_pure=False, pack=1)
    return gl.max(r, axis=0)

@gluon.jit
def _sb_cm_ld(off):
    """FP32 at byte offset `off` of this CTA's dynamic shared memory."""
    return gl.inline_asm_elementwise(
        "{\n\t.reg .b32 %cma;\n\tmov.u32 %cma, global_smem;\n\tadd.u32 %cma, %cma, $1;\n\t"
        "ld.shared.f32 $0, [%cma];\n\t}", "=f,r", [off], dtype=gl.float32, is_pure=False, pack=1)

@gluon.jit
def _sb_cm_init(t, bar, nbytes):
    """Thread 0 initializes this CTA's mbarrier at byte offset `bar` of the dynamic shared memory."""
    r = gl.inline_asm_elementwise(
        "{\n\t.reg .pred %cmp;\n\t.reg .b32 %cma, %cmt;\n\t.reg .b64 %cms;\n\t"
        "mov.u32 %cmt, %tid.x;\n\tsetp.eq.u32 %cmp, %cmt, 0;\n\t"
        "mov.u32 %cma, global_smem;\n\tadd.u32 %cma, %cma, $1;\n\t"
        "@%cmp mbarrier.init.shared::cta.b64 [%cma], 1;\n\t"
        "@%cmp mbarrier.arrive.expect_tx.shared::cta.b64 %cms, [%cma], $2;\n\t"
        "@%cmp fence.mbarrier_init.release.cluster;\n\t"
        "barrier.cluster.arrive.relaxed.aligned;\n\t}\n\tmov.u32 $0, 0;",
        "=r,r,r", [t + bar, t + nbytes], dtype=gl.int32, is_pure=False, pack=1)
    return gl.max(r, axis=0)

@gluon.jit
def _sb_cm_wait(t, bar):
    """Wait for phase 0 of this CTA's mbarrier (all pushed bytes landed)."""
    r = gl.inline_asm_elementwise(
        "{\n\t.reg .pred %cmp;\n\t.reg .b32 %cma;\n\tmov.u32 %cma, global_smem;\n\tadd.u32 %cma, %cma, $1;\n\t"
        "CM_WAIT:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %cmp, [%cma], 0;\n\t"
        "@!%cmp bra CM_WAIT;\n\t}\n\tmov.u32 $0, 0;",
        "=r,r", [t + bar], dtype=gl.int32, is_pure=False, pack=1)
    return gl.max(r, axis=0)

_CM_OPTIN = set()

def _sb_cm_launch(args, kw, batch, ncta, extra, kernel):
    """Launch clustered CTAs with an aligned exchange region after kernel shared memory."""
    import inspect
    k = kernel.warmup(*args, grid=(batch * ncta,), **{**kw, "poff": 128})
    pm = tuple(k.packed_metadata)
    # Triton packs (num_warps, num_ctas, shared); the launch below repacks it with ncta CTAs per cluster.
    if len(pm) != 3 or pm[1] != 1:
        raise RuntimeError(f"unsupported Triton launch metadata {pm} (triton {triton.__version__})")
    poff = (k.metadata.shared + 127) // 128 * 128
    params = kernel.params
    vals = {p.name: p.default for p in params if p.default is not inspect.Parameter.empty}
    vals.update(zip([p.name for p in params], args))
    vals.update({n: v for n, v in kw.items() if n in vals or n in {p.name for p in params}})
    vals["poff"] = poff
    run = k.run  # (loads the module: k.function is set from here on)
    if poff + extra > 48 * 1024 and k.function not in _CM_OPTIN:  # Triton opts in only past its own
        _nv._ck(_nv._cuda().cuFuncSetAttribute(k.function, _nv._FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, 226 * 1024),
                "cuFuncSetAttribute")  # allocation; the exchange region can cross 48 KB on its own
        _CM_OPTIN.add(k.function)
    run(batch, 1, 1, torch.cuda.current_stream().cuda_stream, k.function, (pm[0], ncta, poff + extra), None, None,
        None, *[vals[p.name] for p in params])
    return k


@triton.jit
def _emit_pre(o, lsum, v_scale, eps, gate, out_ptr, tok, qh, rvalid, dd, HQ: tl.constexpr, D: tl.constexpr):
    """Normalize the merged attention, round to BF16 as FA3's output is, then RMSNorm x sigmoid(the preloaded gate)."""
    o = (o / lsum[:, None] * v_scale).to(tl.bfloat16).to(tl.float32)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / D + eps)[:, None]
    o = o * tl.sigmoid(gate.to(tl.float32))
    tl.store(out_ptr + (tok.to(tl.int64)[:, None] * HQ + qh[:, None]) * D + dd[None, :], o.to(tl.bfloat16),
             mask=rvalid[:, None])

@triton.jit
def _fused_attn(qkv_ptr, loc_ptr, cos_sin_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr,
                part_o, part_ml, qkv_stride, pt_stride, chunk, sm_scale, eps,
                HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, HPB: tl.constexpr,
                ROWS: tl.constexpr, LP: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr,
                NSPLIT: tl.constexpr, WINDOW: tl.constexpr, NRB: tl.constexpr, tree_ptr=None, TREE: tl.constexpr = 0):
    """Sliding-window attention for one (request, block of HPB KV heads, block of ROWS query rows, key split)."""
    tl.static_assert(WINDOW > 0, "sliding layers only")
    tl.extra.cuda.gdc_launch_dependents()  # _fa_merge_kernel (PDL) may launch now; its wait covers this whole grid
    G: tl.constexpr = HQ // HKV
    NHB: tl.constexpr = HKV // HPB
    b = tl.program_id(0)
    hblk = tl.program_id(1) // NRB             # block of HPB KV heads
    rb = tl.program_id(1) % NRB                # block of ROWS query rows within it
    s = tl.program_id(2)                       # split of the cached keys
    DB: tl.constexpr = HPB * D                 # columns of one block: HPB heads side by side
    HALF: tl.constexpr = D // 2
    LOG2E: tl.constexpr = 1.4426950408889634
    seq = tl.load(seq_ptr + b)                 # cached tokens; the block's tokens sit at seq .. seq+L-1
    k_scale = tl.load(ks_ptr)
    v_scale = tl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E

    # Query rows r = (head in block, token, group); block-diagonal columns (zero off the row's head).
    r = tl.arange(0, ROWS)
    rg = rb * ROWS + r                         # row index within the head block
    hb = rg // (L * G)
    j = (rg // G) % L
    g = rg % G
    rvalid = rg < HPB * L * G
    qh = (hblk * HPB + hb) * G + g
    tok = b * L + j
    c2 = tl.arange(0, DB // 2)                 # RoPE pair index across the block
    chb = c2 // HALF
    ci = c2 % HALF
    qmask = rvalid[:, None] & (chb[None, :] == hb[:, None])
    qoff = tok.to(tl.int64)[:, None] * qkv_stride + qh[:, None] * D + 2 * ci[None, :]
    qe = tl.load(qkv_ptr + qoff, mask=qmask, other=0.0).to(tl.float32)
    qo = tl.load(qkv_ptr + qoff + 1, mask=qmask, other=0.0).to(tl.float32)
    inv = tl.rsqrt((tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D + eps)[:, None]
    qe = (qe * inv).to(tl.bfloat16).to(tl.float32)
    qo = (qo * inv).to(tl.bfloat16).to(tl.float32)
    qpos = seq + j
    if TREE:  # a DFlash tree block: a row sits at seq + its depth and sees the new keys of its ancestors
        qpos = seq + tl.load(tree_ptr + tok * 2).to(tl.int32)
        amask = tl.load(tree_ptr + tok * 2 + 1).to(tl.int32)
    cs = cos_sin_ptr + qpos.to(tl.int64)[:, None] * D + ci[None, :]
    cq = tl.load(cs, mask=qmask, other=0.0)
    sq = tl.load(cs + HALF, mask=qmask, other=0.0)
    qe, qo = (qe * cq - qo * sq).to(tl.bfloat16).to(tl.float32), (qe * sq + qo * cq).to(tl.bfloat16).to(tl.float32)
    # Queries rounded to E4M3, as FA3 does.
    q8 = tl.reshape(tl.join(qe, qo), [ROWS, DB]).to(tl.float8e4nv)
    q = q8.to(tl.float16)

    dcol = tl.arange(0, DB)
    m_i = tl.full([ROWS], -float("inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, DB], tl.float32)

    # Cached keys of this split: the window's cached part.
    lo = tl.maximum(seq - WINDOW + 1, 0)
    start = lo + s * chunk
    end = tl.minimum(start + chunk, seq)
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    n = start + tl.arange(0, BLOCK_N)
    page = tl.load(pt_row + n // PAGE, mask=n < end, other=0)
    for n0 in range(start, end, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        nm = n < end
        # The next tile's page indices load while this tile's rows are fetched and used.
        nn = n + BLOCK_N
        page_next = tl.load(pt_row + nn // PAGE, mask=nn < end, other=0)
        row = page.to(tl.int64) * PAGE + n % PAGE
        page = page_next
        off = row[:, None] * (HKV * D) + hblk * DB + dcol[None, :]
        k = tl.load(k_cache + off, mask=nm[:, None], other=0.0)
        v = tl.load(v_cache + off, mask=nm[:, None], other=0.0).to(tl.float16)
        # E4M3 x E4M3 products are exact in the fp32 accumulator; q is already E4M3-rounded, as FA3 does.
        sc = tl.dot(q8, tl.trans(k), out_dtype=tl.float32) * scale
        ok = nm[None, :]
        ok = ok & (n[None, :] > qpos[:, None] - WINDOW)
        sc = tl.where(ok, sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_use = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(sc - m_use[:, None])
        alpha = tl.exp2(m_i - m_use)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new

    if s == 0:
        # The block's new keys and values: normalized (+ RoPE), stored to the cache as E4M3, and attended
        # causally from registers (other programs read only rows below seq).
        jn = tl.arange(0, LP)
        jm = jn < L
        ntok = b * L + jn
        koff = ntok.to(tl.int64)[:, None] * qkv_stride + (HQ + hblk * HPB) * D + 2 * c2[None, :]
        ke = tl.load(qkv_ptr + koff, mask=jm[:, None], other=0.0).to(tl.float32)
        ko = tl.load(qkv_ptr + koff + 1, mask=jm[:, None], other=0.0).to(tl.float32)
        ke3 = tl.reshape(ke, [LP, HPB, HALF])
        ko3 = tl.reshape(ko, [LP, HPB, HALF])
        kinv = tl.rsqrt((tl.sum(ke3 * ke3, 2) + tl.sum(ko3 * ko3, 2)) / D + eps)[:, :, None]
        ke = tl.reshape((ke3 * kinv).to(tl.bfloat16).to(tl.float32), [LP, DB // 2])
        ko = tl.reshape((ko3 * kinv).to(tl.bfloat16).to(tl.float32), [LP, DB // 2])
        npos = seq + jn
        if TREE:  # (a leaf's key is rotated for the position it is committed at)
            npos = seq + tl.load(tree_ptr + ntok * 2, mask=jm, other=0).to(tl.int32)
        csk = cos_sin_ptr + npos.to(tl.int64)[:, None] * D + ci[None, :]
        ck = tl.load(csk, mask=jm[:, None], other=0.0)
        sk = tl.load(csk + HALF, mask=jm[:, None], other=0.0)
        ke, ko = (ke * ck - ko * sk).to(tl.bfloat16).to(tl.float32), (ke * sk + ko * ck).to(tl.bfloat16).to(tl.float32)
        k8 = (tl.reshape(tl.join(ke, ko), [LP, DB]) / k_scale).to(tl.float8e4nv)
        vraw = tl.load(qkv_ptr + ntok.to(tl.int64)[:, None] * qkv_stride + (HQ + HKV + hblk * HPB) * D
                       + dcol[None, :], mask=jm[:, None], other=0.0).to(tl.float32)
        loc = tl.load(loc_ptr + ntok, mask=jm, other=0)
        v8 = (vraw / v_scale).to(tl.float8e4nv)
        coff = loc[:, None] * (HKV * D) + hblk * DB + dcol[None, :]
        tl.store(k_cache + coff, k8, mask=jm[:, None] & (rb == 0))
        tl.store(v_cache + coff, v8, mask=jm[:, None] & (rb == 0))
        sc = tl.dot(q, tl.trans(k8.to(tl.float16))) * scale
        okn = jn[None, :] <= j[:, None]
        if TREE:
            okn = ((amask[:, None] >> jn[None, :]) & 1) != 0
        sc = tl.where(jm[None, :] & okn, sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        p = tl.exp2(sc - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v8.to(tl.float16))
        m_i = m_new

    # This split's partial: each row keeps only its own head's columns.
    dd = tl.arange(0, D)
    o_part = acc  # (HPB 1: one head per block)
    unit = ((b * NHB + hblk) * NRB + rb).to(tl.int64)
    pbase = (unit * NSPLIT + s) * ROWS
    tl.store(part_o + (pbase + r[:, None]) * D + dd[None, :], o_part)
    tl.store(part_ml + (pbase + r) * 2, m_i)
    tl.store(part_ml + (pbase + r) * 2 + 1, l_i)

    tl.debug_barrier()

@triton.jit
def _fa_merge_kernel(part_o, part_ml, qkv_ptr, vs_ptr, out_ptr, qkv_stride, eps,
                     HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, L: tl.constexpr, HPB: tl.constexpr,
                     ROWS: tl.constexpr, NRB: tl.constexpr, NSPLIT: tl.constexpr, NSP2: tl.constexpr,
                     RS: tl.constexpr, USE_PDL: tl.constexpr = False):
    """Rows [RS * program_id(1), + RS) of _fused_attn's unit program_id(0): the exact merge of its NSPLIT partials."""
    unit = tl.program_id(0)
    G: tl.constexpr = HQ // HKV
    NHB: tl.constexpr = HKV // HPB
    b = unit // (NHB * NRB)
    hblk = (unit // NRB) % NHB
    rb = unit % NRB
    r = tl.program_id(1) * RS + tl.arange(0, RS)   # rows within the unit's ROWS
    rg = rb * ROWS + r
    hb = rg // (L * G)
    j = (rg // G) % L
    g = rg % G
    rvalid = rg < HPB * L * G
    qh = (hblk * HPB + hb) * G + g
    tok = b * L + j
    dd = tl.arange(0, D)
    goff = tok.to(tl.int64)[:, None] * qkv_stride + (HQ + 2 * HKV) * D + qh[:, None] * D + dd[None, :]
    gate = tl.load(qkv_ptr + goff, mask=rvalid[:, None], other=0.0)  # (before the wait: qkv is complete)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    v_scale = tl.load(vs_ptr)
    sa = tl.arange(0, NSP2)
    sam = sa < NSPLIT
    first = unit * NSPLIT
    mptr = part_ml + ((first + sa[:, None]) * ROWS + r[None, :]) * 2
    ma = tl.load(mptr, mask=sam[:, None], other=-float("inf"), cache_modifier=".cg")
    la = tl.load(mptr + 1, mask=sam[:, None], other=0.0, cache_modifier=".cg")
    oa = tl.load(part_o + ((first + sa[:, None, None]) * ROWS + r[None, :, None]) * D + dd[None, None, :],
                 mask=sam[:, None, None], other=0.0, cache_modifier=".cg")
    mx = tl.max(ma, 0)
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    wa = tl.exp2(ma - mx[None, :])
    o = tl.sum(wa[:, :, None] * oa, 0)
    lsum = tl.sum(wa * la, 0)
    _emit_pre(o, lsum, v_scale, eps, gate, out_ptr, tok, qh, rvalid, dd, HQ, D)

@gluon.jit
def _sv7_ld(ptr, off, mask):
    """qkv values at `off` (BF16) as FP32."""
    return gl.load(ptr + off, mask=mask, other=0.0).to(gl.float32)

@gluon.jit
def _sv7_put(o, m, l, q, s, z, poff, RB: gl.constexpr, NSPLIT: gl.constexpr, RPC: gl.constexpr, D: gl.constexpr,
             el: gl.constexpr):
    """Push this CTA's partial (O, and the row max m / sum l) to the cluster CTAs that merge it: row q to CTA q // RPC."""
    dd = gl.arange(0, D, layout=gl.SliceLayout(0, el))
    zi = gl.zeros(o.shape, gl.int32, layout=el)
    d2 = zi + dd[None, :]
    zf = gl.zeros(o.shape, gl.float32, layout=el)
    ml = gl.where(d2 % 2 == 0, m[:, None] + zf, l[:, None] + zf)
    ok = q < RB
    rank = gl.where(ok, q // RPC, 0)
    slot = s * RPC + q % RPC
    # pack=2 pairs: $2 O dst, $4 dest CTA, $6 mbarrier, $8-9 O, $10 (m, l) dst, $12 column (0 stores m, l), $16 row valid
    gl.inline_asm_elementwise(
        "{\n\t.reg .pred %svp, %svq;\n\t.reg .b32 %sva, %svb, %svc;\n\tsetp.ne.u32 %svq, $16, 0;\n\t"
        "mov.u32 %svc, global_smem;\n\tadd.u32 %svb, %svc, $6;\n\tmapa.shared::cluster.u32 %svb, %svb, $4;\n\t"
        "add.u32 %sva, %svc, $2;\n\tmapa.shared::cluster.u32 %sva, %sva, $4;\n\t"
        "@%svq st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%sva], {$8, $9}, [%svb];\n\t"
        "setp.eq.u32 %svp, $12, 0;\n\tand.pred %svp, %svp, %svq;\n\tadd.u32 %sva, %svc, $10;\n\t"
        "mapa.shared::cluster.u32 %sva, %sva, $4;\n\t"
        "@%svp st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%sva], {$14, $15}, [%svb];\n\t}\n\t"
        "mov.u32 $0, 0;\n\tmov.u32 $1, 0;",
        "=r,=r,r,r,r,r,r,r,f,f,r,r,r,r,f,f,r,r",
        [zi + (poff + 16 + z + slot * (D * 4))[:, None] + d2 * 4, zi + rank[:, None], zi + poff + z, o,
         zi + (poff + 16 + z + NSPLIT * RPC * D * 4 + slot * 8)[:, None], d2, ml, zi + ok.to(gl.int32)[:, None]],
        dtype=gl.int32, is_pure=False, pack=2)

@gluon.jit
def _sv7_merge(poff, z, v_scale, eps, gate, out_ptr, b, h, s, NSPLIT: gl.constexpr, RPC: gl.constexpr,
               D: gl.constexpr, L: gl.constexpr, G: gl.constexpr, HQ: gl.constexpr, m3: gl.constexpr):
    """This CTA's RPC merged rows (s * RPC + i): the exact log-sum-exp merge of the NSPLIT partials pushed to it."""
    si = gl.arange(0, NSPLIT, layout=gl.SliceLayout(1, gl.SliceLayout(2, m3)))
    ii = gl.arange(0, RPC, layout=gl.SliceLayout(0, gl.SliceLayout(2, m3)))
    dm = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(1, m3)))
    slot = si[:, None] * RPC + ii[None, :]
    oa = _sb_cm_ld(poff + z + (slot * (D * 4))[:, :, None] + dm[None, None, :] * 4)
    mo = poff + z + NSPLIT * RPC * D * 4 + slot * 8
    ms = _sb_cm_ld(mo)
    ls = _sb_cm_ld(mo + 4)
    mx = gl.max(ms, axis=0)
    mx = gl.where(mx == -float("inf"), 0.0, mx)
    w = gl.exp2(ms - mx[None, :])
    den = gl.convert_layout(gl.sum(w * ls, axis=0), gl.SliceLayout(1, gl.SliceLayout(0, m3)))
    o = gl.sum(oa * w[:, :, None], axis=0) / den[:, None]
    o = (o * v_scale).to(gl.bfloat16).to(gl.float32)
    o = o * gl.rsqrt(gl.sum(o * o, axis=1) / D + eps)[:, None]
    o = o * (1.0 / (1.0 + gl.exp(-gate)))
    io = gl.arange(0, RPC, layout=gl.SliceLayout(1, gl.SliceLayout(0, m3)))
    do = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(0, m3)))
    r = s * RPC + io
    gl.store(out_ptr + ((b * L + r // G).to(gl.int64) * HQ + h * G + r % G)[:, None] * D + do[None, :],
             o.to(gl.bfloat16))

@gluon.jit
def _sv7_newkv(kx, vx, c0, s0, loc0, k_cache, v_cache, h, k_scale, v_scale, eps, st, sel, L: gl.constexpr,
               NB: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, vl: gl.constexpr):
    """The block's new keys / values as `_fused_attn` makes them, stored to the FP8 cache and returned."""
    ROW: gl.constexpr = HKV * D
    kinv = gl.rsqrt(gl.sum(gl.sum(kx * kx, axis=2), axis=1) / D + eps)
    kx = (kx * kinv[:, None, None]).to(gl.bfloat16).to(gl.float32)
    ke, ko = gl.split(kx)
    c = gl.convert_layout(c0, ke.type.layout)
    sn = gl.convert_layout(s0, ke.type.layout)
    kre = (ke * c - ko * sn).to(gl.bfloat16).to(gl.float32)
    kro = (ke * sn + ko * c).to(gl.bfloat16).to(gl.float32)
    k8 = gl.convert_layout((gl.reshape(gl.join(kre, kro), [NB, D]) / k_scale).to(gl.float8e4nv), vl)
    jv = gl.arange(0, NB, layout=gl.SliceLayout(1, vl))
    dv = gl.arange(0, D, layout=gl.SliceLayout(0, vl))
    jmv = ((jv < L) & sel & st)[:, None] & (dv[None, :] < D)
    v8 = (vx / v_scale).to(gl.float8e4nv)
    coff = loc0.to(gl.int64)[:, None] * ROW + h * D + dv[None, :]
    gl.store(k_cache + coff, k8, mask=jmv)
    gl.store(v_cache + coff, v8, mask=jmv)
    return k8, v8.to(gl.float16)

@gluon.jit
def _sv7_kernel(qkv_ptr, loc_ptr, cs_ptr, ks_ptr, vs_ptr, k_cache, v_cache, pt_ptr, seq_ptr, out_ptr, qkv_stride,
                pt_stride, chunk, sm_scale, eps, poff,
                HQ: gl.constexpr, HKV: gl.constexpr, D: gl.constexpr, L: gl.constexpr, NSPLIT: gl.constexpr,
                NRB: gl.constexpr, BN: gl.constexpr, NT: gl.constexpr, WINDOW: gl.constexpr, dry=0, tree_ptr=None,
                TREE: gl.constexpr = 0):
    """One CTA = (request b, KV head h, row block rb, split s) = pid, in a cluster of the NSPLIT splits of a row block."""
    if dry != 0:
        return
    G: gl.constexpr = HQ // HKV
    R: gl.constexpr = L * G                    # query rows per KV head: the wgmma M (64)
    RB: gl.constexpr = R // NRB                # rows of this CTA's block (the rest of the tile is zero padding)
    ROW: gl.constexpr = HKV * D                # bytes of a cache row
    NB: gl.constexpr = 16                      # the new-key tile (L keys, padded)
    HALF: gl.constexpr = D // 2
    LOG2E: gl.constexpr = 1.4426950408889634
    gl.static_assert(R == 64)
    RPC: gl.constexpr = RB // NSPLIT           # merged rows per CTA
    gl.static_assert(RB == NSPLIT * RPC)
    t1 = gl.full([1], 0, gl.int32, layout=gl.BlockedLayout([1], [32], [4], [0]))
    pid = gl.program_id(0)
    s = pid % NSPLIT
    unit = pid // NSPLIT
    rb = unit % NRB
    bh = unit // NRB
    b = bh // HKV
    h = bh % HKV
    _sb_cm_init(t1, poff, NSPLIT * RPC * (D + 2) * 4)

    s_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32])
    n_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, NB, 32])
    o_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, D, 16])
    vl: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])           # [rows, 64 B]: 16 B per thread
    f16_l: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    k8_l: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
    e3: gl.constexpr = gl.BlockedLayout([1, 1, 2], [2, 16, 1], [4, 1, 1], [2, 1, 0])   # [rows, D / 2, 2]
    m3: gl.constexpr = gl.BlockedLayout([NSPLIT, 1, 2], [1, 1, 32], [1, 4, 1], [2, 1, 0])  # [NSPLIT, RPC, D]
    k_s = gl.allocate_shared_memory(gl.float8e4nv, [NT, BN, D], k8_l)
    v16_s = gl.allocate_shared_memory(gl.float16, [NT, BN, D], f16_l)
    q8_s = gl.allocate_shared_memory(gl.float8e4nv, [R, D], k8_l)
    kn_s = gl.allocate_shared_memory(gl.float8e4nv, [NB, D], k8_l)
    vn_s = gl.allocate_shared_memory(gl.float16, [NB, D], f16_l)

    # Before the PDL wait (the qkv GEMM is still running): the split's K rows (cp.async), its V rows (registers ->
    # FP16), the zero padding of the query tile, the RoPE rows and the cache locations.
    seq = gl.load(seq_ptr + b)
    lo = gl.maximum(seq - WINDOW + 1, 0)
    start = lo + s * chunk
    end = gl.minimum(start + chunk, seq)
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, vl))
    cb = gl.arange(0, D, layout=gl.SliceLayout(0, vl))
    pt_row = pt_ptr + b.to(gl.int64) * pt_stride
    for t in gl.static_range(NT):
        n = start + t * BN + kn
        nm = n < end
        rows = gl.load(pt_row + n, mask=nm, other=0)
        off = rows.to(gl.int64)[:, None] * ROW + h * D + cb[None, :]
        m2 = nm[:, None] & (cb[None, :] < D)
        gcp.async_copy_global_to_shared(k_s.index(t), k_cache + off, mask=m2)
        v16_s.index(t).store(gl.load(v_cache + off, mask=m2, other=0.0).to(gl.float16))
    gcp.commit_group()
    q8_s.store(gl.zeros([R, D], gl.float8e4nv, layout=vl))  # the padding rows (from RB) stay zero
    gl.barrier()  # (before any thread writes the block's rows over them)
    k_scale = gl.load(ks_ptr)
    v_scale = gl.load(vs_ptr)
    scale = sm_scale * k_scale * LOG2E
    fr = gl.arange(0, RB, layout=gl.SliceLayout(1, gl.SliceLayout(2, e3)))
    fi = gl.arange(0, HALF, layout=gl.SliceLayout(0, gl.SliceLayout(2, e3)))
    f2 = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, e3)))
    gq = rb * RB + fr                          # the block's query rows
    dq = gq // G                               # a row's position past seq: its depth in the block
    if TREE:
        dq = gl.load(tree_ptr + (b * L + dq) * 2).to(gl.int32)
    pcq = cs_ptr + (seq + dq).to(gl.int64)[:, None] * D + fi[None, :]
    cq0 = gl.load(pcq)
    sq0 = gl.load(pcq + HALF)
    # Split s < L takes token s's new key and value (load, cache store, causal attention), so the new-key work is
    # spread over 8 splits instead of trailing on one.
    nr = gl.arange(0, NB, layout=gl.SliceLayout(1, gl.SliceLayout(2, e3)))
    nkm = (nr < L) & (nr == s)
    dk = nr
    if TREE:
        dk = gl.load(tree_ptr + (b * L + nr) * 2, mask=nkm, other=0).to(gl.int32)
    pck = cs_ptr + (seq + dk).to(gl.int64)[:, None] * D + fi[None, :]
    ck0 = gl.load(pck, mask=nkm[:, None] & (fi[None, :] < HALF), other=0.0)
    sk0 = gl.load(pck + HALF, mask=nkm[:, None] & (fi[None, :] < HALF), other=0.0)
    jv = gl.arange(0, NB, layout=gl.SliceLayout(1, vl))
    jvm = (jv < L) & (jv == s)
    loc0 = gl.load(loc_ptr + b * L + jv, mask=jvm, other=0)

    z = _sb_pdl(t1, False)  # the PDL wait: the qkv GEMM's output is visible from here
    qkvz = qkv_ptr + z

    # After it: the new key / value rows of token s, the block's query rows and this CTA's gate rows, in one round.
    kx0 = _sv7_ld(qkvz, ((b * L + nr).to(gl.int64) * qkv_stride + (HQ + h) * D)[:, None, None]
                  + 2 * fi[None, :, None] + f2[None, None, :], nkm[:, None, None] & (f2[None, None, :] < 2))
    vx0 = _sv7_ld(qkvz, ((b * L + jv).to(gl.int64) * qkv_stride + (HQ + HKV + h) * D)[:, None] + cb[None, :],
                  jvm[:, None] & (cb[None, :] < D))
    x = _sv7_ld(qkvz, ((b * L + gq // G).to(gl.int64) * qkv_stride + (h * G + gq % G) * D)[:, None, None]
                + 2 * fi[None, :, None] + f2[None, None, :], (fr < RB)[:, None, None] & (f2[None, None, :] < 2))
    gi = gl.arange(0, RPC, layout=gl.SliceLayout(1, gl.SliceLayout(0, m3)))
    gd = gl.arange(0, D, layout=gl.SliceLayout(0, gl.SliceLayout(0, m3)))
    gr = rb * RB + s * RPC + gi
    gate = _sv7_ld(qkvz, ((b * L + gr // G).to(gl.int64) * qkv_stride + (HQ + 2 * HKV) * D
                          + (h * G + gr % G) * D)[:, None] + gd[None, :], (gi < RPC)[:, None] & (gd[None, :] < D))
    inv = gl.rsqrt(gl.sum(gl.sum(x * x, axis=2), axis=1) / D + eps)
    # The o projection may launch now: its weight stream then overlaps the rest of this kernel without competing
    # with the query loads (earlier or later triggers measured slower).
    _sb_pdl(t1, True)
    x = (x * inv[:, None, None]).to(gl.bfloat16).to(gl.float32)
    xe, xo = gl.split(x)
    c = gl.convert_layout(cq0, xe.type.layout)
    sn = gl.convert_layout(sq0, xe.type.layout)
    re = (xe * c - xo * sn).to(gl.bfloat16).to(gl.float32)
    ro = (xe * sn + xo * c).to(gl.bfloat16).to(gl.float32)
    q8_s.slice(0, RB).store(gl.convert_layout(gl.reshape(gl.join(re, ro), [RB, D]).to(gl.float8e4nv), vl))
    if s < L:
        kn8, vn16 = _sv7_newkv(kx0, vx0, ck0, sk0, loc0, k_cache, v_cache, h, k_scale, v_scale, eps, rb == 0, jvm, L,
                               NB, HKV, D, vl)
        kn_s.store(kn8)
        vn_s.store(vn16)

    # The cached keys of this split: S = Q K^T (E4M3), the online softmax, O = P V (FP16), FP32 accumulation.
    rr = gl.arange(0, R, layout=gl.SliceLayout(1, s_l))
    qrow = (rb * RB + rr) // G
    qpos = seq + qrow
    if TREE:
        qpos = seq + gl.load(tree_ptr + (b * L + qrow) * 2, mask=qrow < L, other=0).to(gl.int32)
    sk = gl.arange(0, BN, layout=gl.SliceLayout(0, s_l))
    m_i = gl.full([R], -float("inf"), gl.float32, layout=gl.SliceLayout(1, s_l))
    l_i = gl.zeros([R], gl.float32, layout=gl.SliceLayout(1, s_l))
    acc = gl.zeros([R, D], gl.float32, layout=o_l)
    gcp.wait_group(0)
    fence_async_shared()  # the gathered K, the stored V / queries / new keys before any wgmma reads them
    gl.barrier()
    for t in gl.static_range(NT):
        sc = warpgroup_mma(q8_s, k_s.index(t).permute((1, 0)), gl.zeros([R, BN], gl.float32, layout=s_l),
                           use_acc=False, is_async=True)
        sc = warpgroup_mma_wait(0, deps=[sc])
        n = start + t * BN + sk
        ok = (n < end)[None, :] & (n[None, :] > qpos[:, None] - WINDOW)
        sc = gl.where(ok, sc * scale, -float("inf"))
        m_new = gl.maximum(m_i, gl.max(sc, axis=1))
        m_use = gl.where(m_new == -float("inf"), 0.0, m_new)
        p = gl.exp2(sc - m_use[:, None])
        alpha = gl.exp2(m_i - m_use)
        l_i = l_i * alpha + gl.sum(p, axis=1)
        pa = gl.convert_layout(p.to(gl.float16), gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2))
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, o_l))[:, None]
        acc = warpgroup_mma(pa, v16_s.index(t), acc, is_async=True)
        acc, pa = warpgroup_mma_wait(0, deps=[acc, pa])
        m_i = m_new
    if s < L:  # token s's own key, causally: visible to the block's tokens j >= s
        sn_ = warpgroup_mma(q8_s, kn_s.permute((1, 0)), gl.zeros([R, NB], gl.float32, layout=n_l), use_acc=False)
        rn = gl.arange(0, R, layout=gl.SliceLayout(1, n_l))
        jn = gl.arange(0, NB, layout=gl.SliceLayout(0, n_l))
        okn = (jn < L)[None, :] & (jn[None, :] <= ((rb * RB + rn) // G)[:, None]) & (jn == s)[None, :]
        if TREE:
            okn = _av_anc(tree_ptr, b * L + (rb * RB + rn) // G, jn) & (jn == s)[None, :]
        sn_ = gl.where(okn, sn_ * scale, -float("inf"))
        mi = gl.convert_layout(m_i, gl.SliceLayout(1, n_l))
        mn = gl.maximum(mi, gl.max(sn_, axis=1))
        mn_use = gl.where(mn == -float("inf"), 0.0, mn)  # (a row with no key yet: token < s and no cached key)
        pn = gl.exp2(sn_ - mn_use[:, None])
        an = gl.exp2(mi - mn_use)
        ln = gl.convert_layout(l_i, gl.SliceLayout(1, n_l)) * an + gl.sum(pn, axis=1)
        pan = gl.convert_layout(pn.to(gl.float16), gl.DotOperandLayout(operand_index=0, parent=o_l, k_width=2))
        acc = acc * gl.convert_layout(an, gl.SliceLayout(1, o_l))[:, None]
        acc = warpgroup_mma(pan, vn_s, acc)
        m_i = gl.convert_layout(mn, gl.SliceLayout(1, s_l))
        l_i = gl.convert_layout(ln, gl.SliceLayout(1, s_l))

    # The cluster merge: push the partial rows to their owners, wait for this CTA's NSPLIT partials, merge.
    ro_ = gl.arange(0, R, layout=gl.SliceLayout(1, o_l))
    z1 = _sb_cl(t1, 1)  # every CTA of the cluster has armed its mbarrier
    _sv7_put(acc, gl.convert_layout(m_i, gl.SliceLayout(1, o_l)), gl.convert_layout(l_i, gl.SliceLayout(1, o_l)),
             ro_, s, z1, poff, RB, NSPLIT, RPC, D, o_l)
    z3 = _sb_cm_wait(t1, poff)
    _sv7_merge(poff + 16, z3, v_scale, eps, gate, out_ptr, b, h, rb * NSPLIT + s, NSPLIT, RPC, D, L, G, HQ, m3)

def sv7_slide_verify(data, cfg, qkv, tokens, cos_sin):
    """Clustered sliding verify: BF16 QKV to BF16 normed and gated output."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    window = cfg["window"]
    assert length == 8 and cfg["page_size"] == 1 and window and cfg["rope_theta"] and hq // hkv == 8 and d == 64
    bn = SV7_CFG["bn"]
    span = window - 1
    nsplit = max(1, min(SV7_CFG["split"], triton.cdiv(span, bn)))
    chunk = triton.cdiv(triton.cdiv(span, nsplit), bn) * bn
    nsplit = triton.cdiv(span, chunk)
    nrb = SV7_CFG["nrb"]
    rpc = (length * hq // hkv) // nrb // nsplit
    assert rpc * nsplit * nrb == length * hq // hkv, (nsplit, nrb)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    args = (qkv, data["cache_loc"], cos_sin, data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"],
            data["page_table"], data["seq_lens"], out, qkv.stride(0),
            data["page_table"].stride(0), chunk, cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS)
    kw = dict(HQ=hq, HKV=hkv, D=d, L=length, NSPLIT=nsplit, NRB=nrb, BN=bn, NT=chunk // bn, WINDOW=window,
              num_warps=4, launch_pdl=True, **_tkw(data))
    # clusters of nsplit CTAs; the exchange region: an mbarrier (16 bytes), then nsplit * rpc rows of O and (m, l)
    _sb_cm_launch(args, kw, batch * hkv * nrb, nsplit, 16 + nsplit * rpc * (d + 2) * 4, kernel=_sv7_kernel)
    return out.view(batch, length, hq * d)

def _fused(data, cfg, qkv, tokens, cos_sin):
    """Sliding verify attention with split partials and a separate, row-parallel merge (8 rows per program)."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    window = cfg["window"]
    fc = FUSED_CFG
    if batch >= fc["big_min_batch"]:
        fc = {**fc, **fc["big"]}
    fc = {**fc, **FUSED_BATCH.get(batch, {})}
    rows = max(16, triton.next_power_of_2(length * hq // hkv))
    page_table = data["page_table"]
    span = window - 1   # cached keys a request can attend
    units = batch * hkv
    # per_sm programs per SM: the split count, and so the grouping of the partial sums, follows the device's SM count
    target = fc["per_sm"] * torch.cuda.get_device_properties(qkv.device).multi_processor_count
    nsplit = max(1, min(fc["max_split"], triton.cdiv(span, fc["block_n"]), triton.cdiv(target, units)))
    chunk = triton.cdiv(triton.cdiv(span, nsplit), fc["block_n"]) * fc["block_n"]
    nsplit = triton.cdiv(span, chunk)
    assert nsplit <= 16, "_fa_merge_kernel merges at most 16 splits in one level"
    part_o = torch.empty((units, nsplit, rows, d), dtype=torch.float32, device=qkv.device)
    part_ml = torch.empty((units, nsplit, rows, 2), dtype=torch.float32, device=qkv.device)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    _fused_attn[(batch, hkv, nsplit)](
        qkv, data["cache_loc"], cos_sin, data["k_scale"], data["v_scale"], data["k_cache"], data["v_cache"],
        page_table, data["seq_lens"], part_o, part_ml, qkv.stride(0), page_table.stride(0), chunk,
        cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS, HQ=hq, HKV=hkv, D=d, L=length, HPB=1, ROWS=rows,
        LP=max(16, triton.next_power_of_2(length)), PAGE=page, BLOCK_N=fc["block_n"], NSPLIT=nsplit, WINDOW=window,
        NRB=1, num_warps=4, num_stages=3, **_tkw(data))
    _fa_merge_kernel[(units, triton.cdiv(rows, 8))](
        part_o, part_ml, qkv, data["v_scale"], out, qkv.stride(0), RMS_EPS, HQ=hq, HKV=hkv, D=d, L=length, HPB=1,
        ROWS=rows, NRB=1, NSPLIT=nsplit, NSP2=triton.next_power_of_2(nsplit), RS=8, num_warps=4, **_PDL_KW)
    return out.view(batch, length, hq * d)
