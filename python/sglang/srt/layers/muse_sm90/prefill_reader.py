# Muse prefill MoE reader for SGLang's NVFP4 expert path (Hopper): the grouped NVFP4 expert block (pack, W13 + SwiGLU,
# W2, post-expert norm and weighted sum) as Gluon / Triton kernels, reading moe_cuda's weight records (expert_bank's
# "decode" bank) for the token counts where it is faster than moe_cuda.
#
# The in-register NVFP4 decode (rot4, E5M3 scales) and its record layout derive from bigboateng
# sources (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License:
#
# MIT License
#
# Copyright (c) 2026 bigboateng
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


from sglang.srt.layers.muse_sm90.common import stock_path

import torch
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
import triton
import triton.language as tl
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma, warpgroup_mma_wait
from triton.experimental.gluon.language.nvidia.hopper import mbarrier as hmbar, tma as htma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


D = 4096
LOCAL = 32
N_EXPERTS = 256
TOP_K = 8
PAIR = 128
NKC = D // 64
NP13 = 2 * D // PAIR
NP2 = D // PAIR
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
ACC_BIAS = 2.0 ** 7
SMEM_BUDGET = 225 * 1024

PF_TM = 128
_NSM = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 132

PF_REGS = {2: (168, 232, 40), 4: (96, 112, 32)}


def _pf_ns(nwg):
    """Ring stages (W13, W2) that fit SMEM_BUDGET with the epilogue buffers."""
    stage = nwg * 4608 + 2 * PF_TM * 128
    epi = nwg * PF_TM * 32 * 2
    return (max(2, min(12, (SMEM_BUDGET - epi) // stage)), max(2, min(12, (SMEM_BUDGET - 2 * epi) // stage)))


def _pf_cfg(T):
    nwg = 2 if T <= 1024 else 4
    return (nwg, *_pf_ns(nwg))


_X_TMA = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)


def pf_prepare(r13, r2, w13_gs, w2_gs):
    g = {"r13": r13, "r2": r2, "gs13": (w13_gs.float() * ACC_BIAS).contiguous(),
         "gs2": (w2_gs.float() * ACC_BIAS).contiguous()}
    for name in ("13", "2"):
        words = g["r" + name].view(torch.int32).view(-1, 128)
        g["dc" + name] = TensorDescriptor.from_tensor(words, [8, 128], _CU_BOX)
        g["ds" + name] = TensorDescriptor.from_tensor(words, [1, 128], _CU_BOX)
    return g


@triton.jit
def _pf_count(ids_ptr, ls_ptr, cnt_ptr, P, LOCAL: tl.constexpr, NEXP: tl.constexpr, BLOCK: tl.constexpr,
              pid_ptr=None):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < P
    ids = tl.load(ids_ptr + offs, mask=m, other=0)
    if pid_ptr is not None:
        ids = tl.load(ls_ptr + 1 + ids)
        tl.store(pid_ptr + offs, ids, mask=m)
    lid = (ids - tl.load(ls_ptr) + NEXP) % NEXP
    live = m & (lid < LOCAL)
    hist = tl.histogram(tl.where(live, lid, 0), LOCAL, mask=live)
    tl.atomic_add(cnt_ptr + tl.arange(0, LOCAL), hist, sem="relaxed")
    if pid_ptr is not None:
        tl.atomic_add(ls_ptr + 1 + NEXP + tl.arange(0, LOCAL), hist, sem="relaxed")


@triton.jit
def _pf_plan2(cnt_ptr, cursor_ptr, tiles_ptr, meta_ptr, TMMAX: tl.constexpr, G: tl.constexpr, BT: tl.constexpr,
             LOCAL: tl.constexpr):
    e = tl.arange(0, LOCAL)
    c = tl.load(cnt_ptr + e)
    nfull = c // TMMAX
    rg = (c - nfull * TMMAX + G - 1) // G
    prem = tl.where(rg == 3, 4 * G, rg * G)
    padded = nfull * TMMAX + prem
    seg = tl.cumsum(padded, 0) - padded
    tl.store(cursor_ptr + e, seg)
    nt = nfull + tl.where(rg > 0, 1, 0)
    toff = tl.cumsum(nt, 0) - nt
    total = tl.sum(nt, 0)
    for t0 in range(0, total, BT):
        t = t0 + tl.arange(0, BT)
        sel = (toff[None, :] <= t[:, None]) & ((toff + nt)[None, :] > t[:, None])
        owner = tl.sum(tl.where(sel, e[None, :], 0), 1)
        i = t - tl.sum(tl.where(sel, toff[None, :], 0), 1)
        segs = tl.sum(tl.where(sel, seg[None, :], 0), 1)
        nf = tl.sum(tl.where(sel, nfull[None, :], 0), 1)
        pr = tl.sum(tl.where(sel, prem[None, :], 0), 1)
        m = t < total
        tl.store(tiles_ptr + t * 4 + 0, owner, mask=m)
        tl.store(tiles_ptr + t * 4 + 1, segs + i * TMMAX, mask=m)
        tl.store(tiles_ptr + t * 4 + 2, tl.where(i < nf, TMMAX, pr), mask=m)
    tl.store(meta_ptr, total)


@triton.jit
def _pf_cols(K: tl.constexpr):
    """Logical column j (0..K-1) and its physical column c."""
    j = tl.arange(0, K)
    jl = j % 256
    c = (j // 256) * 256 + 64 * ((jl // 2) % 4) + 8 * (jl // 32) + 4 * ((jl // 16) % 2) + 2 * ((jl // 8) % 2) + jl % 2
    return j, c


@triton.jit
def _pf_rownorm(x_ptr, nw_ptr, t, c, eps, XS, K: tl.constexpr):
    """Row t's pre-expert norm bf16(rms(x) * (1 + w)) at physical columns c (x: bf16 or fp32 rows XS apart)."""
    xv = tl.load(x_ptr + t.to(tl.int64) * XS + c).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(xv * xv, 0) / K + eps)
    return (xv * rstd * tl.load(nw_ptr + c)).to(tl.bfloat16)


@triton.jit
def _pf_pack(x_ptr, ids_ptr, ls_ptr, cursor_ptr, rowmap_ptr, nw_ptr, xs_ptr, eps, XS, K: tl.constexpr,
             TOPK: tl.constexpr, LOCAL: tl.constexpr, NEXP: tl.constexpr, cnt_ptr=None, inter_ptr=None,
             TMMAX: tl.constexpr = 128, G: tl.constexpr = 32, PDL: tl.constexpr = 0):
    t = tl.program_id(0)
    j, c = _pf_cols(K)
    v = _pf_rownorm(x_ptr, nw_ptr, t, c, eps, XS, K)
    ls = tl.load(ls_ptr)
    if PDL & 1:
        tl.extra.cuda.gdc_wait()
    if PDL & 2:
        tl.extra.cuda.gdc_launch_dependents()
    for k in tl.static_range(TOPK):
        lid = (tl.load(ids_ptr + t * TOPK + k) - ls + NEXP) % NEXP
        if lid < LOCAL:
            row = tl.atomic_add(cursor_ptr + lid, 1, sem="relaxed")
            tl.store(rowmap_ptr + t * TOPK + k, row)
            tl.store(xs_ptr + row.to(tl.int64) * K + j, v)
        else:
            tl.store(rowmap_ptr + t * TOPK + k, -1)
    e = tl.arange(0, LOCAL)
    cn = tl.load(cnt_ptr + e)
    nfull = cn // TMMAX
    rg = (cn - nfull * TMMAX + G - 1) // G
    padded = nfull * TMMAX + tl.where(rg == 3, 4 * G, rg * G)
    start = tl.cumsum(padded, 0) - padded + cn
    npad = padded - cn
    zero = tl.zeros([K], tl.bfloat16)
    for p in range(t, LOCAL * 2 * G, tl.num_programs(0)):
        pe = p // (2 * G)
        pj = p % (2 * G)
        if pj < tl.sum(tl.where(e == pe, npad, 0), 0):
            row = (tl.sum(tl.where(e == pe, start, 0), 0) + pj).to(tl.int64)
            tl.store(xs_ptr + row * K + j, zero)
            tl.store(inter_ptr + row * K + j, zero)


@triton.jit
def _pf_finalize(y_ptr, rowmap_ptr, w_ptr, pw_ptr, out_ptr, eps, H: tl.constexpr, TOPK: tl.constexpr,
                 gtile_ptr=None, done_ptr=None, G: tl.constexpr = 1, NEED: tl.constexpr = 1, FT: tl.constexpr = 0):
    """out[t] = sum over t's local slots of weight * rmsnorm(y * (1 + w_post)) (eps 1e-8), bf16."""
    t = tl.program_id(0)
    c = tl.arange(0, H)
    pw = tl.load(pw_ptr + c)
    acc = tl.zeros([H], tl.float32)
    for k in tl.static_range(TOPK):
        row = tl.load(rowmap_ptr + t * TOPK + k)
        if row >= 0:
            if FT:
                tile = tl.load(gtile_ptr + row // G)
                if tile >= 0:
                    seen = tl.atomic_add(done_ptr + tile, 0, sem="acquire")
                    while seen < NEED:
                        seen = tl.atomic_add(done_ptr + tile, 0, sem="acquire")
            pos = (c // 128) * 128 + ((c // 8) % 2) * 64 + ((c // 64) % 2) * 32 + ((c // 16) % 4) * 8 + c % 8
            yv = (tl.load(y_ptr + row.to(tl.int64) * H + pos, cache_modifier=".cg") if FT else tl.load(y_ptr + row.to(tl.int64) * H + pos)).to(tl.float32) * pw
            yv = yv * tl.rsqrt(tl.sum(yv * yv, 0) / H + eps)
            acc += tl.load(w_ptr + t * TOPK + k) * yv
    tl.store(out_ptr + t.to(tl.int64) * H + c, acc.to(tl.bfloat16))


@triton.jit
def _pf_plan5(cnt_ptr, cursor_ptr, tiles_ptr, meta_ptr, chunk_ptr, meta5_ptr,
              TMMAX: tl.constexpr, G: tl.constexpr, TILES: tl.constexpr, LOCAL: tl.constexpr, LT: tl.constexpr,
              gtile_ptr=None, done_ptr=None, FT: tl.constexpr = 0, NGB: tl.constexpr = 1, REM_E5: tl.constexpr = 0):
    """Size-sorted tiles (128 rows, then 64-row and 32-row remainders) and the e5 chunk list (experts
    of at most LT rows, remainders of at most REM_E5 rows)."""
    e = tl.arange(0, LOCAL)
    tl.extra.cuda.gdc_launch_dependents()
    c = tl.load(cnt_ptr + e)
    nfull = c // TMMAX
    rem_rows = c - nfull * TMMAX
    rg = (rem_rows + G - 1) // G
    prem = tl.where(rg == 3, 4 * G, rg * G)
    padded = nfull * TMMAX + prem
    seg = tl.cumsum(padded, 0) - padded
    tl.store(cursor_ptr + e, seg)
    light = (c > 0) & (c <= LT)
    rem_e5 = (~light) & (rem_rows > 0) & (rem_rows <= REM_E5)
    has_rem = (rg > 0) & (~rem_e5)
    nt = tl.where(light, 0, nfull + tl.where(has_rem, 1, 0))
    total = tl.sum(nt, 0)
    t = tl.arange(0, TILES)
    c4 = tl.where(light, 0, nfull + tl.where(has_rem & (rg >= 3), 1, 0))
    c2 = tl.where(light, 0, tl.where(has_rem & (rg == 2), 1, 0))
    c1 = tl.where(light, 0, tl.where(has_rem & (rg == 1), 1, 0))
    o4 = tl.cumsum(c4, 0) - c4
    o2 = tl.cumsum(c2, 0) - c2
    o1 = tl.cumsum(c1, 0) - c1
    t4 = tl.sum(c4, 0)
    t2 = tl.sum(c2, 0)
    k4 = t < t4
    k2 = (t >= t4) & (t < t4 + t2)
    u2 = t - t4
    u1 = t - t4 - t2
    s4 = (o4[None, :] <= t[:, None]) & ((o4 + c4)[None, :] > t[:, None])
    s2 = (o2[None, :] <= u2[:, None]) & ((o2 + c2)[None, :] > u2[:, None])
    s1 = (o1[None, :] <= u1[:, None]) & ((o1 + c1)[None, :] > u1[:, None])
    own4 = tl.sum(tl.where(s4, e[None, :], 0), 1)
    own2 = tl.sum(tl.where(s2, e[None, :], 0), 1)
    own1 = tl.sum(tl.where(s1, e[None, :], 0), 1)
    start4 = tl.sum(tl.where(s4, seg[None, :], 0), 1) + (t - tl.sum(tl.where(s4, o4[None, :], 0), 1)) * TMMAX
    rem = nfull * TMMAX
    start2 = tl.sum(tl.where(s2, (seg + rem)[None, :], 0), 1)
    start1 = tl.sum(tl.where(s1, (seg + rem)[None, :], 0), 1)
    m = t < total
    tl.store(tiles_ptr + t * 4 + 0, tl.where(k4, own4, tl.where(k2, own2, own1)), mask=m)
    tl.store(tiles_ptr + t * 4 + 1, tl.where(k4, start4, tl.where(k2, start2, start1)), mask=m)
    tl.store(tiles_ptr + t * 4 + 2, tl.where(k4, TMMAX, tl.where(k2, 2 * G, G)), mask=m)
    tl.store(meta_ptr, total)
    if FT:
        tl.store(done_ptr + t, tl.zeros([TILES], tl.int32))
        gb = tl.arange(0, NGB)
        tl.store(gtile_ptr + gb, tl.full([NGB], -1, tl.int32))
        tl.debug_barrier()
        tr0 = tl.load(tiles_ptr + t * 4 + 1, mask=m, other=0)
        ttm = tl.load(tiles_ptr + t * 4 + 2, mask=m, other=0)
        for j in tl.static_range(4):
            tl.store(gtile_ptr + tr0 // G + j, t, mask=m & (j * G < ttm))
    in_e5 = light | rem_e5
    c_e5 = tl.where(rem_e5, rem_rows, c)
    seg_e5 = tl.where(rem_e5, seg + nfull * TMMAX, seg)
    key = tl.where(in_e5, (LT + 1 - c_e5) * LOCAL + e, (LT + 2) * LOCAL + e)
    own = tl.sort(key) % LOCAL
    pick = own[:, None] == e[None, :]
    cs = tl.sum(tl.where(pick, c_e5[None, :], 0), 1)
    ss = tl.sum(tl.where(pick, seg_e5[None, :], 0), 1)
    nl = tl.sum(in_e5.to(tl.int32), 0)
    m5 = e < nl
    tl.store(chunk_ptr + e * 4 + 0, own, mask=m5)
    tl.store(chunk_ptr + e * 4 + 1, ss, mask=m5)
    tl.store(chunk_ptr + e * 4 + 2, ss + cs, mask=m5)
    tl.store(chunk_ptr + e * 4 + 3, cs, mask=m5)
    tl.store(meta5_ptr, nl)
    tl.store(meta5_ptr + 1, 0)
    tl.store(meta5_ptr + 2 + e, tl.zeros([LOCAL], tl.int32))


_LW16 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 0, 1, 0, 0], [8, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0]],
    lane_bases=[[0, 1, 0, 0, 0, 0], [0, 2, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0]],
    warp_bases=[[16, 0, 0, 0, 0, 0], [32, 0, 0, 0, 0, 0]], block_bases=[], shape=[64, 4, 2, 2, 2, 2]))
_E_TMA = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=16, rank=2)


@gluon.jit
def _x8(v):
    v2 = gl.join(v, v)
    v4 = gl.join(v2, v2)
    return gl.join(v4, v4)


_ROT4_PTX = gl.constexpr("""
{
.reg .b32 t, u, w, w10, a4, a6, r2;
.reg .b16 sl, sh;
.reg .b32 s0, s1;
mov.b32 {sl, sh}, $24;
mov.b32 s0, {sl, sl};
mov.b32 s1, {sh, sh};
mov.b32 w, $8;
shf.l.wrap.b32 w10, w, w, 10;
shl.b32 a4, w, 4;
shl.b32 a6, w, 6;
shr.u32 r2, w, 2;
and.b32 t, w, 0x81c081c0;
mul.rn.bf16x2 $0, t, s0;
and.b32 t, w10, 0x81c081c0;
mul.rn.bf16x2 $2, t, s0;
and.b32 t, a4, 0x81c081c0;
mul.rn.bf16x2 $4, t, s0;
xor.b32 t, a6, r2;
and.b32 t, t, 0x81c081c0;
mul.rn.bf16x2 $6, t, s0;
mov.b32 w, $10;
shf.l.wrap.b32 w10, w, w, 10;
shl.b32 a4, w, 4;
shl.b32 a6, w, 6;
shr.u32 r2, w, 2;
and.b32 t, w, 0x81c081c0;
mul.rn.bf16x2 $1, t, s1;
and.b32 t, w10, 0x81c081c0;
mul.rn.bf16x2 $3, t, s1;
and.b32 t, a4, 0x81c081c0;
mul.rn.bf16x2 $5, t, s1;
xor.b32 t, a6, r2;
and.b32 t, t, 0x81c081c0;
mul.rn.bf16x2 $7, t, s1;
}
""")
_CU_SCALE_PTX = gl.constexpr("""
{
.reg .b32 t;
and.b32 t, $2, 0x00FF00FF;
mad.lo.u32 $0, t, 16, 0x70007000;
and.b32 t, $2, 0xFF00FF00;
shr.u32 t, t, 4;
or.b32 $1, t, 0x70007000;
}
""")
_CU_BOX = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)


_CODE4_SL = gl.constexpr(gl.SharedLinearLayout(offset_bases=[[0, 0, 1], [0, 0, 2], [0, 1, 0], [0, 2, 0], [1, 0, 0],
                                                             [2, 0, 0], [4, 0, 0], [16, 0, 0], [32, 0, 0], [8, 0, 0]]))
_LWC4 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 1], [0, 0, 2], [8, 0, 0]], lane_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
    warp_bases=[[16, 0, 0], [32, 0, 0]], block_bases=[], shape=[64, 4, 4]))
_SW_SL = gl.constexpr(gl.SharedLinearLayout(offset_bases=[[0, 0, 1], [0, 0, 2], [0, 1, 0], [0, 2, 0], [0, 4, 0],
                                                          [1, 0, 0], [2, 0, 0]]))
_LSW = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[], lane_bases=[[0, 0, 1], [0, 0, 2], [0, 1, 0], [0, 2, 0], [0, 4, 0]], warp_bases=[[1, 0, 0], [2, 0, 0]],
    block_bases=[], shape=[4, 8, 4]))


@gluon.jit
def _cu_load(w_s, s_s, st):
    """Stage buffer st (one tile's record): codes [64, 4, 4] words and the two chunks' scale pair registers."""
    w4 = w_s.index(st)._reinterpret(gl.int32, [64, 4, 4], _CODE4_SL).load(_LWC4)
    sw = s_s.index(st)._reinterpret(gl.int32, [4, 8, 4], _SW_SL).load(_LSW)
    se, so = gl.inline_asm_elementwise(_CU_SCALE_PTX, "=r,=r,r", [sw], dtype=(gl.int32, gl.int32), is_pure=True, pack=1)
    wlo, whi = gl.split(gl.permute(gl.reshape(w4, [64, 4, 2, 2]), (0, 1, 3, 2)))
    return wlo, whi, _v2_rows2(se, 64), _v2_rows2(so, 64)


@gluon.jit
def _pf_adv(s, ph, NS: gl.constexpr):
    s += 1
    if s == NS:
        s = 0
        ph ^= 1
    return s, ph


@gluon.jit
def _pf_stream(e, q, r0, dcw, dcs, dx, w_s, s_s, x_s, ready, empty, s, ph, NB: gl.constexpr, G: gl.constexpr,
               NS: gl.constexpr, NKC: gl.constexpr, NWG: gl.constexpr, NGRP: gl.constexpr, k0: gl.constexpr = 0):
    for kk in range(k0, NKC // 2):
        hmbar.wait(empty.index(s), ph ^ 1)
        fence_async_shared()
        hmbar.expect(ready.index(s), NWG * 4608 + 2 * NB * G * 128)
        for w in gl.static_range(NWG):
            rec = ((e * NGRP + (q * NWG) // 4) * (NKC // 2) + kk) * 4 + (q * NWG) % 4 + w
            htma.async_copy_global_to_shared(dcw, [rec * 9, 0], ready.index(s), w_s.index(s * NWG + w))
            htma.async_copy_global_to_shared(dcs, [rec * 9 + 8, 0], ready.index(s), s_s.index(s * NWG + w))
        for u in gl.static_range(2):
            for j in gl.static_range(NB):
                htma.async_copy_global_to_shared(dx, [r0 + j * G, (2 * kk + u) * 64], ready.index(s),
                                                 x_s.index(s * 2 + u).slice(j * G, G, dim=0))
        s, ph = _pf_adv(s, ph, NS)
    return s, ph


@gluon.jit
def _pf_wpre(e, q, dcw, dcs, w_s, s_s, ready, NB: gl.constexpr, G: gl.constexpr, NPRE: gl.constexpr,
             NKC: gl.constexpr, NWG: gl.constexpr, NGRP: gl.constexpr):
    for kk in gl.static_range(NPRE):
        hmbar.expect(ready.index(kk), NWG * 4608 + 2 * NB * G * 128)
        for w in gl.static_range(NWG):
            rec = ((e * NGRP + (q * NWG) // 4) * (NKC // 2) + kk) * 4 + (q * NWG) % 4 + w
            htma.async_copy_global_to_shared(dcw, [rec * 9, 0], ready.index(kk), w_s.index(kk * NWG + w))
            htma.async_copy_global_to_shared(dcs, [rec * 9 + 8, 0], ready.index(kk), s_s.index(kk * NWG + w))


@gluon.jit
def _pf_xpre(r0, dx, x_s, ready, NB: gl.constexpr, G: gl.constexpr, NPRE: gl.constexpr, NKC: gl.constexpr):
    """The activation boxes of the stages _pf_wpre started, after the wait."""
    for kk in gl.static_range(NPRE):
        for u in gl.static_range(2):
            for j in gl.static_range(NB):
                htma.async_copy_global_to_shared(dx, [r0 + j * G, (2 * kk + u) * 64], ready.index(kk),
                                                 x_s.index(kk * 2 + u).slice(j * G, G, dim=0))




@gluon.jit
def _pf_producer(meta_ptr, tiles_ptr, dcw, dcs, dx, w_s, s_s, x_s, ready, empty,
                 NP: gl.constexpr, NKC: gl.constexpr, NS: gl.constexpr, G: gl.constexpr, NWG: gl.constexpr,
                 NGRP: gl.constexpr, SNAKE: gl.constexpr = False, PDL: gl.constexpr = 0):
    NPRE: gl.constexpr = NS if NS < NKC // 2 else NKC // 2
    nitems = gl.load(meta_ptr) * NP
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    if PDL:
        zero = nitems * 0
        e = zero
        q = zero
        r0 = zero
        tm = zero
        if pid < nitems:
            t = pid // NP
            q = pid % NP
            e = gl.load(tiles_ptr + t * 4 + 0)
            r0 = gl.load(tiles_ptr + t * 4 + 1)
            tm = gl.load(tiles_ptr + t * 4 + 2)
            if tm == 4 * G:
                _pf_wpre(e, q, dcw, dcs, w_s, s_s, ready, 4, G, NPRE, NKC, NWG, NGRP)
            elif tm == 2 * G:
                _pf_wpre(e, q, dcw, dcs, w_s, s_s, ready, 2, G, NPRE, NKC, NWG, NGRP)
            else:
                _pf_wpre(e, q, dcw, dcs, w_s, s_s, ready, 1, G, NPRE, NKC, NWG, NGRP)
        gl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
        s = zero + NPRE % NS
        ph = zero + NPRE // NS
        if pid < nitems:
            if tm == 4 * G:
                _pf_xpre(r0, dx, x_s, ready, 4, G, NPRE, NKC)
                s, ph = _pf_stream(e, q, r0, dcw, dcs, dx, w_s, s_s, x_s, ready, empty, s, ph, 4, G, NS, NKC, NWG, NGRP, NPRE)
            elif tm == 2 * G:
                _pf_xpre(r0, dx, x_s, ready, 2, G, NPRE, NKC)
                s, ph = _pf_stream(e, q, r0, dcw, dcs, dx, w_s, s_s, x_s, ready, empty, s, ph, 2, G, NS, NKC, NWG, NGRP, NPRE)
            else:
                _pf_xpre(r0, dx, x_s, ready, 1, G, NPRE, NKC)
                s, ph = _pf_stream(e, q, r0, dcw, dcs, dx, w_s, s_s, x_s, ready, empty, s, ph, 1, G, NS, NKC, NWG, NGRP, NPRE)
    else:
        s = 0
        ph = 0
    for r in range(PDL, (nitems + nprog - 1) // nprog):
        it = r * nprog + (nprog - 1 - pid if (SNAKE and r % 2 == 1) else pid)
        if it < nitems:
            t = it // NP
            q = it % NP
            e = gl.load(tiles_ptr + t * 4 + 0)
            r0 = gl.load(tiles_ptr + t * 4 + 1)
            tm = gl.load(tiles_ptr + t * 4 + 2)
            if tm == 4 * G:
                s, ph = _pf_stream(e, q, r0, dcw, dcs, dx, w_s, s_s, x_s, ready, empty, s, ph, 4, G, NS, NKC, NWG, NGRP)
            elif tm == 2 * G:
                s, ph = _pf_stream(e, q, r0, dcw, dcs, dx, w_s, s_s, x_s, ready, empty, s, ph, 2, G, NS, NKC, NWG, NGRP)
            else:
                s, ph = _pf_stream(e, q, r0, dcw, dcs, dx, w_s, s_s, x_s, ready, empty, s, ph, 1, G, NS, NKC, NWG, NGRP)




@gluon.jit
def _pf_mainloop(w_s, s_s, x_s, ready, empty, s, ph, WG: gl.constexpr, TM: gl.constexpr, NS: gl.constexpr,
                 NKC: gl.constexpr, NWG: gl.constexpr, PRE: gl.constexpr = False):
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, TM, 16])
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    acc = gl.zeros([64, TM], gl.float32, layout=mma)
    if PRE:
        hmbar.wait(ready.index(s), ph)
        wlo, whi, p0, p1 = _cu_load(w_s, s_s, s * NWG + WG)
    for kk in range(NKC // 2):
        if PRE:
            a0 = _v2_dec(wlo, p0, 64, a_l)
            a1 = _v2_dec(whi, p1, 64, a_l)
            acc = warpgroup_mma(a0, x_s.index(2 * s).slice(0, TM, dim=0).permute((1, 0)), acc, is_async=True)
            acc = warpgroup_mma(a1, x_s.index(2 * s + 1).slice(0, TM, dim=0).permute((1, 0)), acc, is_async=True)
            sn, phn = _pf_adv(s, ph, NS)
            hmbar.wait(ready.index(sn), phn, pred=kk + 1 < NKC // 2)
            wlo, whi, p0, p1 = _cu_load(w_s, s_s, sn * NWG + WG)
            acc, a0, a1 = warpgroup_mma_wait(num_outstanding=0, deps=(acc, a0, a1))
        else:
            hmbar.wait(ready.index(s), ph)
            wlo, whi, p0, p1 = _cu_load(w_s, s_s, s * NWG + WG)
            gl.static_assert(NWG == 4)
            a = _v2_dec(wlo, p0, 64, a_l)
            acc = warpgroup_mma(a, x_s.index(2 * s).slice(0, TM, dim=0).permute((1, 0)), acc, is_async=True)
            acc, a = warpgroup_mma_wait(num_outstanding=0, deps=(acc, a))
            a = _v2_dec(whi, p1, 64, a_l)
            acc = warpgroup_mma(a, x_s.index(2 * s + 1).slice(0, TM, dim=0).permute((1, 0)), acc, is_async=True)
            acc, a = warpgroup_mma_wait(num_outstanding=0, deps=(acc, a))
        hmbar.arrive(empty.index(s), count=1)
        s, ph = _pf_adv(s, ph, NS)
    return acc, s, ph




# Match Marlin's BF16 rounding before global scales and activation.cuh's SiLU order.
_SILUMUL_ASM = gl.constexpr("{ .reg .f32 t; mul.ftz.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.ftz.f32 t, t, 0f3F800000; "
                            "div.approx.ftz.f32 t, $1, t; mul.ftz.f32 $0, $2, t; }")
_SILUMUL_CON = gl.constexpr("=f,f,f")


@gluon.jit
def _pf_silu_mul(g, u):
    v = gl.inline_asm_elementwise(_SILUMUL_ASM, _SILUMUL_CON, [g, u], dtype=gl.float32, is_pure=True, pack=1)
    return v


@gluon.jit
def _pf_mrnd(acc, gs):
    y = _pf_rt1(acc) * gs
    return y


_PFRT2_ASM = gl.constexpr("{ .reg .b32 t; cvt.rn.bf16x2.f32 t, $2, $3; and.b32 $0, t, 0xffff0000; shl.b32 $1, t, 16; }")
_PFRT2_CON = gl.constexpr("=f,=f,f,f")
_PFRT1_ASM = gl.constexpr("{ .reg .b32 t; shr.u32 t, $1, 16; and.b32 t, t, 1; add.u32 t, t, 0x7fff; add.u32 t, t, $1; and.b32 $0, t, 0xffff0000; }")
_PFRT1_CON = gl.constexpr("=f,f")


@gluon.jit
def _pf_rt1(x):
    """round-to-nearest-even to bf16 precision, kept in f32 (integer form; finite x)."""
    return gl.inline_asm_elementwise(_PFRT1_ASM, _PFRT1_CON, [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _pf_rt2(a, b):
    a2, b2 = gl.inline_asm_elementwise(_PFRT2_ASM, _PFRT2_CON, [a, b], dtype=(gl.float32, gl.float32), is_pure=True, pack=1)
    return a2, b2


@gluon.jit
def _pf_epi_smem(acc, gs, e_s, TM: gl.constexpr, WG: gl.constexpr, IS13: gl.constexpr):
    NE: gl.constexpr = 1 if IS13 else 2
    lo, hi = gl.split(gl.permute(gl.reshape(acc, [4, 2, 8, TM]), (0, 2, 3, 1)))
    lo, hi = _pf_rt2(lo, hi)
    lo = lo * gs
    hi = hi * gs
    if IS13:
        g, u = _pf_rt2(lo, hi)
        v = gl.reshape(_pf_silu_mul(g, u), [32, TM]).to(gl.bfloat16)
        e_s.index(WG * NE).slice(0, TM, dim=0).store(gl.permute(v, (1, 0)))
    else:
        e_s.index(WG * NE).slice(0, TM, dim=0).store(gl.permute(gl.reshape(lo.to(gl.bfloat16), [32, TM]), (1, 0)))
        e_s.index(WG * NE + 1).slice(0, TM, dim=0).store(gl.permute(gl.reshape(hi.to(gl.bfloat16), [32, TM]), (1, 0)))


@gluon.jit
def _tms_signal(done_ptr, tile):
    gl.inline_asm_elementwise("cp.async.bulk.wait_group 0; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1)
    _e5_fence_global(4)
    gl.barrier()
    L: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    lane = gl.arange(0, 128, layout=L)
    ptr = done_ptr + (tile + 1) + lane * 0
    gl.inline_asm_elementwise(
        "{ .reg .pred p; setp.eq.s32 p, $1, 0; @p red.release.gpu.global.add.s32 [$2], 1; mov.b32 $0, 0; }",
        "=r,r,l", [lane, ptr], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _pf_item(e, r0, q, gs, tiles_ptr, nit, nitems, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, s, ph, WG: gl.constexpr, NB: gl.constexpr,
             G: gl.constexpr, NS: gl.constexpr, NKC: gl.constexpr, IS13: gl.constexpr, NWG: gl.constexpr,
             PRELD: gl.constexpr = 0, SIG: gl.constexpr = 0, done_ptr=None, ptile=0, NP: gl.constexpr = 1):
    TM: gl.constexpr = NB * G
    NE: gl.constexpr = 1 if IS13 else 2
    acc, s, ph = _pf_mainloop(w_s, s_s, x_s, ready, empty, s, ph, WG, TM, NS, NKC, NWG,
                                 PRELD > 0 and NWG == 2)

    nvalid = nit < nitems
    nt = gl.maximum(gl.minimum(nit, nitems - 1), 0) // NP
    ne = gl.load(tiles_ptr + nt * 4 + 0)
    nr0 = gl.load(tiles_ptr + nt * 4 + 1)
    ntm = gl.load(tiles_ptr + nt * 4 + 2)
    ngs = gl.load(gs_ptr + ne, mask=nvalid, other=0.0)
    htma.store_wait(0)
    gl.barrier()
    if SIG:
        _tms_signal(done_ptr, ptile)
    _pf_epi_smem(acc, gs, e_s, TM, WG, IS13)
    p = (NWG // 2) * q + WG // 2
    wh: gl.constexpr = WG % 2
    fence_async_shared()
    gl.barrier()
    for j in gl.static_range(NB):
        if IS13:
            htma.async_copy_shared_to_global(do, [r0 + j * G, 64 * p + 32 * wh],
                                             e_s.index(WG * NE).slice(j * G, G, dim=0))
        else:
            htma.async_copy_shared_to_global(do, [r0 + j * G, 128 * p + 32 * wh],
                                             e_s.index(WG * NE).slice(j * G, G, dim=0))
            htma.async_copy_shared_to_global(do, [r0 + j * G, 128 * p + 64 + 32 * wh],
                                             e_s.index(WG * NE + 1).slice(j * G, G, dim=0))
    return s, ph, ne, nr0, ntm, ngs


@gluon.jit
def _pf_consumer(meta_ptr, tiles_ptr, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, WG: gl.constexpr,
                 NP: gl.constexpr, NKC: gl.constexpr, NS: gl.constexpr, G: gl.constexpr, IS13: gl.constexpr,
                 NWG: gl.constexpr, SNAKE: gl.constexpr = False, PRELD: gl.constexpr = 0,
                 SIG: gl.constexpr = 0, done_ptr=None):
    nitems = gl.load(meta_ptr) * NP
    ptile = nitems * 0 - 1
    s = 0
    ph = 0
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    t0 = gl.maximum(gl.minimum(pid, nitems - 1), 0) // NP
    e = gl.load(tiles_ptr + t0 * 4 + 0)
    r0 = gl.load(tiles_ptr + t0 * 4 + 1)
    tm = gl.load(tiles_ptr + t0 * 4 + 2)
    gs = gl.load(gs_ptr + e, mask=pid < nitems, other=0.0)
    for r in range((nitems + nprog - 1) // nprog):
        it = r * nprog + (nprog - 1 - pid if (SNAKE and r % 2 == 1) else pid)
        nit = (r + 1) * nprog + (nprog - 1 - pid if (SNAKE and (r + 1) % 2 == 1) else pid)
        if it < nitems:
            t = it // NP
            q = it % NP
            if tm == 4 * G:
                s, ph, e, r0, tm, gs = _pf_item(e, r0, q, gs, tiles_ptr, nit, nitems, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, s, ph, WG, 4, G, NS, NKC, IS13, NWG, PRELD, SIG=SIG, done_ptr=done_ptr, ptile=ptile, NP=NP)
            elif tm == 2 * G:
                s, ph, e, r0, tm, gs = _pf_item(e, r0, q, gs, tiles_ptr, nit, nitems, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, s, ph, WG, 2, G, NS, NKC, IS13, NWG, PRELD, SIG=SIG, done_ptr=done_ptr, ptile=ptile, NP=NP)
            else:
                s, ph, e, r0, tm, gs = _pf_item(e, r0, q, gs, tiles_ptr, nit, nitems, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, s, ph, WG, 1, G, NS, NKC, IS13, NWG, PRELD, SIG=SIG, done_ptr=done_ptr, ptile=ptile, NP=NP)
            ptile = t
    htma.store_wait(0)
    if SIG:
        _tms_signal(done_ptr, ptile)


@gluon.jit
def _pf_gemm(meta_ptr, tiles_ptr, gs_ptr, dcw, dcs, dx, do,
             NP: gl.constexpr, NKC: gl.constexpr, NS: gl.constexpr, G: gl.constexpr, IS13: gl.constexpr,
             NWG: gl.constexpr, CREGS: gl.constexpr, WREGS: gl.constexpr, NGRP: gl.constexpr,
             TRIG: gl.constexpr = 0, SNAKE: gl.constexpr = False, PRELD: gl.constexpr = 0, PDL: gl.constexpr = 0,
             SIG: gl.constexpr = 0, done_ptr=None):
    TMMAX: gl.constexpr = 4 * G
    NE: gl.constexpr = 1 if IS13 else 2
    w_s = gl.allocate_shared_memory(gl.int32, [NS * NWG, 8, 128], dcw.layout)
    s_s = gl.allocate_shared_memory(gl.int32, [NS * NWG, 1, 128], dcs.layout)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [NS * 2, TMMAX, 64], dx.layout)
    e_s = gl.allocate_shared_memory(gl.bfloat16, [NWG * NE, TMMAX, 32], do.layout)
    ready = gl.allocate_shared_memory(gl.int64, [NS, 1], hmbar.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NS, 1], hmbar.MBarrierLayout())
    for i in gl.static_range(NS):
        hmbar.init(ready.index(i), count=1)
        hmbar.init(empty.index(i), count=NWG)
    if TRIG:
        gl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
                                  is_pure=False, pack=1)
    if NWG == 2:
        gl.static_assert(PDL == 1)
        gl.warp_specialize([
            (_pf_consumer, (meta_ptr, tiles_ptr, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, 0, NP, NKC, NS, G, IS13, NWG, SNAKE, PRELD, SIG, done_ptr)),
            (_pf_consumer, (meta_ptr, tiles_ptr, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, 1, NP, NKC, NS, G, IS13, NWG, SNAKE, PRELD, SIG, done_ptr)),
            (_pf_producer, (meta_ptr, tiles_ptr, dcw, dcs, dx, w_s, s_s, x_s, ready, empty, NP, NKC, NS, G, NWG, NGRP, SNAKE, PDL)),
        ], [4, 1], [CREGS, WREGS])
    else:
        gl.warp_specialize([
            (_pf_consumer, (meta_ptr, tiles_ptr, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, 0, NP, NKC, NS, G, IS13, NWG, SNAKE, PRELD, SIG, done_ptr)),
            (_pf_consumer, (meta_ptr, tiles_ptr, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, 1, NP, NKC, NS, G, IS13, NWG, SNAKE, PRELD, SIG, done_ptr)),
            (_pf_consumer, (meta_ptr, tiles_ptr, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, 2, NP, NKC, NS, G, IS13, NWG, SNAKE, PRELD, SIG, done_ptr)),
            (_pf_consumer, (meta_ptr, tiles_ptr, gs_ptr, do, e_s, w_s, s_s, x_s, ready, empty, 3, NP, NKC, NS, G, IS13, NWG, SNAKE, PRELD, SIG, done_ptr)),
            (_pf_producer, (meta_ptr, tiles_ptr, dcw, dcs, dx, w_s, s_s, x_s, ready, empty, NP, NKC, NS, G, NWG, NGRP, SNAKE, PDL)),
        ], [4, 4, 4, 1], [CREGS, CREGS, CREGS, WREGS])


def _desc(t, G, cols=64):
    return TensorDescriptor.from_tensor(t, [G, cols], _X_TMA if cols == 64 else _E_TMA)


@gluon.jit
def _e5_fence_global(NW: gl.constexpr):
    """fence.proxy.async.global: generic-proxy global writes (inter, by other CTAs) before async-proxy (TMA) reads."""
    L: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    z = gl.full([32 * NW], 0, gl.int32, layout=L)
    gl.inline_asm_elementwise("fence.proxy.async.global; mov.b32 $0, $1;", "=r,r", [z], dtype=gl.int32,
                              is_pure=False, pack=1)


_E5_ACC_BIAS = gl.constexpr(2.0 ** 7)


MMA_L = gl.constexpr(gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8]))


L3 = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [8, 0, 0]],
    lane_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
    warp_bases=[[16, 0, 0], [32, 0, 0]], block_bases=[], shape=[64, 4, 8]))


@gluon.jit
def _wsplit4(w3, BN: gl.constexpr):
    """Packed words [BN, 4, 8] (word w = 4 c1 + 2 c0 + wl) -> the four K chunks c = 2 c1 + c0, each [BN, 4, 2]."""
    lo, hi = gl.split(gl.permute(gl.reshape(w3, [BN, 4, 2, 2, 2]), (0, 1, 4, 2, 3)))
    c0, c2 = gl.split(lo)
    c1, c3 = gl.split(hi)
    return c0, c1, c2, c3


@gluon.jit
def _gu_split(t, BN: gl.constexpr, BM: gl.constexpr):
    """[BN, BM] with rows 16 s + 8 g + i -> (g = 0 part, g = 1 part), each [BN / 16, 8, BM] (row 8 apart: one thread)."""
    return gl.split(gl.permute(gl.reshape(t, [BN // 16, 2, 8, BM]), (0, 2, 3, 1)))


L2W = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0]], lane_bases=[[0, 8], [0, 16], [1, 0], [2, 0], [4, 0]],
    warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[64, 32]))


ENG_MMA3_32 = gl.constexpr(gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16]))


ENG_LSW = gl.constexpr(gl.DistributedLinearLayout(
    reg_bases=[[8, 0]],
    lane_bases=[[0, 1], [0, 2], [1, 0], [2, 0], [4, 0]],
    warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[64, 4]))


@gluon.jit
def _v2_rows2(sg, BN: gl.constexpr):
    """[BN / 16, 8, 4] -> [BN, 4, 2]: the same value for rows r and r + 8 and both words of the chunk."""
    sr = gl.reshape(gl.permute(gl.join(sg, sg), (0, 3, 1, 2)), [BN, 4])
    return gl.join(sr, sr)


@gluon.jit
def _v2_scale_pairs4(sw, BN: gl.constexpr):
    """v2 scale words [BN, 4] -> the four groups' bf16x2 pair registers, each int32 [BN, 4, 2]."""
    wa, wb = gl.split(gl.permute(gl.reshape(sw, [BN // 16, 2, 8, 4]), (0, 2, 3, 1)))
    s0, s1 = gl.inline_asm_elementwise(_CU_SCALE_PTX, "=r,=r,r", [wa], dtype=(gl.int32, gl.int32), is_pure=True, pack=1)
    s2, s3 = gl.inline_asm_elementwise(_CU_SCALE_PTX, "=r,=r,r", [wb], dtype=(gl.int32, gl.int32), is_pure=True, pack=1)
    return _v2_rows2(s0, BN), _v2_rows2(s1, BN), _v2_rows2(s2, BN), _v2_rows2(s3, BN)


_CU_CODE_SL = gl.constexpr(gl.SharedLinearLayout(offset_bases=[[0, 1], [0, 2], [0, 8], [0, 16], [1, 0], [2, 0],
                                                               [4, 0], [16, 0], [32, 0], [8, 0], [0, 4]]))


_CU_SCALE_SL = gl.constexpr(gl.SharedLinearLayout(offset_bases=[[0, 1], [0, 2], [1, 0], [2, 0], [4, 0], [16, 0],
                                                                [32, 0], [8, 0]]))


@gluon.jit
def _v2_dec(wc, spc, BN: gl.constexpr, a_l: gl.constexpr):
    """rot4 decode of one 64-wide K chunk: words [BN, 4, 2] + the group's pair registers -> the MMA's A operand."""
    w16 = gl.convert_layout(_x8(wc), _LW16)
    s16 = gl.convert_layout(_x8(spc), _LW16)
    t = gl.inline_asm_elementwise(_ROT4_PTX, "=r,=r,=r,=r,=r,=r,=r,=r," + ",".join(["r"] * 32), [w16, s16],
                                  dtype=gl.bfloat16, is_pure=True, pack=16)
    return gl.convert_layout(gl.reshape(gl.permute(t, (0, 2, 5, 4, 1, 3)), [BN, 64]), a_l)


@gluon.jit
def _v2_mma(wc, spc, xb, acc, BN: gl.constexpr, a_l: gl.constexpr, b_l: gl.constexpr, V2M: gl.constexpr):
    """rot4 decode of one 64-wide K chunk and its MMA: wgmma, or (V2M) mma_v2 with the activations loaded in b_l."""
    if V2M:
        return mma_v2(_v2_dec(wc, spc, BN, a_l), xb.permute((1, 0)).load(b_l), acc)
    else:
        return warpgroup_mma(_v2_dec(wc, spc, BN, a_l), xb.permute((1, 0)), acc)


@gluon.jit
def _e5_item2(it, n13, chunk_ptr, NI13: gl.constexpr, NI2: gl.constexpr, KS2: gl.constexpr):
    """Item -> (chunk slot, weight-tile group, K part of a W2 item (0 for W13), expert, r0, r1)."""
    if it < n13:
        slot = it // NI13
        pr = it % NI13
        kh = 0
    else:
        j = it - n13
        slot = j // (NI2 * KS2)
        pr = (j % (NI2 * KS2)) // KS2
        kh = j % KS2
    return slot, pr, kh, gl.load(chunk_ptr + slot * 4 + 0), gl.load(chunk_ptr + slot * 4 + 1), \
        gl.load(chunk_ptr + slot * 4 + 2)


@gluon.jit
def _e5_stream(wrow, r0, dw, ds, dx, w_s, s_s, x_s, ready, empty, s, ph, k0, nkb,
               NB: gl.constexpr, KB: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr, TP: gl.constexpr):
    for k in range(k0, k0 + nkb):
        hmbar.wait(empty.index(s), ph ^ 1)
        fence_async_shared()
        hmbar.expect(ready.index(s), TP * BN * 144 + 4 * NB * 128)
        for j in gl.static_range(TP):
            rbase = wrow + (j * (KB * 8) + k * 8) * 9
            for h in gl.static_range(2):
                htma.async_copy_global_to_shared(dw, [rbase + 36 * h, 0], ready.index(s),
                                                 w_s.index(s * TP + j).slice(8 * h, 8, dim=0))
                htma.async_copy_global_to_shared(ds, [rbase + 36 * h + 8, 0], ready.index(s),
                                                 s_s.index(s * TP + j).slice(h, 1, dim=0))
        for c in gl.static_range(4):
            htma.async_copy_global_to_shared(dx, [r0, k * 256 + 64 * c], ready.index(s),
                                             x_s.index(s * 4 + c).slice(0, NB, dim=0))
        s, ph = _pf_adv(s, ph, NS)
    return s, ph


@gluon.jit
def _e5_stream_nb(is13, nr, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8, x2_16, x2_32, w_s, s_s, x_s,
                  ready, empty, s, ph, k0, nkb, KB: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr, TP: gl.constexpr):
    """The item's ring stages with the smallest activation box (8, 16 or 32 rows) that covers its nr rows."""
    if is13:
        if nr <= 8:
            s, ph = _e5_stream(wrow, r0, d13w, d13s, x13_8, w_s, s_s, x_s, ready, empty, s, ph, k0, nkb, 8, KB, BN, NS, TP)
        elif nr <= 16:
            s, ph = _e5_stream(wrow, r0, d13w, d13s, x13_16, w_s, s_s, x_s, ready, empty, s, ph, k0, nkb, 16, KB, BN, NS, TP)
        else:
            s, ph = _e5_stream(wrow, r0, d13w, d13s, x13_32, w_s, s_s, x_s, ready, empty, s, ph, k0, nkb, 32, KB, BN, NS, TP)
    else:
        if nr <= 8:
            s, ph = _e5_stream(wrow, r0, d2w, d2s, x2_8, w_s, s_s, x_s, ready, empty, s, ph, k0, nkb, 8, KB, BN, NS, TP)
        elif nr <= 16:
            s, ph = _e5_stream(wrow, r0, d2w, d2s, x2_16, w_s, s_s, x_s, ready, empty, s, ph, k0, nkb, 16, KB, BN, NS, TP)
        else:
            s, ph = _e5_stream(wrow, r0, d2w, d2s, x2_32, w_s, s_s, x_s, ready, empty, s, ph, k0, nkb, 32, KB, BN, NS, TP)
    return s, ph


@gluon.jit
def _e5_producer(meta_ptr, chunk_ptr, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8, x2_16, x2_32,
                 w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty,
                 NT13: gl.constexpr, NT2: gl.constexpr, KB: gl.constexpr, BN: gl.constexpr, NS: gl.constexpr,
                 NI: gl.constexpr, TP: gl.constexpr, KS2: gl.constexpr):
    LI: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 1], [1, 0])
    NI13: gl.constexpr = NT13 // TP
    NI2: gl.constexpr = NT2 // TP
    nch = gl.load(meta_ptr)
    n13 = nch * NI13
    total = n13 + nch * NI2 * KS2
    zero = nch * 0
    s = zero
    ph = zero
    ii = 0
    iph = 0
    it = gl.atomic_add(meta_ptr + 1, 1, sem="relaxed")
    while it < total:
        hmbar.wait(it_empty.index(ii), iph ^ 1)
        it_s.index(ii).store(gl.full([1, 32], it, gl.int32, layout=LI))
        hmbar.arrive(it_ready.index(ii), count=1)
        ii += 1
        if ii == NI:
            ii = 0
            iph ^= 1
        slot, pr, kh, e, r0, r1 = _e5_item2(it, n13, chunk_ptr, NI13, NI2, KS2)
        is13 = it < n13
        if is13:
            k0 = 0
            nkb = KB
            wrow = ((e * (NT13 // 4) + ((pr * TP) >> 2)) * (KB * 8) + ((pr * TP) & 3)) * 9
        else:
            k0 = kh * (KB // KS2)
            nkb = KB // KS2
            wrow = ((e * (NT2 // 4) + ((pr * TP) >> 2)) * (KB * 8) + ((pr * TP) & 3)) * 9
            seen = gl.atomic_add(meta_ptr + 2 + slot, 0, sem="acquire")
            while seen < NI13:
                seen = gl.atomic_add(meta_ptr + 2 + slot, 0, sem="acquire")
            _e5_fence_global(1)
        s, ph = _e5_stream_nb(is13, r1 - r0, wrow, r0, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8,
                              x2_16, x2_32, w_s, s_s, x_s, ready, empty, s, ph, k0, nkb, KB, BN, NS, TP)
        it = gl.atomic_add(meta_ptr + 1, 1, sem="relaxed")
    hmbar.wait(it_empty.index(ii), iph ^ 1)
    it_s.index(ii).store(gl.full([1, 32], -1, gl.int32, layout=LI))
    hmbar.arrive(it_ready.index(ii), count=1)


@gluon.jit
def _pf_ypos(c):
    """The rot4 block's W2 output-column order: natural column c is stored at this position of y."""
    return (c // 128) * 128 + ((c // 8) % 2) * 64 + ((c // 64) % 2) * 32 + ((c // 16) % 4) * 8 + c % 8


@gluon.jit
def _e5_epi(acc, is13, tile, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, I: gl.constexpr,
            H: gl.constexpr, BN: gl.constexpr, BM: gl.constexpr, mma: gl.constexpr):
    """Consumer epilogue of one weight tile: W13 (SiLU, inter in W2's k' order, packed rows) or W2 (BF16 y rows)."""
    n_o = gl.arange(0, BN, layout=gl.SliceLayout(1, mma))
    m_o = gl.arange(0, BM, layout=gl.SliceLayout(0, mma))
    ro = r0 + m_o
    rv = ro < r1
    if is13:
        gsc = gl.load(gs13_ptr + e) * _E5_ACC_BIAS
        rows2 = gl.expand_dims(n_o, 1) + gl.expand_dims(m_o * 0, 0)
        ro2 = gl.expand_dims(ro, 0) + gl.expand_dims(n_o * 0, 1)
        msk2 = gl.expand_dims(rv, 0) & gl.expand_dims(n_o >= 0, 1)
        hg, hu = _gu_split(acc, BN, BM)
        rg, _ru = _gu_split(rows2, BN, BM)
        pg, _pu = _gu_split(ro2, BN, BM)
        mg, _mu = _gu_split(msk2.to(gl.int32), BN, BM)
        hg, hu = _pf_rt2(hg, hu)
        hg, hu = _pf_rt2(hg * gsc, hu * gsc)
        v = _pf_silu_mul(hg, hu)
        col = tile * (BN // 2) + (rg // 16) * 8 + rg % 8
        gl.store(inter_ptr + pg * I + col, v.to(gl.bfloat16), mask=mg != 0)
    else:
        y = _pf_mrnd(acc, gl.load(gs2_ptr + e) * _E5_ACC_BIAS)
        pair_o = gl.load(sorted_ptr + ro, mask=rv, other=0)
        optr = y_ptr + gl.expand_dims(pair_o, 0) * H + gl.expand_dims(_pf_ypos(tile * BN + n_o), 1)
        gl.store(optr, y.to(gl.bfloat16), mask=gl.expand_dims(rv, 0) & gl.expand_dims(n_o >= 0, 1))


@gluon.jit
def _e5_kblock(w_s, s_s, x_s, s, j, acc, BN: gl.constexpr, BM: gl.constexpr, a_l: gl.constexpr, TP: gl.constexpr,
               b_l: gl.constexpr, V2M: gl.constexpr):
    """Consumer: weight tile j of ring stage s (its 4 K chunks of 64) into acc."""
    wq = gl.convert_layout(gl.reshape(w_s.index(s * TP + j)._reinterpret(gl.int32, [BN, 32], _CU_CODE_SL)
                                      .load(L2W), [BN, 4, 8]), L3)
    q0, q1, q2, q3 = _wsplit4(wq, BN)
    p0, p1, p2, p3 = _v2_scale_pairs4(s_s.index(s * TP + j)._reinterpret(gl.int32, [BN, 4], _CU_SCALE_SL)
                                      .load(ENG_LSW), BN)
    acc = _v2_mma(q0, p0, x_s.index(s * 4 + 0).slice(0, BM, dim=0), acc, BN, a_l, b_l, V2M)
    acc = _v2_mma(q1, p1, x_s.index(s * 4 + 1).slice(0, BM, dim=0), acc, BN, a_l, b_l, V2M)
    acc = _v2_mma(q2, p2, x_s.index(s * 4 + 2).slice(0, BM, dim=0), acc, BN, a_l, b_l, V2M)
    acc = _v2_mma(q3, p3, x_s.index(s * 4 + 3).slice(0, BM, dim=0), acc, BN, a_l, b_l, V2M)
    return acc


@gluon.jit
def _e5_tile(it, n13, pr, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, w_s, s_s, x_s, ready, empty,
             s, ph, I: gl.constexpr, H: gl.constexpr, BN: gl.constexpr, KB: gl.constexpr, NS: gl.constexpr,
             BM: gl.constexpr, TP: gl.constexpr, KS2: gl.constexpr):
    V2M: gl.constexpr = BM <= 16
    mma: gl.constexpr = MMA_L if V2M else ENG_MMA3_32
    a_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    b_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    is13 = it < n13
    acc0 = gl.zeros([BN, BM], gl.float32, layout=mma)
    if is13:
        nkb = KB
    else:
        nkb = KB // KS2
    for k in range(nkb):
        hmbar.wait(ready.index(s), ph)
        acc0 = _e5_kblock(w_s, s_s, x_s, s, 0, acc0, BN, BM, a_l, TP, b_l, V2M)
        hmbar.arrive(empty.index(s), count=1)
        s += 1
        if s == NS:
            s = 0
            ph ^= 1
    _e5_epi(acc0, is13, pr * TP, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, I, H, BN, BM, mma)
    return s, ph


@gluon.jit
def _e5_consumer(meta_ptr, chunk_ptr, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr,
                 w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty,
                 I: gl.constexpr, H: gl.constexpr, NT13: gl.constexpr, NT2: gl.constexpr, KB: gl.constexpr,
                 BN: gl.constexpr, NS: gl.constexpr, NI: gl.constexpr, TP: gl.constexpr, KS2: gl.constexpr):
    LI: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, 4], [1, 0])
    NI13: gl.constexpr = NT13 // TP
    NI2: gl.constexpr = NT2 // TP
    n13 = gl.load(meta_ptr) * NI13
    s = 0
    ph = 0
    ii = 0
    iph = 0
    hmbar.wait(it_ready.index(ii), iph)
    it = gl.max(gl.max(it_s.index(ii).load(LI), axis=1), axis=0)
    gl.barrier()
    hmbar.arrive(it_empty.index(ii), count=1)
    while it >= 0:
        slot, pr, kh, e, r0, r1 = _e5_item2(it, n13, chunk_ptr, NI13, NI2, KS2)
        nr = r1 - r0
        if nr <= 8:
            s, ph = _e5_tile(it, n13, pr, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, w_s, s_s, x_s,
                             ready, empty, s, ph, I, H, BN, KB, NS, 8, TP, KS2)
        elif nr <= 16:
            s, ph = _e5_tile(it, n13, pr, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, w_s, s_s, x_s,
                             ready, empty, s, ph, I, H, BN, KB, NS, 16, TP, KS2)
        else:
            s, ph = _e5_tile(it, n13, pr, e, r0, r1, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr, w_s, s_s, x_s,
                             ready, empty, s, ph, I, H, BN, KB, NS, 32, TP, KS2)
        if it < n13:
            _e5_fence_global(4)
            gl.barrier()
            gl.atomic_add(meta_ptr + 2 + slot, 1, sem="release")
        ii += 1
        if ii == NI:
            ii = 0
            iph ^= 1
        hmbar.wait(it_ready.index(ii), iph)
        it = gl.max(gl.max(it_s.index(ii).load(LI), axis=1), axis=0)
        gl.barrier()
        hmbar.arrive(it_empty.index(ii), count=1)


@gluon.jit
def _e5_kernel(meta_ptr, chunk_ptr, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr,
               d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8, x2_16, x2_32,
               I: gl.constexpr, H: gl.constexpr, K: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
               BMAX: gl.constexpr, NS: gl.constexpr, WREGS: gl.constexpr, TP: gl.constexpr, KS2: gl.constexpr):
    """Light experts' W13 + SiLU and W2 (one TMA warp, one consumer warpgroup)."""
    NT13: gl.constexpr = 2 * I // BN
    NT2: gl.constexpr = H // BN
    KB: gl.constexpr = K // BK
    gl.static_assert(I // BK == KB)
    gl.static_assert((NT13 % TP == 0) & (NT2 % TP == 0))
    NI: gl.constexpr = 2
    gl.static_assert((BN == 64) & (BMAX == 32))
    w_s = gl.allocate_shared_memory(gl.int32, [NS * TP, 16, 128], d13w.layout)
    s_s = gl.allocate_shared_memory(gl.int32, [NS * TP, 2, 128], d13s.layout)
    x_s = gl.allocate_shared_memory(gl.bfloat16, [NS * 4, BMAX, 64], x13_8.layout)
    ready = gl.allocate_shared_memory(gl.int64, [NS, 1], hmbar.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [NS, 1], hmbar.MBarrierLayout())
    it_s = gl.allocate_shared_memory(gl.int32, [NI, 1, 32], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
    it_ready = gl.allocate_shared_memory(gl.int64, [NI, 1], hmbar.MBarrierLayout())
    it_empty = gl.allocate_shared_memory(gl.int64, [NI, 1], hmbar.MBarrierLayout())
    for i in gl.static_range(NS):
        hmbar.init(ready.index(i), count=1)
        hmbar.init(empty.index(i), count=1)
    for i in gl.static_range(NI):
        hmbar.init(it_ready.index(i), count=1)
        hmbar.init(it_empty.index(i), count=1)
    gl.warp_specialize([
        (_e5_consumer, (meta_ptr, chunk_ptr, sorted_ptr, gs13_ptr, gs2_ptr, inter_ptr, y_ptr,
                        w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty, I, H, NT13, NT2, KB, BN, NS, NI,
                        TP, KS2)),
        (_e5_producer, (meta_ptr, chunk_ptr, d13w, d13s, d2w, d2s, x13_8, x13_16, x13_32, x2_8, x2_16, x2_32,
                        w_s, s_s, x_s, ready, empty, it_s, it_ready, it_empty, NT13, NT2, KB, BN, NS, NI,
                        TP, KS2)),
    ], [1], [WREGS])

_PFCU_SRC = r"""
struct Maps {
  TMap x[2];
  TMap o;
};  // activation boxes (64 K x 128 / 64 tokens, 128-B swizzle); output (32 x 32, 64-B)
#define NE (IS13 ? 1 : 2)
#define WREC 4608
#define XT (TMMAX * 128)
#define WSTG (NWG * WREC)
#define ET (EH * 64)
#define OFF_E (NS * 2 * XT)
#define OFF_W (OFF_E + NWG * NE * ET)
#define OFF_BAR (OFF_W + NS * WSTG)
#define FULL(b, s) ((b) + OFF_BAR + 8 * (s))
#define EMPTY(b, s) ((b) + OFF_BAR + 8 * NS + 8 * (s))
__device__ __forceinline__ void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}
__device__ __forceinline__ void tma2d_g2s(u32 dst, const TMap* m, int c0, int c1, u32 bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
          "r"(dst),
      "l"(m),
      "r"(c0),
      "r"(c1),
      "r"(bar)
      : "memory");
}
__device__ __forceinline__ void tma2d_s2g(const TMap* m, u32 src, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(m), "r"(src), "r"(c0), "r"(c1)
      : "memory");
}
__device__ __forceinline__ void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
__device__ __forceinline__ void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
__device__ __forceinline__ void bulk_wait() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ void wg_sync(u32 id) {
  asm volatile("bar.sync %0, 128;" ::"r"(id) : "memory");
}
__device__ __forceinline__ void stsm4t(u32 a, u32 r0, u32 r1, u32 r2, u32 r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a),
               "r"(r0),
               "r"(r1),
               "r"(r2),
               "r"(r3)
               : "memory");
}
__device__ __forceinline__ void wg_wait0() {
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}

// One item of one consumer warpgroup: accumulator [64 weight rows, TM tokens] (its weight tile T0)
// over K = 4096 (32 ring stages of two 64-K chunks); each decoded word pair feeds 2 wgmmas on the same activation
// k16 steps. Then the epilogue into the staging tiles and the TMA stores at (r0, column of each tile).
template <int TM>
__device__ __forceinline__ void item(
    const u32 base,
    u32& s,
    u32& ph,
    const float g,
    const int r0,
    const int t0,
    const u32 ct,
    const u32 wg,
    const TMap* om) {
  constexpr int ND = TM / 2;
  float acc[ND];
#pragma unroll
  for (int i = 0; i < ND; i++)
    acc[i] = 0.f;
  u32 a[2][1][8];
  const u32 lead = (ct & 31) == 0;
  uint4 c0, c1;
  u32 sw;
  uint4 n0, n1;
  u32 nw;
  mbar_wait(FULL(base, s), ph);
  {
    const u32 rec = base + OFF_W + s * WSTG + wg * WREC;
    n0 = lds128(rec + 16 * ct);
    n1 = lds128(rec + 2048 + 16 * ct);
    nw = lds32(rec + 4096 + 4 * ct);
  }
  for (int kk = 0; kk < 32; kk++) {
    const u32 prev = s == 0 ? NS - 1 : s - 1;
    {
      c0 = n0;
      c1 = n1;
      sw = nw;
    }
    u32 se, so;
    scale_pairs(sw, se, so);
    const u64 d = desc_sw128(base + s * 2 * XT);
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      const int b = jj & 1;
      {
        const u32 w0 = jj == 0 ? c0.x : jj == 1 ? c0.y : jj == 2 ? c0.z : c0.w;
        const u32 w8 = jj == 0 ? c1.x : jj == 1 ? c1.y : jj == 2 ? c1.z : c1.w;
        dec_rot4(w0, w8, jj < 2 ? se : so, a[b][0]);
      }
      wg_fence(a[b]);
      const u64 d0 = d + (u64)((jj >> 1) * (XT >> 4) + (jj & 1) * 4);  // chunk jj / 2, k16 steps 2 (jj & 1) +
      {
        MMA<TM / 8>::mma(acc, a[b][0][0], a[b][0][1], a[b][0][2], a[b][0][3], d0, (u32)((kk | jj) != 0));
        MMA<TM / 8>::mma(acc, a[b][0][4], a[b][0][5], a[b][0][6], a[b][0][7], d0 + 2, 1u);
      }
      wg_commit();
      if (jj == 3 && kk + 1 < 32) {
        const u32 sn = s + 1 == NS ? 0 : s + 1;
        mbar_wait(FULL(base, sn), sn == 0 ? ph ^ 1 : ph);
        {
          const u32 rec = base + OFF_W + sn * WSTG + wg * WREC;
          n0 = lds128(rec + 16 * ct);
          n1 = lds128(rec + 2048 + 16 * ct);
          nw = lds32(rec + 4096 + 4 * ct);
        }
      }
      wg_wait1(a[b ^ 1]);
      if (jj == 0) mbar_arrive_if(EMPTY(base, prev), lead & (kk > 0));  // the previous stage's last group is done
    }
    if (++s == NS) {
      s = 0;
      ph ^= 1;
    }
  }
  wg_wait0();
  MMA<TM / 8>::pin(acc);
  mbar_arrive_if(EMPTY(base, s == 0 ? NS - 1 : s - 1), lead);
  // epilogue, in passes of TE = min(TM, EH) tokens: per tile, staging tile(s) [TE tokens][32 columns] bf16, 64-B
  // swizzled as the store box; each pass waits until the previous pass's (or item's) stores have read the staging
  constexpr int TE = TM < EH ? TM : EH;
  const u32 warp = ct >> 5, lane = ct & 31;
#pragma unroll
  for (int hh = 0; hh < TM / TE; hh++) {
    if (ct == 0) {
      bulk_wait_read();
    }
    wg_sync(1 + wg);
    {
      const u32 eb = base + OFF_E + wg * NE * ET;
#pragma unroll
      for (int j = hh * TE / 8; j < (hh + 1) * TE / 8;
           j += 2) {  // (rows r -> tile 0, r + 8 -> tile 1) x n8 blocks j, j + 1
        const u32 mi = lane >> 3, n = 8 * (j + (mi >> 1)) + (lane & 7) - hh * TE;
        const float* x = acc;
        stsm4t(
            eb + (mi & 1) * ET + n * 64 + 16 * (warp ^ ((n >> 1) & 3)),
            mpk(x[4 * j + 1], x[4 * j], g, g),
            mpk(x[4 * j + 3], x[4 * j + 2], g, g),
            mpk(x[4 * j + 5], x[4 * j + 4], g, g),
            mpk(x[4 * j + 7], x[4 * j + 6], g, g));
      }
    }
    fence_async_smem();
    wg_sync(1 + wg);
    if (ct == 0) {
      {
        const int T = t0 + (int)wg;  // the weight tile: W13 inter columns 32 T; W2 pair T / 2, half T % 2
        const int col = IS13 ? 32 * T : 128 * (T >> 1) + 32 * (T & 1);
        const u32 eb = base + OFF_E + wg * NE * ET;
#pragma unroll
        for (int jb = 0; jb < TE / 32; jb++)
#pragma unroll
          for (int h = 0; h < NE; h++)
            tma2d_s2g(om, eb + h * ET + jb * 2048, col + 64 * h, r0 + hh * TE + 32 * jb);
      }
      bulk_commit();
    }
  }
}

extern "C" __global__ void __launch_bounds__(128 * (NWG + 1), 1) pfcu_gemm(
    const int* __restrict__ meta,
    const int* __restrict__ tiles,
    const float* __restrict__ gs,
    const unsigned char* __restrict__ recs,
    const __grid_constant__ Maps maps) {
  extern __shared__ __align__(1024) unsigned char dsm[];
  const u32 base = (smem_u32(dsm) + 1023u) & ~1023u;
  const u32 wg = threadIdx.x >> 7;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; i++) {
      mbar_init(FULL(base, i), 1);
      mbar_init(EMPTY(base, i), 4 * NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int pid = blockIdx.x, nprog = gridDim.x;
  const int nitems = __shfl_sync(0xffffffffu, meta[0], 0) * NP;
  const int nrounds = (nitems + nprog - 1) / nprog;
  if (wg == NWG) {  // producer warpgroup: one thread streams the ring
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREGS));
    if (threadIdx.x == 128 * NWG) {
      u32 s = 0, ph = 0;
      for (int r = 0; r < nrounds; r++) {
        const int it = r * nprog + ((SNAKE && (r & 1)) ? nprog - 1 - pid : pid);
        if (it >= nitems) continue;
        const int t = it / NP, q = it - t * NP;
        const int e = tiles[4 * t], r0 = tiles[4 * t + 1], tm = tiles[4 * t + 2];
        const TMap* xm = &maps.x[tm == TMMAX ? 0 : 1];
        const u32 bytes = WSTG + 2u * (u32)tm * 128u;
        const unsigned char* src = recs + ((size_t)(e * NGRP + (q * NWG) / 4) * 128 + (q * NWG) % 4) * WREC;
        for (int kk = 0; kk < 32; kk++) {
          mbar_wait(EMPTY(base, s), ph ^ 1);
          fence_async_smem();  // the consumers' generic reads of this stage before the async refill
          mbar_expect(FULL(base, s), bytes);
          bulk_g2s(base + OFF_W + s * WSTG, src + (size_t)kk * 4 * WREC, WSTG, FULL(base, s));
          tma2d_g2s(base + s * 2 * XT, xm, 128 * kk, r0, FULL(base, s));
          tma2d_g2s(base + s * 2 * XT + XT, xm, 128 * kk + 64, r0, FULL(base, s));
          if (++s == NS) {
            s = 0;
            ph ^= 1;
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CREGS));
  const u32 ct = threadIdx.x & 127;
  u32 s = 0, ph = 0;
  for (int r = 0; r < nrounds; r++) {
    const int it = r * nprog + ((SNAKE && (r & 1)) ? nprog - 1 - pid : pid);
    if (it < nitems) {
      const int t = it / NP, q = it - t * NP;
      const int e = __shfl_sync(0xffffffffu, tiles[4 * t], 0);
      const int r0 = __shfl_sync(0xffffffffu, tiles[4 * t + 1], 0);
      const int tm = __shfl_sync(0xffffffffu, tiles[4 * t + 2], 0);
      const float g = gs[e];
      const int t0 = q * NWG;  // the item's first 64-row weight tile
      if (tm == TMMAX)
        item<TMMAX>(base, s, ph, g, r0, t0, ct, wg, &maps.o);
      else
        item<TMMAX / 2>(base, s, ph, g, r0, t0, ct, wg, &maps.o);
    }
  }
  if (ct == 0) {
    bulk_wait();
  }
}
"""

from sglang.kernels.jit.utils import nvrtc as _nv


def _pfcu_source():
    from sglang.srt.layers.muse_sm90.experts_decode import _CU_SRC, _cu_mma_struct

    # The W2 kernel reuses three slices of moe_cuda.cu, cut at text anchors that must stay in that file: the types
    # ("typedef" .. "#define G "), the smem / mbarrier / TMA helpers (smem_u32 .. __MMA_STRUCTS__) and the
    # fragment helpers (pin_a .. struct Prm); this file's own MMA<16> / MMA<8> go between the last two.
    values = dict(NWG=2, NS=5, IS13=0, NGRP=16, NP=32, SNAKE=1, TMMAX=128, CREGS=232, PREGS=40, EH=64, NMAXR=8, TPW=1, BPW=1)
    head = "".join(f"#define {k} {v}\n" for k, v in values.items())
    prim = (_CU_SRC[_CU_SRC.index("typedef"):_CU_SRC.index("#define G ")]
            + _CU_SRC[_CU_SRC.index("__device__ __forceinline__ u32 smem_u32"):_CU_SRC.index("__MMA_STRUCTS__")]
            + "".join(_cu_mma_struct(nb, 0) for nb in (16, 8))
            + _CU_SRC[_CU_SRC.index("__device__ __forceinline__ void pin_a"):_CU_SRC.index("\nstruct Prm")])
    return head + prim + _PFCU_SRC


_PFCU_FN = None


def _pfcu_function():
    global _PFCU_FN
    if _PFCU_FN is None:

        module = _nv.compile_module(_pfcu_source(), "prefill_w2.cu", options=("--maxrregcount=168",))
        _PFCU_FN = module.function("pfcu_gemm", smem=227584)
    return _PFCU_FN

def _pfcu_w2(meta, tiles, state, inter, out):
    maps = _nv.TMapArray([_nv.TMap(inter, (64, 128), 3, 2), _nv.TMap(inter, (64, 64), 3, 2), _nv.TMap(out, (32, 32), 2, 2)])
    _nv.launch(_pfcu_function(), (_NSM, 1, 1), (384, 1, 1),
               args=[_nv.ptr(meta), _nv.ptr(tiles), _nv.ptr(state["gs2"]), _nv.ptr(state["r2"]), maps],
               smem=227584, pdl=False)


def _pf_e5(xs, inter, y, chunks, meta5, state):
    e5 = state["e5"]
    layout = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    x13 = [TensorDescriptor.from_tensor(xs, [nb, 64], layout) for nb in (8, 16, 32)]
    x2 = [TensorDescriptor.from_tensor(inter, [nb, 64], layout) for nb in (8, 16, 32)]
    ds = state["ds13"]
    _e5_kernel[(_NSM * 4,)](
        meta5, chunks, e5["ident"], e5["gs13"], e5["gs2"], inter, y,
        state["dc13"], ds, state["dc2"], state["ds2"], *x13, *x2,
        I=D, H=D, K=D, BN=64, BK=256, BMAX=32, NS=2, WREGS=40, TP=1, KS2=1,
        num_warps=4, maxnreg=64, launch_pdl=False)


# Dispatch thresholds measured on H200 (EP8); re-tune when the kernels change.
PF_V2_MAX = 2048
PF_VAR_SMALL = {"plan5": 1, "tpdl": 3, "snake": 1, "ftail": 1}
PF_VAR_LARGE = {"plan5": 0, "tpdl": 2, "snake": 0, "ftail": 0}
PF_VAR_MID = {"plan5": 1, "tpdl": 3, "snake": 1, "ftail": 0}  # up to 16383 tokens
PF_MID_MAX = 16384


def pf_experts(xraw, topk_weights, topk_ids, local_start, state, pre_w, post_w, post_eps=POST_NORM_EPS, out=None):
    """The local experts' weighted, post-normed outputs summed per token: bf16 [T, 4096]."""
    T = xraw.shape[0]
    v = PF_VAR_SMALL if T < PF_V2_MAX else PF_VAR_MID if T < PF_MID_MAX else PF_VAR_LARGE
    P = T * TOP_K
    dev = xraw.device
    nwg, ns13, ns2 = _pf_cfg(T)
    G = PF_TM // 4
    maxnreg, cregs, wregs = PF_REGS[nwg]
    ids = topk_ids.to(torch.int32).contiguous()
    turn = 320 <= T <= (1024 if stock_path("turn2k") else 2047)  # Measured on H200 (EP8); re-tune when the kernels change.
    plan5 = v["plan5"] or turn
    tpdl = 3 if turn else v["tpdl"]
    ftail = v["ftail"] if plan5 and nwg == 4 and not turn else 0
    snake = turn or bool(v["snake"] and plan5)
    if ftail:
        ngb = triton.next_power_of_2(triton.cdiv(P + LOCAL * PF_TM, PF_TM // 4))
        w2dn = torch.empty((1 + triton.next_power_of_2(triton.cdiv(P, PF_TM) + LOCAL),), dtype=torch.int32, device=dev)
        w2done = w2dn[1:]
        gtile = torch.empty((ngb,), dtype=torch.int32, device=dev)
    cnt = torch.zeros(LOCAL, dtype=torch.int32, device=dev)
    pids = torch.empty_like(ids) if local_start.numel() > 1 else None
    _pf_count[(triton.cdiv(P, 1024),)](ids, local_start, cnt, P, pid_ptr=pids, LOCAL=LOCAL, NEXP=N_EXPERTS, BLOCK=1024,
                                       num_warps=4)
    ids = ids if pids is None else pids
    n_tiles = triton.next_power_of_2(triton.cdiv(P, PF_TM) + LOCAL)
    tiles = torch.empty((n_tiles, 4), dtype=torch.int32, device=dev)
    meta = torch.empty((1,), dtype=torch.int32, device=dev)
    cursor = torch.empty((LOCAL,), dtype=torch.int32, device=dev)
    if plan5:
        chunks = torch.empty((LOCAL, 4), dtype=torch.int32, device=dev)
        meta5 = torch.empty((2 + LOCAL,), dtype=torch.int32, device=dev)
        _pf_plan5[(1,)](cnt, cursor, tiles, meta, chunks, meta5, TMMAX=PF_TM, G=G,
                        TILES=n_tiles, LOCAL=LOCAL, LT=32 if turn else 0, num_warps=8, REM_E5=32 if turn else 0,
                        **(dict(gtile_ptr=gtile, done_ptr=w2done, FT=1, NGB=ngb) if ftail else {}))
    else:
        _pf_plan2[(1,)](cnt, cursor, tiles, meta, TMMAX=PF_TM, G=G, BT=128, LOCAL=LOCAL, num_warps=8)
    rows = P + LOCAL * PF_TM
    xs = torch.empty((rows, D), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((rows, D), dtype=torch.bfloat16, device=dev)
    y = torch.empty((rows, D), dtype=torch.bfloat16, device=dev) if turn or stock_path("yxs") else xs
    rowmap = torch.empty((P,), dtype=torch.int32, device=dev)
    _pf_pack[(T,)](xraw, ids, local_start, cursor, rowmap, pre_w, xs, RMS_EPS, xraw.stride(0), K=D, TOPK=TOP_K,
                   LOCAL=LOCAL, NEXP=N_EXPERTS, num_warps=8,
                   cnt_ptr=cnt, inter_ptr=inter, TMMAX=PF_TM, G=G,
                   **(dict(PDL=tpdl & 3) if tpdl & 3 else {}), **(dict(launch_pdl=True) if tpdl & 1 else {}))
    grid = (_NSM,)
    regs2 = (maxnreg, cregs, wregs)
    nwg13 = nwg
    if nwg == 2 and 512 <= T <= 1024:
        nwg13, ns13 = 4, _pf_ns(4)[0]
        maxnreg, cregs, wregs = PF_REGS[4]

    if turn:
        main, side = torch.cuda.current_stream(), state["e5"]["stream"]
        packed = torch.cuda.Event()
        packed.record(main)
    _pf_gemm[grid](meta, tiles, state["gs13"], state["dc13"], state["ds13"], _desc(xs, G), _desc(inter, G, 32),
                   NP=2 * NP13 // nwg13, NKC=NKC, NS=ns13, G=G, IS13=True, NWG=nwg13, CREGS=cregs, WREGS=wregs,
                   NGRP=2 * NP13 // 4, TRIG=0, SNAKE=snake, PRELD=0 if turn and nwg13 == 4 else 1, num_warps=4, maxnreg=maxnreg,
                   **(dict(PDL=1, launch_pdl=True) if tpdl & 2 else {}), done_ptr=meta)
    if turn:
        side.wait_event(packed)
        with torch.cuda.stream(side):
            _pf_e5(xs, inter, y, chunks, meta5, state)
        _pfcu_w2(meta, tiles, state, inter, y)
        main.wait_stream(side)
    else:
        _pf_gemm[grid](meta, tiles, state["gs2"], state["dc2"], state["ds2"], _desc(inter, G), _desc(y, G, 32),
                       NP=2 * NP2 // nwg, NKC=NKC, NS=ns2, G=G, IS13=False, NWG=nwg, CREGS=regs2[1],
                       WREGS=regs2[2], NGRP=2 * NP2 // 4, TRIG=int(ftail == 1), SNAKE=snake, PRELD=1, num_warps=4,
                       maxnreg=regs2[0], **(dict(SIG=1, done_ptr=w2dn) if ftail else dict(done_ptr=meta)))
    if out is None or out.shape != (T, D):
        out = torch.empty((T, D), dtype=torch.bfloat16, device=dev)
    kw = dict(gtile_ptr=gtile, done_ptr=w2done, G=PF_TM // 4, NEED=2 * NP2, FT=1, launch_pdl=True) if ftail == 1 else {}
    _pf_finalize[(T,)](y, rowmap, topk_weights.to(torch.float32).contiguous(), post_w, out, post_eps, H=D,
                       TOPK=TOP_K, num_warps=8, **kw)
    return out


# Minimum prefill size measured on H200 (EP8); re-tune when the kernels change.
PREFILL_MIN = 320
_SIDE_STREAMS = {}


def _state(bank):
    """The block's global scales and TMA descriptors over the bank's records, built once per layer."""
    st = bank.get("_pf")
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prefill expert state must be initialized before CUDA graph capture")
        dev = bank["cu_w13"].device
        if dev.index not in _SIDE_STREAMS:
            _SIDE_STREAMS[dev.index] = torch.cuda.Stream(dev)
        st = pf_prepare(bank["cu_w13"], bank["cu_w2"], bank["cu_gs13"], bank["cu_gs2"])
        st["e5"] = {"gs13": bank["cu_gs13"], "gs2": bank["cu_gs2"],
                    "ident": torch.arange(TOP_K * (1024 if stock_path("turn2k") else 2048) + LOCAL * PF_TM,
                                          dtype=torch.int32, device=bank["cu_w13"].device),
                    "stream": _SIDE_STREAMS[dev.index]}
        _pfcu_function()
        bank["_pf"] = st
    return st


def _fp32_weight(cache, name, weight):
    """weight as a contiguous FP32 tensor, converted once per weight tensor."""
    hit = cache.get(name)
    if hit is None or hit[0] is not weight:
        hit = (weight, weight.float().contiguous())
        cache[name] = hit
    return hit[1]


def prefill_reader(experts, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm):
    bank = experts.muse_banks.get("decode")
    T = hidden_states.shape[0]
    if (stock_path("prefill_experts") or bank is None or pre_expert_norm is None or T < PREFILL_MIN or hidden_states.dtype != torch.bfloat16
            or experts.num_local_experts != LOCAL or experts.global_num_experts != N_EXPERTS
            or not getattr(experts, "_post_expert_norm_weight_first", False)):
        return None
    pre_w = pre_expert_norm._get_effective_weight()
    if pre_w is None or experts._post_expert_norm_weight is None or abs(pre_expert_norm.eps - RMS_EPS) > 1e-12:
        return None
    cache = experts.__dict__.setdefault("_muse_pf_w", {})
    return pf_experts(hidden_states, topk_scores, topk_ids, bank["local_start"], _state(bank),
                      _fp32_weight(cache, "pre", pre_w), _fp32_weight(cache, "post", experts._post_expert_norm_weight),
                      post_eps=experts._post_expert_norm_eps,
                      out=None if stock_path("layerbound3") else getattr(experts, "finalize_out", None))


@torch.no_grad()
def warm(bank):
    """Compile the block's kernels (both warpgroup configurations) on the first bank, before any graph capture."""
    if stock_path("prefill_experts"):
        return
    dev = bank["cu_w13"].device
    for T in sorted({max(PREFILL_MIN, 64), 321, 973, 2048, 2049, 4097, 8193, 16384}):
        x = torch.zeros((T, D), dtype=torch.bfloat16, device=dev)
        ids = ((torch.arange(T * TOP_K, device=dev) % LOCAL).view(T, TOP_K).to(torch.int32) + bank["local_start"][0]) % N_EXPERTS
        w = torch.full((T, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=dev)
        ones = torch.ones(D, dtype=torch.float32, device=dev)
        pf_experts(x, w, ids.to(torch.int32), bank["local_start"], _state(bank), ones, ones)
    torch.cuda.synchronize()
