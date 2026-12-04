# SPDX-License-Identifier: Apache-2.0
# Adapted from keell0renz/muse-open-kernel-challenge, kernels/muse_moe_w4a16.py
# (Apache-2.0, commit 890809c), and alygg77/okc-muse-spark-kernels
# kernels/muse_moe_w4a16.py (Apache-2.0, commit 6cae49a).
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Portions Copyright vjeux, https://github.com/vjeux/okc-2026
# (Apache-2.0, commit f35a41e).
# CUDA context guard adapted from Matsvei ("matvey"), agents.kernarc.com,
# under Apache-2.0.
"""Warp-specialized SM90 NVFP4 experts with one packed weight layout."""

from functools import cache
import logging
import threading

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
import torch
from cutlass.base_dsl.ast_helpers import const_expr
from cutlass.cute.nvgpu import warpgroup

from sglang.kernels.ops.moe import muse_spark_w4a16_layout as layout
from sglang.kernels.ops.moe.muse_spark_w4a16_ptx import (
    _ptx_atom_acq_rel_add_s32,
    _ptx_atom_inc_u32,
    _ptx_bar_sync,
    _ptx_bf16_hi,
    _ptx_bf16_lo,
    _ptx_bf16_to_f32,
    _ptx_bulk_g2s,
    _ptx_bulk_g2s_hint,
    _ptx_ctz,
    _ptx_cvt_bf16_rn,
    _ptx_cvt_bf16x2_rn,
    _ptx_f2i_rz,
    _ptx_fadd,
    _ptx_fdiv_approx,
    _ptx_fence_acq_rel_gpu,
    _ptx_fence_mbar_init,
    _ptx_fence_proxy_async_global,
    _ptx_fmul,
    _ptx_hmul2_bcast,
    _ptx_i2f,
    _ptx_imin,
    _ptx_ld_acquire,
    _ptx_ld_f32,
    _ptx_ldcg_v4,
    _ptx_ldcg_v4_f32,
    _ptx_ldg_u16,
    _ptx_ldg_u32,
    _ptx_ldg_v4,
    _ptx_lds_f32,
    _ptx_lds_s16,
    _ptx_lds_s32,
    _ptx_lds_s8,
    _ptx_lds_u16,
    _ptx_lds_v4,
    _ptx_lds_volatile,
    _ptx_match_any,
    _ptx_mbar_arrive,
    _ptx_mbar_expect_tx,
    _ptx_mbar_init,
    _ptx_mbar_wait,
    _ptx_nanosleep,
    _ptx_popc,
    _ptx_prefetch_l2,
    _ptx_red_add_v4_f32,
    _ptx_red_release_add_s32,
    _ptx_rsqrt_approx,
    _ptx_shfl_idx,
    _ptx_shfl_up,
    _ptx_shfl_xor_f32,
    _ptx_silu_div,
    _ptx_stg_b16_keep,
    _ptx_stg_b32,
    _ptx_stg_v4,
    _ptx_sts_b16,
    _ptx_sts_b32,
    _ptx_sts_f32,
    _ptx_sts_v4_b32_char4,
    _ptx_threadfence_block,
    _ptx_wgmma_rs,
)

_lay_EMAX = layout._lay_EMAX
_lay_FT_T = layout._lay_FT_T
_lay_JMAX = layout._lay_JMAX
_lay_MF_CE = layout._lay_MF_CE
_lay_MF_DA = layout._lay_MF_DA
_lay_MF_EXIT = layout._lay_MF_EXIT
_lay_MF_XR = layout._lay_MF_XR
_lay_MF_XRS = layout._lay_MF_XRS
_lay_SK_T = layout._lay_SK_T
_lay_STREAMK = layout._lay_STREAMK
_lay_TWO62 = layout._lay_TWO62
_lay_WGS_FIXW = layout._lay_WGS_FIXW
_lay_WGS_NS = layout._lay_WGS_NS
_lay_WGS_NT = layout._lay_WGS_NT
_lay_WGS_NX = layout._lay_WGS_NX
_lay_WGS_PIECE = layout._lay_WGS_PIECE
_lay_WGS_SLOTS = layout._lay_WGS_SLOTS
_lay_WGS_STG = layout._lay_WGS_STG
_lay_WGS_XROWS = layout._lay_WGS_XROWS
_lay_WGS_XS = layout._lay_WGS_XS
_lay_pack_pd = layout._lay_pack_pd
_lay_pack_seg = layout._lay_pack_seg
_lay_pd_kind = layout._lay_pd_kind
_lay_pd_n = layout._lay_pd_n
_lay_pd_ps = layout._lay_pd_ps
_lay_pd_u = layout._lay_pd_u
_lay_seg_first = layout._lay_seg_first
_lay_seg_n = layout._lay_seg_n
_lay_seg_slot = layout._lay_seg_slot
_lay_seg_u = layout._lay_seg_u
_lay_wgs_map = layout._lay_wgs_map

_wgs_M_FC = 4244438268 - (1 << 32)
_wgs_NW, _wgs_NT, _wgs_NTL = (16, 512, 576)
_wgs_UNIT = 36864
_wgs_STG, _wgs_PIECE, _wgs_XS = (_lay_WGS_STG, _lay_WGS_PIECE, _lay_WGS_XS)
_wgs_NSW, _wgs_NSX = (_lay_WGS_NS, _lay_WGS_NX)
_wgs_BW_F, _wgs_BW_E, _wgs_BX_F, _wgs_BX_E = (0, 3, 6, 9)
_wgs_GS = 2
_wgs_FCI = 4
_wgs_SK_T, _wgs_FT_T = (_lay_SK_T, _lay_FT_T)
_wgs_EMAX, _wgs_JMAX = (_lay_EMAX, _lay_JMAX)
_wgs_M_CODE = 2176876992 - (1 << 32)
_wgs_M_A3 = 2160099520 - (1 << 32)


@cute.jit
def _wgs_muldiv_g(a, c, g, rg):
    p = a * c
    q = _ptx_f2i_rz(_ptx_fmul(_ptx_i2f(p), rg))
    if q * g > p:
        q = q - 1
    elif (q + 1) * g <= p:
        q = q + 1
    return q


def _wgs_dq4(q):
    r0 = q & _wgs_M_CODE
    r1 = q * 16 & _wgs_M_CODE
    r2 = cute.arch.shf(q, q, 10, "l") & _wgs_M_CODE
    r3 = q * 64 & _wgs_M_A3 | cute.arch.shf(q, q, 14, "l") & 16777472
    return (r0, r1, r2, r3)


class MainWgs:
    def __init__(self, hidden, intermediate, local_experts, eps, use_pdl, wide=False):
        sk = _lay_STREAMK
        self.hidden = hidden
        self.intermediate = intermediate
        self.local_experts = local_experts
        self.eps = eps
        self.use_pdl = use_pdl
        # wide: MMAX 768 (one launch up to 768 tokens), two X stages, its own flags buffer; default: the kernel as before.
        self.wide = wide
        dims = layout._lay_DIMS_WIDE if wide else layout._lay_DIMS
        self.sm = _lay_wgs_map(_wgs_NW, dims)
        self.emax, self.jmax, self.xrows, self.ub = dims.emax, dims.jmax, dims.xrows, dims.ub
        self.mf_ce, self.mf_exit, self.mf_xr, self.mf_xrs, self.mf_da, _ = dims.mf
        self.nsx = 2 if wide else _wgs_NSX
        # The y rows (BF16) of a launch must end below the fix-up region, which keeps the 384 layout's offset.
        assert self.emax * 2 <= _wgs_EMAX * 4
        # `ci` reaches 4 * (4 // GS) - 1; the deferred flush at `ci == FCI` must fire (see `stage`): GS = 4 with FCI = 4 deadlocks.
        assert 4 % _wgs_GS == 0 and _wgs_FCI <= 4 * (4 // _wgs_GS) - 1
        self.sk = sk
        self.pa = sum(((c & 255) << 8 * i for i, c in enumerate(sk.cost[0])))
        self.pbc = sum(((c & 255) << 8 * i for i, c in enumerate(sk.cost[1])))
        self.ntl = _wgs_NTL

    @property
    def smem_bytes(self):
        return -(-self.sm.size // 128) * 128 + _wgs_NSW * _wgs_UNIT + self.nsx * _wgs_XS

    @cute.jit
    def __call__(
        self,
        mWa: cute.Tensor,
        mWb: cute.Tensor,
        mGsA: cute.Tensor,
        mGsB: cute.Tensor,
        mNormw: cute.Tensor,
        mX: cute.Tensor,
        mIds: cute.Tensor,
        mTw: cute.Tensor,
        mOut: cute.Tensor,
        mS1: cute.Tensor,
        mS2: cute.Tensor,
        mMfl: cute.Tensor,
        M: cutlass.Int32,
        lo: cutlass.Int32,
        nloc: cutlass.Int32,
        zero: cutlass.Int32,
        nctas: cutlass.Int32,
        use_pdl: cutlass.Int32,
        norm_gain: cutlass.Float32,
        add_gain: cutlass.Int32,
        stream: cuda.CUstream,
    ):

        @cute.struct
        class SharedStorage:
            hdr: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, self.sm.size], 128
            ]
            ring: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Uint8, _wgs_NSW * _wgs_UNIT + self.nsx * _wgs_XS
                ],
                128,
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            mWa,
            mWb,
            mGsA,
            mGsB,
            mNormw,
            mX,
            mIds,
            mTw,
            mOut,
            mS1,
            mS2,
            mMfl,
            M,
            lo,
            nloc,
            zero,
            norm_gain,
            add_gain,
        ).launch(
            grid=[nctas, 1, 1],
            block=[_wgs_NTL, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mWa: cute.Tensor,
        mWb: cute.Tensor,
        mGsA: cute.Tensor,
        mGsB: cute.Tensor,
        mNormw: cute.Tensor,
        mX: cute.Tensor,
        mIds: cute.Tensor,
        mTw: cute.Tensor,
        mOut: cute.Tensor,
        mS1: cute.Tensor,
        mS2: cute.Tensor,
        mMfl: cute.Tensor,
        M: cutlass.Int32,
        lo: cutlass.Int32,
        nloc: cutlass.Int32,
        zero: cutlass.Int32,
        norm_gain: cutlass.Float32,
        add_gain: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        base = storage.hdr.data_ptr().toint()
        ring = storage.ring.data_ptr().toint()
        ptrs = (
            mWa.iterator.toint(),
            mWb.iterator.toint(),
            mGsA.iterator.toint(),
            mGsB.iterator.toint(),
            mNormw.iterator.toint(),
            mX.iterator.toint(),
            mIds.iterator.toint(),
            mTw.iterator.toint(),
            mOut.iterator.toint(),
            mS1.iterator.toint(),
            mS2.iterator.toint(),
            mMfl.iterator.toint(),
        )
        # Producers may depend on upstream kernels; wait before reading any tensor.
        cute.arch.griddepcontrol_wait()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        if warp >= _wgs_NW:
            if warp == _wgs_NW:
                self.wproducer(base, ring, ptrs, tidx, M)
            else:
                self.xproducer(base, ring, ptrs, tidx, bid, gdim)
        else:
            self.consumers(
                base,
                ring,
                ptrs,
                tidx,
                bid,
                gdim,
                M,
                lo,
                nloc,
                zero,
                norm_gain,
                add_gain,
            )

    def cta_sync(self):
        cute.arch.barrier(barrier_id=1, number_of_threads=_wgs_NT)

    def ws_join(self):
        cute.arch.barrier(barrier_id=2, number_of_threads=_wgs_NTL)

    @cute.jit
    def mf_gen(self, base):
        return _ptx_lds_volatile(base + self.sm.misc)

    @cute.jit
    def mfl(self, ptrs):
        return ptrs[11]

    @cute.jit
    def xr_addr(self, base, ptrs, j):
        return (
            self.mfl(ptrs)
            + cutlass.Int64(self.mf_xr + self.mf_gen(base) * self.mf_xrs + j) * 4
        )

    @cute.jit
    def da_addr(self, base, ptrs, j, st):
        return (
            self.mfl(ptrs)
            + cutlass.Int64(
                self.mf_da + self.mf_gen(base) * (self.jmax * 16) + j * 16 + st
            )
            * 4
        )

    def sbar(self, base, i):
        return base + self.sm.bars + 8 * i

    @cute.jit
    def route(self, base, ptrs, tid, M, lo, nloc):
        sm = self.sm
        lane = tid & 31
        warp = cute.arch.make_warp_uniform(tid >> 5)
        # Keep the eight route slots distinct, including invalid or nonlocal IDs.
        e8 = M * 8
        ch = (e8 + _wgs_NW * 32 - 1) // (_wgs_NW * 32) * 32
        i0 = warp * ch
        i1 = i0 + ch
        if e8 < i1:
            i1 = e8
        _ptx_sts_b32(base + sm.wc + 4 * tid, 0)
        e4 = e8 >> 2
        lpt = (self.emax // 4 + _wgs_NT - 1) // _wgs_NT
        ev = cute.make_rmem_tensor(cute.make_layout((lpt * 4,)), cutlass.Int32)
        for k in cutlass.range_constexpr(lpt):
            i4 = tid + k * _wgs_NT
            for c in cutlass.range_constexpr(4):
                ev[4 * k + c] = cutlass.Int32(0)
            if i4 < e4:
                v4 = _ptx_ldg_v4(ptrs[6] + cutlass.Int64(i4) * 16)
                for c in cutlass.range_constexpr(4):
                    ev[4 * k + c] = v4[c]
        for k in cutlass.range_constexpr(lpt):
            i4 = tid + k * _wgs_NT
            if i4 < e4:
                cc = []
                for c in cutlass.range_constexpr(4):
                    v = ev[4 * k + c] - lo
                    r = cutlass.Int32(-1)
                    if v >= 0:
                        if v < nloc:
                            r = v
                    cc.append(r)
                _ptx_sts_v4_b32_char4(
                    base + sm.eid + i4 * 4, cc[0], cc[1], cc[2], cc[3]
                )
        self.cta_sync()
        for b in cutlass.range(i0, i1, 32, unroll=4):
            i = b + lane
            e = cutlass.Int32(-1)
            if i < i1:
                e = _ptx_lds_s8(base + sm.eid + i)
            peers = _ptx_match_any(e)
            if e >= 0:
                if lane == _ptx_ctz(peers):
                    a = base + sm.wc + 4 * (warp * 32 + e)
                    _ptx_sts_b32(a, _ptx_lds_s32(a) + _ptx_popc(peers))
        self.cta_sync()
        self.route_jobs(base, lane, warp, nloc)
        self.cta_sync()
        for b in cutlass.range(i0, i1, 32, unroll=4):
            i = b + lane
            e = cutlass.Int32(-1)
            if i < i1:
                e = _ptx_lds_s8(base + sm.eid + i)
            peers = _ptx_match_any(e)
            if e >= 0:
                q = _ptx_lds_s32(base + sm.wc + 4 * (warp * 32 + e)) + _ptx_popc(
                    peers & (1 << lane) - 1
                )
                _ptx_sts_b16(base + sm.ent + 2 * q, i)
                _ptx_sts_b16(base + sm.pos + 2 * i, q)
            elif i < i1:
                _ptx_sts_b16(base + sm.pos + 2 * i, -1)
            cute.arch.sync_warp()
            if e >= 0:
                if lane == _ptx_ctz(peers):
                    a = base + sm.wc + 4 * (warp * 32 + e)
                    _ptx_sts_b32(a, _ptx_lds_s32(a) + _ptx_popc(peers))
            cute.arch.sync_warp()
        self.cta_sync()

    @cute.jit
    def route_jobs(self, base, lane, warp, nloc):
        sm = self.sm
        if warp == 0:
            tot = cutlass.Int32(0)
            cw = cute.make_rmem_tensor(cute.make_layout((_wgs_NW,)), cutlass.Int32)
            for w in cutlass.range_constexpr(_wgs_NW):
                cw[w] = cutlass.Int32(0)
                if lane < nloc:
                    cw[w] = _ptx_lds_s32(base + sm.wc + 4 * (w * 32 + lane))
                tot = tot + cw[w]
            incl = tot
            for d in cutlass.range_constexpr(5):
                vv = _ptx_shfl_up(incl, 1 << d)
                if lane >= 1 << d:
                    incl = incl + vv
            off = incl - tot
            _ptx_sts_b32(base + sm.cnt + 4 * lane, tot)
            _ptx_sts_b32(base + sm.off + 4 * lane, off)
            o2 = off
            for w in cutlass.range_constexpr(_wgs_NW):
                _ptx_sts_b32(base + sm.wc + 4 * (w * 32 + lane), o2)
                o2 = o2 + cw[w]
            nfj = cutlass.Int32(0)
            if tot > _wgs_SK_T:
                nfj = (tot + _wgs_FT_T - 1) // _wgs_FT_T
            nsj = cutlass.Int32(0)
            if tot > 0:
                if tot <= _wgs_SK_T:
                    nsj = cutlass.Int32(1)
            fi = nfj
            si = nsj
            for d in cutlass.range_constexpr(5):
                v1 = _ptx_shfl_up(fi, 1 << d)
                v2 = _ptx_shfl_up(si, 1 << d)
                if lane >= 1 << d:
                    fi = fi + v1
                    si = si + v2
            nf_tot = _ptx_shfl_idx(fi, 31)
            ns_tot = _ptx_shfl_idx(si, 31)
            fj = fi - nfj
            sj = nf_tot + si - nsj
            for q in cutlass.range(nfj, unroll=1):
                _ptx_sts_b32(base + sm.jE + 4 * (fj + q), lane)
                _ptx_sts_b32(base + sm.jS + 4 * (fj + q), off + q * _wgs_FT_T)
                c = tot - q * _wgs_FT_T
                if c > _wgs_FT_T:
                    c = cutlass.Int32(_wgs_FT_T)
                _ptx_sts_b32(base + sm.jC + 4 * (fj + q), c)
            if nsj > 0:
                _ptx_sts_b32(base + sm.jE + 4 * sj, lane)
                _ptx_sts_b32(base + sm.jS + 4 * sj, off)
                _ptx_sts_b32(base + sm.jC + 4 * sj, tot)
            if lane == 0:
                _ptx_sts_b32(base + sm.nj, nf_tot)
                _ptx_sts_b32(base + sm.nj + 4, ns_tot)
            cute.arch.sync_warp()

    @cute.jit
    def cost(self, pb: cutlass.Constexpr, cnt):
        sh = (cnt + 7 >> 3) - 1
        return cutlass.Int32(cutlass.Int64(self.pbc if pb else self.pa) >> 8 * sh & 255)

    @cute.jit
    def stage_at(self, base, nj, pb: cutlass.Constexpr, x):
        sm = self.sm
        pre = base + (sm.wcpB if pb else sm.wcp)
        lo_ = cutlass.Int32(0)
        hi_ = nj
        while hi_ - lo_ > 1:
            mid = lo_ + hi_ >> 1
            if _ptx_lds_s32(pre + 4 * mid) <= x:
                lo_ = mid
            else:
                hi_ = mid
        cs = self.cost(pb, _ptx_lds_s32(base + sm.jC + 4 * lo_))
        u = self.sk.unit[1 if pb else 0]
        cu = 16 * cs + u
        r = x - _ptx_lds_s32(pre + 4 * lo_)
        un = r // cu
        rem = r - un * cu
        st = cutlass.Int32(0)
        if rem >= u:
            st = _ptx_imin(15, (rem - u) // cs)
        return (lo_ << 9 - (1 if pb else 0)) + un * 16 + st

    @cute.jit
    def range_of(self, base, nj, pb: cutlass.Constexpr, c, g):
        sm = self.sm
        tot = _ptx_lds_s32(base + sm.tot + (4 if pb else 0))
        g0 = cutlass.Int32(0)
        g1 = cutlass.Int32(nj << 9 - (1 if pb else 0))
        # Empty EP partitions own no stages; do not index a nonexistent job.
        if nj > 0:
            g0 = self.stage_at(base, nj, pb, tot * c // g)
            if c != g - 1:
                g1 = self.stage_at(base, nj, pb, tot * (c + 1) // g)
        return (g0, g1)

    @cute.jit
    def ranges(self, base, bid, gdim):
        sm = self.sm
        nj = _ptx_lds_s32(base + sm.nj) + _ptx_lds_s32(base + sm.nj + 4)
        acc = cutlass.Int32(0)
        acc_b = cutlass.Int32(0)
        for j in cutlass.range(nj, unroll=1):
            _ptx_sts_b32(base + sm.wcp + 4 * j, acc)
            _ptx_sts_b32(base + sm.wcpB + 4 * j, acc_b)
            cnt = _ptx_lds_s32(base + sm.jC + 4 * j)
            acc = acc + (self.cost(False, cnt) * 16 + self.sk.unit[0] << 5)
            acc_b = acc_b + (self.cost(True, cnt) * 16 + self.sk.unit[1] << 4)
        _ptx_sts_b32(base + sm.wcp + 4 * nj, acc)
        _ptx_sts_b32(base + sm.wcpB + 4 * nj, acc_b)
        _ptx_sts_b32(base + sm.tot, acc)
        _ptx_sts_b32(base + sm.tot + 4, acc_b)
        a0, a1 = self.range_of(base, nj, False, bid, gdim)
        b0, b1 = self.range_of(base, nj, True, bid, gdim)
        _ptx_sts_b32(base + sm.wgr, a0)
        _ptx_sts_b32(base + sm.wgr + 4, a1)
        _ptx_sts_b32(base + sm.wgr + 8, b0)
        _ptx_sts_b32(base + sm.wgr + 12, b1)

    @cute.jit
    def cta_of(self, base, pb: cutlass.Constexpr, s, g):
        sm = self.sm
        tot = _ptx_lds_s32(base + sm.tot + (4 if pb else 0))
        sh = 9 - (1 if pb else 0)
        j = s >> sh
        sj = s & (1 << sh) - 1
        cs = self.cost(pb, _ptx_lds_s32(base + sm.jC + 4 * j))
        u = self.sk.unit[1 if pb else 0]
        xe = (
            _ptx_lds_s32(base + (sm.wcpB if pb else sm.wcp) + 4 * j)
            + (sj >> 4) * (16 * cs + u)
            + u
            + ((sj & 15) + 1) * cs
        )
        c = cutlass.Int32(cutlass.Int64(xe - 1) * g // tot)
        if c > g - 1:
            c = g - 1
        go = cutlass.Int32(1)
        while go != 0:
            go = cutlass.Int32(0)
            if c + 1 < g:
                if tot * (c + 1) // g < xe:
                    c = c + 1
                    go = cutlass.Int32(1)
        go = cutlass.Int32(1)
        while go != 0:
            go = cutlass.Int32(0)
            if c > 0:
                if tot * c // g >= xe:
                    c = c - 1
                    go = cutlass.Int32(1)
        return c

    @cute.jit
    def split_start(self, pb: cutlass.Constexpr, g0, g1):
        ue = g1 - 1 >> 4 << 4
        sp = g0
        if const_expr(not pb):
            if g1 & 15 != 0:
                if ue > g0:
                    sp = ue
        return sp

    @cute.jit
    def wproducer(self, base, ring, ptrs, tid, M):
        sm = self.sm
        self.ws_join()
        lane = tid & 31
        if lane == 0:
            ws = cutlass.Int32(0)
            n = cutlass.Int32(0)
            wph = cutlass.Int32(0)
            for pb in cutlass.range_constexpr(2):
                g0 = _ptx_lds_s32(base + sm.wgr + 8 * pb)
                g1 = _ptx_lds_s32(base + sm.wgr + 8 * pb + 4)
                ubl = 4 if pb else 5
                wbase = ptrs[1] if pb else ptrs[0]
                gs = self.split_start(bool(pb), g0, g1)
                for i in cutlass.range(g1 - g0, unroll=1):
                    if gs == g1:
                        gs = g0
                    u = gs >> 4
                    st = gs & 15
                    j = u >> ubl
                    ub = u & (1 << ubl) - 1
                    if n >= _wgs_NSW:
                        _ptx_mbar_wait(self.sbar(base, _wgs_BW_E + ws), wph ^ 1)
                    if n >= 2:
                        if M <= 64:
                            pn = n - 2
                            _ptx_mbar_wait(
                                self.sbar(base, _wgs_BW_F + pn % _wgs_NSW),
                                pn // _wgs_NSW & 1,
                            )
                    bar = self.sbar(base, _wgs_BW_F + ws)
                    e = _ptx_lds_s32(base + sm.jE + 4 * j)
                    src = wbase + cutlass.Int64(((e << ubl) + ub) * 16 + st) * _wgs_STG
                    _ptx_mbar_expect_tx(bar, _wgs_STG)
                    _ptx_bulk_g2s_hint(ring + ws * _wgs_UNIT, src, _wgs_STG, bar)
                    ws = ws + 1
                    if ws == _wgs_NSW:
                        ws = cutlass.Int32(0)
                        wph = wph ^ 1
                    gs = gs + 1
                    n = n + 1

    @cute.jit
    def xproducer(self, base, ring, ptrs, tid, bid, gdim):
        sm = self.sm
        cute.arch.barrier(barrier_id=7, number_of_threads=_wgs_NT + 32)
        lane = tid & 31
        if lane == 0:
            self.ranges(base, bid, gdim)
        cute.arch.sync_warp()
        self.ws_join()
        if lane == 0:
            xs = cutlass.Int32(0)
            n = cutlass.Int32(0)
            xph = cutlass.Int32(0)
            xring = ring + _wgs_NSW * _wgs_UNIT
            for pb in cutlass.range_constexpr(2):
                g0 = _ptx_lds_s32(base + sm.wgr + 8 * pb)
                g1 = _ptx_lds_s32(base + sm.wgr + 8 * pb + 4)
                ubl = 4 if pb else 5
                xsrc = (
                    ptrs[10]
                    + cutlass.Int64((self.xrows * self.hidden if pb else 0)) * 2
                )
                curj = cutlass.Int32(-1)
                npad = cutlass.Int32(8)
                jb = xsrc
                gs = self.split_start(bool(pb), g0, g1)
                for i in cutlass.range(g1 - g0, unroll=1):
                    if gs == g1:
                        gs = g0
                    u = gs >> 4
                    st = gs & 15
                    j = u >> ubl
                    if n >= self.nsx:
                        _ptx_mbar_wait(self.sbar(base, _wgs_BX_E + xs), xph ^ 1)
                    if j != curj:
                        curj = j
                        npad = _ptx_lds_s32(base + sm.jC + 4 * j) + 7 >> 3 << 3
                        jb = xsrc + cutlass.Int64(
                            _ptx_lds_s32(base + sm.jrow + 4 * j)
                        ) * (self.hidden * 2)
                        if const_expr(pb == 0):
                            while _ptx_ld_acquire(self.xr_addr(base, ptrs, j)) < npad:
                                _ptx_nanosleep(32)
                            _ptx_fence_proxy_async_global()
                    if const_expr(pb == 1):
                        while _ptx_ld_acquire(self.da_addr(base, ptrs, j, st)) < 8:
                            _ptx_nanosleep(32)
                        _ptx_fence_proxy_async_global()
                    bar = self.sbar(base, _wgs_BX_F + xs)
                    nbytes = npad * 512
                    _ptx_mbar_expect_tx(bar, nbytes)
                    _ptx_bulk_g2s(
                        xring + xs * _wgs_XS,
                        jb + cutlass.Int64(st) * npad * 512,
                        nbytes,
                        bar,
                    )
                    xs = xs + 1
                    if xs == self.nsx:
                        xs = cutlass.Int32(0)
                        xph = xph ^ 1
                    gs = gs + 1
                    n = n + 1

    @cute.jit
    def gather(self, base, ptrs, tid, bid, gdim):
        sm = self.sm
        nj = _ptx_lds_s32(base + sm.nj) + _ptx_lds_s32(base + sm.nj + 4)
        rows = _ptx_lds_s32(base + sm.jrow + 4 * nj)
        rg = _ptx_fdiv_approx(1.0, _ptx_i2f(gdim))
        q0 = _wgs_muldiv_g(rows, bid, gdim, rg)
        q1 = _wgs_muldiv_g(rows, bid + 1, gdim, rg)
        j = cutlass.Int32(0)
        gb = 8
        xa = ptrs[10]
        dd = cute.make_rmem_tensor(cute.make_layout((gb,)), cutlass.Int64)
        vv = cute.make_rmem_tensor(cute.make_layout((gb * 4,)), cutlass.Int32)
        lane = tid & 31
        gk = 8 * (lane >> 1 & 3) + 2 * (lane >> 3) + (lane & 1)
        for qb in cutlass.range(q0, q1, gb, unroll=1):
            for k in cutlass.range_constexpr(gb):
                q = qb + k
                dd[k] = cutlass.Int64(0)
                for c in cutlass.range_constexpr(4):
                    vv[4 * k + c] = cutlass.Int32(0)
                if q < q1:
                    while _ptx_lds_s32(base + sm.jrow + 4 * (j + 1)) <= q:
                        j = j + 1
                    jr = _ptx_lds_s32(base + sm.jrow + 4 * j)
                    r = q - jr
                    cnt = _ptx_lds_s32(base + sm.jC + 4 * j)
                    if r < cnt:
                        ntt = cnt + 7 >> 3
                        dd[k] = (
                            xa
                            + cutlass.Int64(jr) * (self.hidden * 2)
                            + cutlass.Int64(
                                (((tid >> 5) * ntt + (r >> 3)) * 32 + lane) * 8
                                + (r & 7)
                            )
                            * 16
                        )
                        tok = (
                            _ptx_lds_s16(
                                base
                                + sm.ent
                                + 2 * (_ptx_lds_s32(base + sm.jS + 4 * j) + r)
                            )
                            >> 3
                        )
                        xs32 = (
                            ptrs[5]
                            + (cutlass.Int64(tok) * self.hidden + (tid >> 5) * 256) * 2
                            + cutlass.Int64(gk) * 4
                        )
                        for c in cutlass.range_constexpr(4):
                            vv[4 * k + c] = _ptx_ldg_u32(xs32 + 128 * c)
            for k in cutlass.range_constexpr(gb):
                if dd[k] != 0:
                    _ptx_stg_v4(
                        dd[k],
                        (vv[4 * k], vv[4 * k + 1], vv[4 * k + 2], vv[4 * k + 3]),
                    )
        self.cta_sync()
        if tid == 0:
            jj = cutlass.Int32(0)
            q = q0
            while q < q1:
                while _ptx_lds_s32(base + sm.jrow + 4 * (jj + 1)) <= q:
                    jj = jj + 1
                e = _ptx_imin(q1, _ptx_lds_s32(base + sm.jrow + 4 * (jj + 1)))
                _ptx_red_release_add_s32(self.xr_addr(base, ptrs, jj), e - q)
                q = e

    @cute.jit
    def consumers(
        self, base, ring, ptrs, tid, bid, gdim, M, lo, nloc, zero, norm_gain, add_gain
    ):
        sm = self.sm
        mfl = self.mfl(ptrs)
        for li in cutlass.range(
            bid * _wgs_NT + tid,
            M * (self.hidden * 2 // 128),
            gdim * _wgs_NT,
            unroll=1,
        ):
            _ptx_prefetch_l2(ptrs[5] + cutlass.Int64(li) * 128)
        # Full/empty mbarriers protect both independent circular staging rings.
        if tid == 0:
            for k in cutlass.range_constexpr(_wgs_BX_E + self.nsx):
                _ptx_mbar_init(
                    self.sbar(base, k),
                    1 if k < _wgs_BW_E or _wgs_BX_F <= k < _wgs_BX_E else _wgs_NW,
                )
            _ptx_fence_mbar_init()
            # One increment per CTA selects the parity shared by this launch.
            gen = cutlass.Int32(0)
            if _ptx_atom_inc_u32(mfl + self.mf_exit * 4, 2 * gdim - 1) >= gdim:
                gen = cutlass.Int32(1)
            _ptx_sts_b32(base + sm.misc, gen)
        self.route(base, ptrs, tid, M, lo, nloc)
        _ptx_threadfence_block()
        cute.arch.barrier_arrive(barrier_id=7, number_of_threads=_wgs_NT + 32)
        # Clear the other parity, so the next serialized launch cannot see stale counts.
        o = 1 - self.mf_gen(base)
        for i in cutlass.range(
            bid * _wgs_NT + tid,
            32 + self.mf_xrs + self.jmax * 16,
            gdim * _wgs_NT,
            unroll=1,
        ):
            if i < 32:
                _ptx_stg_b32(mfl + cutlass.Int64(self.mf_ce + o * 32 + i) * 4, 0)
            elif i < 32 + self.mf_xrs:
                _ptx_stg_b32(
                    mfl + cutlass.Int64(self.mf_xr + o * self.mf_xrs + (i - 32)) * 4,
                    0,
                )
            else:
                _ptx_stg_b32(
                    mfl
                    + cutlass.Int64(
                        self.mf_da + o * (self.jmax * 16) + (i - 32 - self.mf_xrs)
                    )
                    * 4,
                    0,
                )
        if cute.arch.make_warp_uniform(tid >> 5) == 0:
            nj = cute.arch.make_warp_uniform(
                _ptx_lds_s32(base + sm.nj) + _ptx_lds_s32(base + sm.nj + 4)
            )
            carry = cutlass.Int32(0)
            for j0 in cutlass.range(0, nj, 32, unroll=1):
                j = j0 + tid
                v = cutlass.Int32(0)
                if j < nj:
                    v = _ptx_lds_s32(base + sm.jC + 4 * j) + 7 >> 3 << 3
                incl = v
                for d in cutlass.range_constexpr(5):
                    t = _ptx_shfl_up(incl, 1 << d)
                    if tid >= 1 << d:
                        incl = incl + t
                if j < nj:
                    _ptx_sts_b32(base + sm.jrow + 4 * j, carry + incl - v)
                carry = carry + _ptx_shfl_idx(incl, 31)
            if tid == 0:
                _ptx_sts_b32(base + sm.jrow + 4 * nj, carry)
        self.cta_sync()
        self.gather(base, ptrs, tid, bid, gdim)
        self.ws_join()
        # GEMM1 publishes BF16 activations consumed by GEMM2 through release counters.
        seq = cutlass.Int32(0)
        seq = self.phase(False, base, ring, ptrs, tid, bid, gdim, zero, seq)
        seq = self.phase(True, base, ring, ptrs, tid, bid, gdim, zero, seq)
        cute.arch.griddepcontrol_launch_dependents()
        self.final(base, ring, ptrs, tid, bid, gdim, M, norm_gain, add_gain)

    @cute.jit
    def phase(self, pb: cutlass.Constexpr, base, ring, ptrs, tid, bid, gdim, zero, seq):
        sm = self.sm
        ubl = 4 if pb else 5
        woff = 8 if pb else 0
        sp = self.split_start(
            pb,
            cute.arch.make_warp_uniform(_ptx_lds_s32(base + sm.wgr + woff)),
            cute.arch.make_warp_uniform(_ptx_lds_s32(base + sm.wgr + woff + 4)),
        )
        # Defer completion counts until the corresponding output stores are visible.
        pd = cutlass.Int32(0)
        gs = sp
        ge = cute.arch.make_warp_uniform(_ptx_lds_s32(base + sm.wgr + woff + 4))
        go = cutlass.Int32(1)
        while go != 0:
            if gs >= ge:
                b0 = cute.arch.make_warp_uniform(_ptx_lds_s32(base + sm.wgr + woff))
                b1 = cute.arch.make_warp_uniform(_ptx_lds_s32(base + sm.wgr + woff + 4))
                sp2 = self.split_start(pb, b0, b1)
                if ge == b1:
                    if sp2 > b0:
                        gs = b0
                        ge = sp2
                    else:
                        go = cutlass.Int32(0)
                else:
                    go = cutlass.Int32(0)
            if go != 0:
                u = gs >> 4
                s0 = gs & 15
                n = _ptx_imin(16, s0 + (ge - gs)) - s0
                slot = cutlass.Int32(-1)
                if n != 16:
                    slot = bid
                    if s0 != 0:
                        slot = cute.arch.make_warp_uniform(
                            self.cta_of(base, pb, u << 4, gdim)
                        )
                sg = _lay_pack_seg(u, n, slot, cutlass.Int32(s0 == 0), self.ub)
                ntt = cute.arch.make_warp_uniform(
                    _ptx_lds_s32(base + sm.jC + 4 * (u >> ubl)) + 7 >> 3
                )
                for nn in cutlass.range_constexpr(1, _lay_WGS_NT + 1):
                    if const_expr(nn < _lay_WGS_NT):
                        if ntt == nn:
                            seq, pd = self.seg(
                                pb,
                                nn,
                                base,
                                ring,
                                ptrs,
                                tid,
                                bid,
                                gdim,
                                zero,
                                sg,
                                seq,
                                pd,
                            )
                    elif ntt >= nn:
                        seq, pd = self.seg(
                            pb,
                            nn,
                            base,
                            ring,
                            ptrs,
                            tid,
                            bid,
                            gdim,
                            zero,
                            sg,
                            seq,
                            pd,
                        )
                gs = gs + _lay_seg_n(sg, self.ub)
        if pd != 0:
            self.flush(pb, base, ptrs, tid, bid, gdim, pd)
        return seq

    @cute.jit
    def seg(
        self,
        pb: cutlass.Constexpr,
        ntt: cutlass.Constexpr,
        base,
        ring,
        ptrs,
        tid,
        bid,
        gdim,
        zero,
        sg,
        seq,
        pd,
    ):
        warp = cute.arch.make_warp_uniform(tid >> 5)
        lane = tid & 31
        xd0 = (
            cutlass.Int64(ring + _wgs_NSW * _wgs_UNIT >> 4 & 16383)
            | 128 >> 4 << 16
            | cutlass.Int64(4096 >> 4) << 32
        )
        d = cute.make_rmem_tensor(cute.make_layout((4 * ntt,)), cutlass.Float32)
        prev = cutlass.Int32(-1)
        seq, prev, pd = self.stage(
            True,
            pb,
            ntt,
            base,
            ring,
            ptrs,
            tid,
            bid,
            gdim,
            zero,
            xd0,
            d,
            seq,
            prev,
            pd,
        )
        for st in cutlass.range(1, _lay_seg_n(sg, self.ub), unroll=1):
            seq, prev, pd = self.stage(
                False,
                pb,
                ntt,
                base,
                ring,
                ptrs,
                tid,
                bid,
                gdim,
                zero,
                xd0,
                d,
                seq,
                prev,
                pd,
            )
        warpgroup.wait_group(0)
        if lane == 0:
            _ptx_mbar_arrive(self.sbar(base, _wgs_BX_E + prev))
        return seq, self.publish(pb, ntt, base, ptrs, tid, sg, d)

    @cute.jit
    def publish(
        self, pb: cutlass.Constexpr, ntt: cutlass.Constexpr, base, ptrs, tid, sg, d
    ):
        sm = self.sm
        ubl = 4 if pb else 5
        warp = cute.arch.make_warp_uniform(tid >> 5)
        wg = warp >> 2
        wp = warp & 3
        wt = tid & 127
        accf = d
        u = _lay_seg_u(sg, self.ub)
        slot = _lay_seg_slot(sg, self.ub)
        j = u >> ubl
        pd = cutlass.Int32(0)
        if slot >= 0:
            fb = (
                self.fix_addr(pb, ptrs)
                + cutlass.Int64((slot * 4 + wg) * _lay_WGS_FIXW + wt * 4) * 4
            )
            for nt in cutlass.range_constexpr(ntt):
                _ptx_red_add_v4_f32(
                    fb + nt * 2048,
                    (
                        accf[4 * nt],
                        accf[4 * nt + 1],
                        accf[4 * nt + 2],
                        accf[4 * nt + 3],
                    ),
                )
            pk = cutlass.Int32(2)
            if const_expr(pb):
                if _lay_seg_first(sg, self.ub) != 0:
                    pk = cutlass.Int32(3)
            pd = _lay_pack_pd(pk, _lay_seg_n(sg, self.ub), slot, u)
        else:
            r16 = (u & (1 << ubl) - 1) * 16 + wg * 4 + wp
            for nt in cutlass.range_constexpr(ntt):
                self.epi_tile(
                    pb,
                    base,
                    ptrs,
                    tid,
                    j,
                    r16,
                    nt,
                    (
                        accf[4 * nt],
                        accf[4 * nt + 1],
                        accf[4 * nt + 2],
                        accf[4 * nt + 3],
                    ),
                )
            if const_expr(not pb):
                pd = _lay_pack_pd(1, 0, 0, u)
            else:
                pd = _lay_pack_pd(
                    4,
                    0,
                    cute.arch.make_warp_uniform(
                        self.mf_gen(base) * 32 + _ptx_lds_s32(base + sm.jE + 4 * j)
                    ),
                    u,
                )
        return pd

    def fix_addr(self, pb, ptrs):
        return (
            ptrs[9]
            + cutlass.Int64(
                _wgs_EMAX * self.hidden
                + (1 if pb else 0) * _lay_WGS_SLOTS * 4 * _lay_WGS_FIXW
            )
            * 4
        )

    def cnt_addr(self, pb, ptrs):
        return (
            ptrs[9]
            + cutlass.Int64(
                _wgs_EMAX * self.hidden
                + 2 * _lay_WGS_SLOTS * 4 * _lay_WGS_FIXW
                + (1 if pb else 0) * _lay_WGS_SLOTS * 4
            )
            * 4
        )

    @cute.jit
    def stage(
        self,
        first: cutlass.Constexpr,
        pb: cutlass.Constexpr,
        ntt: cutlass.Constexpr,
        base,
        ring,
        ptrs,
        tid,
        bid,
        gdim,
        zero,
        xd0,
        d,
        seq,
        prev,
        pd,
    ):
        warp = cute.arch.make_warp_uniform(tid >> 5)
        lane = tid & 31
        wg = warp >> 2
        wp = warp & 3
        # Decode SC6 planes into exponent bits without altering the packed scale codes.
        k16c = 4 + zero
        ws = seq % _wgs_NSW
        xs = seq % self.nsx
        _ptx_mbar_wait(self.sbar(base, _wgs_BW_F + ws), seq // _wgs_NSW & 1)
        pc = ring + wg * _wgs_PIECE + ws * _wgs_UNIT
        _ptx_mbar_wait(self.sbar(base, _wgs_BX_F + xs), seq // self.nsx & 1)
        cwn = _ptx_lds_v4(pc + (wp * 32 + lane) * 16)
        xd = xd0 + cutlass.Int64(xs * (_wgs_XS >> 4))
        tt = wp * 32 + lane
        w = _ptx_lds_s32(pc + 8192 + tt * 4)
        h = _ptx_lds_u16(pc + 8192 + 512 + tt * 2)
        x = w & _wgs_M_FC
        hm = h & 64764
        p6 = (w & 197379) * 68173824
        p7 = (h & 771 | w & 50331648) * 272629764
        sgs = (
            cute.arch.prmt(x, cutlass.Int32(0), 16704) * k16c + 1610637312,
            cute.arch.prmt(x, cutlass.Int32(0), 17218) * k16c + 1610637312,
            cute.arch.prmt(hm, cutlass.Int32(0), 16704) * k16c + 1610637312,
            cute.arch.prmt(p6, p7, 1795) * k16c + 1610637312,
        )
        for lg in cutlass.range_constexpr(4):
            cwg = cwn
            if const_expr(lg < 3):
                cwn = _ptx_lds_v4(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16)
            elif lane == 0:
                _ptx_mbar_arrive(self.sbar(base, _wgs_BW_E + ws))
            for hh in cutlass.range_constexpr(4 // _wgs_GS):
                ci = lg * (4 // _wgs_GS) + hh
                af = []
                for jj in cutlass.range_constexpr(_wgs_GS):
                    js = hh * _wgs_GS + jj
                    r0, r1, r2, r3 = _wgs_dq4(cwg[js])
                    af.append(
                        (
                            _ptx_hmul2_bcast(r0, sgs[js], False),
                            _ptx_hmul2_bcast(r1, sgs[js], True),
                            _ptx_hmul2_bcast(r2, sgs[js], False),
                            _ptx_hmul2_bcast(r3, sgs[js], True),
                        )
                    )
                warpgroup.fence()
                for jj in cutlass.range_constexpr(_wgs_GS):
                    desc = xd + (lg * 4 + hh * _wgs_GS + jj) * 16
                    if const_expr(first and ci == 0 and (jj == 0)):
                        res = _ptx_wgmma_rs(ntt, None, af[jj], desc)
                    else:
                        res = _ptx_wgmma_rs(
                            ntt, tuple((d[i] for i in range(4 * ntt))), af[jj], desc
                        )
                    for i in cutlass.range_constexpr(4 * ntt):
                        d[i] = res[i]
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                if const_expr(ci == 0):
                    if prev >= 0:
                        if lane == 0:
                            _ptx_mbar_arrive(self.sbar(base, _wgs_BX_E + prev))
                        prev = cutlass.Int32(-1)
                if const_expr(first and ci == _wgs_FCI):
                    if pd != 0:
                        self.flush(pb, base, ptrs, tid, bid, gdim, pd)
                        pd = cutlass.Int32(0)
        return (seq + 1, xs, pd)

    @cute.jit
    def epi_tile(self, pb: cutlass.Constexpr, base, ptrs, tid, j, r16, nt, d4):
        sm = self.sm
        lane = tid & 31
        g = lane >> 2
        t = lane & 3
        cnt = _ptx_lds_s32(base + sm.jC + 4 * j)
        e = _ptx_lds_s32(base + sm.jE + 4 * j)
        if const_expr(not pb):
            col = r16 * 8 + g
            ntt = cnt + 7 >> 3
            gsc = _ptx_ld_f32(ptrs[2] + cutlass.Int64(e) * 4)
            xb = (
                ptrs[10]
                + cutlass.Int64(self.xrows * self.hidden) * 2
                + cutlass.Int64(_ptx_lds_s32(base + sm.jrow + 4 * j))
                * (self.hidden * 2)
                + (col & 7) * 2
            )
            for h in cutlass.range_constexpr(2):
                tk = nt * 8 + 2 * t + h
                if tk < cnt:
                    gt = self.scaled_output(d4[h], gsc)
                    up = self.scaled_output(d4[2 + h], gsc)
                    bf = _ptx_cvt_bf16_rn(_ptx_silu_div(gt, up))
                    _ptx_stg_b16_keep(
                        xb
                        + cutlass.Int64(
                            (((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3))
                            * 64
                            + (tk & 7) * 8
                        )
                        * 2,
                        bf,
                    )
        else:
            jst = _ptx_lds_s32(base + sm.jS + 4 * j)
            n0 = r16 * 16 + g
            gsc = _ptx_ld_f32(ptrs[3] + cutlass.Int64(e) * 4)
            yb = ptrs[9]
            for h in cutlass.range_constexpr(2):
                tk = nt * 8 + 2 * t + h
                if tk < cnt:
                    a = yb + (cutlass.Int64(jst + tk) * self.hidden + n0) * 2
                    _ptx_stg_b16_keep(
                        a, _ptx_cvt_bf16_rn(self.scaled_output(d4[h], gsc))
                    )
                    _ptx_stg_b16_keep(
                        a + 16, _ptx_cvt_bf16_rn(self.scaled_output(d4[2 + h], gsc))
                    )

    @cute.jit
    def flush(self, pb: cutlass.Constexpr, base, ptrs, tid, bid, gdim, pd):
        sm = self.sm
        warp = cute.arch.make_warp_uniform(tid >> 5)
        wg = warp >> 2
        wt = tid & 127
        ubl = 4 if pb else 5
        pk = _lay_pd_kind(pd)
        pn = _lay_pd_n(pd)
        ps = _lay_pd_ps(pd)
        pu = _lay_pd_u(pd)
        j = pu >> ubl
        ub = pu & (1 << ubl) - 1
        _ptx_bar_sync(3 + wg, 128)
        if const_expr(pb):
            if pk == 4:
                if wt == 0:
                    _ptx_red_release_add_s32(
                        self.mfl(ptrs)
                        + cutlass.Int64(self.mf_ce) * 4
                        + cutlass.Int64(ps) * 4,
                        1,
                    )
            else:
                fc = self.cnt_addr(pb, ptrs) + cutlass.Int64(ps * 4 + wg) * 4
                if pk == 2:
                    if wt == 0:
                        _ptx_red_release_add_s32(fc, pn)
                else:
                    if wt == 0:
                        while _ptx_ld_acquire(fc) < 16 - pn:
                            _ptx_nanosleep(32)
                    _ptx_bar_sync(3 + wg, 128)
                    self.finish(pb, base, ptrs, tid, j, ub, ps)
        elif pk == 1:
            if wt == 0:
                _ptx_red_release_add_s32(self.da_addr(base, ptrs, j, ub >> 1), 1)
        else:
            fc = self.cnt_addr(pb, ptrs) + cutlass.Int64(ps * 4 + wg) * 4
            if wt == 0:
                old = _ptx_atom_acq_rel_add_s32(fc, pn)
                _ptx_sts_b32(base + sm.wglast + 4 * wg, cutlass.Int32(old + pn == 16))
            _ptx_bar_sync(3 + wg, 128)
            last = cute.arch.make_warp_uniform(_ptx_lds_s32(base + sm.wglast + 4 * wg))
            if last != 0:
                self.finish(pb, base, ptrs, tid, j, ub, ps)

    @cute.jit
    def finish(self, pb: cutlass.Constexpr, base, ptrs, tid, j, ub, slot):
        sm = self.sm
        warp = cute.arch.make_warp_uniform(tid >> 5)
        wg = warp >> 2
        wp = warp & 3
        wt = tid & 127
        _ptx_fence_acq_rel_gpu()
        fb = (
            self.fix_addr(pb, ptrs)
            + cutlass.Int64((slot * 4 + wg) * _lay_WGS_FIXW + wt * 4) * 4
        )
        ntt = cute.arch.make_warp_uniform(_ptx_lds_s32(base + sm.jC + 4 * j) + 7 >> 3)
        r16 = ub * 16 + wg * 4 + wp
        v = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        for nt0 in cutlass.range(0, ntt, 2, unroll=1):
            for k in cutlass.range_constexpr(2):
                for c in cutlass.range_constexpr(4):
                    v[4 * k + c] = cutlass.Float32(0.0)
                if nt0 + k < ntt:
                    w4 = _ptx_ldcg_v4_f32(fb + (nt0 + k) * 2048)
                    for c in cutlass.range_constexpr(4):
                        v[4 * k + c] = w4[c]
            for k in cutlass.range_constexpr(2):
                if nt0 + k < ntt:
                    _ptx_stg_v4(fb + (nt0 + k) * 2048, (cutlass.Int32(0),) * 4)
                    self.epi_tile(
                        pb,
                        base,
                        ptrs,
                        tid,
                        j,
                        r16,
                        nt0 + k,
                        (v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]),
                    )
        if wt == 0:
            _ptx_stg_b32(self.cnt_addr(pb, ptrs) + cutlass.Int64(slot * 4 + wg) * 4, 0)
        _ptx_bar_sync(3 + wg, 128)
        if wt == 0:
            if const_expr(pb):
                _ptx_red_release_add_s32(
                    self.mfl(ptrs)
                    + cutlass.Int64(
                        self.mf_ce
                        + self.mf_gen(base) * 32
                        + _ptx_lds_s32(base + sm.jE + 4 * j)
                    )
                    * 4,
                    1,
                )
            else:
                _ptx_red_release_add_s32(self.da_addr(base, ptrs, j, ub >> 1), 1)

    @cute.jit
    def final(self, base, ring, ptrs, tid, bid, gdim, M, norm_gain, add_gain):
        sm = self.sm
        lane = tid & 31
        warp = cute.arch.make_warp_uniform(tid >> 5)
        yb = ptrs[9]
        gen = self.mf_gen(base)
        mfl = self.mfl(ptrs)
        # Missing local routes skip all waits and reads, and contribute an exact zero.
        qv = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Int32)
        ps = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        acc = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        # The live effective norm is common to every route and token in this launch.
        norm_values = self.norm_values(ptrs, tid, norm_gain, add_gain)
        for tk in cutlass.range(bid, M, gdim, unroll=1):
            if tid < 8:
                q8 = _ptx_lds_s16(base + sm.pos + 2 * (tk * 8 + tid))
                if q8 >= 0:
                    e = _ptx_lds_s8(base + sm.eid + tk * 8 + tid)
                    tot = _ptx_lds_s32(base + sm.cnt + 4 * e)
                    jobs = cutlass.Int32(1)
                    if tot > _wgs_SK_T:
                        jobs = (tot + _wgs_FT_T - 1) // _wgs_FT_T
                    cp = mfl + cutlass.Int64(self.mf_ce + gen * 32 + e) * 4
                    # A job completes after 16 units from each of four warpgroups.
                    while _ptx_ld_acquire(cp) < 64 * jobs:
                        _ptx_nanosleep(32)
            self.cta_sync()
            for sl in cutlass.range_constexpr(8):
                qv[sl] = cute.arch.make_warp_uniform(
                    _ptx_lds_s16(base + sm.pos + 2 * (tk * 8 + sl))
                )
                ps[sl] = cutlass.Float32(0.0)
                if qv[sl] >= 0:
                    yr = _ptx_ldcg_v4(
                        yb + cutlass.Int64(qv[sl]) * (self.hidden * 2) + tid * 16
                    )
                    ps[sl] = self.sumsq(self.weighted_row(yr, norm_values))
            for sl in cutlass.range_constexpr(8):
                if qv[sl] >= 0:
                    for o in cutlass.range_constexpr(5):
                        ps[sl] = _ptx_fadd(ps[sl], _ptx_shfl_xor_f32(ps[sl], 16 >> o))
            if lane == 0:
                for sl in cutlass.range_constexpr(8):
                    _ptx_sts_f32(ring + (warp * 8 + sl) * 4, ps[sl])
            self.cta_sync()
            if tid < 8:
                tsum = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(_wgs_NW):
                    tsum = _ptx_fadd(tsum, _ptx_lds_f32(ring + (w * 8 + tid) * 4))
                _ptx_sts_f32(ring + (_wgs_NW * 8 + tid) * 4, tsum)
            self.cta_sync()
            for i in cutlass.range_constexpr(8):
                acc[i] = cutlass.Float32(0.0)
            for sl in cutlass.range_constexpr(8):
                if qv[sl] >= 0:
                    yr = _ptx_ldcg_v4(
                        yb + cutlass.Int64(qv[sl]) * (self.hidden * 2) + tid * 16
                    )
                    # Norm multiplies before variance; sum routes in their original slot order.
                    values = self.weighted_row(yr, norm_values)
                    inv = _ptx_rsqrt_approx(
                        _ptx_fadd(
                            _ptx_fmul(
                                _ptx_lds_f32(ring + (_wgs_NW * 8 + sl) * 4),
                                1.0 / self.hidden,
                            ),
                            self.eps,
                        )
                    )
                    weight = _ptx_ld_f32(ptrs[7] + cutlass.Int64(tk * 8 + sl) * 4)
                    for i in cutlass.range_constexpr(8):
                        product = _ptx_fmul(_ptx_fmul(values[i], inv), weight)
                        acc[i] = _ptx_fadd(acc[i], product)
            _ptx_stg_v4(
                ptrs[8] + (cutlass.Int64(tk) * self.hidden + tid * 8) * 2,
                tuple(
                    (_ptx_cvt_bf16x2_rn(acc[2 * i], acc[2 * i + 1]) for i in range(4))
                ),
            )
            self.cta_sync()

    @cute.jit
    def scaled_output(self, acc, scale):
        # Match the two Marlin BF16 boundaries, separately from WGMMA accumulation.
        rounded = _ptx_bf16_to_f32(_ptx_cvt_bf16_rn(_ptx_fmul(acc, _lay_TWO62)))
        return _ptx_bf16_to_f32(_ptx_cvt_bf16_rn(_ptx_fmul(rounded, scale)))

    @cute.jit
    def norm_values(self, ptrs, tid, norm_gain, add_gain):
        # PyTorch converts a wrapped scalar to the BF16 tensor dtype before adding.
        norm_gain = _ptx_bf16_to_f32(_ptx_cvt_bf16_rn(norm_gain))
        values = []
        for i in cutlass.range_constexpr(4):
            w0 = _ptx_bf16_to_f32(
                _ptx_ldg_u16(ptrs[4] + cutlass.Int64(tid * 8 + 2 * i) * 2)
            )
            w1 = _ptx_bf16_to_f32(
                _ptx_ldg_u16(ptrs[4] + cutlass.Int64(tid * 8 + 2 * i + 1) * 2)
            )
            # Mirror BF16 weight + gain_center when no frozen effective weight exists.
            if add_gain != 0:
                w0 = _ptx_bf16_to_f32(_ptx_cvt_bf16_rn(_ptx_fadd(w0, norm_gain)))
                w1 = _ptx_bf16_to_f32(_ptx_cvt_bf16_rn(_ptx_fadd(w1, norm_gain)))
            values.append(w0)
            values.append(w1)
        return tuple(values)

    @cute.jit
    def weighted_row(self, yr, weights):
        values = []
        for i in cutlass.range_constexpr(4):
            values.append(_ptx_fmul(_ptx_bf16_lo(yr[i]), weights[2 * i]))
            values.append(_ptx_fmul(_ptx_bf16_hi(yr[i]), weights[2 * i + 1]))
        return tuple(values)

    def sumsq(self, values):
        total = _ptx_fmul(values[0], values[0])
        for i in range(1, 8):
            total = _ptx_fadd(total, _ptx_fmul(values[i], values[i]))
        return total


@cache
def _kernel_type():
    return MainWgs


@cache
def _compile(architecture, shape, eps, use_pdl, wide=False):
    import cutlass
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda

    hidden, intermediate, local_experts, topk = shape
    kernel = _kernel_type()(hidden, intermediate, local_experts, eps, use_pdl, wide)
    kinds = (
        cutlass.Uint8,
        cutlass.Uint8,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.BFloat16,
        cutlass.BFloat16,
        cutlass.Int32,
        cutlass.Float32,
        cutlass.BFloat16,
        cutlass.Float32,
        cutlass.BFloat16,
        cutlass.Int32,
    )
    aligns = (16, 16, 4, 4, 4, 16, 16, 4, 16, 16, 16, 16)
    tensors = tuple(
        cute.runtime.make_fake_compact_tensor(
            dtype, (cute.sym_int64(),), stride_order=(0,), assumed_align=align
        )
        for dtype, align in zip(kinds, aligns)
    )
    i32 = cutlass.Int32
    return cute.compile(
        kernel,
        *tensors,
        i32(1),
        i32(0),
        i32(local_experts),
        i32(0),
        i32(1),
        i32(use_pdl),
        cutlass.Float32(0.0),
        i32(0),
        cuda.CUstream(0),
    )


_WORKSPACES = {}
_WIDE_FLAGS = {}

def _workspace(device_index, capacity, hidden, wide=False):
    if device_index in _WORKSPACES:
        buffers = _WORKSPACES[device_index]
        if buffers[-1].shape[1] != hidden or buffers[-1].shape[0] < capacity:
            raise ValueError("WGS workspace already reserved with a smaller capacity")
        if wide and (device_index not in _WIDE_FLAGS or buffers[1].numel() < 2 * layout._lay_DIMS_WIDE.xrows * hidden):
            raise ValueError("WGS workspace already reserved without the wide layout")
        return buffers
    device = torch.device("cuda", device_index)
    entries = layout._lay_EMAX
    flags = torch.zeros(layout._lay_MF_INTS, dtype=torch.int32, device=device)
    s1 = torch.zeros(
        entries * hidden + layout._lay_WGS_FIXF,
        dtype=torch.float32,
        device=device,
    )
    s2 = torch.zeros(
        2 * (layout._lay_DIMS_WIDE if wide else layout._lay_DIMS).xrows * hidden,
        dtype=torch.bfloat16,
        device=device,
    )
    out = torch.empty((capacity, hidden), dtype=torch.bfloat16, device=device)
    ones = torch.ones(hidden, dtype=torch.bfloat16, device=device)
    buffers = s1, s2, flags, ones, out
    _WORKSPACES[device_index] = buffers
    if wide:
        _WIDE_FLAGS[device_index] = torch.zeros(
            layout._lay_DIMS_WIDE.mf[5], dtype=torch.int32, device=device
        )
    return buffers


def _tensor(tensor, align):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(tensor.view(-1), assumed_align=align).mark_layout_dynamic()


@cache
def _compilation_cache():
    from pathlib import Path

    from sglang.kernels.jit.cute_aot_cache import get_jit_cache

    sources = tuple(
        str(Path(__file__).with_name(name))
        for name in (
            "muse_spark_w4a16_layout.py",
            "muse_spark_w4a16_ptx.py",
            "muse_spark_w4a16_cutedsl.py",
            "muse_spark_w4a16_prefill.py",
        )
    )
    return get_jit_cache("muse_spark_w4a16", source_paths=sources, enable_tvm_ffi=False)


def prepare(layer, geometry, capacity):
    with torch.cuda.device(layer.gate_up_proj.device):
        _ensure_context(layer.gate_up_proj.device.index)
        return _prepare(layer, geometry, capacity)


def _check_resources(properties, smem_bytes):
    if not 0 < properties.multi_processor_count < layout._lay_WGS_SLOTS:
        raise ValueError("grid capacity")
    try:
        limit = properties.shared_memory_per_block_optin
    except AttributeError:
        limit = None
    if limit is None:
        raise ValueError("shared memory unavailable")
    if smem_bytes > limit:
        raise ValueError("shared memory insufficient")


def _prepare(layer, geometry, capacity):
    """Build and warm before replacing any native parameter; errors leave it intact."""

    from sglang.kernels.jit.utils import is_arch_support_pdl

    device = layer.gate_up_proj.device
    properties = torch.cuda.get_device_properties(device)
    grid = properties.multi_processor_count
    use_pdl = is_arch_support_pdl()
    eps = layer.post_expert_norm.eps
    from sglang.srt.environ import envs

    # One launch up to 768 tokens (SGLANG_MUSE_A_ONE_LAUNCH): needs a grid whose Int32 stage sums cannot overflow and a
    # workspace under the 2 GB budget; otherwise keep the sliced kernel (A itself stays enabled).
    wide = bool(envs.SGLANG_MUSE_A_ONE_LAUNCH.get())
    if wide and (
        grid > layout._lay_WIDE_MAX_GRID
        or layout.workspace_bytes(capacity, geometry.hidden, True) > 2_000_000_000
    ):
        logging.getLogger(__name__).warning("WGS one-launch layout refused (grid %d, capacity %d)", grid, capacity)
        wide = False
    kernels = {}
    for w in (False, True) if wide else (False,):
        kernel = _kernel_type()(
            geometry.hidden,
            geometry.intermediate,
            geometry.local_experts,
            eps,
            use_pdl,
            w,
        )
        _check_resources(properties, kernel.smem_bytes)
        kernels[w] = None
    # At most one persistent CTA per SM; never launch a grid requiring a second wave.
    shape = (
        geometry.hidden,
        geometry.intermediate,
        geometry.local_experts,
        geometry.topk,
    )
    jit_cache = _compilation_cache()
    for w in kernels:
        key = ("wgs-v3", "sm_90a", shape, eps, use_pdl)
        if w:
            key += (("wide", True),)
        if key not in jit_cache:
            jit_cache[key] = _compile("sm_90a", shape, eps, use_pdl, w)
        kernels[w] = jit_cache[key]
    weights = (
        layout.repack(
            layer.gate_up_proj, layer.gate_up_proj_weight_scale, gate_up=True
        ),
        layout.repack(layer.down_proj, layer.down_proj_weight_scale, gate_up=False),
    )
    # Marlin broadcasts the gate column to both halves, rounded to BF16.
    gs_a = (
        layer.gate_up_proj_weight_scale_2[:, 0].to(torch.bfloat16).float().contiguous()
    )
    gs_b = layer.down_proj_weight_scale_2.to(torch.bfloat16).float().contiguous()
    buffers = _workspace(device.index, capacity, geometry.hidden, wide)
    s1, s2, flags, ones, out = buffers
    state = dict(
        geometry=geometry,
        compiled=kernels[False],
        wide=kernels.get(True),
        tail_wide=tuple(_tensor(t, 16) for t in (s1, s2, _WIDE_FLAGS[device.index]))
        if wide
        else None,
        grid=grid,
        capacity=capacity,
        buffers=buffers,
        keep=(*weights, gs_a, gs_b),
        use_pdl=use_pdl,
        head=tuple(
            _tensor(t, a) for t, a in zip((*weights, gs_a, gs_b), (16, 16, 4, 4))
        ),
        tail=tuple(_tensor(t, 16) for t in (s1, s2, flags)),
    )
    from sglang.kernels.ops.moe import muse_spark_w4a16_prefill as prefill

    state["prefill"] = None
    # Exercise short WGS jobs and both parities before any graph capture.
    warm_cases = [
        (1, True),
        (min(geometry.topk, capacity), True),
        (min(layout._lay_MMAX, capacity), True),
        (1, False),
    ]
    if wide:  # slices above 384 tokens; two launches of each so that both flag parities of the wide kernel run
        warm_cases += [
            (t, True) for t in (layout._lay_MMAX + 1,) * 2 + (layout._lay_MMAX_WIDE,) * 2 if t <= capacity
        ]
    for tokens, local_routes in warm_cases:
        x = torch.zeros((tokens, geometry.hidden), dtype=torch.bfloat16, device=device)
        ids = (
            (
                (
                    torch.arange(tokens * geometry.topk, device=device)
                    % geometry.local_experts
                )
                + geometry.local_start
            )
            .to(torch.int32)
            .view(tokens, geometry.topk)
        )
        if not local_routes:
            ids.fill_(-1)
        tw = torch.full(
            (tokens, geometry.topk),
            1.0 / geometry.topk,
            dtype=torch.float32,
            device=device,
        )
        run(state, x, ids, tw, layer.post_expert_norm)
    torch.cuda.current_stream(device).synchronize()
    try:
        state["prefill"] = prefill.prepare(
            state,
            layer.post_expert_norm.eps,
            properties,
            envs.SGLANG_MUSE_WGS_PREFILL_MIN_TOKENS.get(),
        )
        if state["prefill"] is not None:
            prefill.warm(state, layer.post_expert_norm)
        torch.cuda.current_stream(device).synchronize()
    except Exception as error:
        error_name = type(error).__name__
        error.__traceback__ = None
        state["prefill"] = None
        prefill.release(device.index)
        torch.cuda.empty_cache()
        prefill.logger.warning(
            "Grouped WGS prefill preparation/warmup failed (%s); retaining sliced WGS",
            error_name,
        )
    torch.cuda.current_stream(device).synchronize()
    return state


class _ThreadContext(threading.local):
    device_index = None


_CONTEXT = _ThreadContext()


def _ensure_context(device_index):
    if _CONTEXT.device_index == device_index:
        return
    err, context = cuda.cuCtxGetCurrent()
    if err != cuda.CUresult.CUDA_SUCCESS or int(context) == 0:
        raise RuntimeError("WGS needs a current CUDA context in this thread")
    _CONTEXT.device_index = device_index


def run(state, x, topk_ids, topk_weights, norm):
    with torch.cuda.device(x.device):
        _ensure_context(x.device.index)
        return _run(state, x, topk_ids, topk_weights, norm)


def _output(state, x):
    shared = state["buffers"][-1]
    if x.shape[0] <= shared.shape[0]:
        return shared[: x.shape[0]]
    # Configured graph sizes fit the reservation; eager batches may be larger.
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "WGS output exceeds reserved capacity during CUDA graph capture"
        )
    return torch.empty_like(x)


def _run(state, x, topk_ids, topk_weights, norm):
    """Shared scratch, ordinary output for oversized eager batches; no JIT."""
    import cutlass
    import cuda.bindings.driver as cuda

    geometry = state["geometry"]
    tokens = x.shape[0]
    assert x.dtype == torch.bfloat16 and x.is_contiguous()
    assert x.data_ptr() != state["buffers"][-1].data_ptr()
    assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
    assert topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
    # Muse consumes this shared output on the same stream before the next expert layer.
    out = _output(state, x)
    # Export the live tensor again: loading or replacing a norm must not freeze its pointer.
    norm_weight, gain, add_gain = layout.norm_source(norm)
    if norm_weight is None:
        norm_weight = state["buffers"][-2]
    if (
        norm_weight.dtype != torch.bfloat16
        or norm_weight.device != x.device
        or norm_weight.shape != (geometry.hidden,)
        or not norm_weight.is_contiguous()
    ):
        raise ValueError(
            "WGS requires a contiguous live BF16 norm vector on the input device"
        )
    norm_arg = _tensor(norm_weight.detach(), 4)
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    prefill_state = state.get("prefill")
    if prefill_state is not None and prefill_state.get("ready", False):
        if prefill_state["minimum"] <= tokens <= prefill_state["capacity"]:
            from sglang.kernels.ops.moe import muse_spark_w4a16_prefill as prefill

            prefill.run(
                state, norm_arg, x, topk_ids, topk_weights, out, gain, add_gain, stream
            )
            return out
    # Slices of 384 tokens, or of 768 on the wide kernel (a tail of at most 384 tokens runs on the base kernel).
    for start, end, wide in layout.slice_kernels(tokens, state["wide"] is not None):
        dynamic = tuple(
            _tensor(t[start:end], align)
            for t, align in ((x, 16), (topk_ids, 16), (topk_weights, 4), (out, 16))
        )
        (state["wide"] if wide else state["compiled"])(
            *state["head"],
            norm_arg,
            *dynamic,
            *(state["tail_wide"] if wide else state["tail"]),
            cutlass.Int32(end - start),
            cutlass.Int32(geometry.local_start),
            cutlass.Int32(geometry.local_experts),
            cutlass.Int32(0),
            cutlass.Int32(state["grid"]),
            cutlass.Int32(state["use_pdl"]),
            cutlass.Float32(gain),
            cutlass.Int32(add_gain),
            stream,
        )
    return out
