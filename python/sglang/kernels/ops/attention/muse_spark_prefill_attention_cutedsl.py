"""Muse Spark's prefill (extend) attention on SM90 as CuTe DSL kernels: causal varlen query blocks, 8 q heads per
KV head, head dim 64, page-size-1 FP8 E4M3 KV cache, full or sliding-window. FA3's FP8 arithmetic (E4M3 Q and P, FP8
wgmma with FP32 accumulators, exp2 softmax with FA3's 2^8 offset, BF16 output).

gather: each request's keys into contiguous K [B, Hkv, S, 64] and V^T [B, Hkv, 64, S] (16-key groups permuted, PI16).
Deterministic; launch configurations depend only on the host-side lengths.
"""

import gc
import math
from functools import cache, partial
from typing import List, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_basic
import torch
from cutlass import BFloat16, Constexpr, Float32, Int32, Int64, const_expr, pipeline, range_constexpr
from cutlass._mlir.dialects import llvm
from cutlass.cute import arch
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import LayoutEnum
from quack import copy_utils, layout_utils
from quack import sm90_utils as qsm90

from sglang.kernels.ops.attention.flash_attn.cute import pipeline as fa_pipeline
from sglang.kernels.ops.attention.flash_attn.cute.block_info import BlockInfo
from sglang.kernels.ops.attention.flash_attn.cute.mask import AttentionMask
from sglang.kernels.ops.attention.flash_attn.cute.named_barrier import NamedBarrierFwd
from sglang.kernels.ops.attention.flash_attn.cute.pack_gqa import make_packgqa_tiled_tma_atom
from sglang.kernels.ops.attention.flash_attn.cute.seqlen_info import SeqlenInfoQK
from sglang.kernels.ops.attention.muse_spark_verify_attention_cutedsl import (
    _ex2, _fake, _num_sms, _op, _p_to_a, _prmt, _stream)

_D = 64
_HKV = 2
_QH = 8  # query heads per kv head
FP8 = cutlass.Float8E4M3FN
LOG2E = math.log2(math.e)
# Slot 4t + j of a 16-key group holds key PI16[4t + j] = 2t + (j & 1) + 8 (j >> 1), as _p_to_a's A fragment needs.
# P = 2^(x - ref + P_OFFSET), ref the row's running max: the max maps to 2^8 = 256 (e4m3 holds up to 448), as in FA3.
_P_OFFSET = 8
# cluster combine: floats per consumer thread in sX (32 of O, 2 log2-sum-exp, padding to 16 B) and bytes sent.
_X_STRIDE = 36
_X_BYTES = 34 * 4




# 16 B through the read-only path when ok != 0, else zeros.
_ld_v4_if = _op((Int32, 4), "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@p ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];\n\t}",
                "=r,=r,=r,=r,l,r", Int64, Int32)
_ld_b32_if = _op(
    Int32, "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, 0;\n\t@p ld.global.nc.b32 $0, [$1];\n\t}",
    "=r,l,r", Int64, Int32)
_st_v4 = _op(None, "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", Int64, Int32, Int32, Int32, Int32)
_st_b32 = _op(None, "st.global.b32 [$0], $1;", "l,r", Int64, Int32)


def _transpose4x4(a, b, c, d):
    """Rows a..d of 4 bytes each -> columns: out[e] = (a.e, b.e, c.e, d.e), a in the low byte."""
    t0, t1 = _prmt(a, b, 0x5140), _prmt(a, b, 0x7362)
    t2, t3 = _prmt(c, d, 0x5140), _prmt(c, d, 0x7362)
    return _prmt(t0, t2, 0x5410), _prmt(t0, t2, 0x7632), _prmt(t1, t3, 0x5410), _prmt(t1, t3, 0x7632)


# Gather: the paged cache (page size 1) to per-call contiguous K and permuted V^T.

_GATHER_WARPS = 4


@cute.jit
def _gather_rows(lane_row, key0, n_keys, lane, b, kc, vc, k_pitch, v_pitch, ko, vto, s_pad):
    """One warp's key slots [key0, key0 + 32): K rows, permuted V^T columns, zeros past n_keys (pitches in bytes)."""
    c = lane % 8
    r0 = lane // 8
    # Keys: lanes 8r..8r+7 copy the 16-byte chunks of key 4i + r's cache row (all kv heads).
    k_words = []
    for i in range_constexpr(8):
        off = 4 * i + r0
        row = arch.shuffle_sync(lane_row, off)
        ok = Int32(key0 + off < n_keys)
        for h in range_constexpr(_HKV * _D // 128):
            k_words.append(_ld_v4_if(kc + Int64(row) * k_pitch + (c + 8 * h) * 16, ok))
    # Values: lane (sg, dc) builds slots 4 sg.. of d in [16 dc, 16 dc + 16), per kv head, from its group's PI16 keys.
    sg, dc = c, r0
    v_words = []
    for j in range_constexpr(4):
        off = 16 * (sg // 4) + 2 * (sg % 4) + (j & 1) + 8 * (j >> 1)
        row = arch.shuffle_sync(lane_row, off)
        ok = Int32(key0 + off < n_keys)
        v_words.append([_ld_v4_if(vc + Int64(row) * v_pitch + h * _D + dc * 16, ok) for h in range(_HKV)])
    for i in range_constexpr(8):
        for h in range_constexpr(_HKV * _D // 128):
            cc = c + 8 * h
            w = k_words[i * (_HKV * _D // 128) + h]
            dst = ko + ((Int64(b) * _HKV + cc // 4) * s_pad + key0 + 4 * i + r0) * _D + (cc % 4) * 16
            _st_v4(dst, w[0], w[1], w[2], w[3])
    for h in range_constexpr(_HKV):
        for q in range_constexpr(4):
            cols = _transpose4x4(v_words[0][h][q], v_words[1][h][q], v_words[2][h][q], v_words[3][h][q])
            for e in range_constexpr(4):
                d = dc * 16 + 4 * q + e
                _st_b32(vto + ((Int64(b) * _HKV + h) * _D + d) * s_pad + key0 + 4 * sg, cols[e])


@cute.kernel
def _pf_gather_kernel(
        mKC: cute.Tensor, mVC: cute.Tensor, mPT: cute.Tensor, mSeqK: cute.Tensor, mCuQ: cute.Tensor, mK: cute.Tensor,
        mVt: cute.Tensor, window: Int32):
    tidx, _, _ = arch.thread_idx()
    bx, b, _ = arch.block_idx()
    # The attention kernel may launch at once; it reads nothing before its own wait (for this kernel).
    arch.griddepcontrol_launch_dependents()
    warp = tidx // 32
    lane = tidx % 32
    key0 = (bx * _GATHER_WARPS + warp) * 32
    s_pad = mVt.shape[1]
    # Slot j holds position first + j: the last q_len + window - 1 positions (sliding) or all, at most the buffer.
    seqk = mSeqK[b]
    first = Int32(0)
    if window > 0:
        first = cutlass.max(seqk - (mCuQ[b + 1] - mCuQ[b] + window - 1), 0)
    n_keys = cutlass.min(seqk - first, s_pad)
    limit = (n_keys + _TILE_N - 1) // _TILE_N * _TILE_N
    pt = mPT.iterator.toint() + Int64(b) * Int64(mPT.stride[0]) * 4
    if key0 < limit:
        # One page-table read per lane: the cache row of slot key0 + lane.
        lane_row = _ld_b32_if(pt + Int64(first + key0 + lane) * 4, Int32(key0 + lane < n_keys))
        _gather_rows(lane_row, key0, n_keys, lane, b, mKC.iterator.toint(), mVC.iterator.toint(), Int64(mKC.stride[0]),
                     Int64(mVC.stride[0]), mK.iterator.toint(), mVt.iterator.toint(), s_pad)


@cute.jit
def _pf_gather_launch(
        mKC: cute.Tensor, mVC: cute.Tensor, mPT: cute.Tensor, mSeqK: cute.Tensor, mCuQ: cute.Tensor, mK: cute.Tensor,
        mVt: cute.Tensor, window: Int32, stream):
    s_pad = mVt.shape[1]
    _pf_gather_kernel(mKC, mVC, mPT, mSeqK, mCuQ, mK, mVt, window).launch(
        grid=(s_pad // (32 * _GATHER_WARPS), mSeqK.shape[0], 1), block=(32 * _GATHER_WARPS, 1, 1), stream=stream)


# Softmax over the sm90 QK accumulator ((2, 2, N/8), 1, 1) of one thread: two rows, each spread over a quad.


class _PfSoftmax:
    """Online softmax, P = 2^(x - ref + P_OFFSET) by ex2.approx.ftz as FA3; a warp skips the rescale if no max moved."""

    def __init__(self, scale_log2: Float32):
        self.scale_log2 = scale_log2
        self.row_max = cute.make_rmem_tensor(2, Float32)
        self.row_sum = cute.make_rmem_tensor(2, Float32)

    @cute.jit
    def online(self, acc_S, is_first=False):
        """acc_S exponentiated in place; returns (row_scale, any_moved): if any_moved, O and row sums take row_scale."""
        acc = layout_utils.reshape_acc_to_mn(acc_S)  # (2 rows, N/4 values per row)
        n = cute.size(acc, mode=[1])
        row_scale = cute.make_rmem_tensor(2, Float32)
        moved = Int32(0)
        for r in range_constexpr(2):
            # Four independent chains, then a tree: the FMNMX dependency chain is n / 4 + 2 long, not n.
            part = [acc[r, c] for c in range(4)]
            for c in range_constexpr(4, n):
                part[c % 4] = arch.fmax(part[c % 4], acc[r, c])
            m = arch.fmax(arch.fmax(part[0], part[1]), arch.fmax(part[2], part[3]))
            m = arch.fmax(m, arch.shuffle_sync_bfly(m, offset=2))
            m = arch.fmax(m, arch.shuffle_sync_bfly(m, offset=1))
            row_scale[r] = Float32(1.0)
            if const_expr(is_first):
                ref = m
            else:
                old = self.row_max[r]
                ref = arch.fmax(old, m)
                diff = Float32(0.0) if ref == -Float32.inf else old - ref  # rows still fully masked: no NaN
                row_scale[r] = _ex2(diff * self.scale_log2)
            self.row_max[r] = ref
            ref_safe = Float32(0.0) if ref == -Float32.inf else ref
            bias = -ref_safe * self.scale_log2 + Float32(_P_OFFSET)
            for c in range_constexpr(n):
                acc[r, c] = _ex2(cute.math.fma(acc[r, c], self.scale_log2, bias))
            if const_expr(not is_first):
                if row_scale[r] != Float32(1.0):
                    moved = Int32(1)
        any_moved = arch.vote_any_sync(moved != 0) if const_expr(not is_first) else cutlass.Boolean(False)
        return row_scale, any_moved

    @cute.jit
    def add_block_sums(self, acc_sum, row_scale=None):
        """row_sum = (row_sum + this block's row sums from the PV wgmma) * row_scale."""
        sums = layout_utils.reshape_acc_to_mn(acc_sum)  # (2 rows, 2 columns), every column the row's sum
        for r in range_constexpr(2):
            if const_expr(row_scale is None):
                self.row_sum[r] = self.row_sum[r] + sums[r, 0]
            else:
                self.row_sum[r] = (self.row_sum[r] + sums[r, 0]) * row_scale[r]

    @cute.jit
    def finalize(self, final_scale):
        """1 / row_sum * final_scale per row (the wgmma's row sums are whole: no quad reduction)."""
        row_scale = cute.make_rmem_tensor(2, Float32)
        for r in range_constexpr(2):
            s = self.row_sum[r]
            bad = s == 0.0 or s != s
            row_scale[r] = arch.rcp_approx(Float32(1.0) if bad else s) * final_scale
        return row_scale

    @cute.jit
    def lse(self):
        """Per row, log2 of the sum of exp2(score * scale_log2): ref * scale_log2 + log2(sum) without the offset."""
        out = cute.make_rmem_tensor(2, Float32)
        for r in range_constexpr(2):
            s = self.row_sum[r]
            ref = self.row_max[r] * self.scale_log2
            out[r] = -Float32.inf if s == 0.0 or s != s else ref - Float32(_P_OFFSET) + cute.math.log2(s, fastmath=True)
        return out


@cute.jit
def _request_by_rank(mSeqK, rank):
    """The request with the rank-th most keys (ties: lower index), longest first; warp-parallel (<= 32 requests)."""
    n = mSeqK.shape[0]
    lane = arch.lane_idx()
    mine = Int32(-1)
    if lane < n:
        mine = mSeqK[lane]
    ahead = Int32(0)
    for j in cutlass.range(n, unroll=1):
        lj = arch.shuffle_sync(mine, j)
        if lj > mine or (lj == mine and j < lane):
            ahead += 1
    hit = Int32(0)
    if lane < n and ahead == rank:
        hit = lane
    for off in (16, 8, 4, 2, 1):
        hit = hit + arch.shuffle_sync_bfly(hit, offset=off)
    return hit


def _ragged_for_tma(t: cute.Tensor) -> cute.Tensor:
    """quack's create_ragged_tensor_for_tma with run-time sizes: its static 2^30.. shape overflows CuTe's size math."""
    big = 2**30
    shape = (Int32(big),) + tuple(t.shape[1:]) + (Int32(2**31 - 1),)
    ptr = cute.domain_offset((-big,) + (None,) * (cute.rank(t) - 1), t).iterator
    return cute.make_tensor(ptr, cute.make_layout(shape, stride=tuple(t.stride) + (t.stride[0],)))


@cute.jit
def _rescale_O(acc_O, row_scale):
    acc = layout_utils.reshape_acc_to_mn(acc_O)
    for r in range_constexpr(cute.size(row_scale)):
        acc[r, None].store(acc[r, None].load() * row_scale[r])


# Attention kernel.


class _PfAttention:
    """Causal FP8 PackGQA attention: a TMA producer warp group, tile_m // 64 consumer groups; a PDL gather dependent."""

    def __init__(self, window, split, cluster_combine, tail):
        # window: 0 = causal over every key; W > 0: a query sees itself and the W - 1 keys before it.
        self.window = window
        # split: a CTA takes one of num_splits key ranges, writing normalized fp32 O and log2-sum-exp for the combine.
        self.split = split
        # cluster_combine (2 splits): split 1 st.async's O and log2-sum-exp to split 0, which merges and writes them.
        self.cluster_combine = bool(cluster_combine)
        # tail (num_splits = n_tail): the last n_tail tiles dispatched run as two key splits merged over a cluster.
        self.tail = tail
        self.num_wg_mma = _TILE_M // 64
        self.num_mma_threads = 128 * self.num_wg_mma
        self.num_threads = 128 * (self.num_wg_mma + 1)
        self.num_mma_regs, self.num_producer_regs = 160, 32
        # Sliding layers take turns issuing wgmmas (FA3's scheduler barrier); full layers start _STAGGER fences apart.
        self.pingpong = bool(window)

    def _tiled_mma(self, n: int, a_rmem: bool):
        K = cute.nvgpu.OperandMajorMode.K
        kw = dict(a_source=warpgroup.OperandSource.RMEM) if a_rmem else {}
        return sm90_basic.make_trivial_tiled_mma(FP8, FP8, K, K, Float32, (self.num_wg_mma, 1, 1), (64, n), **kw)

    @cute.jit
    def __call__(
            self, mQ: cute.Tensor, mK: cute.Tensor, mVt: cute.Tensor, mO: cute.Tensor, mCuQ: cute.Tensor,
            mSeqK: cute.Tensor, mKScale: cute.Tensor, mVScale: cute.Tensor, softmax_scale_log2: Float32,
            max_seqlen_q: Int32, mOpart: cute.Tensor, mLSE: cute.Tensor, num_splits: Int32, n_coarse: Int32, stream):
        """mQ e4m3, mO bf16 (T, Hq, 64) (request b: rows mCuQ[b]..), mK (B, Hkv, S, 64) and mVt (B, Hkv, 64, S) e4m3;
        softmax_scale_log2 = softmax_scale * log2(e) (k_scale is applied here)."""
        mQ, mO = [layout_utils.select(t, [0, 2, 1]) for t in (mQ, mO)]  # (T, 64, Hq)
        mK, mVt = [layout_utils.select(t, [2, 3, 1, 0]) for t in (mK, mVt)]  # (S, 64, Hkv, B), (64, S, Hkv, B)
        tiled_mma_qk, tiled_mma_pv = self._tiled_mma(_TILE_N, False), self._tiled_mma(_D, True)
        sQ_layout = qsm90.make_smem_layout(FP8, LayoutEnum.ROW_MAJOR, (_TILE_M, _D))
        sK_layout = qsm90.make_smem_layout(FP8, LayoutEnum.ROW_MAJOR, (_TILE_N, _D), _STAGES)
        # Each V^T stage ends in 8 rows of e4m3 ones: the PV wgmma (N = 72) leaves P's row sums in columns 64..71.
        sVt_layout = qsm90.make_smem_layout(FP8, LayoutEnum.ROW_MAJOR, (_D + 8, _TILE_N), _STAGES)
        sO_layout = qsm90.make_smem_layout(BFloat16, LayoutEnum.ROW_MAJOR, (_TILE_M, _D))

        @cute.struct
        class SharedStorage:
            mbar_Q: cute.struct.MemRange[Int64, 2]
            mbar_K: cute.struct.MemRange[Int64, _STAGES * 2]
            mbar_V: cute.struct.MemRange[Int64, _STAGES * 2]
            sQ: cute.struct.Align[cute.struct.MemRange[FP8, cute.cosize(sQ_layout)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[FP8, cute.cosize(sK_layout)], 1024]
            sVt: cute.struct.Align[cute.struct.MemRange[FP8, cute.cosize(sVt_layout)], 1024]
            sO: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sO_layout)], 1024]
            mbar_X: cute.struct.MemRange[Int64, 1]
            # cluster_combine: split 1's O (32 floats) and log2-sum-exp (2) per consumer thread, 144 B apart
            sX: cute.struct.Align[cute.struct.MemRange[Float32, _X_STRIDE * self.num_mma_threads if const_expr(
                self.cluster_combine) else 4], 16]

        self.tma_bytes_Q = cute.size_in_bytes(FP8, sQ_layout)
        self.tma_bytes_K = cute.size_in_bytes(FP8, cute.select(sK_layout, mode=[0, 1]))
        self.tma_bytes_V = _D * _TILE_N
        tma_atom_Q, tma_Q = make_packgqa_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mQ, sQ_layout, (_TILE_M, _D), qhead_per_kvhead=_QH, head_idx=2)
        tma_atom_K, tma_K = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mK, cute.select(sK_layout, mode=[0, 1]), (_TILE_N, _D), 1)
        tma_atom_V, tma_V = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mVt, qsm90.make_smem_layout(
            FP8, LayoutEnum.ROW_MAJOR, (_D, _TILE_N)), (_D, _TILE_N), 1)
        # O: a ragged tensor, so that the TMA store clips each request's last tile at the request's end.
        mO_ragged = _ragged_for_tma(mO)
        tma_atom_O, tma_O = make_packgqa_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mO_ragged, sO_layout, (_TILE_M, _D), qhead_per_kvhead=_QH,
            head_idx=2)
        n_m = (max_seqlen_q * _QH + _TILE_M - 1) // _TILE_M
        # x: (kv head fastest, then split, then m_block, longest first); y: the requests, longest first.
        grid = (n_m * (num_splits if const_expr(self.split) else 1) * mK.shape[2], mK.shape[3], 1)
        if const_expr(self.tail):
            grid = (n_m * mK.shape[2] * mK.shape[3] + num_splits, 1, 1)
        elif const_expr(self.split and not self.cluster_combine):
            grid = (n_m * mK.shape[2] * mK.shape[3] * (num_splits + 1) - n_coarse, 1, 1)
        self.kernel(tma_Q, tma_K, tma_V, tma_O, mCuQ, mSeqK, mKScale, mVScale, mOpart, mLSE, num_splits, n_coarse,
                    max_seqlen_q, tma_atom_Q, tma_atom_K, tma_atom_V, tma_atom_O, softmax_scale_log2, sQ_layout,
                    sK_layout, sVt_layout, sO_layout, tiled_mma_qk, tiled_mma_pv, SharedStorage).launch(
            grid=grid, block=[self.num_threads, 1, 1], cluster=[2 if const_expr(self.cluster_combine) else 1, 1, 1],
            stream=stream, min_blocks_per_mp=1, use_pdl=True)

    @cute.kernel
    def kernel(
            self, mQ: cute.Tensor, mK: cute.Tensor, mVt: cute.Tensor, mO: cute.Tensor, mCuQ: cute.Tensor,
            mSeqK: cute.Tensor, mKScale: cute.Tensor, mVScale: cute.Tensor, mOpart: cute.Tensor, mLSE: cute.Tensor,
            num_splits: Int32, n_coarse: Int32, max_seqlen_q: Int32, tma_atom_Q: cute.CopyAtom,
            tma_atom_K: cute.CopyAtom, tma_atom_V: cute.CopyAtom, tma_atom_O: cute.CopyAtom,
            softmax_scale_log2: Float32, sQ_layout: cute.ComposedLayout, sK_layout: cute.ComposedLayout,
            sVt_layout: cute.ComposedLayout, sO_layout: cute.ComposedLayout, tiled_mma_qk: cute.TiledMma,
            tiled_mma_pv: cute.TiledMma, SharedStorage: Constexpr):
        warp_idx = arch.make_warp_uniform(arch.warp_idx())
        if warp_idx == 0:
            for atom in (tma_atom_Q, tma_atom_K, tma_atom_V, tma_atom_O):
                cpasync.prefetch_descriptor(atom)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        Group = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
        tma_warp = Group(1)
        mma_warps = Group(self.num_mma_threads // 32)
        pipeline_q = fa_pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar_Q.data_ptr(), num_stages=1, producer_group=tma_warp,
            consumer_group=mma_warps, tx_count=self.tma_bytes_Q, defer_sync=True)
        pipeline_k = fa_pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar_K.data_ptr(), num_stages=_STAGES, producer_group=tma_warp,
            consumer_group=mma_warps, tx_count=self.tma_bytes_K, defer_sync=True)
        pipeline_v = fa_pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar_V.data_ptr(), num_stages=_STAGES, producer_group=tma_warp,
            consumer_group=mma_warps, tx_count=self.tma_bytes_V, defer_sync=True)
        if const_expr(self.cluster_combine):
            if warp_idx == 0:
                with arch.elect_one():
                    arch.mbarrier_init(storage.mbar_X.data_ptr(), 1)
        # With cluster_combine, a cluster-wide sync: split 0's mbar_X is initialized before split 1 can store.
        cluster = (2, 1) if const_expr(self.cluster_combine) else (1, 1)
        pipeline_init_arrive(cluster_shape_mn=cluster, is_relaxed=True)
        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sVt = storage.sVt.get_tensor(sVt_layout.outer, swizzle=sVt_layout.inner)
        sO = storage.sO.get_tensor(sO_layout.outer, swizzle=sO_layout.inner)
        sVl = storage.sVt.get_tensor(  # the TMA's box: a stage's first 64 rows
            cute.make_layout((_D, _TILE_N, _STAGES), stride=(_TILE_N, 1, (_D + 8) * _TILE_N)),
            swizzle=sVt_layout.inner)
        block_info = BlockInfo(
            _TILE_M, _TILE_N, not self.window, bool(self.window), self.split,
            self.window - 1 if const_expr(self.window) else None, 0 if const_expr(self.window) else None,
            qhead_per_kvhead_packgqa=_QH)
        bx, by, _ = arch.block_idx()
        n_hkv = mK.shape[2]
        hkv = bx % n_hkv
        work = bx // n_hkv
        split_idx = Int32(0)
        if const_expr(self.cluster_combine):  # the cluster's two CTAs are the splits of one tile
            split_idx = bx % 2
            hkv = (bx // 2) % n_hkv
            work = bx // (2 * n_hkv)
        nsplit = num_splits
        n_work = (max_seqlen_q * _QH + _TILE_M - 1) // _TILE_M
        if const_expr(self.split and not self.cluster_combine):
            # Tile slots in dispatch order, splits adjacent: slots from n_coarse on take num_splits + 1 splits.
            first, rest = Int32(0), bx
            if bx >= n_coarse * num_splits:
                first, rest, nsplit = n_coarse, bx - n_coarse * num_splits, num_splits + 1
            t = first + rest // nsplit
            split_idx = rest % nsplit
            hkv = t % n_hkv
            work = (t // n_hkv) % n_work
            by = t // n_hkv // n_work
        if const_expr(self.tail):
            n_tiles = n_work * n_hkv * mSeqK.shape[0]
            n_pairs = (n_tiles - num_splits) // 2  # clusters of two whole tiles
            cl = bx // 2
            t = bx  # the tile, in dispatch order
            split_idx = Int32(0)
            nsplit = Int32(1)
            if cl >= n_pairs:
                t = n_tiles - num_splits + cl - n_pairs
                split_idx = bx % 2
                nsplit = Int32(2)
            hkv = t % n_hkv
            work = (t // n_hkv) % n_work
            by = t // (n_hkv * n_work)
        b = Int32(0)
        if mSeqK.shape[0] > 1:
            b = _request_by_rank(mSeqK, by)
        q_len = mCuQ[b + 1] - mCuQ[b]
        # The keys in the gather's buffer: with a window, the last L + W - 1 of the request's.
        n_keys = mSeqK[b]
        if const_expr(self.window):
            n_keys = cutlass.min(n_keys, q_len + self.window - 1)
        n_keys = cutlass.min(n_keys, mK.shape[0])
        seqlen = SeqlenInfoQK.create(b, max_seqlen_q, n_keys, mCuSeqlensQ=mCuQ, tile_m=_TILE_M, tile_n=_TILE_N)
        n_work_b = (q_len * _QH + _TILE_M - 1) // _TILE_M
        valid = work < n_work_b
        m_block = n_work_b - 1 - work  # causal: the last m_blocks have the most keys
        n_block_min, n_block_max = block_info.get_n_block_min_max(seqlen, m_block, split_idx, nsplit)
        if not valid:
            n_block_max = n_block_min
        pipeline_init_wait(cluster_shape_mn=cluster)
        if const_expr(self.split and not self.cluster_combine):
            # Only our combine kernel launches early (it waits for this one); others follow this kernel's end.
            arch.griddepcontrol_launch_dependents()
        if warp_idx < 4:
            arch.setmaxregister_decrease(self.num_producer_regs)
            if warp_idx == 0:
                if n_block_max > n_block_min:
                    self.load(mQ, mK, mVt, sQ, sK, sVl, tma_atom_Q, tma_atom_K, tma_atom_V, pipeline_q, pipeline_k,
                              pipeline_v, n_block_min, n_block_max, m_block, hkv, b, seqlen)
        else:
            arch.setmaxregister_increase(self.num_mma_regs)
            tidx, _, _ = arch.thread_idx()
            if n_block_max > n_block_min:
                if const_expr(self.split and not self.cluster_combine):
                    if split_idx == 0:  # (a tile's first split is never empty)
                        self.write_partial(None, None, mOpart, mLSE, tidx - 128, nsplit, m_block, hkv, b, False)
                self.mma(
                    tiled_mma_qk, tiled_mma_pv, mO, sQ, sK, sVt, sO, pipeline_q, pipeline_k, pipeline_v,
                    tma_atom_O, tidx - 128, softmax_scale_log2, mKScale, mVScale, block_info, seqlen, n_block_min,
                    n_block_max, m_block, hkv, b, mOpart, mLSE, split_idx, nsplit,
                    storage.sX.get_tensor(_X_STRIDE * self.num_mma_threads if const_expr(self.cluster_combine) else 4),
                    storage.mbar_X.data_ptr())
            elif const_expr(self.split):
                if valid:  # an empty split of a real tile
                    if const_expr(self.cluster_combine and self.tail):
                        if nsplit == 2:  # (a whole tile always has key blocks)
                            self.send_split(None, None, storage.sX.get_tensor(_X_STRIDE * self.num_mma_threads),
                                            storage.mbar_X.data_ptr(), tidx - 128)
                    elif const_expr(self.cluster_combine):
                        self.send_split(None, None, storage.sX.get_tensor(_X_STRIDE * self.num_mma_threads),
                                        storage.mbar_X.data_ptr(), tidx - 128)
                    else:
                        self.write_partial(None, None, mOpart, mLSE, tidx - 128, split_idx, m_block, hkv, b)

    @cute.jit
    def load(self, mQ, mK, mVt, sQ, sK, sVt, tma_atom_Q, tma_atom_K, tma_atom_V, pipeline_q, pipeline_k, pipeline_v,
             n_block_min, n_block_max, m_block, hkv, b, seqlen):
        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _STAGES)
        mQ_cur = seqlen.offset_batch_Q(mQ, b, dim=3)[None, None, hkv]
        gQ = cute.local_tile(mQ_cur, (_TILE_M, _D), (m_block, 0))
        load_Q, _, _ = copy_utils.tma_get_copy_fn(tma_atom_Q, 0, cute.make_layout(1), gQ, sQ, single_stage=True)
        gK = cute.local_tile(mK[None, None, hkv, b], (_TILE_N, _D), (None, 0))
        gVt = cute.local_tile(mVt[None, None, hkv, b], (_D, _TILE_N), (0, None))
        load_K, _, _ = copy_utils.tma_get_copy_fn(tma_atom_K, 0, cute.make_layout(1), gK, sK)
        load_K = copy_utils.tma_producer_copy_fn(load_K, pipeline_k)
        load_V, _, _ = copy_utils.tma_get_copy_fn(tma_atom_V, 0, cute.make_layout(1), gVt, sVt)
        load_V = copy_utils.tma_producer_copy_fn(load_V, pipeline_v)
        # Every load after the gather's completion: the kernel's only PDL wait (the consumers read only these loads).
        arch.griddepcontrol_wait()
        pipeline_q.producer_acquire_w_index_phase(0, Int32(1))
        load_Q(tma_bar_ptr=pipeline_q.sync_object_full.get_barrier(0))
        # Same order as the consumers: K of block n, then V of block n + 1 (the PV that overlaps QK of n).
        n_block = n_block_max - 1
        pipeline_k.producer_acquire(state)
        load_K(src_idx=n_block, producer_state=state)
        for i in cutlass.range(n_block_max - 1 - n_block_min, unroll=1):
            n_prev = n_block_max - 1 - i
            state_prev = state.clone()
            state.advance()
            pipeline_k.producer_acquire(state)
            load_K(src_idx=n_prev - 1, producer_state=state)
            pipeline_v.producer_acquire(state_prev)
            load_V(src_idx=n_prev, producer_state=state_prev)
        pipeline_v.producer_acquire(state)
        load_V(src_idx=n_block_min, producer_state=state)
        state.advance()
        pipeline_v.producer_tail(state)

    @cute.jit
    def mma(self, tiled_mma_qk, tiled_mma_pv, mO, sQ, sK, sVt, sO, pipeline_q, pipeline_k, pipeline_v,
            tma_atom_O, tidx, softmax_scale_log2, mKScale, mVScale, block_info, seqlen, n_block_min, n_block_max,
            m_block, hkv, b, mOpart, mLSE, split_idx, num_splits, sX, mbar_X):
        wg_idx = arch.make_warp_uniform(tidx // 128)
        wg_layout = cute.make_layout(self.num_wg_mma, stride=128)
        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        wg_mma_qk = tiled_mma_qk.get_slice(wg_layout(wg_idx))
        mma_pv72 = self._tiled_mma(_D + 8, True)
        _, tSrQ, tSrK = qsm90.partition_fragment_ABC(wg_mma_qk, (_TILE_M, _TILE_N, _D), sQ, sK)
        acc, tOrP, tOrVt = qsm90.partition_fragment_ABC(
            mma_pv72.get_slice(wg_layout(wg_idx)), (_TILE_M, _D + 8, _TILE_N), None, sVt)
        # The N = 72 accumulator: registers 0..31 are O, 32..35 the thread's two rows' sums of P (no quad shuffles).
        acc_O = cute.make_tensor(acc.iterator, cute.make_layout(((2, 2, 8), 1, 1)))
        acc_sum = cute.make_tensor(acc.iterator + 32, cute.make_layout(((2, 2), 1, 1)))
        so = cute.recast_tensor(sVt, Int32)
        for i in cutlass.range(tidx, 2 * _TILE_N * _STAGES, self.num_mma_threads, unroll=1):
            so[_D + i % 8, i // 8 % (_TILE_N // 4), i // (2 * _TILE_N)] = Int32(0x38383838)  # e4m3 1.0 x 4
        arch.fence_view_async_shared()
        arch.barrier(barrier_id=7, number_of_threads=self.num_mma_threads)
        mma_qk = partial(qsm90.gemm_zero_init, tiled_mma_qk, (_TILE_M, _TILE_N), tSrQ, tSrK)
        mma_pv = partial(qsm90.gemm_w_idx, mma_pv72, acc, tOrP, tOrVt, False)
        if const_expr(self.pingpong):
            if wg_idx == 0:
                arch.barrier_arrive(barrier_id=int(NamedBarrierFwd.WarpSchedulerWG1), number_of_threads=2 * 128)
        k_scale = mKScale[0]
        v_scale = mVScale[0]
        self.bar_sync_id = int(NamedBarrierFwd.WarpSchedulerWG1) + wg_idx
        self.bar_arrive_id = int(NamedBarrierFwd.WarpSchedulerWG1) + (wg_idx + 1) % self.num_wg_mma
        softmax = _PfSoftmax(softmax_scale_log2 * k_scale)
        softmax.row_sum.fill(0.0)
        mask = AttentionMask(
            _TILE_M, _TILE_N, seqlen, block_info.window_size_left, block_info.window_size_right,
            qhead_per_kvhead_packgqa=_QH)
        mask_fn = partial(
            mask.apply_mask, batch_idx=b, head_idx=hkv, m_block=m_block, thr_mma=thr_mma_qk,
            mask_causal=not self.window, mask_local=bool(self.window))
        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, _STAGES)
        pipeline_q.consumer_wait_w_index_phase(0, Int32(0))

        pipeline_k.consumer_wait(state, pipeline_k.consumer_try_wait(state))
        acc_S = mma_qk(B_idx=state.index, wg_wait=0)
        pipeline_k.consumer_release(state)
        mask_fn(acc_S, n_block=n_block_max - 1, mask_seqlen=True)
        if const_expr(not self.window):
            for _ in cutlass.range(wg_idx * _STAGGER, unroll=1):
                arch.fence_view_async_shared()
        softmax.online(acc_S, is_first=True)
        _p_to_a(acc_S, tOrP)
        # Middle blocks: QK of block n overlaps PV of block n + 1.
        acc.fill(0.0)
        n_causal = block_info.get_n_block_min_causal_local_mask(seqlen, m_block, n_block_min)
        for i in cutlass.range(n_block_max - 1 - n_causal, unroll=1):
            state = self.step(state, n_block_max - 2 - i, mma_qk, mma_pv, pipeline_k, pipeline_v, acc_O, tOrP,
                              softmax, partial(mask_fn, mask_seqlen=False), acc_sum)
        n_top = cutlass.min(n_block_max - 1, n_causal)
        # Unmasked blocks, then (window) the blocks under the window's lower edge, masked.
        n_bot = n_block_min
        if const_expr(self.window):
            n_bot = cutlass.min(n_top, block_info.get_n_block_min_before_local_mask(seqlen, m_block, n_block_min))
        for i in cutlass.range(n_top - n_bot, unroll=1):
            state = self.step(
                state, n_top - 1 - i, mma_qk, mma_pv, pipeline_k, pipeline_v, acc_O, tOrP, softmax, None, acc_sum)
        if const_expr(self.window):
            for i in cutlass.range(n_bot - n_block_min, unroll=1):
                state = self.step(state, n_bot - 1 - i, mma_qk, mma_pv, pipeline_k, pipeline_v, acc_O, tOrP,
                                  softmax, partial(mask_fn, mask_seqlen=False), acc_sum)
        pipeline_q.consumer_release_w_index(0)
        # The PV of the P left in tOrP by the last step, and its row sums.
        pipeline_v.consumer_wait(state, pipeline_v.consumer_try_wait(state))
        mma_pv(B_idx=state.index, wg_wait=0)
        pipeline_v.consumer_release(state)
        softmax.add_block_sums(acc_sum)

        _rescale_O(acc_O, softmax.finalize(final_scale=v_scale))
        if const_expr(self.split):
            if const_expr(self.cluster_combine):
                lse = softmax.lse()
                if split_idx == 1:
                    self.send_split(acc_O, lse, sX, mbar_X, tidx)
                else:
                    if const_expr(self.tail):
                        if num_splits == 2:  # (tail mode: num_splits is this tile's, 1 or 2)
                            self.merge_split(acc_O, lse, sX, mbar_X, tidx)
                    else:
                        self.merge_split(acc_O, lse, sX, mbar_X, tidx)
                    self.epilogue(acc_O, mO, sO, tma_atom_O, tiled_mma_pv, tidx, m_block, hkv, b, seqlen)
            else:
                self.write_partial(acc_O, softmax.lse(), mOpart, mLSE, tidx, split_idx, m_block, hkv, b)
        else:
            self.epilogue(acc_O, mO, sO, tma_atom_O, tiled_mma_pv, tidx, m_block, hkv, b, seqlen)

    @cute.jit
    def write_partial(self, acc_O, lse, mOpart, mLSE, tidx, split_idx, m_block, hkv, b, write_o=True):
        """Normalized fp32 O and log2-sum-exp (empty: 0, -inf); without write_o, -inf in the slot past the splits."""
        thr = self._tiled_mma(_D, True).get_slice(tidx)
        gO = cute.local_tile(mOpart[split_idx, b, hkv, None, None], (_TILE_M, _D), (m_block, 0))
        tOgO = thr.partition_C(gO)
        tOcO = thr.partition_C(cute.make_identity_tensor((_TILE_M, _D)))
        for i in range_constexpr(cute.size(tOgO) if const_expr(write_o) else 0):
            tOgO[i] = Float32(0.0) if const_expr(acc_O is None) else acc_O[i]
        tOcO_mn = layout_utils.reshape_acc_to_mn(tOcO)
        if tidx % 4 == 0 and (write_o or split_idx < mLSE.shape[0]):
            for r in range_constexpr(2):
                row = m_block * _TILE_M + tOcO_mn[r, 0][0]
                mLSE[split_idx, b, hkv, row] = -Float32.inf if const_expr(lse is None) else lse[r]

    @cute.jit
    def send_split(self, acc_O, lse, sX, mbar_X, tidx):
        """cluster_combine, split 1: this thread's O and log2-sum-exp into split 0's sX slot by st.async (mbar_X)."""
        addr = sX.iterator.toint() + tidx * (_X_STRIDE * 4)  # a 16-byte multiple: X_STRIDE * 4 = 144

        def at(offset):
            return cute.make_ptr(
                Float32, addr + offset, cute.AddressSpace.smem, assumed_align=16 if offset % 16 == 0 else 8)

        for i in range_constexpr(8):
            w = [Int32(0)] * 4 if const_expr(acc_O is None) else [
                Int32(llvm.bitcast(T.i32(), acc_O[4 * i + j].ir_value())) for j in range(4)]
            arch.store_async_dsmem(at(16 * i), (w[0], w[1], w[2], w[3]), mbar_X, 0)
        minus_inf = Int32(-8388608)  # 0xff800000
        l0 = minus_inf if const_expr(lse is None) else Int32(llvm.bitcast(T.i32(), lse[0].ir_value()))
        l1 = minus_inf if const_expr(lse is None) else Int32(llvm.bitcast(T.i32(), lse[1].ir_value()))
        arch.store_async_dsmem(at(128), (l0, l1), mbar_X, 0)

    @cute.jit
    def merge_split(self, acc_O, lse, sX, mbar_X, tidx):
        """cluster_combine, split 0: acc_O = both splits' O weighted by 2^lse; O register i is in row (i // 2) % 2."""
        if tidx == 0:
            arch.mbarrier_arrive_and_expect_tx(mbar_X, _X_BYTES * self.num_mma_threads)
        arch.mbarrier_wait(mbar_X, 0)
        base = tidx * _X_STRIDE
        w0, w1 = [], []
        for r in range_constexpr(2):
            other = sX[base + 32 + r]
            m = arch.fmax(lse[r], other)
            m = Float32(0.0) if m == -Float32.inf else m
            a = _ex2(lse[r] - m)
            c = _ex2(other - m)
            inv = arch.rcp_approx(a + c)
            w0.append(a * inv)
            w1.append(c * inv)
        for i in range_constexpr(cute.size(acc_O)):
            r = (i // 2) % 2
            acc_O[i] = acc_O[i] * w0[r] + sX[base + i] * w1[r]

    @cute.jit
    def step(self, state, n_block, mma_qk, mma_pv, pipeline_k, pipeline_v, acc_O, tOrP, softmax, mask_fn, acc_sum):
        """One key block: QK of this block, PV of the previous one, the softmax. mask_fn None: an unmasked block."""
        state_v = state.clone()
        state.advance()
        pipeline_k.consumer_wait(state, pipeline_k.consumer_try_wait(state))
        self.scheduler_sync()
        acc_S = mma_qk(B_idx=state.index, wg_wait=-1)
        pipeline_v.consumer_wait(state_v, pipeline_v.consumer_try_wait(state_v))
        mma_pv(B_idx=state_v.index, wg_wait=-1)
        self.scheduler_arrive()
        warpgroup.wait_group(1)
        pipeline_k.consumer_release(state)
        if const_expr(mask_fn is not None):
            mask_fn(acc_S, n_block=n_block)
        row_scale, moved = softmax.online(acc_S)
        warpgroup.wait_group(0)
        pipeline_v.consumer_release(state_v)
        # That PV used the previous P (the max before this update): its sum joins the row sum before the rescale.
        softmax.add_block_sums(acc_sum, row_scale)
        for r in range_constexpr(2):  # restart the sums (x - x: a constant 0 here breaks ptxas's wgmma plan)
            acc_sum[2 * r] = acc_sum[2 * r] - acc_sum[2 * r]
        _p_to_a(acc_S, tOrP)
        if moved:
            _rescale_O(acc_O, row_scale)
        return state

    def scheduler_sync(self):
        """Wait for this warp group's turn (bar_sync_id, set once per CTA in mma)."""
        if const_expr(self.pingpong):
            arch.barrier(barrier_id=self.bar_sync_id, number_of_threads=2 * 128)

    def scheduler_arrive(self):
        if const_expr(self.pingpong):
            arch.barrier_arrive(barrier_id=self.bar_arrive_id, number_of_threads=2 * 128)

    @cute.jit
    def epilogue(self, acc_O, mO, sO, tma_atom_O, tiled_mma_pv, tidx, m_block, hkv, b, seqlen):
        rO = cute.make_fragment_like(acc_O, BFloat16)
        rO.store(acc_O.load().to(BFloat16))
        atom = copy_utils.get_smem_store_atom(BFloat16)
        thr = cute.make_tiled_copy_C(atom, tiled_mma_pv).get_slice(tidx)
        cute.copy(atom, thr.retile(rO), thr.partition_D(sO))
        arch.fence_view_async_shared()
        arch.barrier_arrive(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=self.num_mma_threads + 32)
        mO_cur = seqlen.offset_batch_Q(mO, b, dim=3, ragged=True)[None, None, hkv]
        gO = cute.local_tile(mO_cur, (_TILE_M, _D), (m_block, 0))
        store_O, _, _ = copy_utils.tma_get_copy_fn(tma_atom_O, 0, cute.make_layout(1), sO, gO, single_stage=True)
        if arch.make_warp_uniform(arch.warp_idx()) == 4:
            arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=self.num_mma_threads + 32)
            store_O()
            arch.cp_async_bulk_commit_group()
            arch.cp_async_bulk_wait_group(0, read=True)


# Split combine: out = sum_s w_s O_s / sum_s w_s, w_s = 2^(lse_s - max lse); 16 threads per row.

_COMBINE_ROWS = 16


@cute.kernel
def _pf_combine_kernel(mOpart: cute.Tensor, mLSE: cute.Tensor, mO: cute.Tensor, mCuQ: cute.Tensor):
    tidx, _, _ = arch.thread_idx()
    bx, hkv, b = arch.block_idx()
    row = bx * _COMBINE_ROWS + tidx // 16
    c4 = (tidx % 16) * 4
    arch.griddepcontrol_wait()
    q0 = mCuQ[b]
    token = row // _QH
    if token < mCuQ[b + 1] - q0:
        splits = mLSE.shape[0]
        m = -Float32.inf
        for s in cutlass.range(splits, unroll=1):
            m = arch.fmax(m, mLSE[s, b, hkv, row])
        m = Float32(0.0) if m == -Float32.inf else m
        acc = cute.make_rmem_tensor(4, Float32)
        acc.fill(0.0)
        wsum = Float32(0.0)
        for s in cutlass.range(splits, unroll=1):
            lse = mLSE[s, b, hkv, row]
            w = _ex2(lse - m)
            wsum = wsum + w
            for j in range_constexpr(4):
                o = mOpart[s, b, hkv, row, c4 + j]  # an unused slot (lse = -inf) holds garbage
                acc[j] = acc[j] + w * (Float32(0.0) if lse == -Float32.inf else o)
        inv = arch.rcp_approx(wsum)
        head = hkv * _QH + row % _QH
        for j in range_constexpr(4):
            mO[q0 + token, head, c4 + j] = (acc[j] * inv).to(BFloat16)


@cute.jit
def _pf_combine_launch(
        mOpart: cute.Tensor, mLSE: cute.Tensor, mO: cute.Tensor, mCuQ: cute.Tensor, stream):
    rows = mOpart.shape[3]
    _pf_combine_kernel(mOpart, mLSE, mO, mCuQ).launch(
        grid=((rows + _COMBINE_ROWS - 1) // _COMBINE_ROWS, mOpart.shape[2], mOpart.shape[1]),
        block=(16 * _COMBINE_ROWS, 1, 1), stream=stream, use_pdl=True)


# Host side: compile once per configuration (symbolic sizes), launch on torch's current stream.

_TILE_M, _TILE_N, _STAGES = 192, 128, 2
_STAGGER = 15
_MAX_SPLITS = 8
# Below this many query tiles (one request under ~460 tokens) the kernels gain little over FA3 (H200).
_MIN_TILES = 40
# Key blocks per split at least (sliding layers: a window spans ~18 blocks, 3 splits fill a later turn's waves).
_MIN_SPLIT_BLOCKS = {False: 8, True: 6}
# Full layers whose requests all have this many keys split twice as fine as occupancy asks: a split's own
# running max keeps more P from underflowing in e4m3 (error above FA3's past ~40K keys otherwise).
_HALVES_MIN_KEYS = 40960
# Sliding layers whose split grid fills its waves below this run >= 4 splits (error above FA3's otherwise,
# e.g. later turns of 600 / 1200 tokens on 2 / 1 splits).
_SLIDING_REFILL = 0.9
# Requests per launch, and the gather buffers' size per launch (bytes); a batch past either runs in groups.
_MAX_BATCH = 32
_GATHER_BUDGET = 128 << 20
# Bytes of fp32 partials a launch may take to fill its last wave with finer splits.
_PARTIAL_BUDGET = 96 << 20
_compiled = {}
_ones = {}
_placeholders = {}


def _s16():
    return cute.sym_int64(divisibility=16)


def _partials(splits, batch, rows):
    """fp32 O partials [splits, B, Hkv, rows, 64] and their log2-sum-exp [splits, B, Hkv, rows]."""
    o = _fake(Float32, (splits, batch, _HKV, rows, _D), (_s16(), _s16(), _s16(), _D, 1))
    return o, _fake(Float32, (splits, batch, _HKV, rows), (cute.sym_int64(), cute.sym_int64(), cute.sym_int64(), 1), 4)


def _compile(key, fn, *args):
    if key not in _compiled:
        _compiled[key] = cute.compile(fn, *args, options="--enable-tvm-ffi")
        gc.collect()  # CuTe module cycles must not be collected later, during CUDA graph capture
    return _compiled[key]


def _gather_fn():
    if ("gather",) in _compiled:
        return _compiled[("gather",)]
    rows, w, b, rk = (cute.sym_int() for _ in range(4))
    s_pad = cute.sym_int(divisibility=128)
    row_bytes = _HKV * _D
    return _compile(
        ("gather",), _pf_gather_launch, _fake(cutlass.Uint8, (rows, row_bytes), (_s16(), 1)),
        _fake(cutlass.Uint8, (cute.sym_int(), row_bytes), (_s16(), 1)), _fake(Int32, (b, w), (cute.sym_int64(), 1), 4),
        _fake(Int32, (b,), (1,), 4), _fake(Int32, (cute.sym_int(),), (1,), 4), _fake(cutlass.Uint8, (rk, _D), (_D, 1)),
        _fake(cutlass.Uint8, (cute.sym_int(), s_pad), (s_pad, 1)), Int32(0), _stream())


def _attention_fn(window: int, split: bool, cluster: bool, tail: bool):
    key = ("attn", window, split, cluster, tail)
    if key in _compiled:
        return _compiled[key]
    hq, hkv, d = _QH * _HKV, _HKV, _D
    tokens, bsym = cute.sym_int(), cute.sym_int()
    s = cute.sym_int(divisibility=_TILE_N)
    q = _fake(FP8, (tokens, hq, d), (hq * d, d, 1))
    # O's token stride is symbolic (64-bit): the ragged TMA tensor shifts its base by 2^30 token rows.
    o = _fake(BFloat16, (cute.sym_int(), hq, d), (cute.sym_int64(divisibility=8), d, 1))
    k = _fake(FP8, (bsym, hkv, s, d), (_s16(), _s16(), d, 1))
    vt = _fake(FP8, (bsym, hkv, d, s), (_s16(), _s16(), _s16(), 1))
    cu_q = _fake(Int32, (cute.sym_int(),), (1,), 4)
    seqk = _fake(Int32, (bsym,), (1,), 4)
    scale = _fake(Float32, (1,), (1,), 4)
    # The partials' batch is its own symbol: unsplit calls pass a placeholder (1, 1, Hkv, tile_m, 64).
    nsp, rows, bpart = cute.sym_int(), cute.sym_int(divisibility=_TILE_M), cute.sym_int()
    opart, lse = _partials(nsp, bpart, rows)
    kernel = _PfAttention(window, split, cluster, tail)
    return _compile(
        key, kernel, q, k, vt, o, cu_q, seqk, scale, scale, Float32(1.0), Int32(1), opart, lse, Int32(1), Int32(1),
        _stream())


def _combine_fn():
    if ("combine",) in _compiled:
        return _compiled[("combine",)]
    hq, d = _QH * _HKV, _D
    splits, bsym, rows = cute.sym_int(), cute.sym_int(), cute.sym_int()
    opart, lse = _partials(splits, bsym, rows)
    o = _fake(BFloat16, (cute.sym_int(), hq, d), (hq * d, d, 1))
    cu_q = _fake(Int32, (cute.sym_int(),), (1,), 4)
    return _compile(("combine",), _pf_combine_launch, opart, lse, o, cu_q, _stream())


def _fill(units: int, sms: int) -> float:
    """The fraction of its waves a grid of units CTAs (one per SM) fills."""
    return units / (sms * -(-units // sms))


def _choose_splits(tiles: int, n_blocks: int, sms: int, min_blocks: int = 8) -> int:
    """Key splits per tile: the fewest with the last wave >= 95% full (a CTA per SM), >= min_blocks blocks each."""
    if tiles >= sms:
        return 1
    best, best_eff = 1, 0.0
    for s in range(1, _MAX_SPLITS + 1):
        if s > 1 and n_blocks < s * min_blocks:
            break
        eff = _fill(tiles * s, sms)
        if eff > best_eff + 1e-9:
            best, best_eff = s, eff
        if eff >= 0.95:
            return s
    return best


def _fill_tiles(tiles: int, splits: int, sms: int) -> int:
    """Tiles (the last dispatched) split once more so the last wave's idle slots take the extra units; 0 when none."""
    units = tiles * splits
    spare = -units % sms  # idle slots in the last wave
    kept = max(0, -(-splits * (tiles - spare) // sms))  # leading waves that stay whole-split
    return tiles - sms * kept // splits if kept < -(-units // sms) else 0


def _first_fine_slot(lens_q: List[int], lens_k: List[int], m_blocks: int, fine: int) -> int:
    """The slot where the last fine real tiles begin (dispatch order: requests by keys descending, own tiles first)."""
    order = sorted(range(len(lens_k)), key=lambda i: -lens_k[i])
    for r in reversed(range(len(order))):
        own = _tiles([lens_q[order[r]]])
        if fine <= own:
            return r * m_blocks * _HKV + own - fine
        fine -= own


def _choose_tail(tiles: int, last_blocks: int, sms: int) -> int:
    """Tail-mode tiles (two key splits at the end): a partial last wave of long tiles, if its halves fit one wave."""
    rem = tiles % sms
    if tiles < sms or rem == 0 or 2 * rem > sms or last_blocks < 64:
        return 0
    return rem


@cache
def _device_supported(device_index: int) -> bool:
    props = torch.cuda.get_device_properties(device_index)
    return (props.major, props.minor) == (9, 0)


def _tiles(q_lens: List[int]) -> int:
    return sum((n * _QH + _TILE_M - 1) // _TILE_M for n in q_lens) * _HKV


def muse_spark_prefill_attention_supported(
        *, num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int, kv_dtype: torch.dtype, window: int,
        q_lens: Optional[List[int]] = None) -> bool:
    """The shapes the kernels serve; with q_lens (one forward's query lengths), also enough query tiles."""
    return (head_dim == _D and num_kv_heads == _HKV and num_q_heads == _QH * num_kv_heads and page_size == 1
            and kv_dtype == torch.float8_e4m3fn and window in (0, 2048)
            and (q_lens is None or _tiles(q_lens) >= _MIN_TILES) and _device_supported(torch.cuda.current_device()))


def prepare_muse_spark_prefill_attention(device: torch.device) -> None:
    """Compile every kernel the attention can launch and allocate the unit kv scale (outside graph capture)."""
    device = torch.device(device)
    i = torch.cuda.current_device() if device.index is None else device.index
    if i not in _ones:
        _ones[i] = torch.ones((1,), dtype=torch.float32, device=torch.device("cuda", i))
        # partial buffers for launches without a split combine (never read or written)
        _placeholders[i] = (
            torch.empty((1, 1, _HKV, _TILE_M, _D), dtype=torch.float32, device=_ones[i].device),
            torch.empty((1, 1, _HKV, _TILE_M), dtype=torch.float32, device=_ones[i].device))
    _gather_fn()
    for window in (0, 2048):
        for split, cluster, tail in ((False, False, False), (True, False, False), (True, True, False)):
            _attention_fn(window, split, cluster, tail)
    _attention_fn(0, True, True, True)
    _combine_fn()


def _cache_rows(cache: torch.Tensor) -> torch.Tensor:
    """A page-size-1 cache [slots, 1, Hkv, 64] as uint8 rows [slots, Hkv * 64] with the cache's slot stride."""
    c = cache.view(torch.uint8)
    assert c.shape[1:] == (1, _HKV, _D) and c.stride()[2:] == (_D, 1) and c.stride(0) % 16 == 0
    return c.as_strided((c.shape[0], _HKV * _D), (c.stride(0), 1))


def _groups(n_keys: List[int], limit: int) -> List[Tuple[int, int]]:
    """Consecutive request ranges whose gather buffers (count x longest x 256 B) stay within the budget."""
    groups, start, longest = [], 0, 0
    for i, n in enumerate(n_keys):
        longest_i = max(longest, n)
        if i > start and ((i - start + 1) * longest_i * limit > _GATHER_BUDGET or i - start == _MAX_BATCH):
            groups.append((start, i))
            start, longest_i = i, n
        longest = longest_i
    groups.append((start, len(n_keys)))
    return groups


def muse_spark_prefill_attention(
        *, q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor,
        cache_seqlens: torch.Tensor, cu_seqlens_q: torch.Tensor, q_lens: List[int], seq_lens: List[int], window: int,
        softmax_scale: float, k_scale: Optional[torch.Tensor] = None, v_scale: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Causal (bottom-right aligned) attention of varlen query blocks over a page-size-1 FP8 E4M3 KV cache.

    q: e4m3 [T, Hq, 64]; k_cache, v_cache: e4m3 [slots, ..., Hkv, 64]; page_table int32 [B, width]; cache_seqlens int32
    [B] (keys, the block included); cu_seqlens_q [B + 1], q_lens and seq_lens on the host; window: keys a query sees,
    itself included (0: all). Returns bf16 [T, Hq, 64].
    """
    hq, d = q.shape[1], q.shape[2]
    dev = q.device
    dst = out
    if out is None or out.dtype != torch.bfloat16 or out.stride()[1:] != (d, 1) or out.data_ptr() % 16:
        out = torch.empty((q.shape[0], hq, d), dtype=torch.bfloat16, device=dev)
    ones = _ones[dev.index]
    k_scale = ones if k_scale is None else k_scale.reshape(1)
    v_scale = ones if v_scale is None else v_scale.reshape(1)
    kc, vc = _cache_rows(k_cache), _cache_rows(v_cache)
    scale_log2 = softmax_scale * LOG2E
    sms = _num_sms(dev.index)
    qh = hq // _HKV
    n_keys = [min(s, ql + window - 1) if window else s for s, ql in zip(seq_lens, q_lens)]
    groups = _groups(n_keys, 2 * _HKV * _D)
    for g0, g1 in groups:
        batch = g1 - g0
        lens_q = q_lens[g0:g1]
        max_q = max(lens_q)
        if max_q == 0:
            continue
        s_pad = (max(n_keys[g0:g1]) + _TILE_N - 1) // _TILE_N * _TILE_N
        if len(groups) == 1:
            pt, seqk, cu_q = page_table, cache_seqlens, cu_seqlens_q
        else:
            pt, seqk, cu_q = page_table[g0:g1], cache_seqlens[g0:g1], cu_seqlens_q[g0:g1 + 1]
        # K [B, Hkv, S, 64] and V^T [B, Hkv, 64, S], one allocation
        kv = torch.empty((2, batch * _HKV * s_pad * _D), dtype=torch.uint8, device=dev)
        _gather_fn()(kc, vc, pt, seqk, cu_q, kv[0].view(-1, _D), kv[1].view(-1, s_pad), window)
        kv = kv.view(torch.float8_e4m3fn)
        k = kv[0].view(batch, _HKV, s_pad, _D)
        vt = kv[1].view(batch, _HKV, _D, s_pad)
        m_blocks = (max_q * qh + _TILE_M - 1) // _TILE_M
        tiles = _tiles(lens_q)
        n_blocks = s_pad // _TILE_N
        if window:  # the key blocks one query tile's window touches
            n_blocks = min(n_blocks, (window - 1 + _TILE_M // qh) // _TILE_N + 2)
        num_splits = _choose_splits(tiles, n_blocks, sms, _MIN_SPLIT_BLOCKS[bool(window)])
        n_tail = 0
        # m_block 0 of the request with the fewest keys is dispatched last
        last_blocks = (min(n_keys[g0:g1]) - max_q + _TILE_M // qh) // _TILE_N
        if not window and min(n_keys[g0:g1]) >= _HALVES_MIN_KEYS:
            num_splits *= 2
        elif window and tiles < sms and _fill(tiles * num_splits, sms) < _SLIDING_REFILL:
            num_splits = max(num_splits, min(4, n_blocks // 4))
        elif num_splits == 1 and not window and min(lens_q) == max_q:
            n_tail = _choose_tail(tiles, last_blocks, sms)
            if (tiles - n_tail) % 2:
                n_tail = 0
        split = num_splits > 1 or n_tail > 0
        # Fill the last wave: the last dispatched tiles (tile slots n_coarse on) take one split more.
        n_coarse, slots = m_blocks * _HKV * batch, num_splits
        fine = 0
        if num_splits > 1 and not window:
            fine = _fill_tiles(tiles, num_splits, sms)
        if (fine and last_blocks >= (num_splits + 1) * _MIN_SPLIT_BLOCKS[False]
                and (num_splits + 1) * n_coarse * _TILE_M * _D * 4 <= _PARTIAL_BUDGET):
            n_coarse, slots = _first_fine_slot(lens_q, seq_lens[g0:g1], m_blocks, fine), num_splits + 1
        cluster = slots == 2 or n_tail > 0  # merged over the cluster: no partials, no combine kernel
        if split and not cluster:
            opart = torch.empty((slots, batch, _HKV, m_blocks * _TILE_M, _D), dtype=torch.float32, device=dev)
            lse = torch.empty((slots, batch, _HKV, m_blocks * _TILE_M), dtype=torch.float32, device=dev)
        else:
            opart, lse = _placeholders[dev.index]
        _attention_fn(window, split, cluster, n_tail > 0)(
            q, k, vt, out, cu_q, seqk, k_scale, v_scale, scale_log2, max_q, opart, lse, n_tail or num_splits, n_coarse)
        if split and not cluster:
            _combine_fn()(opart, lse, out, cu_q)
    if dst is not None and dst is not out:
        dst.copy_(out.view(dst.shape))
        return dst
    return out
