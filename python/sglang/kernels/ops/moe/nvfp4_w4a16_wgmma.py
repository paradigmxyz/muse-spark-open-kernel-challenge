"""SM90 NVFP4 W13/W2 GEMMs with exact BF16 decode and fixed-order FP32 accumulation.

One BF16 rounding per output; staged FP32 SiLU uses div.full (<=2 ulp), fused SiLU uses IEEE division.
K=N=4096. Narrow padded tiles use an identical accumulator prefix. W2 waits for its W13 block.
The k_order permutation matches decoded weight fragments; TMA fills the barrier ring."""

from __future__ import annotations

import functools
from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import dsl_user_op

from sglang.kernels.ops.moe.nvfp4_w4a16_cute import (
    EPI_SCALE,
    K_DIM,
    N_DIM,
    NCB,
    NCHUNK,
    _as_cute,
    _asm,
    _bar_arrive,
    _bar_sync,
    _div_full,
    _hmul2,
    _i32x,
    _lds,
    _lds128,
    _nproj,
    _stg128,
    _words,
    decode_codes,
    decode_consts,
    no_routes,
    scale_multipliers,
)

_PRODUCER = pipeline.PipelineUserType.Producer
_CONSUMER = pipeline.PipelineUserType.Consumer
KS = 64
NKS = K_DIM // KS
PIECE = 512  # code bytes per (32-column block, 16-row group, K step, projection)
SPIECE = 64  # scale bytes per piece
SMEM_BYTES = 227 * 1024 - 1024  # dynamic shared memory per CTA, less the barriers
TILE_TOKENS = (16, 32, 128)  # compiled token tiles (= align block sizes)
FUSED_TILE_TOKENS = (16, 32)  # tiles with a fused W13 + W2 launch
# tiles whose W2 can push / W13 can pull (one CTA per SM, staged rows)
PUSH_TILE_TOKENS = (128,)
PULL_CTAS = 16
PULL_MAX_BLOCKS = 4096  # token blocks with pull flags
PULL_SPLIT = 4  # flags per token block: its tiles start once a quarter is copied
# replica pulls (ep_prefill_relief.py): CTAs that copy the held expert's stacks first, one ready flag each
RING_CTAS = 8  # 8 SMs pull a 27 MiB expert in ~180 us on 8xH200 NVLink
RING_UNROLL = 8  # 16-byte loads in flight per thread
RING_WS = 3 + PULL_SPLIT * PULL_MAX_BLOCKS
# early W2: [claim counter, exit counter, stored-h count per token block] after the ring's flags
W2_WS = RING_WS + RING_CTAS
W13_PUBLISHERS = 2 * (NCB // 4)
FUSED_MAX_BLOCKS = 4096


def _k_order_dst(a, base=0):
    """k_order position of column ``a`` of a 64-wide K block, + ``base``."""
    return base + 16 * ((a >> 2) & 3) + 8 * ((a >> 1) & 1) + 2 * (a >> 4) + (a & 1)


@dsl_user_op
def _ldg128(addr, *, loc=None, ip=None):
    ptx = "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];"
    return _words(loc, ip, _asm(loc, ip, _i32x(4), ptx, "=r,=r,=r,=r,l", addr), 4)


@dsl_user_op
def _stg16x2(addr, v0, v1, *, loc=None, ip=None) -> None:
    ptx = "{.reg .b16 a, b; cvt.rn.bf16.f32 a, $1; cvt.rn.bf16.f32 b, $2;"
    ptx += " st.global.b16 [$0], a; st.global.b16 [$0+16], b;}"
    _asm(loc, ip, None, ptx, "l,f,f", addr, Float32(v0), Float32(v1))


@dsl_user_op
def _sts128(addr: Int32, v, *, loc=None, ip=None) -> None:
    ptx = "st.shared.v4.b32 [$0], {$1,$2,$3,$4};"
    _asm(loc, ip, None, ptx, "r,r,r,r,r", Int32(addr), *(Int32(x) for x in v))


def _acquire(addr):
    return cute.arch.load(addr, Int32, sem="acquire", scope="gpu")


def _store_relaxed(addr, value):
    cute.arch.store(addr, value, sem="relaxed", scope="gpu")


def _atomic_inc(addr, sem):
    return cute.arch.atomic_add(addr, Int32(1), sem=sem, scope="gpu")


def _release_inc(addr):
    cute.arch.red(addr, Int32(1), op="add", dtype="s32", sem="release", scope="gpu")


def _copy_row(x_src, x_dst, slot, st_off, xb, xl):
    xv = [_ldg128(x_src + 512 * n) for n in range(K_DIM // 256)]
    for n in range(K_DIM // 256):
        _sts128(slot + 512 * (n % 8) + st_off, xv[n])
        if n % 8 == 7:
            cute.arch.sync_warp()
            for m in range(n - 7, n + 1):
                w = [
                    _lds(
                        slot + 512 * (m % 8) + 128 * xb + 32 * (q ^ xb) + 4 * (xl % 8),
                        0,
                    )
                    for q in range(4)
                ]
                _stg128(x_dst + 512 * m, w)
            cute.arch.sync_warp()


def _stage_h(sE, acc, gsc, i8, col, tq):
    for c in range(2):
        v0 = acc[c + 4 * i8] * gsc
        v1 = acc[c + 2 + 4 * i8] * gsc
        # div.full: IEEE division costs ~6% here at 16K tokens
        val = _div_full(v0, Float32(1.0) + cute.arch.exp(-v0)) * v1
        sE[i8 * 8 + 2 * tq + c, col] = val.to(BFloat16)


def _tiled_mma(tokens: int):
    return sm90_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        warpgroup.OperandMajorMode.K,
        warpgroup.OperandMajorMode.K,
        Float32,
        (1, 1, 1),
        (64, tokens),
        a_source=warpgroup.OperandSource.RMEM,
    )


class _GroupedGemmKernel:

    LAG = 2
    SCHED = 4
    DECODE_AHEAD = True

    def __init__(
        self,
        gated: bool,
        BN: int,
        push: bool = False,
        pull_top_k: int = 0,
    ):
        assert BN in TILE_TOKENS
        self.gated, self.BN = gated, BN
        self.PUSH = push
        self.PULL_TOP_K = pull_top_k
        self.NP = 2 if gated else 1
        self.NWG = 2  # consumer warpgroups
        # 32-column blocks per tile (128 rows per warpgroup)
        self.NCBT = (2 if gated else 4) * self.NWG
        self.NT = NCB // self.NCBT
        self.P = PIECE * self.NP // 4
        self.SP = SPIECE * self.NP // 4
        self.A_BYTES = self.NCBT * 2 * PIECE * self.NP
        self.S_BYTES = self.NCBT * 2 * SPIECE * self.NP
        self.B_BYTES = BN * KS * 2
        self.CTAS = 2 if BN <= 32 else 1
        # only the staged W2 pushes, only the staged W13 pulls
        assert not push or (self.CTAS == 1 and not gated)
        assert not pull_top_k or (self.CTAS == 1 and gated)
        self.BL = max(BN // 4, 16)
        self.MIXED = self.BL < BN
        self.EARLY = self.CTAS == 1
        self.CLAIMS = pull_top_k > 0 or (self.EARLY and not gated)
        # bf16 per staged row; +16 B against bank conflicts
        self.E_ROW = self.NCBT * 32 + 8
        e_bytes = BN * self.E_ROW * 2 if self.CTAS == 1 else 0
        stage_bytes = self.A_BYTES + self.S_BYTES + self.B_BYTES
        self.BOX_BYTES = self.BL * KS * 2
        self.STAGES = (
            6 if self.CTAS > 1 else min(8, (SMEM_BYTES - e_bytes) // stage_bytes)
        )
        self.threads = (self.NWG + 1) * 128
        assert (
            not pull_top_k or self.B_BYTES * self.STAGES >= self.threads // 32 * K_DIM
        )
        # setmaxnreg moves producer registers to the consumers
        cap = 65536 // (self.CTAS * self.threads) // 8 * 8
        producer = 40 if self.CTAS == 1 else 24
        self.REGS = (producer, (cap * (self.NWG + 1) - producer) // self.NWG // 8 * 8)

    def _weight_tma(self, m: cute.Tensor, words: int, ncbt: int):
        nb = m.shape[0] // NCHUNK
        g = cute.make_tensor(
            m.iterator,
            cute.make_layout(
                (words, 2, nb, 8, NCHUNK),
                stride=(1, 8 * words, 128 * words, words, 16 * words),
            ),
        )
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            g,
            cute.slice_(
                self._weight_staged(words, ncbt), (None, None, None, None, None, 0)
            ),
            (words, 2, ncbt, 1, 1),
        )

    def _weight_staged(self, words: int, ncbt: int):
        return cute.make_ordered_layout(
            (words, 2, ncbt, 1, 1, self.STAGES), order=(0, 1, 2, 3, 4, 5)
        )

    def _act_layouts(self):
        b_atom = warpgroup.make_smem_layout_atom(
            warpgroup.SmemLayoutAtomKind.K_SW128, BFloat16
        )
        b_staged = cute.tile_to_shape(
            b_atom, (self.BN, KS, self.STAGES), order=(0, 1, 2)
        )
        return b_staged, cute.tile_to_shape(b_atom, (self.BL, KS), order=(0, 1))

    def _act_tma(self, *tensors):
        box_b = self._act_layouts()[1]
        return [
            x
            for m in tensors
            for x in cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), m, box_b, (self.BL, KS)
            )
        ]

    def _tiled_mmas(self):
        return _tiled_mma(self.BN), _tiled_mma(self.BL)

    def stage_buffers(self, smem):
        b_staged = self._act_layouts()[0]
        sB = smem.allocate_tensor(
            BFloat16, b_staged.outer, 1024, swizzle=b_staged.inner
        )
        sA = smem.allocate_tensor(Int32, self._weight_staged(self.P, self.NCBT), 128)
        sS = smem.allocate_tensor(Int32, self._weight_staged(self.SP, self.NCBT), 128)
        return sB, sA, sS

    def stage_pipeline(self):
        """TMA mbarrier ring expecting the weights and one activation box; ``issue_stage`` adds further live boxes."""
        return pipeline.PipelineTmaAsync.create(
            num_stages=self.STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 4 * self.NWG
            ),
            tx_count=self.A_BYTES + self.S_BYTES + self.BOX_BYTES,
        )

    def consumer_ids(self, tidx, warp_idx):
        lane = tidx % 32
        return warp_idx // 4, warp_idx % 4, tidx % 128, lane, lane // 4, lane % 4

    def stage_addrs(self, sA, sS, np_, wg, wi, lane):
        if const_expr(np_ == 2):
            pc = (wg * 4 + wi, wg * 4 + wi)
        else:
            pc = (wg * 8 + wi, wg * 8 + 4 + wi)
        a_base = sA.iterator.toint()
        s_base = sS.iterator.toint()
        a_addr = [a_base + (p * PIECE * np_ + lane * 16) for p in pc]
        s_addr = [s_base + (p * SPIECE * np_ + lane * 2 * np_) for p in pc]
        return pc, (a_addr, s_addr)

    def load_stage(self, addrs, st, consts, np_):
        a_addr, s_addr = addrs
        if np_ == 2:
            gw = _lds128(a_addr[0] + st * self.A_BYTES, 0)
            uw = _lds128(a_addr[0] + st * self.A_BYTES, PIECE)
            bs = scale_multipliers(_lds(s_addr[0] + st * self.S_BYTES, 0), consts)
            return gw, uw, bs
        xw = _lds128(a_addr[0] + st * self.A_BYTES, 0)
        yw = _lds128(a_addr[1] + st * self.A_BYTES, 0)
        sx = scale_multipliers(_lds(s_addr[0] + st * self.S_BYTES, 0, "u16"), consts)
        sy = scale_multipliers(_lds(s_addr[1] + st * self.S_BYTES, 0, "u16"), consts)
        return xw, yw, (sx[0], sx[1], sy[0], sy[1])

    def decode(self, regs, j, consts, np_):
        w0, w1, bs = regs
        a = decode_codes(w0[j], consts)
        b = decode_codes(w1[j], consts)
        if np_ == 2:
            chains = (
                ((a[0], b[0], a[2], b[2]), bs[0::2]),
                ((a[1], b[1], a[3], b[3]), bs[1::2]),
            )
        else:
            chains = ((a, bs[:2]), (b, bs[2:]))
        return chains

    def consumer_mmas(self, tiled_mma, tiled_mma_n, sB, tid_wg, narrow):
        """Chain x / y accumulators and per-MMA-width (fragments, B, atom), narrowest first on an accumulator prefix."""
        thr_mma = tiled_mma.get_slice(tid_wg)
        acc_x = cute.make_rmem_tensor(thr_mma.partition_shape_C((64, self.BN)), Float32)
        acc_y = cute.make_rmem_tensor(thr_mma.partition_shape_C((64, self.BN)), Float32)
        frag_x = thr_mma.make_fragment_A(thr_mma.partition_shape_A((64, KS)))
        frag_y = thr_mma.make_fragment_A(thr_mma.partition_shape_A((64, KS)))
        fx = cute.recast_tensor(frag_x, Int32)
        fy = cute.recast_tensor(frag_y, Int32)
        tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB))
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        mma_atom.set(warpgroup.Field.ACCUMULATE, True)
        mmas = [((fx, fy, frag_x, frag_y, acc_x, acc_y), tCrB, mma_atom)]
        for q in range(1, self.BN // self.BL) if narrow else ():
            tiled_q = tiled_mma_n if q == 1 else _tiled_mma(q * self.BL)
            thr_q = tiled_q.get_slice(tid_wg)
            shape_q = cute.make_layout(thr_q.partition_shape_C((64, q * self.BL)))
            acc_q = [cute.make_tensor(a.iterator, shape_q) for a in (acc_x, acc_y)]
            sB_q = cute.local_tile(sB, (q * self.BL, KS, self.STAGES), (0, 0, 0))
            atom_q = cute.make_mma_atom(tiled_q.op)
            atom_q.set(warpgroup.Field.ACCUMULATE, True)
            tCrB_q = thr_q.make_fragment_B(thr_q.partition_B(sB_q))
            mmas.insert(q - 1, ((fx, fy, frag_x, frag_y, *acc_q), tCrB_q, atom_q))
        return acc_x, acc_y, mmas

    def weight_partition(self, atom, g_tma, s_buf, words, ncbt):
        s_tensor = cute.make_tensor(s_buf.iterator, self._weight_staged(words, ncbt))
        g = cute.local_tile(g_tma, (words, 2, ncbt, 1, 1), (0, 0, None, None, None))
        return atom, *cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_tensor, 0, 5),
            cute.group_modes(g, 0, 5),
        )

    def box_partitions(self, atom, g_tma, sB):
        sB_boxes = [
            cute.local_tile(sB, (self.BL, KS, self.STAGES), (hb, 0, 0))
            for hb in range(self.BN // self.BL)
        ]
        g = cute.group_modes(cute.local_tile(g_tma, (self.BL, KS), (None, None)), 0, 2)
        return [
            cpasync.tma_partition(
                atom, 0, cute.make_layout(1), cute.group_modes(sb, 0, 2), g
            )
            for sb in sB_boxes
        ]

    def half_step(self, regs, h, st, frags, tCrB, mma_atom, consts, np_):
        # k16 steps 2h, 2h + 1. wait_group(1) frees their fragment slots (read two groups ago); ptxas keeps the
        # wgmmas asynchronous only with one group in flight.
        fx, fy, frag_x, frag_y, acc_x, acc_y = frags
        ahead = self.DECODE_AHEAD and self.CTAS == 1
        if const_expr(not ahead):
            warpgroup.wait_group(1)
        decoded = [self.decode(regs, j, consts, np_) for j in range(2 * h, 2 * h + 2)]
        if const_expr(ahead):
            warpgroup.wait_group(1)
        # Keep the scale multiply after the wait: copying pre-scaled values
        # permits register coalescing with A while the previous MMA reads it.
        for q in range(2):
            for frag, (codes, scales) in zip((fx, fy), decoded[q]):
                for i in range(4):
                    frag[(0, i % 2, i // 2), 0, 2 * h + q] = _hmul2(codes[i], scales[i % 2])
        warpgroup.fence()
        for j in range(2 * h, 2 * h + 2):
            cute.gemm(
                mma_atom, acc_x, frag_x[None, None, j], tCrB[None, None, j, st], acc_x
            )
            cute.gemm(
                mma_atom, acc_y, frag_y[None, None, j], tCrB[None, None, j, st], acc_y
            )
        warpgroup.commit_group()

    @cute.jit
    def issue_stage(self, pipe, pstate, w_parts, act, cbt, tb, ks, wide):
        b_atom, tB = act
        NBX = self.BN // self.BL
        pipe.producer_acquire(pstate)
        bar = pipe.producer_get_barrier(pstate)
        if const_expr(self.MIXED):
            if wide >= 1:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_expect_tx(bar, wide * self.BOX_BYTES)
        kw = ks % 8
        c = ks // 8
        st = pstate.index
        for atom, ts, tg in w_parts:
            cute.copy(atom, tg[None, cbt, kw, c], ts[None, st], tma_bar_ptr=bar)
        cute.copy(
            b_atom, tB[0][1][None, NBX * tb, ks], tB[0][0][None, st], tma_bar_ptr=bar
        )
        for q in cutlass.range_constexpr(1, NBX):
            if wide >= q:
                cute.copy(
                    b_atom,
                    tB[q][1][None, NBX * tb + q, ks],
                    tB[q][0][None, st],
                    tma_bar_ptr=bar,
                )
        pipe.producer_commit(pstate)

    @cute.jit
    def mainloop(self, pipe, cstate, rstate, addrs, consts, np_, mma, wg):
        """Consumer K loop of one tile; a stage is released once the wgmmas reading it retire."""
        frags, tB, atom = mma
        if const_expr(self.LAG > 0):
            if wg == 1:
                _bar_sync(3, 128 * self.NWG)
        pipe.consumer_wait(cstate)
        regs = self.load_stage(addrs, cstate.index, consts, np_)
        self.half_step(regs, 0, cstate.index, frags, tB, atom, consts, np_)
        self.half_step(regs, 1, cstate.index, frags, tB, atom, consts, np_)
        cstate.advance()
        spans = ((1, self.LAG), (self.LAG, NKS)) if self.LAG > 1 else ((1, NKS),)
        for part in cutlass.range_constexpr(len(spans)):
            if const_expr(self.LAG > 0 and part == len(spans) - 1):
                if wg == 0:
                    _bar_arrive(3, 128 * self.NWG)
            for _ in cutlass.range(spans[part][0], spans[part][1]):
                pipe.consumer_wait(cstate)
                regs = self.load_stage(addrs, cstate.index, consts, np_)
                self.half_step(regs, 0, cstate.index, frags, tB, atom, consts, np_)
                warpgroup.wait_group(1)
                pipe.consumer_release(rstate)
                rstate.advance()
                self.half_step(regs, 1, cstate.index, frags, tB, atom, consts, np_)
                cstate.advance()
        warpgroup.wait_group(0)
        pipe.consumer_release(rstate)
        rstate.advance()
        return cstate, rstate

    @cute.jit
    def claim_tile(self, ws, lane):
        t = Int32(0)
        if lane == 0:
            t = _atomic_inc(ws, "relaxed")
        return cute.arch.shuffle_sync(t, 0)

    @cute.jit
    def live_boxes(self, mSorted, tb, numel):
        full = Int32(self.BN // self.BL - 1)
        for q in cutlass.range_constexpr(self.BN // self.BL - 1, 0, -1):
            if mSorted[tb * self.BN + q * self.BL] >= numel:
                full = Int32(q - 1)
        return full

    def tile_ring(self, bars):
        return pipeline.PipelineAsync.create(
            num_stages=self.SCHED,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 128 * self.NWG
            ),
            barrier_storage=bars,
        )

    @cute.jit
    def pull_rows(self, io, ring, ws, pull_ctas, tidx, warp_idx):
        """Claim row/replica copies before W13 tiles, with no waits; release epoch+1 per
        flag. No acquire-spin depends on residency. Return (epoch, first tile)."""
        sB, sTile, mSorted, mNumPadded, mX, mPeers, shard_routes, numel = io
        mRing, ring_ctas = ring
        BN = self.BN
        # stable: stored by the last launch
        epoch = cute.arch.load(ws + 2, Int32, sem="relaxed", scope="gpu")
        if tidx == 0:
            sTile[self.SCHED] = _atomic_inc(ws, "relaxed")
        cute.arch.barrier()
        t = sTile[self.SCHED] - pull_ctas
        if t + ring_ctas < 0:
            # A warp transposes rows to k_order through 4 KB of the still unused activation ring, XOR-swizzled:
            # word 8 q + u of a 32-word block -> 4 u + q.
            xl = tidx % 32
            xb = xl // 8
            slot = sB.iterator.toint() + warp_idx * K_DIM
            st_off = 128 * xb + 32 * (((xl % 8) // 2) ^ xb) + 16 * (xl % 2)
            rows = BN // PULL_SPLIT
            for u in cutlass.range(
                t + pull_ctas, (mNumPadded[0] // BN) * PULL_SPLIT, pull_ctas - ring_ctas
            ):
                for r in cutlass.range(
                    u * rows + warp_idx, (u + 1) * rows, self.threads // 32
                ):
                    x_route = mSorted[r]
                    x_dst = mX.iterator.toint() + Int64(r) * (K_DIM * 2) + xl * 16
                    if x_route < numel:  # padding rows are zero
                        x_tok = x_route // self.PULL_TOP_K
                        x_own = x_tok // shard_routes
                        x_src = (
                            mPeers[x_own]
                            + Int64(x_tok - x_own * shard_routes) * (K_DIM * 2)
                            + xl * 16
                        )
                        _copy_row(x_src, x_dst, slot, st_off, xb, xl)
                    else:
                        for n in cutlass.range_constexpr(K_DIM // 256):
                            _stg128(x_dst + 512 * n, (Int32(0),) * 4)
                # as the fused kernel's h: generic stores -> fence -> release; acquire -> fence -> TMA
                cute.arch.fence_proxy("async.global")
                cute.arch.barrier()
                if tidx == 0:
                    cute.arch.store(ws + 3 + u, epoch + 1, sem="release", scope="gpu")
            # the ring's next writer is TMA
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier()
        elif t < 0:
            self.pull_replica(mRing, t + ring_ctas, ring_ctas, tidx)
            cute.arch.fence_proxy("async.global")
            cute.arch.barrier()
            if tidx == 0:
                cute.arch.store(
                    ws + RING_WS + t + ring_ctas, epoch + 1, sem="release", scope="gpu"
                )
        return epoch, t

    @cute.jit
    def pull_replica(self, mRing, k, ring_ctas, tidx):
        x = mRing[0]
        step = ring_ctas * self.threads
        if x >= 0:
            for s in cutlass.range_constexpr(4):
                src, dst = mRing[13 + 6 * x + s], mRing[1 + s]
                nv = Int32(mRing[7 + s] // 16)
                for i in cutlass.range(k * self.threads + tidx, nv, step * RING_UNROLL):
                    # a thread's last loads may repeat word nv - 1 (same bytes, same place)
                    last = [
                        cutlass.min(i + u * step, nv - 1) for u in range(RING_UNROLL)
                    ]
                    idx = [Int64(j) * 16 for j in last]
                    vals = [_ldg128(src + j) for j in idx]
                    for j, v in zip(idx, vals):
                        _stg128(dst + j, v)

    @cute.jit
    def epilogue(self, accs, ids, pc, io, tile):
        sE, mOut, mSorted, numel, mPeers, shard_routes, ws_w2 = io
        tb, cbt, full, gsc = tile
        BN, BL, NP, NCBT = self.BN, self.BL, self.NP, self.NCBT
        wg, wi, tid_wg, lane, g, tq = ids
        rows = BN // 4
        _bar_sync(wg + 1, 128)
        if const_expr(NP == 2):
            # W13 fragment: column 16*p+8*ch+g, token 8*i8+2*tq+c; warpgroup owns one k_order block.
            for ch in cutlass.range_constexpr(2):
                acc = accs[ch]
                a = (16 * pc[0] + 8 * ch + g) % 64
                col = _k_order_dst(a, wg * 64)
                for hb in cutlass.range_constexpr(BN // BL):
                    if full >= hb:  # boxes after a narrow tile's live ones are padding
                        for i8 in cutlass.range_constexpr(
                            hb * BL // 8, (hb + 1) * BL // 8
                        ):
                            _stage_h(sE, acc, gsc, i8, col, tq)
            _bar_sync(wg + 1, 128)
            row = wi * rows + lane // 8
            col_b = (wg * 64 + (lane % 8) * 8) * 2
            e_addr = sE.iterator.toint() + row * (2 * self.E_ROW) + col_b
            h_addr = mOut.iterator.toint() + (cbt * (NCBT * 32) * 2 + col_b)
            h_addr = h_addr + Int64(tb * BN + row) * (N_DIM * 2)
            live = BL + full * BL
            for k in cutlass.range_constexpr(rows // 4):
                if row + 4 * k < live:
                    v = _lds128(e_addr, 4 * k * 2 * self.E_ROW)
                    _stg128(h_addr + 4 * k * N_DIM * 2, v)
            if const_expr(self.EARLY):
                # as the pull's rows: generic stores -> fence -> release, for W2's TMA loads on other SMs
                cute.arch.fence_proxy("async.global")
                _bar_sync(wg + 1, 128)
                if tid_wg == 0:
                    _release_inc(ws_w2 + 2 + tb)
        if const_expr(NP == 1):
            # W2 fragment: columns 16*p+g and +8, token 8*i8+2*tq+c; each warpgroup copies 128 columns.
            for ch in cutlass.range_constexpr(2):
                acc = accs[ch]
                col = 16 * pc[ch] + g
                for i8 in cutlass.range_constexpr(BN // 8):
                    for c in cutlass.range_constexpr(2):
                        r = i8 * 8 + 2 * tq + c
                        sE[r, col] = (acc[c + 4 * i8] * gsc).to(BFloat16)
                        sE[r, col + 8] = (acc[c + 2 + 4 * i8] * gsc).to(BFloat16)
            _bar_sync(wg + 1, 128)
            row0 = wi * rows
            my_route = mSorted[tb * BN + row0 + lane % rows]
            half = lane // 16
            col_b = (wg * 128 + (lane % 16) * 8) * 2
            e_addr = sE.iterator.toint() + (row0 + half) * (2 * self.E_ROW) + col_b
            o_addr = mOut.iterator.toint() + (cbt * (NCBT * 32) * 2 + col_b)
            for k in cutlass.range_constexpr(0 if self.PUSH else rows // 2):
                route = cute.arch.shuffle_sync(my_route, 2 * k + half)
                if route < numel:
                    v = _lds128(e_addr, 2 * k * 2 * self.E_ROW)
                    _stg128(o_addr + Int64(route) * (N_DIM * 2), v)
            if const_expr(self.PUSH):
                # Route r: rank r//shard_routes, row r%shard_routes. Zero address means padding.
                my_row = Int64(0)
                if my_route < numel:
                    owner = my_route // shard_routes
                    local_row = Int64(my_route - owner * shard_routes)
                    my_row = mPeers[owner] + local_row * (N_DIM * 2)
                row_lo = Int32(my_row & 0xFFFFFFFF)
                row_hi = Int32(my_row >> 32)
                col_off = cbt * (NCBT * 32) * 2 + col_b
                for k in cutlass.range_constexpr(rows // 2):
                    lo = cute.arch.shuffle_sync(row_lo, 2 * k + half)
                    hi = cute.arch.shuffle_sync(row_hi, 2 * k + half)
                    if (lo | hi) != 0:
                        v = _lds128(e_addr, 2 * k * 2 * self.E_ROW)
                        dst = (Int64(hi) << 32) | (Int64(lo) & 0xFFFFFFFF)
                        _stg128(dst + col_off, v)

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mS: cute.Tensor,
        mB: cute.Tensor,  # sorted activations, k_order
        mSorted: cute.Tensor,  # route per sorted position (numel = padding)
        mBlockE: cute.Tensor,  # local expert per align block
        mNumPadded: cute.Tensor,  # sorted positions in use
        mOut: cute.Tensor,  # bf16 [rows (gated, k_order) or numel, 4096]
        mGs: cute.Tensor,
        numel: Int32,
        grid: Int32,
        mPeers: cute.Tensor,
        shard_routes: Int32,
        mWs: cute.Tensor,
        pull_ctas: Int32,
        mRing: cute.Tensor,
        ring_ctas: Int32,
        stream: cuda.CUstream,
    ):
        kernel = self.kernel(
            *self._weight_tma(mA, self.P, self.NCBT),
            *self._weight_tma(mS, self.SP, self.NCBT),
            *self._act_tma(mB),
            mSorted,
            mBlockE,
            mNumPadded,
            mOut,
            mGs,
            numel,
            *self._tiled_mmas(),
            mPeers,
            shard_routes,
            mB,
            mWs,
            pull_ctas,
            mRing,
            ring_ctas,
        )
        self._launch(kernel, grid, stream)

    def _launch(self, kernel, grid, stream):
        kernel.launch(
            grid=[grid, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.CTAS,
            use_pdl=self.EARLY and not self.gated,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_tma: cute.Tensor,
        tma_atom_s: cute.CopyAtom,
        mS_tma: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_tma: cute.Tensor,
        mSorted: cute.Tensor,
        mBlockE: cute.Tensor,
        mNumPadded: cute.Tensor,
        mOut: cute.Tensor,
        mGs: cute.Tensor,
        numel: Int32,
        tiled_mma: cute.TiledMma,
        tiled_mma_n: cute.TiledMma,
        mPeers: cute.Tensor,
        shard_routes: Int32,
        mX: cute.Tensor,  # plain view of mB, written by the pull
        mWs: cute.Tensor,
        pull_ctas: Int32,
        mRing: cute.Tensor,
        ring_ctas: Int32,
    ):
        BN, BL, NP, NCBT, NT = self.BN, self.BL, self.NP, self.NCBT, self.NT
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        EARLY_W2 = self.EARLY and not self.gated
        if const_expr(self.EARLY and self.gated):
            cute.arch.griddepcontrol_launch_dependents()

        if warp_idx == 4 * self.NWG:
            with cute.arch.elect_one():
                for atom in (tma_atom_a, tma_atom_s, tma_atom_b):
                    cpasync.prefetch_descriptor(atom)

        smem = utils.SmemAllocator()
        sB, sA, sS = self.stage_buffers(smem)
        sE = smem.allocate_tensor(
            BFloat16, cute.make_layout((BN, self.E_ROW), stride=(self.E_ROW, 1)), 16
        )
        pipe = self.stage_pipeline()
        PULL = self.PULL_TOP_K > 0
        if const_expr(self.CLAIMS):
            sTile = smem.allocate_tensor(Int32, cute.make_layout(self.SCHED + 1), 16)
            sched = self.tile_ring(smem.allocate_array(Int64, 2 * self.SCHED))

        w_parts = (
            self.weight_partition(tma_atom_a, mA_tma, sA, self.P, NCBT),
            self.weight_partition(tma_atom_s, mS_tma, sS, self.SP, NCBT),
        )
        tB = self.box_partitions(tma_atom_b, mB_tma, sB)
        num_tiles = (mNumPadded[0] // BN) * NT
        t = bidx
        ws = mWs.iterator
        ws_w2 = ws + W2_WS
        if const_expr(PULL):
            pull_io = (sB, sTile, mSorted, mNumPadded, mX, mPeers, shard_routes, numel)
            ring = (mRing, ring_ctas)
            epoch, t = self.pull_rows(pull_io, ring, ws, pull_ctas, tidx, warp_idx)

        if warp_idx >= 4 * self.NWG:
            cute.arch.setmaxregister_decrease(self.REGS[0])
        if warp_idx == 4 * self.NWG:
            pstate = pipeline.make_pipeline_state(_PRODUCER, self.STAGES)
            if const_expr(self.CLAIMS):
                sstate = pipeline.make_pipeline_state(_PRODUCER, self.SCHED)
            if const_expr(PULL):
                if t < 0:
                    t = self.claim_tile(ws, tidx % 32) - pull_ctas
            elif const_expr(self.CLAIMS):
                t = self.claim_tile(ws_w2, tidx % 32)  # token-block order
            while t < num_tiles:
                if const_expr(self.CLAIMS):
                    sched.producer_acquire(sstate)
                    sTile[sstate.index] = t
                    with cute.arch.elect_one():
                        sched.producer_commit(sstate)
                    sstate.advance()
                tb = t // NT
                cbt = (mBlockE[tb] & 0x7FFFFFFF) * NT + t % NT
                full = self.live_boxes(mSorted, tb, numel)
                if const_expr(PULL):
                    # acquire this block's pulled rows, fence for the TMA
                    for u in cutlass.range_constexpr(PULL_SPLIT):
                        ready = _acquire(ws + 3 + PULL_SPLIT * tb + u)
                        while ready != epoch + 1:
                            ready = _acquire(ws + 3 + PULL_SPLIT * tb + u)
                    # a slot tile runs the held replica: acquire every ring flag
                    if ring_ctas > 0 and (mBlockE[tb] & 0x7FFFFFFF) == mGs.shape[0] - 1:
                        for k in cutlass.range(ring_ctas):
                            ready = _acquire(ws + RING_WS + k)
                            while ready != epoch + 1:
                                ready = _acquire(ws + RING_WS + k)
                    cute.arch.fence_proxy("async.global")
                if const_expr(EARLY_W2):
                    # acquire this block's h (every W13 tile's count), fence for the TMA
                    done = Int32(0)
                    while done < W13_PUBLISHERS:
                        done = _acquire(ws_w2 + 2 + tb)
                    cute.arch.fence_proxy("async.global")
                for ks in cutlass.range(NKS):
                    self.issue_stage(
                        pipe, pstate, w_parts, (tma_atom_b, tB), cbt, tb, ks, full
                    )
                    pstate.advance()
                if const_expr(PULL):
                    t = self.claim_tile(ws, tidx % 32) - pull_ctas
                elif const_expr(self.CLAIMS):
                    t = self.claim_tile(ws_w2, tidx % 32)
                else:
                    t = t + gdim
            if const_expr(self.CLAIMS):
                sched.producer_acquire(sstate)
                sTile[sstate.index] = t  # past the last tile: the consumers stop
                with cute.arch.elect_one():
                    sched.producer_commit(sstate)
            pipe.producer_tail(pstate)
        if warp_idx < 4 * self.NWG:
            cute.arch.setmaxregister_increase(self.REGS[1])
            ids = self.consumer_ids(tidx, warp_idx)
            wg, wi, tid_wg, lane = ids[:4]
            acc_x, acc_y, mmas = self.consumer_mmas(
                tiled_mma, tiled_mma_n, sB, tid_wg, True
            )
            pc, addrs = self.stage_addrs(sA, sS, NP, wg, wi, lane)
            io = (sE, mOut, mSorted, numel, mPeers, shard_routes, ws_w2)
            num_e = mGs.shape[0]

            consts = decode_consts()
            cstate = pipeline.make_pipeline_state(_CONSUMER, self.STAGES)
            rstate = pipeline.make_pipeline_state(_CONSUMER, self.STAGES)
            if const_expr(self.CLAIMS):
                sstate = pipeline.make_pipeline_state(_CONSUMER, self.SCHED)
                sched.consumer_wait(sstate)
                t = sTile[sstate.index]
                sched.consumer_release(sstate)
                sstate.advance()
            while t < num_tiles:
                tb = t // NT
                cbt = t % NT
                e = mBlockE[tb] & 0x7FFFFFFF
                gsc = mGs[e % num_e] * Float32(EPI_SCALE)
                acc_x.fill(0.0)
                acc_y.fill(0.0)
                full = self.live_boxes(mSorted, tb, numel)
                for wide in cutlass.range_constexpr(len(mmas)):
                    if full == wide:
                        cstate, rstate = self.mainloop(
                            pipe, cstate, rstate, addrs, consts, NP, mmas[wide], wg
                        )

                self.epilogue((acc_x, acc_y), ids, pc, io, (tb, cbt, full, gsc))
                if const_expr(self.CLAIMS):
                    sched.consumer_wait(sstate)
                    t = sTile[sstate.index]
                    sched.consumer_release(sstate)
                    sstate.advance()
                else:
                    t = t + gdim

        if const_expr(PULL):
            # the last CTA out resets the counters, advances the epoch
            cute.arch.barrier()
            if tidx == 0:
                if _atomic_inc(ws + 1, "acq_rel") == gdim - 1:
                    _store_relaxed(ws, Int32(0))
                    _store_relaxed(ws + 1, Int32(0))
                    _store_relaxed(ws + 2, epoch + 1)
        if const_expr(EARLY_W2):
            cute.arch.griddepcontrol_wait()
            cute.arch.barrier()
            if tidx == 0:
                if _atomic_inc(ws_w2 + 1, "acq_rel") == gdim - 1:
                    for b in cutlass.range(mNumPadded[0] // BN + 2):
                        _store_relaxed(ws_w2 + b, Int32(0))


class _FusedExpertKernel(_GroupedGemmKernel):
    """W13 then W2 tiles of one layer from one counter (BN <= 32); W2 acquire-waits for its block's 32 W13 releases.
    Workspace (int32, re-zeroed by the last CTA): [0] tile counter, [1] exit counter, [2 + tb] W13 tiles done."""

    LAG = 0

    def __init__(self, BN: int, push: bool = False):
        assert BN in (16, 32)
        super().__init__(True, BN)
        self.PUSH = push
        self.NCBT2 = 4 * self.NWG
        self.NT2 = NCB // self.NCBT2
        self.P2, self.SP2 = PIECE // 4, SPIECE // 4

    @cute.jit
    def store_tile(self, kind, accs, ids, pc, io, tile):
        """Per-element stores of one tile (kind 0: h; kind 1: ``mOut`` rows), then a W13 tile counts itself done."""
        mH, mOut, mSorted, numel, ws, tidx = io[:6]
        ncbt, tb, cbt, wide_t, gsc = tile
        BN = self.BN
        g, tq = ids[4:]
        for ch in cutlass.range_constexpr(2):
            acc = accs[ch]
            cbl = pc[ch] // 2
            grp = pc[ch] % 2
            base = (cbt * ncbt + cbl) * 32 + grp * 16
            for i8 in cutlass.range_constexpr(BN // 8):
                # a narrow tile's second half is padding (W2 reads none of it)
                live = Int32(1)
                if const_expr(self.MIXED and i8 >= BN // 16):
                    live = wide_t
                if live == 1:
                    for c in cutlass.range_constexpr(2):
                        pos = tb * BN + i8 * 8 + 2 * tq + c
                        v0 = acc[c + 4 * i8] * gsc
                        v1 = acc[c + 2 + 4 * i8] * gsc
                        if const_expr(kind == 0):
                            a = (8 * ch + g) % 64 + base % 64
                            lpos = _k_order_dst(a)
                            val = v0 / (Float32(1.0) + cute.arch.exp(-v0)) * v1
                            mH[pos, (base & ~63) + lpos] = val.to(BFloat16)
                        else:
                            route = mSorted[pos]
                            if route < numel:
                                self.put(io, route, base + g, v0, v1)
        if const_expr(kind == 0):
            # publish this tile's h to W2 TMA loads on other SMs
            cute.arch.fence_proxy("async.global")
            cute.arch.barrier(barrier_id=1, number_of_threads=128 * self.NWG)
            if tidx == 0:
                _release_inc(ws + 2 + tb)

    @cute.jit
    def put(self, io, route, col, v0, v1):
        if const_expr(self.PUSH):
            mPeers, shard_routes = io[6:]
            owner = route // shard_routes
            row = cutlass.Int64(route - owner * shard_routes) * K_DIM + col
            _stg16x2(mPeers[owner] + row * 2, v0, v1)
        else:
            io[1][route, col] = v0.to(BFloat16)
            io[1][route, col + 8] = v1.to(BFloat16)

    @cute.jit
    def __call__(
        self,
        mA13: cute.Tensor,
        mS13: cute.Tensor,
        mA2: cute.Tensor,
        mS2: cute.Tensor,
        mX: cute.Tensor,  # k_order
        mH: cute.Tensor,  # W13 out / W2 in, k_order
        mSorted: cute.Tensor,
        mBlockE: cute.Tensor,
        mNumPadded: cute.Tensor,
        mOut: cute.Tensor,
        mGs13: cute.Tensor,
        mGs2: cute.Tensor,
        mWs: cute.Tensor,
        numel: Int32,
        grid: Int32,
        mPeers: cute.Tensor,
        shard_routes: Int32,
        stream: cuda.CUstream,
    ):
        kernel = self.kernel(
            *self._weight_tma(mA13, self.P, self.NCBT),
            *self._weight_tma(mS13, self.SP, self.NCBT),
            *self._weight_tma(mA2, self.P2, self.NCBT2),
            *self._weight_tma(mS2, self.SP2, self.NCBT2),
            *self._act_tma(mX, mH),
            mSorted,
            mBlockE,
            mNumPadded,
            mH,
            mOut,
            mGs13,
            mGs2,
            mWs,
            numel,
            *self._tiled_mmas(),
            (mPeers, shard_routes) if const_expr(self.PUSH) else (),
        )
        self._launch(kernel, grid, stream)

    @cute.kernel
    def kernel(
        self,
        atom_a13: cute.CopyAtom,
        gA13_tma: cute.Tensor,
        atom_s13: cute.CopyAtom,
        gS13_tma: cute.Tensor,
        atom_a2: cute.CopyAtom,
        gA2_tma: cute.Tensor,
        atom_s2: cute.CopyAtom,
        gS2_tma: cute.Tensor,
        atom_x: cute.CopyAtom,
        gX_tma: cute.Tensor,
        atom_h: cute.CopyAtom,
        gH_tma: cute.Tensor,
        mSorted: cute.Tensor,
        mBlockE: cute.Tensor,
        mNumPadded: cute.Tensor,
        mH: cute.Tensor,
        mOut: cute.Tensor,
        mGs13: cute.Tensor,
        mGs2: cute.Tensor,
        mWs: cute.Tensor,
        numel: Int32,
        tiled_mma: cute.TiledMma,
        tiled_mma_n: cute.TiledMma,
        push_args: tuple,
    ):
        BN, NT13, NT2 = self.BN, self.NT, self.NT2
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        gdim, _, _ = cute.arch.grid_dim()

        if warp_idx == 4 * self.NWG:
            with cute.arch.elect_one():
                for atom in (atom_a13, atom_s13, atom_a2, atom_s2, atom_x, atom_h):
                    cpasync.prefetch_descriptor(atom)

        smem = utils.SmemAllocator()
        sB, sA, sS = self.stage_buffers(smem)
        sTile = smem.allocate_tensor(Int32, cute.make_layout(self.SCHED), 16)
        sched_bars = smem.allocate_array(Int64, 2 * self.SCHED)
        pipe = self.stage_pipeline()
        sched = self.tile_ring(sched_bars)

        w13_parts = (
            self.weight_partition(atom_a13, gA13_tma, sA, self.P, self.NCBT),
            self.weight_partition(atom_s13, gS13_tma, sS, self.SP, self.NCBT),
        )
        w2_parts = (
            self.weight_partition(atom_a2, gA2_tma, sA, self.P2, self.NCBT2),
            self.weight_partition(atom_s2, gS2_tma, sS, self.SP2, self.NCBT2),
        )
        tX = self.box_partitions(atom_x, gX_tma, sB)
        tH = self.box_partitions(atom_h, gH_tma, sB)
        num_blocks = mNumPadded[0] // BN
        n13 = num_blocks * NT13
        num_tiles = n13 + num_blocks * NT2
        ws = mWs.iterator

        if warp_idx >= 4 * self.NWG:
            cute.arch.setmaxregister_decrease(self.REGS[0])
        if warp_idx == 4 * self.NWG:
            lane_p = tidx % 32
            pstate = pipeline.make_pipeline_state(_PRODUCER, self.STAGES)
            sstate = pipeline.make_pipeline_state(_PRODUCER, self.SCHED)
            t = self.claim_tile(ws, lane_p)
            while t < num_tiles:
                sched.producer_acquire(sstate)
                sTile[sstate.index] = t
                with cute.arch.elect_one():
                    sched.producer_commit(sstate)
                sstate.advance()
                tb = t // NT13
                if t >= n13:
                    tb = (t - n13) // NT2
                wide_p = self.live_boxes(mSorted, tb, numel)
                if t < n13:
                    cbt = (mBlockE[tb] & 0x7FFFFFFF) * NT13 + t % NT13
                    for ks in cutlass.range(NKS):
                        self.issue_stage(
                            pipe, pstate, w13_parts, (atom_x, tX), cbt, tb, ks, wide_p
                        )
                        pstate.advance()
                else:
                    cbt = (mBlockE[tb] & 0x7FFFFFFF) * NT2 + (t - n13) % NT2
                    # wait for this block's NT13 W13 tiles: h stores (generic proxy) -> TMA
                    done = _acquire(ws + 2 + tb)
                    while done < NT13:
                        done = _acquire(ws + 2 + tb)
                    cute.arch.fence_proxy("async.global")
                    for ks in cutlass.range(NKS):
                        self.issue_stage(
                            pipe, pstate, w2_parts, (atom_h, tH), cbt, tb, ks, wide_p
                        )
                        pstate.advance()
                t = self.claim_tile(ws, lane_p)
            sched.producer_acquire(sstate)
            sTile[sstate.index] = Int32(-1)
            with cute.arch.elect_one():
                sched.producer_commit(sstate)
            pipe.producer_tail(pstate)
        if warp_idx < 4 * self.NWG:
            cute.arch.setmaxregister_increase(self.REGS[1])
            ids = self.consumer_ids(tidx, warp_idx)
            wg, wi, tid_wg, lane = ids[:4]
            acc_x, acc_y, mmas = self.consumer_mmas(
                tiled_mma, tiled_mma_n, sB, tid_wg, self.MIXED
            )
            io = (mH, mOut, mSorted, numel, ws, tidx, *push_args)
            pcs, addrs = zip(
                *(self.stage_addrs(sA, sS, n, wg, wi, lane) for n in (2, 1))
            )
            num_e = mGs13.shape[0]
            consts = decode_consts()
            cstate = pipeline.make_pipeline_state(_CONSUMER, self.STAGES)
            rstate = pipeline.make_pipeline_state(_CONSUMER, self.STAGES)
            sstate = pipeline.make_pipeline_state(_CONSUMER, self.SCHED)
            sched.consumer_wait(sstate)
            t = sTile[sstate.index]
            sched.consumer_release(sstate)
            sstate.advance()
            while t >= 0:
                kind_t = Int32(0)
                if t >= n13:
                    kind_t = Int32(1)
                for kind in cutlass.range_constexpr(2):
                    if kind_t == kind:
                        np_ = (2, 1)[kind]
                        nt = (NT13, NT2)[kind]
                        ncbt = (self.NCBT, self.NCBT2)[kind]
                        pc = pcs[kind]
                        tk = t - kind * n13
                        tb = tk // nt
                        cbt = tk % nt
                        e = mBlockE[tb] & 0x7FFFFFFF
                        gsc = (mGs13, mGs2)[kind][e % num_e] * Float32(EPI_SCALE)
                        acc_x.fill(0.0)
                        acc_y.fill(0.0)
                        wide_t = self.live_boxes(mSorted, tb, numel)
                        for wide in cutlass.range_constexpr(len(mmas)):
                            if wide_t == wide:
                                cstate, rstate = self.mainloop(
                                    pipe,
                                    cstate,
                                    rstate,
                                    addrs[kind],
                                    consts,
                                    np_,
                                    mmas[wide],
                                    wg,
                                )
                        tile = (ncbt, tb, cbt, wide_t, gsc)
                        self.store_tile(kind, (acc_x, acc_y), ids, pc, io, tile)
                sched.consumer_wait(sstate)
                t = sTile[sstate.index]
                sched.consumer_release(sstate)
                sstate.advance()

        cute.arch.barrier()
        if tidx == 0:
            if _atomic_inc(ws + 1, "acq_rel") == gdim - 1:
                for b in cutlass.range(num_blocks):
                    _store_relaxed(ws + 2 + b, Int32(0))
                _store_relaxed(ws, Int32(0))
                _store_relaxed(ws + 1, Int32(0))


_COMPILED: dict = {}


def _cached(key, make):
    if key not in _COMPILED:
        _COMPILED[key] = make()
    return _COMPILED[key]


def _num_sms(device: torch.device) -> int:
    props = torch.cuda.get_device_properties
    return _cached(("sms", device.index), lambda: props(device).multi_processor_count)


def _run(key, make_kernel, device, args, numel, *extra):
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn = _COMPILED.get(key)
    if fn is None:
        kern = make_kernel()
        compiled = cute.compile(kern, *args, Int32(numel), Int32(1), *extra, stream)
        fn = _COMPILED[key] = (compiled, kern.CTAS)
    fn[0](*args, Int32(numel), Int32(_num_sms(device) * fn[1]), *extra, stream)


def grouped_gemm(
    weight: tuple[torch.Tensor, torch.Tensor],
    x_sorted: torch.Tensor,
    sorted_ids: torch.Tensor,
    block_expert_ids: torch.Tensor,
    num_padded: torch.Tensor,
    out: torch.Tensor,
    global_scale: torch.Tensor,
    block_size: int,
    numel: int,
    push: Optional[tuple[torch.Tensor, int]] = None,
    pull: Optional[tuple[torch.Tensor, int]] = None,
    ring: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Grouped GEMM: numel is the padding sentinel. push routes W2 rows to token owners;
    pull gathers W13 inputs, and ring first copies replica weights. Every W13 call requires
    its matching W2 call with the same routing."""
    codes, scales = weight
    gated = _nproj(codes) == 2
    blocks = x_sorted.shape[0] // block_size
    assert block_size in PUSH_TILE_TOKENS
    assert (
        x_sorted.shape[0] % block_size == 0
        and x_sorted.shape[1] == K_DIM
        and out.shape[1] == N_DIM
    )
    assert push is None or not gated
    assert pull is None or gated
    assert ring is None or pull is not None
    assert blocks <= PULL_MAX_BLOCKS
    dev = codes.device
    peer_rows, shard_routes = (
        push or pull or (_zeros("no_peers", 1, torch.int64, dev), 0)
    )
    args = (
        *(_as_cute(t.view(torch.int32), 128) for t in weight),
        _as_cute(x_sorted, 16, 1),
        _as_cute(sorted_ids, 4, 0),
        _as_cute(block_expert_ids, 4, 0),
        _as_cute(num_padded, 4),
        _as_cute(out, 16, 1),
        _as_cute(global_scale, 4),
    )
    pull_top_k = numel // (pull[1] * pull[0].numel()) if pull is not None else 0
    peer_args = (
        _as_cute(peer_rows, 8),
        Int32(shard_routes),
        # [claim, exit, epoch, flags]: the last CTA zeroes the counters and advances the
        # epoch, so stale flags never match; then the early-W2 words, re-zeroed by each W2
        _as_cute(_zeros("pull_ws", W2_WS + 2 + PULL_MAX_BLOCKS, torch.int32, dev), 4),
        Int32(PULL_CTAS + (RING_CTAS if ring is not None else 0)),
        _as_cute(
            ring if ring is not None else _zeros("no_ring", 1, torch.int64, dev), 8, 0
        ),
        Int32(RING_CTAS if ring is not None else 0),
    )
    variant = (gated, block_size, push is not None, pull_top_k)
    key = (variant, codes.shape, global_scale.shape, dev.index)
    _run(key, lambda: _GroupedGemmKernel(*variant), dev, args, numel, *peer_args)
    return out


def _zeros(name: str, numel: int, dtype: torch.dtype, device: torch.device):
    zeros = functools.partial(torch.zeros, (numel,), dtype=dtype, device=device)
    return _cached((name, device.index), zeros)


def fused_expert_gemms(
    w13: tuple[torch.Tensor, torch.Tensor],
    w2: tuple[torch.Tensor, torch.Tensor],
    x_sorted: torch.Tensor,
    sorted_ids: torch.Tensor,
    block_expert_ids: torch.Tensor,
    num_padded: torch.Tensor,
    h_sorted: torch.Tensor,
    out: torch.Tensor,
    gs13: torch.Tensor,
    gs2: torch.Tensor,
    block_size: int,
    numel: int,
    push: Optional[tuple[torch.Tensor, int]] = None,
) -> torch.Tensor:
    assert (
        block_size in FUSED_TILE_TOKENS and _nproj(w13[0]) == 2 and _nproj(w2[0]) == 1
    )
    rows = x_sorted.shape[0]
    assert (
        rows % block_size == 0
        and rows // block_size <= FUSED_MAX_BLOCKS
        and h_sorted.shape[0] == rows
    )
    dev = x_sorted.device
    args = (
        *(_as_cute(t.view(torch.int32), 128) for t in (*w13, *w2)),
        _as_cute(x_sorted, 16, 1),
        _as_cute(h_sorted, 16, 1),
        _as_cute(sorted_ids, 4, 0),
        _as_cute(block_expert_ids, 4, 0),
        _as_cute(num_padded, 4),
        _as_cute(out, 16, 1),
        _as_cute(gs13, 4),
        _as_cute(gs2, 4),
        _as_cute(_zeros("ws", 2 + FUSED_MAX_BLOCKS, torch.int32, dev), 4),
    )
    peer_rows, shard_routes = push or (_zeros("no_peers", 1, torch.int64, dev), 0)
    pushes = push is not None
    key = ("fused", block_size, pushes, w13[0].shape, w2[0].shape, gs13.shape)
    peers = (_as_cute(peer_rows, 8), Int32(shard_routes))
    kernel = functools.partial(_FusedExpertKernel, block_size, pushes)
    _run((*key, dev.index), kernel, dev, args, numel, *peers)
    return out


def warmup(weights, global_scales, push: bool = False, pull_top_k: int = 0) -> None:
    dev = weights[0][0].device

    def empty(block_size, outs=1):
        shape = (block_size, N_DIM)
        outputs = (
            torch.empty(shape, dtype=torch.bfloat16, device=dev) for _ in range(outs)
        )
        return (*no_routes(block_size, dev), *outputs)

    for block_size in PUSH_TILE_TOKENS:
        for weight, gs in zip(weights, global_scales):
            grouped_gemm(weight, *empty(block_size), gs, block_size, 1)
    no_peers = _zeros("no_peers", 1, torch.int64, dev)
    for block_size in PUSH_TILE_TOKENS if push else ():
        args = (*empty(block_size), global_scales[1], block_size)
        grouped_gemm(weights[1], *args, numel=1, push=(no_peers, block_size))
    for block_size in PUSH_TILE_TOKENS if pull_top_k else ():
        args = (*empty(block_size), global_scales[0], block_size)
        grouped_gemm(weights[0], *args, numel=pull_top_k, pull=(no_peers, 1))
    for block_size in FUSED_TILE_TOKENS:
        args = (*empty(block_size, outs=2), *global_scales, block_size)
        for p in ((no_peers, block_size),) * push + (None,):
            fused_expert_gemms(*weights, *args, numel=1, push=p)


__all__ = [
    "FUSED_TILE_TOKENS",
    "fused_expert_gemms",
    "grouped_gemm",
    "warmup",
]
