# okc: problem=muse_prefill_layer
"""Muse Spark prefill layer on one H200.

Our kernels: a persistent TMA + wgmma dense GEMM (sm_90a) chosen per token-count bucket against cuBLAS in
prepare(); a fused qkv post-pass (QK RMSNorm, interleaved RoPE, FP8 casts, cache write); a fused per-head
output norm and gate; two residual boundaries in CUDA that never store the intermediate stream; the routed experts
(NVFP4 W4A16 grouped GEMMs on QuACK/CuTe DSL, device-built schedules, SwiGLU in the GEMM1 epilogue, the
pre-expert norm folded into the token gather, fused post-norm and combine). FA3 runs attention (num_splits
on long full layers) and SGLang's routing kernel picks the experts. Every kernel of ours is self-checked
in prepare() and replaced by SGLang's module if it fails.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

try:
    from dataclasses import dataclass
    from typing import NamedTuple, Optional

    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Boolean, const_expr

    from quack.gemm_sm90 import GemmSm90
    from quack.epilogue.visit import _EpiModMixinBase
    from quack.epilogue.ops import RowVecLoad
    from quack.tile_scheduler import TileScheduler, PersistenceMode, WorkTileInfo, TileSchedulerOptions
    from quack.operand_transform.transform import TransformAW4, AuxKTileStrip
    from quack.operand_transform.formats import decode_format, Nvfp4, _mul4
    from quack.blockscaled.nvfp4_utils import _s32, prmt
    from quack.operand_transform.host import w4_operand_views, w4_fake_operands
    from quack.gemm_tvm_ffi_utils import compile_gemm_kernel, make_scheduler_args
    from quack.compile_utils import make_fake_tensor
    from quack.cute_dsl_utils import mlir_namedtuple, get_max_active_clusters
    from quack.gemm_w4 import prepare_w4_weight
    from quack.activation import swiglu as _swiglu_f32
    import quack.blockscaled.nvfp4_utils as _nvfp4u
    import quack.utils as _qutils

    HAVE_QUACK = True
except Exception as _e:  # CPU build pass without the DSL stack
    HAVE_QUACK = False
    _IMPORT_ERROR = _e

EX_HIDDEN = 4096          # K of both GEMMs, and the expert output width
D_FF = 4096            # expert intermediate
N13 = 2 * D_FF         # gate + up rows
E_LOCAL = 32
TOPK = 8
TILE_K = 64            # nvfp4 repack k-tile
TOTAL_W_ROWS = E_LOCAL * (N13 + EX_HIDDEN)
POST_NORM_EPS = 1e-8

# A kernel config is (tile_m weight rows, tile_n tokens, occupancy2). Each expert's tokens are cut into
# floor(c / big_n) big tiles and ceil(rem / small_n) small tiles (small=None: ceil(c / big_n) big tiles only).
# Every expert segment is padded to a multiple of big_n rows; padding rows are computed at most up to the tile.
SMALL_N = None           # None: by T (see plan_for)
SMALL_OCC2 = False
CONFIG_OVERRIDE = None   # experiments: (big, small) used for every T
DYNAMIC = True           # atomic work counter instead of a static stride
NS_UP = 3                # an expert remainder of NS_UP+ small tiles becomes one more big tile
CHAINS = True            # per-tile-size GEMM1 -> GEMM2 chains on two streams
OVERLAP = True           # big and small tile kernels on two streams (graph branches)
FUSE_SWIGLU = True       # SwiGLU in the GEMM1 epilogue (W13 rows interleaved gate/up in 8-row blocks)
IMAD_DECODE = True       # 4-op-per-pair mask/IMAD e2m1 decode (needs normal positive e4m3 scales)
IMAD_POW = 128.0         # the IMAD decode yields w * 2^-7; the epilogue scale carries the 2^7
GLUE_FUSED = True        # glue::ex_plan (one CUDA CTA) replaces the local-id, count and plan kernels and the scatter's bookkeeping
PDL = False              # programmatic dependent launch on ex_plan, scatter, qkv post and norm-gate: correct, no gain (glue.md)
ROUTER_FIRST_MAX_T = 1536  # at or below this T the router GEMM runs on the main stream before the pooler
ZERO_PAD = True          # the fused scatter zeroes the experts' padding rows (zero MMA operands save power at 16K)
ROUTE_HILO = False       # above ROUTER_FIRST_MAX_T one Triton kernel adds the router's hi + lo halves and routes
_PMASK = 0x81C081C0
_LEFT = 0x00D800D8
# bit slots inside each 16-bit half for (sign, m2, m1, m0) of the value that lands in register j
_POS = ((15, 8, 7, 6), (12, 5, 4, 3), (9, 2, 1, 0), (11, 10, 14, 13))


def plan_for(T):
    if CONFIG_OVERRIDE is not None:
        return CONFIG_OVERRIDE
    # Measured (candD sweeps m1, m4): 48-token small tiles fit the ~40-route experts of small batches;
    # 144-token big tiles cut the padding of the 100-to-300-route experts at T = 3012 (667 vs 678 us).
    if T * TOPK <= 8192:
        return (128, 192, False), (256, SMALL_N or 48, SMALL_OCC2)
    if T * TOPK < 32768:
        return (128, 144, False), (256, SMALL_N or 48, SMALL_OCC2)
    return (128, 256, False), (256, SMALL_N or 64, SMALL_OCC2)


# a043: the 16K big tiles (256 tokens) run as M clusters of EX_CLUSTER_M CTAs on adjacent weight row-blocks of one
# token tile, which they share by TMA multicast: L2 bytes per FLOP fall from 8.9 to 5.0 per kFLOP at cluster 2, and
# the power-capped clock answers to data movement (a043 clk.py, 16K dense GEMMs: 1x1 -> 1x2 +2.5% clock).
EX_CLUSTER_M = 2


def _cluster_m(cfg):
    return EX_CLUSTER_M if cfg[1] >= 256 and not cfg[2] else 1


def _bases(tile_m):
    m13 = N13 // tile_m
    m2 = EX_HIDDEN // tile_m
    return m13, m2, E_LOCAL * m13


# ----------------------------------------------------------------------------------------------------------
# Triton glue
# ----------------------------------------------------------------------------------------------------------
@triton.jit
def _count_kernel(ids_ptr, counts_ptr, rank_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < n
    e = tl.load(ids_ptr + offs, mask=inb, other=255).to(tl.int32)
    local = inb & (e >= 0) & (e < 32)
    e_c = tl.where(local, e, 0)
    r = tl.atomic_add(counts_ptr + e_c, tl.full([BLOCK], 1, tl.int32), mask=local)
    tl.store(rank_ptr + offs, tl.where(local, r, -1), mask=inb)


@triton.jit
def _count_local_kernel(ids_ptr, ls_ptr, local_ptr, counts_ptr, rank_ptr, n, BLOCK: tl.constexpr):
    # _count_kernel on global ids: writes the local ids ((id - local_start) % 256, as torch computes it) as well.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < n
    e = (tl.load(ids_ptr + offs, mask=inb, other=0).to(tl.int32) - tl.load(ls_ptr)) & 255
    local = inb & (e < 32)
    e_c = tl.where(local, e, 0)
    r = tl.atomic_add(counts_ptr + e_c, tl.full([BLOCK], 1, tl.int32), mask=local)
    tl.store(local_ptr + offs, e, mask=inb)
    tl.store(rank_ptr + offs, tl.where(local, r, -1), mask=inb)

@triton.jit
def _write_schedule(s1_ptr, s2_ptr, n_tiles, t_start, unit_start, TU: tl.constexpr, BLOCK: tl.constexpr,
                    M13: tl.constexpr, M2: tl.constexpr, BASE2: tl.constexpr):
    # n_tiles[e] tiles of TU rows for expert e; the expert's first tile is at row unit_start[e] (in rows).
    e = tl.arange(0, 32)
    t_end = t_start + n_tiles
    total = tl.sum(n_tiles, 0)
    tl.store(s1_ptr, total)
    tl.store(s1_ptr + 1, M13)
    tl.store(s1_ptr + 2, 0)
    tl.store(s2_ptr, total)
    tl.store(s2_ptr + 1, M2)
    tl.store(s2_ptr + 2, 0)
    first_unit = unit_start // TU - t_start
    for start in range(0, total, BLOCK):
        i = start + tl.arange(0, BLOCK)
        hit = (i[:, None] >= t_start[None, :]) & (i[:, None] < t_end[None, :])
        e_i = tl.sum(tl.where(hit, e[None, :], 0), 1)
        pid_n = tl.sum(tl.where(hit, first_unit[None, :], 0), 1) + i
        m = i < total
        tl.store(s1_ptr + 4 + 2 * i, pid_n, mask=m)
        tl.store(s1_ptr + 5 + 2 * i, e_i * M13, mask=m)
        tl.store(s2_ptr + 4 + 2 * i, pid_n, mask=m)
        tl.store(s2_ptr + 5 + 2 * i, BASE2 + e_i * M2, mask=m)


@triton.jit
def _plan_kernel(counts_ptr, seg_ptr, sb1_ptr, sb2_ptr, ss1_ptr, ss2_ptr,
                 TB: tl.constexpr, TS: tl.constexpr, NS_UP: tl.constexpr, SINGLE_TILE: tl.constexpr, BLOCK: tl.constexpr,
                 M13: tl.constexpr, M2: tl.constexpr, BASE2: tl.constexpr,
                 M13S: tl.constexpr, M2S: tl.constexpr, BASE2S: tl.constexpr):
    e = tl.arange(0, 32)
    c = tl.load(counts_ptr + e)
    if SINGLE_TILE:
        nb = (c + TB - 1) // TB
        ns = c * 0
    else:
        nb = c // TB
        ns = (c - nb * TB + TS - 1) // TS
        # a remainder that needs NS_UP or more small tiles costs more than one more (padded) big tile
        up = ns >= NS_UP
        nb = tl.where(up, nb + 1, nb)
        ns = tl.where(up, 0, ns)
    rows = ((nb * TB + ns * TS + TB - 1) // TB) * TB
    seg_end = tl.cumsum(rows, 0)
    seg_start = seg_end - rows
    tl.store(seg_ptr + e, seg_start)
    tl.store(seg_ptr + 32, tl.sum(rows, 0))
    nb_start = tl.cumsum(nb, 0) - nb
    _write_schedule(sb1_ptr, sb2_ptr, nb, nb_start, seg_start, TB, BLOCK, M13, M2, BASE2)
    if not SINGLE_TILE:
        ns_start = tl.cumsum(ns, 0) - ns
        _write_schedule(ss1_ptr, ss2_ptr, ns, ns_start, seg_start + nb * TB, TS, BLOCK, M13S, M2S, BASE2S)


@triton.jit
def _scatter_kernel(x_ptr, ids_ptr, rank_ptr, seg_ptr, gs13_ptr, gs2_ptr, xp_ptr, pos_ptr, v13_ptr, v2_ptr, w_ptr,
                    D: tl.constexpr, K: tl.constexpr, PRENORM: tl.constexpr, EPS: tl.constexpr):
    t = tl.program_id(0)
    cols = tl.arange(0, D)
    row = tl.load(x_ptr + t.to(tl.int64) * D + cols)
    if PRENORM:  # the pre-expert RMSNorm, (1 + w) included, folded into the gather
        xf = row.to(tl.float32)
        row = (xf * tl.rsqrt(tl.sum(xf * xf, axis=0) / D + EPS) * tl.load(w_ptr + cols)).to(tl.bfloat16)
    for s in tl.static_range(K):
        r = tl.load(rank_ptr + t * K + s)
        e = tl.load(ids_ptr + t * K + s).to(tl.int32)
        local = r >= 0
        e_c = tl.where(local, e, 0)
        dest = tl.where(local, tl.load(seg_ptr + e_c) + r, -1)
        tl.store(pos_ptr + t * K + s, dest)
        d64 = tl.where(local, dest, 0).to(tl.int64)
        tl.store(xp_ptr + d64 * D + cols, row, mask=(cols < D) & local)
        tl.store(v13_ptr + d64, tl.load(gs13_ptr + e_c), mask=local)
        tl.store(v2_ptr + d64, tl.load(gs2_ptr + e_c), mask=local)


@triton.jit
def _scatter_pos_kernel(x_ptr, ids_ptr, ls_ptr, pos_ptr, gs13_ptr, gs2_ptr, xp_ptr, v13_ptr, v2_ptr, w_ptr, seg_ptr, D: tl.constexpr,
                        K: tl.constexpr, PRENORM: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr, PADMAX: tl.constexpr):
    # The scatter after glue::ex_plan has written each route's row (pos): token rows and the per-row scales.
    t = tl.program_id(0)
    cols = tl.arange(0, D)
    if PRENORM:
        wn = tl.load(w_ptr + cols)
    if PDL:  # the norm weight is not written by the predecessor, so it loads before the wait
        gdc_wait()
    row = tl.load(x_ptr + t.to(tl.int64) * D + cols)
    if PRENORM:
        xf = row.to(tl.float32)
        row = (xf * tl.rsqrt(tl.sum(xf * xf, axis=0) / D + EPS) * wn).to(tl.bfloat16)
    ls = tl.load(ls_ptr)
    for s in tl.static_range(K):
        dest = tl.load(pos_ptr + t * K + s)
        local = dest >= 0
        e_c = tl.where(local, (tl.load(ids_ptr + t * K + s) - ls) & 255, 0)
        d64 = tl.where(local, dest, 0).to(tl.int64)
        tl.store(xp_ptr + d64 * D + cols, row, mask=(cols < D) & local)
        tl.store(v13_ptr + d64, tl.load(gs13_ptr + e_c), mask=local)
        tl.store(v2_ptr + d64, tl.load(gs2_ptr + e_c), mask=local)
    if PADMAX > 0:
        # Padding rows of the experts' last tiles (ranges from glue::ex_plan) become zeros with zero scales: the
        # GEMMs never read their results, and zero operands draw less tensor-core power under the clock cap.
        zero = tl.zeros([D], dtype=tl.bfloat16)
        for i in range(t, 32 * PADMAX, tl.num_programs(0)):
            e = i // PADMAX
            r = tl.load(seg_ptr + 64 + 2 * e) + i % PADMAX
            if r < tl.load(seg_ptr + 65 + 2 * e):
                r64 = r.to(tl.int64)
                tl.store(xp_ptr + r64 * D + cols, zero)
                tl.store(v13_ptr + r64, 0.0)
                tl.store(v2_ptr + r64, 0.0)


@triton.jit
def _swiglu_kernel(h_ptr, i_ptr, seg_ptr, D: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    # Rows [0, seg[32]) of the permuted buffer (includes per-expert padding rows; their values are never read).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_blocks = tl.cdiv(tl.load(seg_ptr + 32), ROWS)
    r_off = tl.arange(0, ROWS)
    c_off = tl.arange(0, BLOCK)
    for rb in range(pid, n_blocks, nprog):
        rows = (rb * ROWS + r_off).to(tl.int64)
        for c0 in tl.static_range(0, D, BLOCK):
            cols = c0 + c_off
            g_ptrs = h_ptr + rows[:, None] * (2 * D) + cols[None, :]
            g = tl.load(g_ptrs).to(tl.float32)
            u = tl.load(g_ptrs + D).to(tl.float32)
            act = g / (1.0 + tl.exp(-g))
            tl.store(i_ptr + rows[:, None] * D + cols[None, :], (act * u).to(tl.bfloat16))


@triton.jit
def _combine_kernel(y_ptr, pos_ptr, tw_ptr, w_ptr, out_ptr, D: tl.constexpr, K: tl.constexpr, EPS: tl.constexpr):
    t = tl.program_id(0)
    cols = tl.arange(0, D)
    scale = 1.0 + tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)
    for s in tl.static_range(K):
        p = tl.load(pos_ptr + t * K + s)
        if p >= 0:
            wgt = tl.load(tw_ptr + t * K + s).to(tl.float32)
            y = tl.load(y_ptr + p.to(tl.int64) * D + cols).to(tl.float32) * scale
            acc += y * (wgt / tl.sqrt(tl.sum(y * y, 0) / D + EPS))
    tl.store(out_ptr + t.to(tl.int64) * D + cols, acc.to(tl.bfloat16))


# ----------------------------------------------------------------------------------------------------------
# Grouped NVFP4 W4A16 GEMM: QuACK GemmSm90 + TransformAW4 with a device-scheduled expert work list
# ----------------------------------------------------------------------------------------------------------
if HAVE_QUACK:

    @dataclass
    class _GroupedParams:
        schedule: cute.Tensor
        cluster_shape_mnk: cutlass.Constexpr[cute.Shape]
        persistence_mode: cutlass.Constexpr[PersistenceMode]
        dynamic: cutlass.Constexpr[bool] = False
        num_split_k: cutlass.Constexpr[int] = 1

    class GroupedScheduler(TileScheduler):
        """Static persistent scheduler over a device-built list of (token tile, weight row-block base) slots.
        Work index w -> slot w // num_m, weight tile w % num_m (weight tiles fastest: the expert's weights
        stay in L2 while consecutive CTAs share one activation tile). The tile coordinate's split slot carries
        the weight row-block base of the slot's expert (split_k is 1, so no kernel code reads it as a split)."""

        @staticmethod
        def to_underlying_arguments(args, *, loc=None, ip=None):
            return args

        @staticmethod
        def get_grid_shape(params, max_active_clusters, *, loc=None, ip=None):
            return (params.cluster_shape_mnk[0], 1, max_active_clusters)

        @cute.jit
        def _delinearize_work_idx(self, work_idx, bidz=None, is_valid=None, *, block_zero_only=False,
                                  loc=None, ip=None):
            # With an M cluster of cm CTAs, one work index is cm adjacent weight row-blocks of one token tile:
            # the cluster's CTAs share (multicast) the token tile, CTA r takes row-block cm * (index) + r.
            cm = self.params.cluster_shape_mnk[0]
            sched = self.params.schedule
            num_m = sched[1] // cm
            total = sched[0] * num_m
            valid = work_idx < total
            pid_m, pid_n, a_base = Int32(0), Int32(0), Int32(0)
            if valid:
                slot = work_idx // num_m
                pid_m = (work_idx - slot * num_m) * cm
                if const_expr(cm > 1 and not block_zero_only):
                    pid_m = pid_m + Int32(cute.arch.block_in_cluster_idx()[0])
                pid_n = sched[4 + 2 * slot]
                a_base = sched[5 + 2 * slot]
            return WorkTileInfo((pid_m, pid_n, a_base, Int32(0)), valid)

        @cute.jit
        def _fetch_next_work_idx(self, *, loc=None, ip=None):
            num_ctas = Int32(cute.arch.grid_dim()[2])
            if const_expr(not self.params.dynamic):
                return self._current_work_idx + num_ctas
            else:
                # schedule[2] is a per-call work counter (zeroed by the plan kernel): CTAs that start late,
                # e.g. behind the other tile size's kernel on a parallel stream, simply take fewer tiles.
                nxt = Int32(0)
                if cute.arch.lane_idx() == 0:
                    nxt = num_ctas + cute.arch.atomic_add(self.params.schedule.iterator + 2, Int32(1))
                return cute.arch.shuffle_sync(nxt, 0)

        @cute.jit
        def write_work_tile_to_smem(self, work_tile_info, *, loc=None, ip=None):
            if const_expr(self._sched_smem is not None):
                pipeline_state_producer = self._producer_state()
                self._scheduler_pipeline.producer_acquire(pipeline_state_producer)
                sched_data = [
                    work_tile_info.tile_idx[0],
                    work_tile_info.tile_idx[1],
                    work_tile_info.tile_idx[2],
                    Int32(work_tile_info.is_valid_tile),
                ]
                cm = self.params.cluster_shape_mnk[0]
                if const_expr(cm == 1):
                    if cute.arch.lane_idx() == 0:
                        pipeline_idx = self._pipeline_state.index
                        for i in cutlass.range_constexpr(4):
                            self._sched_smem[i, pipeline_idx] = sched_data[i]
                        self._scheduler_pipeline.producer_commit(self._pipeline_state)
                else:
                    # QuACK's cluster broadcast: lane r writes peer CTA r's slot, its row-block offset r added.
                    lane = cute.arch.lane_idx()
                    if lane < cm:
                        pipeline_idx = self._pipeline_state.index
                        mbar_ptr = self._scheduler_pipeline.producer_get_barrier(self._pipeline_state)
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, 16, lane)
                        _qutils.store_shared_remote_x4(
                            sched_data[0] + lane, sched_data[1], sched_data[2], sched_data[3],
                            smem_ptr=self._sched_smem[None, pipeline_idx].iterator,
                            mbar_ptr=mbar_ptr, peer_cta_rank_in_cluster=lane,
                        )

        @cute.jit
        def get_current_work(self, *, loc=None, ip=None):
            self._scheduler_pipeline.consumer_wait(self._pipeline_state)
            pid_m, pid_n, a_base, is_valid_i32 = [
                self._sched_smem[i, self._pipeline_state.index] for i in range(4)
            ]
            if const_expr(self.params.cluster_shape_mnk[0] > 1):
                cute.arch.fence_view_async_shared()
            self._scheduler_pipeline.consumer_release(self._pipeline_state)
            self._pipeline_state.advance()
            return WorkTileInfo((pid_m, pid_n, a_base, Int32(0)), Boolean(is_valid_i32))

    class Nvfp4Imad(Nvfp4):
        """nvfp4 with the blob words re-encoded (prepare) so each bf16x2 register of a k16 block is
        w & M, (w << 3) & M, (w << 6) & M or ((w >> 7) & L) * 2081 & M: the e2m1 code times 2^-126 as bf16
        (sign at bit 15, the 3 magnitude bits at bits 8..6 of each half). The e4m3 scale pair becomes
        bf16 scale * 2^119 by one PRMT and one IMAD. Product: w * 2^-7 exactly; the epilogue folds 2^7."""

        def make_consts(self):
            return None

        @cute.jit
        def decode_k16(self, xw, sfw, b, consts):
            w = xw[b]
            m = Int32(_s32(_PMASK))
            r0 = w & m
            r1 = (w << 3) & m
            r2 = (w << 6) & m
            r3 = (((w >> 7) & Int32(_LEFT)) * Int32(2081)) & m
            idx = (b % 2) * 2
            h = prmt(sfw[b // 2], Int32(0), Int32(0x4040 + idx + ((idx + 1) << 8))) * Int32(16) + Int32(0x77807780)
            return _mul4(r0, r1, r2, r3, h)

    class _GroupedSFStrip(AuxKTileStrip):
        def gmem_slice(self, mAux, tile_coord_mnkl, batch_idx):
            # (sfb, tm64, Gt, RestK, 1) -> (sfb, tm64, RestK) at the expert's row block
            return mAux[None, None, tile_coord_mnkl[2] + tile_coord_mnkl[0], None, 0]

    class GroupedTransformAW4(TransformAW4):
        def __init__(self, gemm, occupancy2=False, imad=False):
            # QuACK asserts (1, cN, 1) clusters for w4. Under an M cluster, A and its scale strips stay per-CTA
            # loads (their TMA multicast count is cluster N = 1); only the token tile B is multicast.
            cluster = gemm.cluster_shape_mnk
            gemm.cluster_shape_mnk = (1,) + tuple(cluster[1:])
            super().__init__(gemm, "nvfp4")
            gemm.cluster_shape_mnk = cluster
            if imad:
                self.fmt = Nvfp4Imad()
            self.aux = _GroupedSFStrip(gemm, self.fmt.sf_bytes)
            if occupancy2 and gemm.occupancy == 1:
                # NOTE: QuACK's own small-N rule (tile_N <= 32) extended to tile_N 64: 2 CTAs/SM to hide
                # decode latency; 384 threads at an 80-register launch cap.
                gemm.occupancy = 2
                gemm.num_regs_load, gemm.num_regs_mma = 32, 104

        def a_gmem_slice(self, mA, tile_coord_mnkl, batch_idx):
            # (256, 8, tm64, Gt, RestK, 1) -> (256, 8, tm64, RestK) at the expert's row block
            return mA[None, None, None, tile_coord_mnkl[2] + tile_coord_mnkl[0], None, 0]

    def _scale_epilogue(acc, v):
        return {"D": acc * v}

    class _EpiArgsNT(NamedTuple):
        v: Optional[cute.Tensor] = None
        split_k_semaphore: Optional[cute.Tensor] = None
        split_k_workspace: Optional[cute.Tensor] = None

    _EpiArgs = mlir_namedtuple(_EpiArgsNT)
    _EpiArgs.add_to_output = False

    class GroupedW4Gemm(_EpiModMixinBase, GemmSm90):
        _epi_ops = (RowVecLoad("v"),)
        _epi_mod_fn = staticmethod(_scale_epilogue)
        _epi_mod_operands = (("v", "row"),)
        _extra_param_fields = (
            ("split_k_semaphore", Optional[cute.Tensor], None),
            ("split_k_workspace", Optional[cute.Tensor], None),
        )
        EpilogueArguments = _EpiArgs
        dynamic_sched = False

        def get_scheduler_class(self, varlen_m: bool = False):
            return GroupedScheduler

        def get_scheduler_arguments(self, mA, mB, mD, scheduler_args, varlen_args, epilogue_args):
            return _GroupedParams(
                scheduler_args.batch_idx_permute, self.cluster_shape_mnk, PersistenceMode.STATIC, self.dynamic_sched
            )

    class _SwiGLUArgsNT(NamedTuple):
        v: Optional[cute.Tensor] = None
        inter: Optional[cute.Tensor] = None
        split_k_semaphore: Optional[cute.Tensor] = None
        split_k_workspace: Optional[cute.Tensor] = None

    _SwiGLUArgs = mlir_namedtuple(_SwiGLUArgsNT)
    _SwiGLUArgs.add_to_output = False

    class GroupedW4GemmSwiGLU(GroupedW4Gemm):
        """GEMM1 with SwiGLU applied to the register accumulator. W13 rows are interleaved so that within each
        16-row block rows 0-7 are gate[8b..8b+7] and rows 8-15 are up[8b..8b+7]: in the SM90 GMMA accumulator a
        thread's value-mode (v0, v1, v2) has v1 = row +8, so every (gate, up) pair sits in one thread. The pair
        is scaled by the tile's expert tensor scale (all tokens of a tile share one expert), combined in fp32,
        and stored as bf16 straight to inter[token, feature]. The kernel's own D store targets a 1-row dummy
        tensor, so TMA clips it away."""

        _extra_param_fields = GroupedW4Gemm._extra_param_fields + (("inter", object, None),)
        EpilogueArguments = _SwiGLUArgs

        def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
            self.rounding_mode = self._epi_mod_rounding
            self.epi_needs_acc_prepass = False
            d = self._epi_ops_to_params_dict(args)
            d["split_k_semaphore"] = None
            d["split_k_workspace"] = None
            d["inter"] = args.inter
            return self.EpilogueParams(**d)

        @cute.jit
        def epi_visit_acc(self, params, acc, tiled_mma, tile_coord_mnkl, tidx):
            tile_m = self.cta_tile_shape_mnk[0]
            tile_n = self.cta_tile_shape_mnk[1]
            tCcD = tiled_mma.get_slice(tidx).partition_C(cute.make_identity_tensor((tile_m, tile_n)))
            m0 = tile_coord_mnkl[0] * tile_m
            n0 = tile_coord_mnkl[1] * tile_n
            scale = params.v[n0]
            mInter32 = cute.recast_tensor(params.inter, Int32)
            vshape = acc.shape[0]
            for n in cutlass.range_constexpr(cute.size(acc.shape[2])):
                for m in cutlass.range_constexpr(cute.size(acc.shape[1])):
                    for v2 in cutlass.range_constexpr(cute.size(vshape[2])):
                        # v0 = 0/1 are adjacent tokens. Lanes 4 apart hold adjacent features: one butterfly
                        # shuffle turns each lane's (token pair, one feature) into (one token, feature pair).
                        h0 = _swiglu_f32(acc[(0, 0, v2), m, n] * scale, acc[(0, 1, v2), m, n] * scale)
                        h1 = _swiglu_f32(acc[(1, 0, v2), m, n] * scale, acc[(1, 1, v2), m, n] * scale)
                        mine = _nvfp4u._pack_bf16x2_f32(h0, h1)
                        other = cute.arch.shuffle_sync_bfly(mine, offset=4)
                        crd = tCcD[(0, 0, v2), m, n]
                        row = m0 + crd[0]
                        odd = row & 1
                        sel = Int32(0x5410) - odd * 8602  # 0x5410 (lo halves) for even rows, 0x3276 (hi halves) for odd
                        word = _nvfp4u.prmt(mine, other, sel)
                        feat = (row // 16) * 8 + row % 8 - odd
                        mInter32[n0 + crd[1] + odd, feat // 2] = word

        def epilogue(self, params, epi_smem_tensors, epi_pipeline, epi_store_pipeline, epi_read_state,
                     epi_producer_state, epi_tile, load_acc_subtile, **kwargs):
            # The output already left in epi_visit_acc; skip the D tile store entirely.
            return epi_read_state, epi_producer_state

    def compile_grouped_gemm(tile_m, tile_n, occupancy2=False, dynamic=False, fuse_swiglu=False, imad=False,
                             cluster_m=1):
        fmt = decode_format("nvfp4")
        cls = GroupedW4GemmSwiGLU if fuse_swiglu else GroupedW4Gemm
        mA = w4_fake_operands(fmt, TOTAL_W_ROWS, EX_HIDDEN, tile_m)
        n_sym = cute.sym_int()
        mB = cute.runtime.make_fake_tensor(cutlass.BFloat16, (n_sym, EX_HIDDEN), stride=(EX_HIDDEN, 1), assumed_align=16)
        d_rows = cute.sym_int() if fuse_swiglu else n_sym
        mD = make_fake_tensor(cutlass.BFloat16, (d_rows, cute.sym_int()), leading_dim=1, divisibility=8)
        vec = make_fake_tensor(cutlass.Float32, (cute.sym_int(),), leading_dim=0, divisibility=4)
        if fuse_swiglu:
            inter = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int(), D_FF), stride=(D_FF, 1), assumed_align=16
            )
            epi_args = cls.EpilogueArguments(v=vec, inter=inter)
        else:
            epi_args = cls.EpilogueArguments(v=vec)
        sched = make_fake_tensor(cutlass.Int32, (cute.sym_int(),), leading_dim=0, divisibility=4)
        scheduler_args = TileSchedulerOptions(
            max_active_clusters=Int32(1), max_swizzle_size=Int32(8), batch_idx_permute=sched
        )
        def post_init(gemm):
            gemm.dynamic_sched = dynamic

        return compile_gemm_kernel(
            cls, cutlass.BFloat16, (tile_m, tile_n, TILE_K), (cluster_m, 1, 1),
            False, True, False, False, (9, 0),
            mA, mB, mD, None, epi_args, scheduler_args, None,
            transform_a=lambda gemm: GroupedTransformAW4(gemm, occupancy2, imad), cd_transposed=True, post_init=post_init,
        )


def _round_up(a, b):
    return (a + b - 1) // b * b


def _imad_encode(blob):
    w = blob.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(w)
    for j, pos in enumerate(_POS):
        for half in range(2):
            v = (w >> (4 * (2 * j + half))) & 0xF
            for bit, p in zip((3, 2, 1, 0), pos):
                out |= ((v >> bit) & 1) << (16 * half + p)
    out = torch.where(out >= 1 << 31, out - (1 << 32), out).to(torch.int32)
    return out.view(torch.uint8).view(blob.shape)


def _scales_normal(weights):
    for name in ("w13_sf", "w2_sf"):
        b = weights[name].view(torch.uint8)
        if not bool((((b & 0x80) == 0) & (((b >> 3) & 0xF) != 0) & (b != 0x7F)).all()):
            return False
    return True


def _ex_prepare(weights):
    assert HAVE_QUACK, f"quack unavailable: {_IMPORT_ERROR!r}"
    dev = weights["w13"].device
    imad = IMAD_DECODE and _scales_normal(weights)
    pow_ = IMAD_POW if imad else 1.0
    blobs, sfs = [], []
    gate_up = torch.stack(
        [torch.arange(D_FF, device=dev).view(-1, 8), D_FF + torch.arange(D_FF, device=dev).view(-1, 8)], 1
    ).reshape(-1)
    for name in ("w13", "w2"):
        for e in range(E_LOCAL):
            q, q_sf = weights[name][e], weights[name + "_sf"][e]
            if name == "w13" and FUSE_SWIGLU:
                q, q_sf = q[gate_up], q_sf[gate_up]
            b, s = prepare_w4_weight(q, q_sf, wformat="nvfp4")
            blobs.append(_imad_encode(b) if imad else b)
            sfs.append(s.view(torch.uint8))
    blob = torch.cat(blobs, 0).contiguous()
    sf = torch.cat(sfs, 0).contiguous()
    del blobs, sfs
    state = {
        "blob": blob,
        "sf": sf,
        "operand": {},
        "gemms": {},
        "gs13": (weights["w13_gs"].float().reshape(E_LOCAL) * pow_).contiguous(),
        "gs2": (weights["w2_gs"].float().reshape(E_LOCAL) * pow_).contiguous(),
        "imad": imad,
        "pen": weights["post_expert_norm"].contiguous(),
        "n_sm": get_max_active_clusters(1),
        "n_cl": {c: get_max_active_clusters(c) for c in (1, 2, 4)},
        "side_stream": _side_streams(dev),
        "fused": FUSE_SWIGLU,
        "dummy_d": torch.empty(1, N13, dtype=torch.bfloat16, device=dev),
        "zero_i32": torch.zeros(1, dtype=torch.int32, device=dev),
    }
    for T in (64, 3012, 16384):  # one T per tile policy
        for cfg in plan_for(T):
            if cfg is not None:
                _get_gemm(state, cfg, False)
                if FUSE_SWIGLU:
                    _get_gemm(state, cfg, True)
    torch.cuda.synchronize(dev)
    return state


def _side_streams(dev):
    # One side stream per stream priority, made here so no stream is created during capture. kernel_fn's side work
    # runs at the priority of the stream it was called on, never above it.
    try:
        least, greatest = torch.cuda.Stream.priority_range()
    except AttributeError:
        least, greatest = 0, -1
    streams = {}
    for pri in range(greatest, least + 1):
        st = torch.cuda.Stream(dev, priority=pri)
        streams.setdefault(st.priority, st)
    return streams


def _side(streams):
    pri = torch.cuda.current_stream().priority
    if pri not in streams:
        streams[pri] = torch.cuda.Stream(torch.cuda.current_stream().device, priority=pri)
    return streams[pri]


def _get_gemm(state, cfg, fused=False):
    key = (cfg, DYNAMIC, fused, state["imad"], _cluster_m(cfg))
    if key not in state["gemms"]:
        tile_m, tile_n, occ2 = cfg
        if tile_m not in state["operand"]:
            state["operand"][tile_m] = w4_operand_views(decode_format("nvfp4"), state["blob"], state["sf"], tile_m)
        state["gemms"][key] = compile_grouped_gemm(tile_m, tile_n, occ2, DYNAMIC, fused, state["imad"],
                                                   _cluster_m(cfg))
    return state["gemms"][key]


def _gemm_pair(state, big, small, b_mat, out, vec, s_big, s_small, inter=None):
    if small is None:
        _ex_gemm(state, big, b_mat, out, vec, s_big, inter)
    elif not OVERLAP:
        _ex_gemm(state, big, b_mat, out, vec, s_big, inter)
        _ex_gemm(state, small, b_mat, out, vec, s_small, inter)
    else:
        main = torch.cuda.current_stream()
        side = _side(state["side_stream"])
        side.wait_stream(main)
        _ex_gemm(state, big, b_mat, out, vec, s_big, inter)
        with torch.cuda.stream(side):
            _ex_gemm(state, small, b_mat, out, vec, s_small, inter)
        main.wait_stream(side)


def _sched_len(max_slots):
    return _round_up(4 + 2 * max_slots, 4)


def _ex_gemm(state, cfg, b_mat, out, vec, sched, inter=None):
    fused = inter is not None
    fn = _get_gemm(state, cfg, fused)
    epi = _SwiGLUArgs(v=vec, inter=inter) if fused else _EpiArgs(v=vec)
    fn(state["operand"][cfg[0]], b_mat, state["dummy_d"] if fused else out, None, epi,
       make_scheduler_args(state["n_cl"][_cluster_m(cfg)], 8, None, batch_idx_permute=sched), None, None, None)


class _Plan(NamedTuple):
    T: int
    big: tuple
    small: Optional[tuple]
    rows_cap: int
    seg: torch.Tensor
    sb1: torch.Tensor
    sb2: torch.Tensor
    ss1: torch.Tensor
    ss2: torch.Tensor
    pos: torch.Tensor
    v13: torch.Tensor
    v2: torch.Tensor
    rank: Optional[torch.Tensor] = None   # rank and local are set only on the Triton path,
    local: Optional[torch.Tensor] = None  # whose scatter still writes pos
    ids: Optional[torch.Tensor] = None    # the fused path's scatter writes v13 and v2 from the global ids
    local_start: Optional[torch.Tensor] = None


def _ex_alloc(T, dev):
    # Every buffer of the plan, allocated on the calling (main) stream so the side stream can fill it.
    big, small = plan_for(T)
    tb = big[1]
    ts = tb if small is None else small[1]
    assert tb % ts == 0, "small tiles must tile the big-tile grid of each expert segment"
    n_routes = T * TOPK
    rows_cap = _round_up(n_routes, tb) + E_LOCAL * tb
    max_big = triton.cdiv(n_routes, tb) + E_LOCAL
    max_small = E_LOCAL * (tb // ts)
    sb1 = torch.empty(_sched_len(max_big), dtype=torch.int32, device=dev)
    ss1 = torch.empty(_sched_len(max_small), dtype=torch.int32, device=dev)
    return _Plan(T, big, small, rows_cap, torch.empty(128, dtype=torch.int32, device=dev), sb1, torch.empty_like(sb1),
                 ss1, torch.empty_like(ss1), torch.empty(n_routes, dtype=torch.int32, device=dev),
                 torch.empty(rows_cap, dtype=torch.float32, device=dev), torch.empty(rows_cap, dtype=torch.float32, device=dev))


def _ex_plan(plan, topk_ids, local_start, state, fused=None):
    # Local ids, per-expert counts and ranks, segments, the four tile schedules, each route's row (pos) and the
    # per-row scales. fused (default GLUE_FUSED): one single-CTA CUDA kernel (glue::ex_plan); otherwise v3's
    # Triton count and plan kernels, and the scatter finishes pos, v13 and v2 (returns the plan with rank set).
    big, small = plan.big, plan.small
    tb = big[1]
    ts = tb if small is None else small[1]
    m13, m2, base2 = _bases(big[0])
    m13s, m2s, base2s = _bases(big[0] if small is None else small[0])
    ids = topk_ids.contiguous()
    n_routes = ids.numel()
    if fused is None:
        fused = state.get("glue_fused", False)
    if fused:
        _glue_mod.ex_plan(ids, local_start, plan.seg, plan.sb1, plan.sb2, plan.ss1, plan.ss2, plan.pos, tb, ts, NS_UP,
                          small is None, m13, m2, base2, m13s, m2s, base2s, PDL)
        return plan._replace(ids=ids, local_start=local_start)
    local = ((ids - local_start) % 256).to(torch.int32)
    counts = torch.zeros(E_LOCAL, dtype=torch.int32, device=ids.device)
    rank = torch.empty(n_routes, dtype=torch.int32, device=ids.device)
    _count_kernel[(triton.cdiv(n_routes, 1024),)](local, counts, rank, n_routes, BLOCK=1024)
    _plan_kernel[(1,)](counts, plan.seg, plan.sb1, plan.sb2, plan.ss1, plan.ss2, TB=tb, TS=ts, NS_UP=NS_UP,
                       SINGLE_TILE=small is None, BLOCK=128, M13=m13, M2=m2, BASE2=base2, M13S=m13s, M2S=m2s, BASE2S=base2s)
    return plan._replace(rank=rank, local=local)


def _ex_experts_d(x, topk_weights, topk_ids, state, prenorm=None, local_start=None, plan=None, fused=None):
    # topk_ids are global expert ids when local_start is given, else already local (v3's convention).
    T = x.shape[0]
    dev = x.device
    if plan is None:
        ls = local_start if local_start is not None else state["zero_i32"]
        plan = _ex_alloc(T, dev)
        plan = _ex_plan(plan, topk_ids, ls, state, fused)
    big, small, rows_cap = plan.big, plan.small, plan.rows_cap
    seg, sb1, sb2, ss1, ss2, pos, v13, v2 = plan.seg, plan.sb1, plan.sb2, plan.ss1, plan.ss2, plan.pos, plan.v13, plan.v2
    tw = topk_weights.contiguous()
    x = x.contiguous()

    xp = torch.empty(rows_cap, EX_HIDDEN, dtype=torch.bfloat16, device=dev)
    w_pre = state["gs13"] if prenorm is None else prenorm
    if plan.rank is None:
        _scatter_pos_kernel[(T,)](x, plan.ids, plan.local_start, pos, state["gs13"], state["gs2"], xp, v13, v2, w_pre, seg, D=EX_HIDDEN, K=TOPK, PRENORM=prenorm is not None, EPS=1e-5, PDL=PDL,
                                  PADMAX=big[1] if ZERO_PAD else 0, num_warps=4, launch_pdl=PDL)
    else:
        _scatter_kernel[(T,)](x, plan.local, plan.rank, seg, state["gs13"], state["gs2"], xp, pos, v13, v2, w_pre,
                              D=EX_HIDDEN, K=TOPK, PRENORM=prenorm is not None, EPS=1e-5, num_warps=4)

    inter = torch.empty(rows_cap, D_FF, dtype=torch.bfloat16, device=dev)
    y = xp  # each row of xp is dead once its own tile's GEMM1 is done; GEMM2 of that tile reuses it
    if CHAINS and OVERLAP and small is not None and state["fused"]:
        # Big-tile and small-tile token rows are disjoint, so each tile size runs GEMM1 then GEMM2 on its
        # own stream with no join between the GEMMs: the shorter chain's SMs flow to the longer one.
        main = torch.cuda.current_stream()
        side = _side(state["side_stream"])
        side.wait_stream(main)
        _ex_gemm(state, big, xp, None, v13, sb1, inter)
        _ex_gemm(state, big, inter, y, v2, sb2)
        with torch.cuda.stream(side):
            _ex_gemm(state, small, xp, None, v13, ss1, inter)
            _ex_gemm(state, small, inter, y, v2, ss2)
        main.wait_stream(side)
    elif state["fused"]:
        _gemm_pair(state, big, small, xp, None, v13, sb1, ss1, inter=inter)
    else:
        h = torch.empty(rows_cap, N13, dtype=torch.bfloat16, device=dev)
        _gemm_pair(state, big, small, xp, h, v13, sb1, ss1)
        _swiglu_kernel[(8 * state["n_sm"],)](h, inter, seg, D=D_FF, ROWS=2, BLOCK=1024, num_warps=8)

    if not (CHAINS and OVERLAP and small is not None and state["fused"]):
        _gemm_pair(state, big, small, inter, y, v2, sb2, ss2)

    out = torch.empty(T, EX_HIDDEN, dtype=torch.bfloat16, device=dev)
    _combine_kernel[(T,)](y, pos, tw, state["pen"], out, D=EX_HIDDEN, K=TOPK, EPS=POST_NORM_EPS, num_warps=4)
    return out


# ----------------------------------------------------------------------------------------------------------
# candH3's narrow path (okc-harness loop/work/v7/experts), in front of candD.
# ----------------------------------------------------------------------------------------------------------
_H_KERNEL_SRC = '// candH3 narrow path: candH2 with the stream structure of the v7 co-residency probe (v7/probe/mix.py).\n//   * 384 threads: one producer warpgroup (setmaxnreg.dec 40) and 2 consumer warpgroups (setmaxnreg.inc 232),\n//     each owning 2 m64 blocks (MB 2, 128 rows) of the 256-row weight stage, so a slot frees after 8 warp arrivals;\n//   * a ring of PH_WS slots (5 to 7) with token slots sized for PH_NMAX, walked by a running cursor across units\n//     (a unit no longer has to be whole laps of the ring); a slot is released after the first wgmma group of the\n//     next stage.\n//   * the token tiles are gathered by a separate kernel (PH_SEPGATHER), launched by the host on the main stream\n//     before the big-tile path forks off, so no CTA waits on a grid-wide gather count.\n//   * defaults (run6): PH_NMAX 48, PH_WS 7, widths 16/24/32/40/48. NMAX 96 with 5 slots and NMAX 64 with 6 measured\n//     the same at T=753 and slower at T=3012.\n// candH2 narrow path: candH with the lean stage body of v4/decode (bench.cu stages_v, DEC 2, PF 0).\n//   * codes: one uint4 per (m64 block, k half, thread), candD\'s _POS bit placement, 4-op decode;\n//   * scales: one bit-placed word per thread, S0 / S1 = (w & 0x0FF00FF0) | 0x70007000, HMUL2 H0_H0 / H1_H1,\n//     products code * scale * 2^-22 (the 2^22 is folded into gs13 / gs2);\n//   * one ring of 4 slots: each slot is a weight chunk and its token tile on one mbarrier with one expect_tx;\n//   * the ring is unrolled over its 4 slots, addressed by immediates off one 32-bit shared base.\n// candH narrow path: routed-expert GEMMs for token pieces of up to 96 routes, at the build\'s nearest width.\n// Grown from Track G (v3/G/kernel.cu): its NVFP4 decode, B tile layout, gather, unit FIFO and GEMM1 -> GEMM2\n// readiness counters are reused. What changed:\n//   * four consumer warpgroups, each owning one m64 block of the 256-row weight stage, run RS wgmma m64nNk16\n//     (weights decoded in registers as A, tokens from shared memory as B);\n//   * the repack interleaves gate and up rows inside every m16 block, so SwiGLU stays in the thread;\n//   * separate rings for weight stages (18 KB) and token tiles (256 N bytes);\n//   * the plan works in candD\'s row space: candD\'s grouped QuACK GEMM takes the big tiles of hot experts,\n//     this kernel takes every other piece, and GEMM2 writes y rows that candD\'s combine reads;\n//   * the consumers gather the B-layout token tiles from candD\'s permuted rows at kernel start, while the\n//     weight ring fills; the tile warp waits on a grid counter before its first GEMM1 tile;\n//   * every wait has a clock64 timeout that traps.\n#include <cuda_bf16.h>\n#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n#ifndef PH_X1TMA\n#define PH_X1TMA 0\n#endif\n#ifndef PH_X1KS\n#define PH_X1KS 0                  // X1: the last GEMM2 units run as two K halves (16 stages each) on two CTAs\n#endif\n#ifndef PH_X1EPI\n#define PH_X1EPI 0\n#endif\n#ifndef PH_X1EF\n#define PH_X1EF 0                  // X1 round 3: weight stages load L2 evict_first: 1 all, 2 experts with one tile, 3 GEMM2,\n                                   // 4 GEMM2 of experts with one tile (the plan writes the multi-tile expert mask to ctr[2])\n#endif\n#ifndef PH_X1ORD\n#define PH_X1ORD 0                 // X1 round 3 unit order: 0 G1 big, G1 small, G2 big, G2 small; 1 G1 big and small\n#endif                             // interleaved; 2 G1 big, then G1 small and G2 big interleaved, then G2 small\n#ifndef PH_X1ORDF\n#define PH_X1ORDF 2\n#endif\n#ifndef PH_ST4\n#define PH_ST4 7                   // stamps only: round 4 pieces (1 stage waits, 2 copy issue times, 4 scheduler)\n#endif\n#ifndef PH_X1FIRST\n#define PH_X1FIRST 0               // X1 round 4: CTA b\'s first unit is unit b (no atomic claim), later claims start at the grid size\n#endif\n#ifndef PH_X1CLAIM\n#define PH_X1CLAIM 0               // X1 round 4: 0 claims unit i + 1 when the consumers begin unit i; L > 0 claims it when the\n#endif                             // weight warp issues stage k1 - L of unit i, so a CTA never holds a unit behind a long one\n#ifndef PH_X1E1\n#define PH_X1E1 0                  // X1 round 3: 1 has the GEMM1 epilogue store alternating m (2-way banks)\n#endif\n#if 0\n#endif\n#if PH_X1TMA\n// X1 TMA build: GEMM1 token tiles load from the scatter\'s rows (one row per column, K permuted inside each 64-K span\n// so a k16 step reads 16 consecutive positions) by two 2-D TMA boxes per stage, 128-byte swizzled; GEMM1\'s staged\n// output (GEMM2\'s token tiles) uses the same swizzled layout, so every wgmma B descriptor is K-major SW128.\n#include <cuda.h>\n#include <cudaTypedefs.h>\n#define PH_GC __grid_constant__\n#else\n#define PH_GC\n#endif\n\nnamespace ph {\n\nconstexpr int HD = 4096;\nconstexpr int NKS = 32;            // K stages of 128 per unit\nconstexpr int RB1 = 32;            // GEMM1 units per tile: 2 x 4096 rows / 256\nconstexpr int RB2 = 16;            // GEMM2 units per tile: 4096 rows / 256\nconstexpr int CODE_BYTES = 16384;  // 256 rows x 128 K x 4 bit\nconstexpr int WCHUNK = 18432;      // + 2048 B of E4M3 scales\n#ifndef PH_CTAS\n#define PH_CTAS 1\n#endif\n#ifndef PH_NMAX\n#define PH_NMAX 64\n#endif\nconstexpr int NMAX = PH_NMAX;      // widest piece\n#ifndef PH_WS\n#define PH_WS 5\n#endif\nconstexpr int WS = PH_WS;          // ring slots: weight chunk + token tile, one full and one empty barrier each\nconstexpr int TSLOT = 256 * NMAX;  // token tile of one K stage\n// PH_CTAS 2 (solo): two CTAs per SM, each one consumer warpgroup (threads 0..127, 4 m64 blocks, MB 4) and one\n// producer warp (warp 4) that claims units, publishes them and issues both bulk copies of every stage. No\n// setmaxnreg: 160 threads x 2 CTAs leave ptxas 200 registers per thread.\nconstexpr bool SOLO = PH_CTAS == 2;\nconstexpr int CTAS_PER_SM = PH_CTAS;\nconstexpr int NCONS = SOLO ? 128 : 256;  // consumer warpgroups: 1 or 2\nconstexpr int NTHREADS = SOLO ? 160 : 128 + NCONS;\nconstexpr int CBASE = SOLO ? 0 : 128;\nconstexpr int MB = 512 / NCONS;    // m64 blocks per consumer warpgroup\nconstexpr int LAUNCH_REGS = 168;   // 65536 / 384, rounded down to 8 (the 1-CTA build)\n// k16 steps per wgmma group (KG) and wgmma groups in flight (AP) per piece width. v4/decode run4 measured\n// N16 KG4 AP2 816, N32 KG2 AP4 926, N48 KG2 AP2 1072 clk per stage in single-width kernels. Built together with\n// the other widths, AP 4 anywhere, KG 4 anywhere, or KG 2 at 64 or 96 makes ptxas serialize the wgmma (C7511 /\n// C7512, CUDA 13.0 ptxas), so the build runs AP 2 with KG 2 up to 48 and KG 1 at 64 and 96.\n// PH_CTAS 2: one CTA\'s epilogue, waits and tail overlap the other CTA\'s stream. MB 4 runs one k16 step per group.\n#if PH_CTAS == 2\n#define PH_KG_NARROW 1\n#else\n#define PH_KG_NARROW 2\n#endif\n#ifndef PH_KG16\n#define PH_KG16 PH_KG_NARROW\n#endif\n#ifndef PH_KG32\n#define PH_KG32 PH_KG_NARROW\n#endif\n#ifndef PH_KG48\n#define PH_KG48 PH_KG_NARROW\n#endif\n#ifndef PH_KG64\n#define PH_KG64 1\n#endif\n#ifndef PH_KG96\n#define PH_KG96 1\n#endif\n#ifndef PH_AP\n#define PH_AP 2\n#endif\n__host__ __device__ constexpr int kg_for(int n) { return n <= 16 ? PH_KG16 : n <= 32 ? PH_KG32 : n <= 48 ? PH_KG48 : n <= 64 ? PH_KG64 : PH_KG96; }\n__host__ __device__ constexpr int ap_for(int) { return PH_AP; }\nconstexpr int UQ = 4;\nconstexpr int UQ_READERS = (SOLO ? 0 : 2) + NCONS + (PH_X1EPI == 3 ? 1 : 0);\nconstexpr int NLOCAL = 32;\nconstexpr int TOPK = 8;\nconstexpr int MAXTILES = 512;\n// X1 (PH_X1FIRST): plan_x1_kernel writes the first-unit record of CTA b (the 8 scheduler words for unit b) at\n// units + FIRST_OFF + 8 b, so each CTA gets its first unit with one load instead of three dependent ones.\nconstexpr int FIRSTMAX = 264, FIRST_OFF = MAXTILES * 48;\nconstexpr uint32_t D_PMASK = 0x81C081C0u;    // candD placement: (sign, m2, m1, m0) of each half at 15, 8, 7, 6\nconstexpr uint32_t D_LEFT = 0x00D800D8u;\nconstexpr uint32_t LEAN_SMASK = 0x0FF00FF0u;\nconstexpr uint32_t LEAN_SBIAS = 0x70007000u;  // OR bias: scale pattern s * 2^104, product code * s * 2^-22\nconstexpr long long TIMEOUT_CLK = 3000000000ll;  // about 1.7 s at 1.75 GHz\n// PH_SEPGATHER 1: a separate gather kernel runs before the narrow kernel, so no CTA waits on the grid-wide\n// gather count (CTAs that start late, behind the big-tile GEMM, no longer hold back the others).\n#ifndef PH_SEPGATHER\n#define PH_SEPGATHER 1\n#endif\n#ifndef PH_STAMPS\n#define PH_STAMPS 0\n#endif\n// X1 stage 2 epilogues (PH_X1EPI 1): GEMM1 stages its SwiGLU output in the token area of the unit\'s last ring slot and\n// writes it with one bulk copy (a GEMM1 unit\'s 128 features are one contiguous K stage of the inter tile); GEMM2 writes\n// 8-byte words into y rows whose 256-row blocks are permuted to the accumulator layout (x1 combine undoes it).\n#ifndef PH_X1EPI\n#define PH_X1EPI 0\n#endif\n// X1 stage 3 (PH_X1GATHER 1): the tile warp gathers GEMM1 token tiles itself with 16-byte cp.async from x rows that\n// norm_x1_kernel wrote in the B layout\'s K order (p.xp = xn, one row per token, colinfo.x = token); 32 lanes arrive\n// on the full barrier with cp.async.mbarrier.arrive.noinc.\n#ifndef PH_X1GATHER\n#define PH_X1GATHER 0\n#endif\n#ifndef PH_CONS_REGS\n#define PH_CONS_REGS 232           // 2 x 128 consumer threads\n#endif\n#define PH_PROD_REGS 40            // the producer warpgroup\n// NOTE: setmaxnreg.inc only takes registers that a dec released inside the CTA. Launched at 168 per thread\n// (LAUNCH_REGS), the producers must free at least what the consumers add, or the inc blocks forever.\nstatic_assert(128 * (LAUNCH_REGS - PH_PROD_REGS) >= NCONS * (PH_CONS_REGS - LAUNCH_REGS), "setmaxnreg budget");\n#ifndef UNIT_INLINE\n#define UNIT_INLINE __forceinline__\n#endif\n\nstruct Params {\n  const uint8_t* w13;         // [32][32 rb][32 ks][18432], H layout (see _h_code_chunks)\n  const uint8_t* w2;          // [32][16 rb][32 ks][18432]\n  const float* gs13;          // [32] tensor scale * 2^22\n  const float* gs2;\n  const int* tiles;           // [tile][8]: expert, n, ntok, xrow0, tb\n  const int* units;           // [unit]: gemm << 30 | rb << 16 | tile\n  const int* hdr;             // [0] tiles, [1] units, [2] columns\n  const __nv_bfloat16* xp;    // candD\'s permuted rows of x\n  const int2* colinfo;        // [col]: xp row (-1: padding), n / 8 | column in tile << 8\n  uint8_t* xg;                // token tiles of x, B layout, 8192 B per column (gathered in this kernel)\n  uint8_t* inter;             // token tiles of silu(gate) * up, B layout\n  __nv_bfloat16* y;           // [row][4096] GEMM2 output rows (candD\'s row space)\n  unsigned* ready1;           // [tile] GEMM1 units done\n  unsigned* ctr;              // [0] unit claims, [1] CTAs done gathering\n  unsigned long long* stamps;  // PH_STAMPS builds: [cta][16]\n  uint32_t sbias;             // LEAN_SBIAS, as a register operand of the scale LOP3\n  int nu_idx;                 // X1: hdr slot holding this launch\'s unit count (candH3: 1)\n  int flags;                  // X1: bit 0 trigger dependents at start (PDL), bit 1 wait for the primary before exit\n#if PH_X1TMA\n  CUtensorMap tmap[6];        // xp rows, box 64 K x N rows, N = 8, 16, 32, 48, 96, 144, SWIZZLE_128B\n#endif\n};\n\nstruct __align__(128) Smem {\n  uint8_t wring[WS * WCHUNK];\n  uint8_t tring[WS * TSLOT];\n  unsigned long long full[WS];   // one arrive.expect_tx (weights + tokens) by the weight warp\n  unsigned long long empty[WS];  // lane 0 of each consumer warp\n  unsigned long long uq_full[UQ];\n  unsigned long long uq_empty[UQ];\n  int uq[UQ][8];              // kind (0 GEMM1, 1 GEMM2, -1 end), rb, tile, expert, n, ntok, xrow0, tb\n  int ks_old;                       // X1KS: the pair counter\'s value before this half counted in\n  unsigned long long staged;         // X1EPI 3: the 8 consumer warps have staged a GEMM1 unit\'s output\n#if PH_X1CLAIM\n  unsigned long long need;           // X1CLAIM: the weight warp is PH_X1CLAIM stages from the end of its current unit\n#endif\n  unsigned long long epi_full[2];   // X1: a staged GEMM1 output is ready for the store warp (warp 3)\n  unsigned long long epi_empty[2];\n  int epi_q[2][4];                  // tile (-1: end), tb, rb, n | slot << 16\n#if PH_STAMPS\n  int32_t st_iw[2][WS], st_it[2][WS];  // stamps only: low clock64 bits of each slot\'s weight / token issue, by lap parity\n  int32_t st_wst[WS], st_done[WS];  // stamps only: when the consumer began waiting on the slot, and when it passed\n  int32_t st_acc[8];                // stamps only: the stage-wait split (producer_weights)\n#endif\n};\nconstexpr int ST4 = 132 * 28;       // stamps only: round 4\'s per-CTA block of 16 (cold start and stage waits)\n\n// ---------------------------------------------------------------------------------------\n// PTX wrappers\n// ---------------------------------------------------------------------------------------\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }\n\n// NOTE: no printf here: a call inside this function makes ptxas serialize every wgmma of the kernel (C7510).\n__device__ __noinline__ void hang_trap(unsigned code) {\n  asm volatile("trap;" :: "r"(code));\n}\n\n// A ring cursor holds the slot in its low 16 bits and the phase parity in bit 16.\ntemplate <int NS>\n__device__ __forceinline__ uint32_t ring_next(uint32_t k) {\n  return (k & 0xFFFFu) + 1u == static_cast<uint32_t>(NS) ? (k & 0xFFFF0000u) + 0x10000u : k + 1u;\n}\n\n__device__ __forceinline__ void mbar_init(unsigned long long* bar, unsigned count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");\n}\n__device__ __forceinline__ void mbar_expect_tx(unsigned long long* bar, unsigned bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");\n}\n__device__ __forceinline__ void mbar_arrive(unsigned long long* bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ bool mbar_try(unsigned long long* bar, unsigned parity) {\n  uint32_t ok;\n  asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\nselp.u32 %0, 1, 0, p;\\n}\\n"\n               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");\n  return ok != 0;\n}\n__device__ __forceinline__ void mbar_wait(unsigned long long* bar, unsigned parity, unsigned code) {\n  if (mbar_try(bar, parity)) return;\n  const long long t0 = clock64();\n  while (!mbar_try(bar, parity)) {\n    if (clock64() - t0 > TIMEOUT_CLK) hang_trap(code);\n  }\n}\n// The consumers\' stage-loop wait: a noinline call inside the loop makes ptxas save the accumulators around it\n// (50 KB of spill code), so it returns false on timeout and the caller traps after the unit.\n__device__ __forceinline__ bool mbar_wait_hot(unsigned long long* bar, unsigned parity) {\n  if (mbar_try(bar, parity)) return true;\n  const long long t0 = clock64();\n  while (!mbar_try(bar, parity)) {\n    if (clock64() - t0 > TIMEOUT_CLK) return false;\n  }\n  return true;\n}\n__device__ __forceinline__ long long clk() { return PH_STAMPS ? static_cast<long long>(clock64()) : 0ll; }\n__device__ __forceinline__ unsigned long long gtimer() {\n  unsigned long long t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\n__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, unsigned bytes, unsigned long long* bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ uint64_t policy_evict_first() {\n  uint64_t pol;\n  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n  return pol;\n}\n__device__ __forceinline__ void bulk_g2s_hint(void* dst, const void* src, unsigned bytes, unsigned long long* bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"\n               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");\n}\n__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {\n  unsigned v;\n  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\n__device__ __forceinline__ void red_release_add(unsigned* p, unsigned v) {\n  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");\n}\n__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }\n__device__ __forceinline__ void fence_proxy_async_shared() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n__device__ __forceinline__ void bulk_s2g(void* dst, uint32_t src, unsigned bytes) {\n  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes) : "memory");\n}\n__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }\n__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }\n__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }\n__device__ __forceinline__ void arrive_count(uint32_t bar, uint32_t n) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(n) : "memory");\n}\n__device__ __forceinline__ void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }\n__device__ __forceinline__ void bar_consumers() { asm volatile("bar.sync 1, %0;" :: "n"(NCONS) : "memory"); }\n\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int n> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(n) : "memory"); }\ntemplate <int R> __device__ __forceinline__ void fence_regs(float (&r)[R]) {\n#pragma unroll\n  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(r[i]) :: "memory");\n}\n\n//@WGMMA@\n\n// No-swizzle K-major descriptor: core matrices of 8 rows x 16 B, LBO between the two K halves\n// of a k16 step (16 N bytes), SBO between 8-row groups along N (128 B).\n__device__ __forceinline__ uint64_t make_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {\n  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(lbo >> 4) << 16) |\n         (static_cast<uint64_t>(sbo >> 4) << 32);\n}\n\n// K-major 128-byte-swizzled descriptor: 8-row atoms of 128 B (SBO 1024 B), LBO unused (16 B), layout 1 at bit 62.\n__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {\n  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);\n}\n// Descriptor offset (16-byte units) of k16 step s of a stage: no swizzle, 32 N bytes per step; SW128, the step\'s\n// 64-K half is a box of N rows x 128 B and a step is 32 B inside the row.\ntemplate <int N>\n__host__ __device__ constexpr int koff(int s) { return PH_X1TMA ? (s >> 2) * 8 * N + (s & 3) * 2 : s * 2 * N; }\n\n// a * (lo half of s, both lanes) and a * (hi half of s, both lanes): ptxas folds the splat into an operand swizzle.\n__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {\n  uint32_t r;\n  asm("{\\n.reg .b16 l, h;\\n.reg .b32 t;\\nmov.b32 {l, h}, %2;\\nmov.b32 t, {l, l};\\nmul.rn.bf16x2 %0, %1, t;\\n}" : "=r"(r) : "r"(a), "r"(s));\n  return r;\n}\n__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {\n  uint32_t r;\n  asm("{\\n.reg .b16 l, h;\\n.reg .b32 t;\\nmov.b32 {l, h}, %2;\\nmov.b32 t, {h, h};\\nmul.rn.bf16x2 %0, %1, t;\\n}" : "=r"(r) : "r"(a), "r"(s));\n  return r;\n}\n\n// One encoded word (8 E2M1 codes, candD placement) -> the 4 A-fragment registers of one k16 step, scaled by the\n// halves of one lean scale register (code * scale * 2^-22, exact).\n__device__ __forceinline__ void dequant(uint32_t w, uint32_t s, uint32_t (&a)[4]) {\n  a[0] = bmul_lo(w & D_PMASK, s);\n  a[1] = bmul_hi(__funnelshift_l(w, w, 10) & D_PMASK, s);\n  a[2] = bmul_lo(__funnelshift_l(w, w, 13) & D_PMASK, s);\n  a[3] = bmul_hi(((w & 0x001B001Bu) * 4228u) & D_PMASK, s);\n}\n\n// The scale word holds b0 << 4 | b3 << 12 | b1 << 20 and b2 split over bits 28..31, 0..3: S0 = (b0, b1) of k half 0\n// (rows g, g + 8), S1 = (b2, b3) of k half 1, each E4M3 byte at bits 4..11 of its bf16 half.\n__device__ __forceinline__ void lean_scales(uint32_t sw, uint32_t bias, uint32_t& s0, uint32_t& s1) {\n  s0 = (sw & LEAN_SMASK) | bias;\n  s1 = (__funnelshift_l(sw, sw, 8) & LEAN_SMASK) | bias;\n}\n\n__device__ __forceinline__ bool try_u32(uint32_t bar, uint32_t parity) {\n  uint32_t ok;\n  asm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\nselp.u32 %0, 1, 0, p;\\n}\\n"\n               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  return ok != 0;\n}\n__device__ __forceinline__ bool wait_u32(uint32_t bar, uint32_t parity) {\n  if (try_u32(bar, parity)) return true;\n  const long long t0 = clock64();\n  while (!try_u32(bar, parity)) {\n    if (clock64() - t0 > TIMEOUT_CLK) return false;\n  }\n  return true;\n}\n__device__ __forceinline__ void arrive_u32(uint32_t bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");\n}\n__device__ __forceinline__ uint4 lds128(uint32_t a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\n__device__ __forceinline__ uint32_t lds32(uint32_t a) {\n  uint32_t v;\n  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");\n  return v;\n}\n\n\n// Byte offset of (column col, K index K) in a token tile of n columns (Track G\'s tile_offset).\n// Per k16 MMA step: two K halves of 16 n bytes, n / 8 core matrices of 8 columns x 16 B each.\n__device__ __forceinline__ uint32_t tile_offset(int n, int col, int K) {\n  const int ks = K >> 7, sp = (K >> 6) & 1, nn = K & 63;\n  const int q = nn >> 4, kk = (nn >> 2) & 3, h = (nn >> 1) & 1, j = nn & 1;\n  return static_cast<uint32_t>(ks * 256 * n + (sp * 4 + kk) * 32 * n + h * 16 * n + (col >> 3) * 128 + (col & 7) * 16 + (2 * q + j) * 2);\n}\n\n// Byte offset of (column col, feature f < 128) in one SW128 K stage of n columns: K half sp = f / 64 is a box of n rows\n// x 128 B; position 16 kk + 8 h + 2 q + j of the row holds f = 64 sp + 16 q + 4 kk + 2 h + j; 16-byte chunks XOR (col & 7).\n__device__ __forceinline__ uint32_t sw_offset(int n, int col, int f) {\n  const int sp = f >> 6, nn = f & 63;\n  const int q = nn >> 4, kk = (nn >> 2) & 3, h = (nn >> 1) & 1, j = nn & 1;\n  const int chunk = (2 * kk + h) ^ (col & 7);\n  return static_cast<uint32_t>(sp * 128 * n + col * 128 + chunk * 16 + (2 * q + j) * 2);\n}\n\n// ---------------------------------------------------------------------------------------\n// The plan (one CTA of 1024 threads), in candD\'s row space.\n// Expert e owns rows [seg[e], seg[e] + roundup(c_e, tb)) of xp / y. Its first nb_e * tb rows are candD big tiles;\n// the rest (rem_e routes) is cut into ceil(rem_e / NMAX) even pieces, each a narrow tile of its count rounded to 8.\n// ---------------------------------------------------------------------------------------\nconstexpr int RT = 1024;\nconstexpr int X1_FTAB = 4097;      // plan_x1: split table entries (routes per expert up to H_MAX_T)\n\nstruct PlanArgs {\n  int tb, big_min, rem_max, m13, m2, base2, nmax, big_own;\n};\n\n__device__ __forceinline__ int find_le(const int* base, int n, int idx) {\n  int lo = 0, hi = n - 1;\n  while (lo < hi) {\n    const int mid = (lo + hi + 1) >> 1;\n    if (base[mid] <= idx) lo = mid; else hi = mid - 1;\n  }\n  return lo;\n}\n\n// wtab[i]: the kernel width that holds a piece of 8 i routes (the build\'s widths, rounded up).\n__global__ void __launch_bounds__(RT, 1) plan_kernel(const int* counts, const int* wtab, int* seg, int* sb1, int* sb2, int* tiles,\n                                                     int* units, int2* colinfo, int* hdr, unsigned* ready1, unsigned* ctr,\n                                                     int* units_big, PlanArgs a) {\n  // X1 stage 1 (a.big_own): the big tiles are tiles of this table too, at indices [0, NB), run by a second build of\n  // the narrow kernel (width tb) from units_big; the narrow pieces follow at NB.\n  __shared__ int s_np[NLOCAL], s_tbase[NLOCAL], s_u1[NLOCAL], s_u2[NLOCAL];\n  __shared__ int s_nb[NLOCAL], s_b1[NLOCAL], s_b2[NLOCAL], s_big0[NLOCAL];\n  __shared__ int s_NB;\n  __shared__ int t_n[MAXTILES], t_cb[MAXTILES], t_xrow[MAXTILES], t_ntok[MAXTILES];\n  __shared__ int s_cols;\n  __shared__ int s_ntiles;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  if (tid < 4) ctr[tid] = 0u;\n  if (warp == 0) {\n    const int e = lane, c = counts[e];\n    int nb = 0, rem = c;\n    if (c >= a.big_min) {\n      nb = c / a.tb;\n      rem = c - nb * a.tb;\n      if (rem > a.rem_max) { nb += 1; rem = 0; }\n    }\n    const int rows = (c + a.tb - 1) / a.tb * a.tb;\n    int rs = rows, bs = nb;\n#pragma unroll\n    for (int off = 1; off < 32; off <<= 1) {\n      const int r2 = __shfl_up_sync(0xffffffffu, rs, off), b2 = __shfl_up_sync(0xffffffffu, bs, off);\n      if (lane >= off) { rs += r2; bs += b2; }\n    }\n    const int seg_e = rs - rows, big0 = bs - nb;\n    const int NB = a.big_own ? __shfl_sync(0xffffffffu, bs, 31) : 0;\n    seg[e] = seg_e;\n    if (a.big_own) {\n      s_nb[lane] = nb; s_big0[lane] = big0; s_b1[lane] = RB1 * big0; s_b2[lane] = RB2 * big0;\n      if (lane == 0) s_NB = NB;\n      for (int i = 0; i < nb; ++i) {\n        const int idx = big0 + i, ntok = min(a.tb, c - i * a.tb), xrow = seg_e + i * a.tb;\n        if (idx < MAXTILES) {\n          t_n[idx] = a.tb; t_xrow[idx] = xrow; t_ntok[idx] = ntok;\n          reinterpret_cast<int4*>(tiles + idx * 8)[0] = make_int4(e, a.tb, ntok, xrow);\n        }\n      }\n    }\n    if (lane == 31) {\n      seg[32] = rs;\n      sb1[0] = bs; sb1[1] = a.m13; sb1[2] = 0; sb1[3] = 0;\n      sb2[0] = bs; sb2[1] = a.m2; sb2[2] = 0; sb2[3] = 0;\n    }\n    for (int i = 0; i < nb; ++i) {\n      const int idx = big0 + i;\n      sb1[4 + 2 * idx] = seg_e / a.tb + i;\n      sb1[5 + 2 * idx] = e * a.m13;\n      sb2[4 + 2 * idx] = seg_e / a.tb + i;\n      sb2[5 + 2 * idx] = a.base2 + e * a.m2;\n    }\n    // Busiest narrow expert first.\n    int pos = 0;\n    for (int j = 0; j < NLOCAL; ++j) {\n      const int rj = __shfl_sync(0xffffffffu, rem, j);\n      pos += (rj > rem || (rj == rem && j < lane)) ? 1 : 0;\n    }\n    const int np = (rem + a.nmax - 1) / a.nmax;\n    s_np[pos] = np;\n    __syncwarp();\n    const int np_p = s_np[lane];\n    int ts = np_p;\n#pragma unroll\n    for (int off = 1; off < 32; off <<= 1) {\n      const int t2 = __shfl_up_sync(0xffffffffu, ts, off);\n      if (lane >= off) ts += t2;\n    }\n    s_tbase[lane] = ts - np_p;\n    s_u1[lane] = RB1 * (ts - np_p);\n    s_u2[lane] = RB2 * (ts - np_p);\n    if (lane == 31) s_ntiles = ts + NB < MAXTILES ? ts + NB : MAXTILES;\n    __syncwarp();\n    const int tb0 = s_tbase[pos] + NB;\n    for (int i = 0; i < np; ++i) {\n      const int lo = rem * i / np, hi = rem * (i + 1) / np, idx = tb0 + i;\n      if (idx < MAXTILES) {\n        const int n = __ldg(wtab + ((hi - lo + 7) >> 3));\n        t_n[idx] = n;\n        t_xrow[idx] = seg_e + nb * a.tb + lo;\n        t_ntok[idx] = hi - lo;\n        int4* tp = reinterpret_cast<int4*>(tiles + idx * 8);\n        tp[0] = make_int4(e, n, hi - lo, seg_e + nb * a.tb + lo);\n      }\n    }\n  }\n  __syncthreads();\n  const int ntiles = s_ntiles;\n  if (warp == 0) {\n    // Column bases of the tiles, in tile order.\n    int acc = 0;\n    for (int t0 = 0; t0 < ntiles; t0 += 32) {\n      const int t = t0 + lane;\n      const int n = t < ntiles ? t_n[t] : 0;\n      int s = n;\n#pragma unroll\n      for (int off = 1; off < 32; off <<= 1) {\n        const int s2 = __shfl_up_sync(0xffffffffu, s, off);\n        if (lane >= off) s += s2;\n      }\n      if (t < ntiles) {\n        tiles[t * 8 + 4] = acc + s - n;\n        t_cb[t] = acc + s - n;\n      }\n      acc += __shfl_sync(0xffffffffu, s, 31);\n    }\n    if (lane == 0) {\n      const int nbig = a.big_own ? s_NB : 0;\n      s_cols = acc;\n      hdr[0] = ntiles;\n      hdr[1] = (ntiles - nbig) * (RB1 + RB2);\n      hdr[2] = acc;\n      hdr[3] = nbig * (RB1 + RB2);\n    }\n  }\n  __syncthreads();\n  for (int col = tid; col < s_cols; col += RT) {\n    const int t = find_le(t_cb, ntiles, col), i = col - t_cb[t];\n    colinfo[col] = make_int2(i < t_ntok[t] ? t_xrow[t] + i : -1, (t_n[t] >> 3) | (i << 8));\n  }\n  for (int t = tid; t < ntiles; t += RT) ready1[t] = 0u;\n  // GEMM1 units of a position: rb-major over its tiles (one weight row block is read by all its tiles in turn).\n  const int nbig = a.big_own ? s_NB : 0, nnar = ntiles - nbig;\n  for (int u = tid; u < RB1 * nnar; u += RT) {\n    const int pos = find_le(s_u1, NLOCAL, u), i = u - s_u1[pos], nt = s_np[pos];\n    units[u] = ((i / nt) << 16) | (nbig + s_tbase[pos] + i % nt);\n  }\n  for (int u = tid; u < RB2 * nnar; u += RT) {\n    const int pos = find_le(s_u2, NLOCAL, u), i = u - s_u2[pos], nt = s_np[pos];\n    units[RB1 * nnar + u] = (1 << 30) | ((i / nt) << 16) | (nbig + s_tbase[pos] + i % nt);\n  }\n  // Big tiles: GEMM1 rb-major over each expert\'s tiles (they read one weight row block in turn), then GEMM2.\n  for (int u = tid; u < RB1 * nbig; u += RT) {\n    const int e = find_le(s_b1, NLOCAL, u), i = u - s_b1[e], nt = s_nb[e];\n    units_big[u] = ((i / nt) << 16) | (s_big0[e] + i % nt);\n  }\n  for (int u = tid; u < RB2 * nbig; u += RT) {\n    const int e = find_le(s_b2, NLOCAL, u), i = u - s_b2[e], nt = s_nb[e];\n    units_big[RB1 * nbig + u] = (1 << 30) | ((i / nt) << 16) | (s_big0[e] + i % nt);\n  }\n}\n\n// X1 stage 2: every route of every expert in one persistent kernel. Expert e\'s c routes are cut into tiles by\n// ftab, the cheapest split into the build\'s widths precomputed in prepare (ftab[r]: width of the next tile when r\n// routes are left; the tile takes min(width, r) of them). Expert e owns rows [seg[e], seg[e] + c rounded to 8).\n// Unit order: GEMM1 of the big tiles (width >= big_w), busiest expert first and rb-major over an expert\'s tiles,\n// then GEMM1 of the small tiles, then GEMM2 of the big tiles, then GEMM2 of the small tiles.\n__global__ void __launch_bounds__(RT, 1) plan_x1_kernel(const int* __restrict__ ids, const int* __restrict__ lsp, int* __restrict__ local_out, int* __restrict__ rank_out, int n_routes, int* counts, const int* ftab, int* seg, int* tiles, int* units,\n                                                        int2* colinfo, int* hdr, unsigned* ready1, unsigned* ctr, int big_w,\n                                                        int ftab_len, int fill_x) {\n  __shared__ int s_nb[NLOCAL], s_ns[NLOCAL], s_bb[NLOCAL], s_sb[NLOCAL];\n  __shared__ short s_ftab[X1_FTAB];\n  __shared__ int s_u1b[NLOCAL], s_u1s[NLOCAL], s_u2b[NLOCAL], s_u2s[NLOCAL];\n  __shared__ int t_n[MAXTILES], t_ntok[MAXTILES], s_co_cb[MAXTILES], s_co_t[MAXTILES];\n  __shared__ int s_cols, s_ntiles, s_NB;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int fill = fill_x & 3;\n  if (tid < 4) ctr[tid] = 0u;\n  for (int i = tid; i < ftab_len && i < X1_FTAB; i += RT) s_ftab[i] = static_cast<short>(__ldg(ftab + i));\n  // Local ids ((id - local_start) & 255), ranks within the expert and counts, as _count_local_kernel wrote them:\n  // shared-memory counts, one atomic per expert per warp (lanes of one expert take consecutive ranks).\n  __shared__ int s_cnt[NLOCAL];\n  if (tid < NLOCAL) s_cnt[tid] = 0;\n  __syncthreads();\n  {\n    const int ls = __ldg(lsp);\n    for (int base = 0; base < n_routes; base += 4 * RT) {\n      int ev[4];\n#pragma unroll\n      for (int j = 0; j < 4; ++j) {\n        const int i = base + j * RT + tid;\n        ev[j] = i < n_routes ? ((__ldg(ids + i) - ls) & 255) : 255;\n      }\n#pragma unroll\n      for (int j = 0; j < 4; ++j) {\n        const int i = base + j * RT + tid, e = ev[j];\n        const bool loc = e < NLOCAL;\n        const unsigned peers = __match_any_sync(0xffffffffu, loc ? e : -1);\n        const int leader = __ffs(peers) - 1, below = __popc(peers & ((1u << lane) - 1u));\n        int b = 0;\n        if (loc && lane == leader) b = atomicAdd(&s_cnt[e], __popc(peers));\n        b = __shfl_sync(0xffffffffu, b, leader);\n        if (i < n_routes) {\n          local_out[i] = e;\n          rank_out[i] = loc ? b + below : -1;\n        }\n      }\n    }\n  }\n  __syncthreads();\n  if (warp == 0) {\n    const int e = lane, c = s_cnt[e];\n    counts[e] = c;\n    int nb = 0, ns = 0, cw = 0;\n    for (int r = c; r > 0;) {\n      const int w = s_ftab[r], nt = min(w, r);\n      r -= nt;\n      cw += w;\n      if (w >= big_w) ++nb; else ++ns;\n    }\n    // Columns (and y rows) are expert-contiguous, tiles in walk order: route rank r of expert e is column seg[e] + r.\n    int rs = cw, ts = nb + ns;\n#pragma unroll\n    for (int off = 1; off < 32; off <<= 1) {\n      const int r2 = __shfl_up_sync(0xffffffffu, rs, off), t2 = __shfl_up_sync(0xffffffffu, ts, off);\n      if (lane >= off) { rs += r2; ts += t2; }\n    }\n    const int seg_e = rs - cw, tco = ts - nb - ns;\n    seg[e] = seg_e;\n    if (lane == 31) { seg[32] = rs; s_cols = rs; }\n    int pos = 0;\n    for (int j = 0; j < NLOCAL; ++j) {\n      const int cj = __shfl_sync(0xffffffffu, c, j);\n      pos += (cj > c || (cj == c && j < lane)) ? 1 : 0;\n    }\n    s_nb[pos] = nb;\n    s_ns[pos] = ns;\n    __syncwarp();\n    const int nbp = s_nb[lane], nsp = s_ns[lane];\n    int ib = nbp, is = nsp;\n#pragma unroll\n    for (int off = 1; off < 32; off <<= 1) {\n      const int b2 = __shfl_up_sync(0xffffffffu, ib, off), s2 = __shfl_up_sync(0xffffffffu, is, off);\n      if (lane >= off) { ib += b2; is += s2; }\n    }\n    const int NB = __shfl_sync(0xffffffffu, ib, 31), NS = __shfl_sync(0xffffffffu, is, 31);\n    const unsigned multi = __ballot_sync(0xffffffffu, nb + ns > 1);\n    if (lane == 0) ctr[2] = multi;\n    s_bb[lane] = ib - nbp;\n    s_sb[lane] = NB + is - nsp;\n    s_u1b[lane] = RB1 * (ib - nbp);\n    s_u2b[lane] = RB2 * (ib - nbp);\n    s_u1s[lane] = RB1 * (is - nsp);\n    s_u2s[lane] = RB2 * (is - nsp);\n    if (lane == 0) {\n      s_NB = NB;\n      s_ntiles = NB + NS < MAXTILES ? NB + NS : MAXTILES;\n    }\n    __syncwarp();\n    int bi = s_bb[pos], si = s_sb[pos], off = 0, k = 0;\n    for (int r = c; r > 0; ++k) {\n      const int w = s_ftab[r], nt = min(w, r);\n      const int idx = w >= big_w ? bi++ : si++;\n      if (idx < MAXTILES && tco + k < MAXTILES) {\n        t_n[idx] = w;\n        t_ntok[idx] = nt;\n        s_co_cb[tco + k] = seg_e + off;\n        s_co_t[tco + k] = idx;\n        reinterpret_cast<int4*>(tiles + idx * 8)[0] = make_int4(e, w, nt, seg_e + off);\n        tiles[idx * 8 + 4] = seg_e + off;\n      }\n      off += w;\n      r -= nt;\n    }\n    if (lane == 0) {\n      hdr[0] = s_ntiles;\n      const int nu0 = s_ntiles * (RB1 + RB2);\n      const int ns = PH_X1KS ? min(min(fill_x >> 8, RB2 * (s_ntiles - s_NB)), MAXTILES * 48 - nu0) : 0;\n      hdr[1] = nu0 + ns;\n      hdr[3] = nu0 - ns;  // X1KS: units from here are K halves, A then B of each split unit\n    }\n    if (lane == 31) hdr[2] = rs;\n  }\n  __syncthreads();\n  const int ntiles = s_ntiles;\n  // colinfo.x: stage 2 (fill_x), the xp row of the column\'s route, which is the column itself; stage 3, the token,\n  // written by norm_x1_kernel. Padding columns keep -1.\n  for (int col = tid; col < s_cols; col += RT) {\n    const int co = find_le(s_co_cb, ntiles, col), t = s_co_t[co], i = col - s_co_cb[co];\n    colinfo[col] = make_int2(fill && i < t_ntok[t] ? col : -1, (t_n[t] >> 3) | (i << 8));\n  }\n  for (int t = tid; t < ntiles; t += RT) ready1[t] = 0u;\n  const int nu0 = ntiles * (RB1 + RB2);\n  const int ks0 = PH_X1KS ? nu0 - min(min(fill_x >> 8, RB2 * (ntiles - s_NB)), MAXTILES * 48 - nu0) : nu0;\n  for (int j = tid; j < nu0 - ks0; j += RT) ready1[MAXTILES + j] = 0u;\n  // A GEMM2 unit at or after ks0 is written twice (its two K halves); the scheduler tells the halves apart.\n  auto put2 = [&](int idx, int v) {\n    if (idx < ks0) {\n      units[idx] = v;\n    } else {\n      units[ks0 + 2 * (idx - ks0)] = v;\n      units[ks0 + 2 * (idx - ks0) + 1] = v;\n    }\n  };\n  const int NB = s_NB, NS = ntiles - NB;\n  const int o1s = RB1 * NB, o2b = RB1 * ntiles, o2s = o2b + RB2 * NB;\n  auto g1b = [&](int u) { const int p = find_le(s_u1b, NLOCAL, u), i = u - s_u1b[p], nt = s_nb[p]; return ((i / nt) << 16) | (s_bb[p] + i % nt); };\n  auto g1s = [&](int u) { const int p = find_le(s_u1s, NLOCAL, u), i = u - s_u1s[p], nt = s_ns[p]; return ((i / nt) << 16) | (s_sb[p] + i % nt); };\n  auto g2b = [&](int u) { const int p = find_le(s_u2b, NLOCAL, u), i = u - s_u2b[p], nt = s_nb[p]; return (1 << 30) | ((i / nt) << 16) | (s_bb[p] + i % nt); };\n  auto g2s = [&](int u) { const int p = find_le(s_u2s, NLOCAL, u), i = u - s_u2s[p], nt = s_ns[p]; return (1 << 30) | ((i / nt) << 16) | (s_sb[p] + i % nt); };\n  // Interleave lists A (at most L - S) and B (S) over L positions: position u holds B[c1 - 1] when c1 = floor((u + 1) S / L)\n  // grows there, else A[u - c1].\n  auto merged = [&](int u, int L, int S, bool& from_b) {\n    const int c1 = static_cast<int>(static_cast<long long>(u + 1) * S / L), c0 = static_cast<int>(static_cast<long long>(u) * S / L);\n    from_b = c1 > c0;\n    return from_b ? c1 - 1 : u - c1;\n  };\n  if (PH_X1ORD == 1 || PH_X1ORD == 3) {\n    // 3: only the first PH_X1ORDF quarters of the small GEMM1 units are interleaved; the rest stay last.\n    const int Sm = PH_X1ORD == 1 ? RB1 * NS : RB1 * NS * PH_X1ORDF / 4, L = RB1 * NB + Sm;\n    for (int u = tid; u < RB1 * ntiles; u += RT) {\n      bool small = true;\n      const int k = u < L ? merged(u, L, Sm, small) : Sm + u - L;\n      units[u] = small ? g1s(k) : g1b(k);\n    }\n  } else {\n    for (int u = tid; u < RB1 * NB; u += RT) units[u] = g1b(u);\n  }\n  if (PH_X1ORD == 2) {\n    for (int u = tid; u < RB1 * NS + RB2 * NB; u += RT) {\n      bool g2;\n      const int k = merged(u, RB1 * NS + RB2 * NB, RB2 * NB, g2);\n      units[o1s + u] = g2 ? g2b(k) : g1s(k);\n    }\n  } else {\n    if (PH_X1ORD == 0)\n      for (int u = tid; u < RB1 * NS; u += RT) units[o1s + u] = g1s(u);\n    for (int u = tid; u < RB2 * NB; u += RT) put2(o2b + u, g2b(u));\n  }\n  for (int u = tid; u < RB2 * NS; u += RT) put2(o2s + u, g2s(u));\n  __syncthreads();\n  const int nu = 2 * nu0 - ks0;\n  for (int u = tid; u < FIRSTMAX; u += RT) {\n    int d[8] = {-1, 0, 0, 0, 0, 0, 0, 0};\n    if (u < nu) {\n      const int wv = units[u], tile = wv & 0xFFFF;\n      d[0] = wv >> 30; d[1] = (wv >> 16) & 0x3FFF; d[2] = tile;\n      d[3] = tiles[tile * 8]; d[4] = tiles[tile * 8 + 1]; d[5] = tiles[tile * 8 + 2]; d[6] = tiles[tile * 8 + 3];\n      d[7] = tiles[tile * 8 + 4];\n      if (PH_X1KS && u >= ks0) d[0] |= ((1 + ((u - ks0) & 1)) << 1) | (((u - ks0) >> 1) << 3);\n    }\n    int4* fr = reinterpret_cast<int4*>(units + FIRST_OFF + u * 8);\n    fr[0] = make_int4(d[0], d[1], d[2], d[3]);\n    fr[1] = make_int4(d[4], d[5], d[6], d[7]);\n  }\n}\n\n// x rows (candD\'s permuted xp) into the token tiles: one task is 64 K of one column (128 B in, 8 x 16 B out).\n// Of 32 consecutive tasks, lanes take 8 neighbouring columns of one 8-column group and 4 K spans, so each warp\n// store writes four whole 128 B lines of the tile layout (Track G\'s gather).\n__device__ __forceinline__ void gather_task(const __nv_bfloat16* xp, const int2* colinfo, uint8_t* xg, int task) {\n  const int r = task & 511, col = ((task >> 9) << 3) + (r & 7), sp = ((r >> 5) << 2) + ((r >> 3) & 3);\n  const int2 info = __ldg(colinfo + col);\n  const int xrow = info.x, n = (info.y & 0xFF) * 8, i = info.y >> 8;\n  uint32_t wv[32];\n  if (xrow >= 0) {\n    const uint4* src = reinterpret_cast<const uint4*>(xp + static_cast<size_t>(xrow) * HD + sp * 64);\n#pragma unroll\n    for (int j = 0; j < 8; ++j) {\n      const uint4 v = __ldg(src + j);\n      wv[4 * j] = v.x; wv[4 * j + 1] = v.y; wv[4 * j + 2] = v.z; wv[4 * j + 3] = v.w;\n    }\n  } else {\n#pragma unroll\n    for (int j = 0; j < 32; ++j) wv[j] = 0u;\n  }\n  uint8_t* dst = xg + static_cast<size_t>(col - i) * 8192 + tile_offset(n, i, sp * 64);\n#pragma unroll\n  for (int kk = 0; kk < 4; ++kk)\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n      *reinterpret_cast<uint4*>(dst + kk * 32 * n + h * 16 * n) =\n          make_uint4(wv[2 * kk + h], wv[8 + 2 * kk + h], wv[16 + 2 * kk + h], wv[24 + 2 * kk + h]);\n}\n\n// ---------------------------------------------------------------------------------------\n// Consumer: the 32 stages (8 laps of the ring) of one unit for a piece of N columns. Consumer warpgroup c owns the\n// stage\'s m64 block c: thread (warp w, lane g q) holds rows 64 c + 16 w + {g, g + 8} (GEMM1: gate and up of one\n// feature). Per stage it reads two uint4 of codes and one uint32 of scales. A unit starts at slot 0 with parity 0\n// (every unit is whole laps), and the slot of a stage is released once its last wgmma group is complete.\n// ---------------------------------------------------------------------------------------\nconstexpr uint32_t OFF_TRING = WS * WCHUNK;\nconstexpr uint32_t OFF_FULL = OFF_TRING + WS * TSLOT;\nconstexpr uint32_t OFF_EMPTY = OFF_FULL + 8 * WS;\nstatic_assert(offsetof(Smem, tring) == OFF_TRING && offsetof(Smem, full) == OFF_FULL && offsetof(Smem, empty) == OFF_EMPTY,\n              "the consumers address the ring by these offsets");\n\n// The K stages of a unit: all 32, or for a split GEMM2 unit (kind 1 | half << 1 | pair << 3) half A\'s first 16 and\n// half B\'s last 16.\n__device__ __forceinline__ int unit_k0(int kind) { return ((kind >> 1) & 3) == 2 ? NKS / 2 : 0; }\n__device__ __forceinline__ int unit_nks(int kind) { return (kind >> 1) & 3 ? NKS / 2 : NKS; }\n\ntemplate <int N, int KG, int AP>\n__device__ __forceinline__ void run_stages(Smem& S, uint32_t sbase, float (&acc)[MB][N / 2], int c, int twg, int lane, uint32_t bias,\n                                           uint32_t& rk, uint32_t& last, long long& twait, bool& failed, int nks, long long& thead) {\n  constexpr int GPS = 8 / KG;  // wgmma groups per stage\n  static_assert(AP >= 2 && AP - 2 < GPS, "the release point must be inside the stage");\n  static_assert(GPS % AP == 0, "the buffer index must repeat every stage");\n  const uint32_t tcode = sbase + static_cast<uint32_t>(c * MB * 2 * 128 + twg) * 16u;\n  const uint32_t tscale = sbase + CODE_BYTES + static_cast<uint32_t>(c * MB * 128 + twg) * 4u;\n#if PH_X1TMA\n  const uint64_t dbase = make_desc_sw128(sbase + OFF_TRING);\n#else\n  const uint64_t dbase = make_desc(sbase + OFF_TRING, 16 * N, 128);\n#endif\n  uint32_t A[AP][MB][KG][4];\n#pragma unroll 1\n  for (int ks = 0; ks < nks; ++ks) {\n    const uint32_t slot = rk & 0xFFFFu;\n    const long long tw0 = clk();\n    if (!failed) failed = !wait_u32(sbase + OFF_FULL + 8 * slot, (rk >> 16) & 1u);\n    twait += clk() - tw0;\n    if (PH_STAMPS && ks < 4) thead += clk() - tw0;\n#if PH_STAMPS && (PH_ST4 & 1)\n    // Round 4: for stages the consumer waited on, when the later of the two copies was issued and how long it took.\n    // The weight warp does the accounting when it reuses the slot (producer_weights).\n    if (c == 0 && twg == 0) {\n      S.st_wst[slot] = static_cast<int32_t>(tw0);\n      S.st_done[slot] = static_cast<int32_t>(clock64());\n    }\n#endif\n    // NOTE: all of the stage\'s codes load before its first wgmma: the wgmma asm clobbers memory, so a load\n    // written after one stays after it and its latency lands on every group.\n    const uint32_t wo = slot * static_cast<uint32_t>(WCHUNK);\n    uint32_t cw[MB][8], s0[MB], s1[MB];\n#pragma unroll\n    for (int m = 0; m < MB; ++m) {\n      const uint4 v0 = lds128(tcode + wo + m * 4096), v1 = lds128(tcode + wo + m * 4096 + 2048);\n      cw[m][0] = v0.x; cw[m][1] = v0.y; cw[m][2] = v0.z; cw[m][3] = v0.w;\n      cw[m][4] = v1.x; cw[m][5] = v1.y; cw[m][6] = v1.z; cw[m][7] = v1.w;\n      lean_scales(lds32(tscale + wo + m * 512), bias, s0[m], s1[m]);\n    }\n    const uint64_t dslot = dbase + static_cast<uint64_t>((slot * static_cast<uint32_t>(TSLOT)) >> 4);\n#pragma unroll\n    for (int gi = 0; gi < GPS; ++gi) {\n      const int b = gi % AP;\n#pragma unroll\n      for (int m = 0; m < MB; ++m)\n#pragma unroll\n        for (int jj = 0; jj < KG; ++jj) {\n          const int kstep = gi * KG + jj;\n          dequant(cw[m][kstep], kstep < 4 ? s0[m] : s1[m], A[b][m][jj]);\n        }\n      wg_fence();\n#pragma unroll\n      for (int jj = 0; jj < KG; ++jj)\n#pragma unroll\n        for (int m = 0; m < MB; ++m)\n          wgmma_t<N>(acc[m], A[b][m][jj], dslot + static_cast<uint64_t>(koff<N>(gi * KG + jj)));\n      wg_commit();\n      wg_wait<AP - 1>();\n      // Every group of the previous stage is complete once at most AP - 1 are pending after group AP - 2.\n      if (gi == AP - 2 && lane == 0 && ks > 0) arrive_u32(sbase + OFF_EMPTY + 8 * last);\n    }\n    last = slot;\n    rk = ring_next<WS>(rk);\n  }\n}\n\n__device__ __forceinline__ float silu(float v) { return v / (1.0f + __expf(-v)); }\n\n// Lanes 4 apart hold rows g and g ^ 1 of the same two columns. One exchange gives the even-g lane\n// (row g, row g + 1) of column 2q and the odd-g lane (row g - 1, row g) of column 2q + 1, as one bf16x2 word.\n__device__ __forceinline__ uint32_t pair_rows(float c0, float c1, bool odd) {\n  const float other = __shfl_xor_sync(0xffffffffu, odd ? c0 : c1, 4);\n  const __nv_bfloat162 w = odd ? __floats2bfloat162_rn(other, c1) : __floats2bfloat162_rn(c0, other);\n  return *reinterpret_cast<const uint32_t*>(&w);\n}\n\n// GEMM1: acc value v of column group jn is column 8 jn + 2 q + (v & 1); v < 2 gate, v >= 2 up of feature\n// 128 rb + 32 c + 8 w + g.\ntemplate <int N>\n__device__ __forceinline__ void epilogue1(const Params& p, const int (&d)[8], float (&acc)[N / 2], int c, int w, int g, int q) {\n  const int rb = d[1], ex = d[3], ntok = d[5], tb = d[7];\n  const float gsc = __ldg(p.gs13 + ex);\n  uint8_t* t = p.inter + static_cast<size_t>(tb) * 8192;\n  const bool odd = g & 1;\n  const int f = 128 * rb + 32 * c + 8 * w + (g & ~1);\n#pragma unroll\n  for (int jn = 0; jn < N / 8; ++jn) {\n    const float h0 = silu(acc[4 * jn] * gsc) * (acc[4 * jn + 2] * gsc);\n    const float h1 = silu(acc[4 * jn + 1] * gsc) * (acc[4 * jn + 3] * gsc);\n    const uint32_t word = pair_rows(h0, h1, odd);\n    const int col = 8 * jn + 2 * q + (odd ? 1 : 0);\n    if (col < ntok) *reinterpret_cast<uint32_t*>(t + tile_offset(N, col, f)) = word;\n  }\n}\n__device__ __forceinline__ void epilogue1_done(const Params& p, const int (&d)[8], int ctid) {\n  const int tile = d[2];\n  // The generic stores are read by the GEMM2 bulk copies (async proxy) of other CTAs.\n  fence_proxy_async_global();\n  bar_consumers();\n  if (ctid == 0) red_release_add(p.ready1 + tile, 1u);\n}\n\n// GEMM2: y rows 256 rb + 64 c + 16 w + g (+ 8) of the piece\'s routes, times the expert\'s tensor scale.\ntemplate <int N>\n__device__ __forceinline__ void epilogue2(const Params& p, const int (&d)[8], float (&acc)[N / 2], int c, int w, int g, int q) {\n  const int rb = d[1], ex = d[3], ntok = d[5], xrow0 = d[6];\n  const float gsc = __ldg(p.gs2 + ex);\n  const bool odd = g & 1;\n  const int r0 = 256 * rb + 64 * c + 16 * w + g;\n#pragma unroll\n  for (int jn = 0; jn < N / 8; ++jn) {\n#pragma unroll\n    for (int rr = 0; rr < 2; ++rr) {\n      const uint32_t word = pair_rows(acc[4 * jn + 2 * rr] * gsc, acc[4 * jn + 2 * rr + 1] * gsc, odd);\n      const int col = 8 * jn + 2 * q + (odd ? 1 : 0);\n      const int row = r0 + 8 * rr - (odd ? 1 : 0);\n      if (col < ntok) *reinterpret_cast<uint32_t*>(p.y + static_cast<size_t>(xrow0 + col) * HD + row) = word;\n    }\n  }\n}\n\n__device__ __forceinline__ float silu_fast(float v) { return __fdividef(v, 1.0f + __expf(-v)); }\n__device__ __forceinline__ uint32_t pack2(float a, float b) {\n  const __nv_bfloat162 w = __floats2bfloat162_rn(a, b);\n  return *reinterpret_cast<const uint32_t*>(&w);\n}\n\n// X1 GEMM1: SwiGLU words into the staging area, in the B layout of one K stage (all N columns; padding columns hold\n// silu(0) * 0 = 0).\ntemplate <int N>\n__device__ __forceinline__ void epilogue1_stage(uint32_t stage, float gsc, float (&acc)[N / 2], int c, int w, int g, int q) {\n  const bool odd = g & 1;\n  const int f = 32 * c + 8 * w + (g & ~1);\n#pragma unroll\n  for (int jn = 0; jn < N / 8; ++jn) {\n    const float h0 = silu_fast(acc[4 * jn] * gsc) * (acc[4 * jn + 2] * gsc);\n    const float h1 = silu_fast(acc[4 * jn + 1] * gsc) * (acc[4 * jn + 3] * gsc);\n    const uint32_t word = pair_rows(h0, h1, odd);\n    const int col = 8 * jn + 2 * q + (odd ? 1 : 0);\n#if PH_X1TMA\n    sts32(stage + sw_offset(N, col, f), word);\n#else\n    sts32(stage + tile_offset(N, col, f), word);\n#endif\n  }\n}\n\n// X1 round 3 (PH_X1E1): both m blocks per call: odd-g lanes store m 1 first, so a warp store covers words q and q + 2\n// of each chunk (2-way bank conflicts instead of 4-way). Column 8 jn + c0 of the SW128 stage sits 1024 jn bytes after\n// column c0. SiLU in FP32 with ex2 and rcp, as SGLang\'s fast-math silu_and_mul.\n__device__ __forceinline__ float swiglu_half(float gate, float up, float scale) {\n  return silu_fast(gate * scale) * (up * scale);\n}\ntemplate <int N>\n__device__ __forceinline__ void epilogue1_stage2(uint32_t stage, float gsc, float (&acc)[MB][N / 2], int c, int w, int g, int q) {\n  static_assert(MB == 2 && (PH_X1TMA || N < 0), "the SW128 staging of two m blocks");\n  const bool odd = g & 1;\n  const int col = 2 * q + (odd ? 1 : 0), f = 8 * w + (g & ~1);\n  const uint32_t a0 = stage + sw_offset(N, col, 32 * (MB * c) + f), a1 = stage + sw_offset(N, col, 32 * (MB * c + 1) + f);\n  const uint32_t first = odd ? a1 : a0, second = odd ? a0 : a1;\n#pragma unroll\n  for (int jn = 0; jn < N / 8; ++jn) {\n    uint32_t wd[MB];\n#pragma unroll\n    for (int m = 0; m < MB; ++m)\n      wd[m] = pair_rows(swiglu_half(acc[m][4 * jn], acc[m][4 * jn + 2], gsc),\n                        swiglu_half(acc[m][4 * jn + 1], acc[m][4 * jn + 3], gsc), odd);\n    sts32(first + 1024u * jn, odd ? wd[1] : wd[0]);\n    sts32(second + 1024u * jn, odd ? wd[0] : wd[1]);\n  }\n}\n\n// X1 GEMM2: route row (xrow0 + col), its 256-row block rb permuted so that thread (c, w, g) owns 4 neighbouring\n// values (m, rr) at 128 c + 32 w + 4 g + 2 m + rr for row 64 (2 c + m) + 16 w + g + 8 rr.\ntemplate <int N>\n__device__ __forceinline__ void epilogue2_perm(const Params& p, const int (&d)[8], float (&acc)[MB][N / 2], int c, int w, int g, int q) {\n  static_assert(MB == 2, "the permuted y layout assumes 2 m64 blocks per consumer warpgroup");\n  const int rb = d[1], ex = d[3], ntok = d[5], xrow0 = d[6];\n  const float gsc = __ldg(p.gs2 + ex);\n  __nv_bfloat16* base = p.y + static_cast<size_t>(xrow0) * HD + 256 * rb + 128 * c + 32 * w + 4 * g;\n#pragma unroll\n  for (int jn = 0; jn < N / 8; ++jn) {\n#pragma unroll\n    for (int v = 0; v < 2; ++v) {\n      const int col = 8 * jn + 2 * q + v;\n      const uint2 word = make_uint2(pack2(acc[0][4 * jn + v] * gsc, acc[0][4 * jn + 2 + v] * gsc),\n                                    pack2(acc[1][4 * jn + v] * gsc, acc[1][4 * jn + 2 + v] * gsc));\n      if (col < ntok) *reinterpret_cast<uint2*>(base + static_cast<size_t>(col) * HD) = word;\n    }\n  }\n}\n\n// X1 GEMM1 hand-off to the store warp: entry seq & 1 of a 2-deep queue (seq counts this thread\'s posts).\n__device__ __noinline__ void epi_post(Smem& S, int& seq, int tile, int tb, int rb, int nslot, bool& failed) {\n  const int n = seq, e = n & 1;\n  if (n >= 2 && !failed) failed = !mbar_wait_hot(&S.epi_empty[e], ((n >> 1) - 1) & 1);\n  volatile int* q = S.epi_q[e];\n  q[0] = tile; q[1] = tb; q[2] = rb; q[3] = nslot;\n  mbar_arrive(&S.epi_full[e]);\n  seq = n + 1;\n}\n\n// Warp 3 of the producer warpgroup: bulk-stores each staged GEMM1 output, frees its ring slot once read, and\n// releases the tile\'s ready1 count once the store has landed.\n__device__ void epi_store_warp(Smem& S, const Params& p, int lane) {\n  if (lane != 0) return;\n  const uint32_t sbase = smem_u32(&S);\n  for (int n = 0;; ++n) {\n    const int e = n & 1;\n    mbar_wait(&S.epi_full[e], (n >> 1) & 1, 6u);\n    volatile int* q = S.epi_q[e];\n    const int tile = q[0], tb = q[1], rb = q[2], ns = q[3];\n    if (tile < 0) break;\n    const int n_cols = ns & 0xFFFF;\n    const uint32_t slot = static_cast<uint32_t>(ns) >> 16;\n    bulk_s2g(p.inter + static_cast<size_t>(tb) * 8192 + static_cast<size_t>(rb) * 256 * n_cols,\n             sbase + OFF_TRING + slot * static_cast<uint32_t>(TSLOT), 256u * n_cols);\n    bulk_commit();\n    bulk_wait_read0();\n    arrive_count(sbase + OFF_EMPTY + 8 * slot, NCONS / 32);\n    mbar_arrive(&S.epi_empty[e]);\n    bulk_wait0();\n    fence_proxy_async_global();\n    red_release_add(p.ready1 + tile, 1u);\n  }\n}\n\ntemplate <int N>\n__device__ UNIT_INLINE void unit_body(Smem& S, const Params& p, const int (&d)[8], long long (&ts)[12], uint32_t& rk, bool& failed) {\n  const int ctid = static_cast<int>(threadIdx.x) - CBASE, lane = ctid & 31;\n  const int c = ctid >> 7, twg = ctid & 127, w = (ctid >> 5) & 3, g = lane >> 2, q = lane & 3;\n  float acc[MB][N / 2];\n#pragma unroll\n  for (int m = 0; m < MB; ++m) {\n#pragma unroll\n    for (int i = 0; i < N / 2; ++i) acc[m][i] = 0.f;\n    fence_regs(acc[m]);\n  }\n  const long long t0 = clk();\n  long long twait = 0, thead = 0;\n  uint32_t last = 0;\n  const uint32_t sbase = smem_u32(&S);\n  run_stages<N, kg_for(N), ap_for(N)>(S, sbase, acc, c, twg, lane, p.sbias, rk, last, twait, failed, unit_nks(d[0]), thead);\n  wg_wait<0>();\n#pragma unroll\n  for (int m = 0; m < MB; ++m) fence_regs(acc[m]);\n#if PH_X1EPI\n  const long long t1 = clk();\n  if (d[0] == 0) {\n    // The other warpgroup\'s wgmma may still read this slot: both finish before the staging writes.\n    bar_consumers();\n    const uint32_t stage = sbase + OFF_TRING + last * static_cast<uint32_t>(TSLOT);\n    const float gsc = __ldg(p.gs13 + d[3]);\n#if PH_X1E1\n    epilogue1_stage2<N>(stage, gsc, acc, c, w, g, q);\n#else\n#pragma unroll\n    for (int m = 0; m < MB; ++m) epilogue1_stage<N>(stage, gsc, acc[m], MB * c + m, w, g, q);\n#endif\n    fence_proxy_async_shared();\n#if PH_X1EPI == 3\n    // The store warp (warp 3) writes the staged stage out, frees the slot and releases ready1.\n    __syncwarp();\n    if (lane == 0) arrive_u32(smem_u32(&S.staged));\n#else\n    bar_consumers();\n#endif\n    // PH_X1EPI 2: the consumer loop hands the staged output to the store warp (epi_post), which frees the slot.\n    if (PH_X1EPI == 1 && ctid == 0) {\n      bulk_s2g(p.inter + static_cast<size_t>(d[7]) * 8192 + static_cast<size_t>(d[1]) * 256 * N, stage, 256u * N);\n      bulk_commit();\n      bulk_wait_read0();\n      arrive_count(sbase + OFF_EMPTY + 8 * last, NCONS / 32);\n      bulk_wait0();\n      fence_proxy_async_global();\n      red_release_add(p.ready1 + d[2], 1u);\n    }\n  } else {\n    if (lane == 0) arrive_u32(sbase + OFF_EMPTY + 8 * last);\n#if PH_X1KS\n    // Only GEMM2 units of small tiles (N <= 48) are split, so the wide bodies keep their registers.\n    const int half = N <= 48 ? (d[0] >> 1) & 3 : 0;\n    if (N <= 48 && half) {\n      // Each half writes its FP32 partial to its own slot of p.xg (unused by the TMA build) and counts in; the half\n      // that counts in second adds the other\'s partial (a + b, the same sum in either order) and runs the epilogue.\n      const int pair = d[0] >> 3;\n      float4* base = reinterpret_cast<float4*>(p.xg) + static_cast<size_t>(pair) * 2 * (MB * NMAX / 8) * NCONS + ctid;\n      float4* mine = base + (half - 1) * (MB * NMAX / 8) * NCONS;\n      const float4* other = base + (2 - half) * (MB * NMAX / 8) * NCONS;\n#pragma unroll\n      for (int m = 0; m < MB; ++m)\n#pragma unroll\n        for (int i = 0; i < N / 8; ++i)\n          mine[(m * N / 8 + i) * NCONS] = make_float4(acc[m][4 * i], acc[m][4 * i + 1], acc[m][4 * i + 2], acc[m][4 * i + 3]);\n      bar_consumers();\n      if (ctid == 0) {\n        __threadfence();\n        S.ks_old = static_cast<int>(atomicAdd(p.ready1 + MAXTILES + pair, 1u));\n        __threadfence();\n      }\n      bar_consumers();\n      if (S.ks_old == 1) {\n#pragma unroll\n        for (int m = 0; m < MB; ++m)\n#pragma unroll\n          for (int i = 0; i < N / 8; ++i) {\n            const float4 v = __ldcg(other + (m * N / 8 + i) * NCONS);\n            acc[m][4 * i] += v.x; acc[m][4 * i + 1] += v.y; acc[m][4 * i + 2] += v.z; acc[m][4 * i + 3] += v.w;\n          }\n        epilogue2_perm<N>(p, d, acc, c, w, g, q);\n      }\n      bar_consumers();\n    } else {\n      epilogue2_perm<N>(p, d, acc, c, w, g, q);\n    }\n#else\n    epilogue2_perm<N>(p, d, acc, c, w, g, q);\n#endif\n  }\n  ts[6] += d[0] ? clk() - t1 : 0;\n#else\n  if (lane == 0) arrive_u32(sbase + OFF_EMPTY + 8 * last);\n  const long long t1 = clk();\n  if (d[0] == 0) {\n#pragma unroll\n    for (int m = 0; m < MB; ++m) epilogue1<N>(p, d, acc[m], MB * c + m, w, g, q);\n    epilogue1_done(p, d, ctid);\n  } else {\n#pragma unroll\n    for (int m = 0; m < MB; ++m) epilogue2<N>(p, d, acc[m], MB * c + m, w, g, q);\n  }\n#endif\n  const long long t2 = clk();\n  ts[0] += twait;\n  ts[1] += t1 - t0 - twait;\n  ts[2] += t2 - t1;\n  ts[4] += 1;\n  ts[5] += d[0] != 0;\n  // stamps only: GEMM1 full-wait and compute, small-unit (N <= 48) full-wait and compute\n  ts[7] += d[0] == 0 ? twait : 0;\n  ts[8] += d[0] == 0 ? t1 - t0 - twait : 0;\n  ts[9] += N <= 48 ? twait : 0;\n  ts[10] += N <= 48 ? t1 - t0 - twait : 0;\n  ts[11] += thead;\n}\n\n__device__ __forceinline__ void unit_work(Smem& S, const Params& p, const int (&d)[8], long long (&ts)[12], uint32_t& rk, bool& failed) {\n  switch (d[4] >> 3) {\n//@DISPATCH@\n    default: break;\n  }\n}\n// ---------------------------------------------------------------------------------------\n// The unit FIFO\n// ---------------------------------------------------------------------------------------\n__device__ __forceinline__ void uq_read(Smem& S, int i, int (&d)[8], bool& failed) {\n  const int slot = i % UQ;\n  if (!failed) failed = !mbar_wait_hot(&S.uq_full[slot], (i / UQ) & 1);\n#pragma unroll\n  for (int j = 0; j < 8; ++j) d[j] = *reinterpret_cast<volatile int*>(&S.uq[slot][j]);\n}\n__device__ __forceinline__ void uq_done(Smem& S, int i) { mbar_arrive(&S.uq_empty[i % UQ]); }\n\n__device__ __forceinline__ bool first_rec(const Params& p, int i, int (&d)[8]) {\n  if (!PH_X1FIRST || i != 0 || blockIdx.x >= FIRSTMAX) return false;\n  const int4* fr = reinterpret_cast<const int4*>(p.units + FIRST_OFF + blockIdx.x * 8);\n  const int4 a = __ldg(fr), b = __ldg(fr + 1);\n  d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w; d[4] = b.x; d[5] = b.y; d[6] = b.z; d[7] = b.w;\n  return true;\n}\n// Unit i for a producer warp: unit 0 straight from its record (the FIFO slot is still released).\n__device__ __forceinline__ void uq_read_first(Smem& S, const Params& p, int i, int lane, int (&d)[8]);\n__device__ __forceinline__ void uq_read_warp(Smem& S, int i, int lane, int (&d)[8]) {\n  bool failed = false;\n  if (lane == 0) {\n    uq_read(S, i, d, failed);\n    if (failed) hang_trap(2u);\n  }\n#pragma unroll\n  for (int j = 0; j < 8; ++j) d[j] = __shfl_sync(0xffffffffu, d[j], 0);\n  if (lane == 0) uq_done(S, i);\n}\n__device__ __forceinline__ void uq_read_first(Smem& S, const Params& p, int i, int lane, int (&d)[8]) {\n  if (PH_X1FIRST && i == 0 && blockIdx.x < FIRSTMAX) {\n    if (lane == 0) first_rec(p, i, d);\n#pragma unroll\n    for (int j = 0; j < 8; ++j) d[j] = __shfl_sync(0xffffffffu, d[j], 0);\n    if (lane == 0) uq_done(S, i);\n  } else {\n    uq_read_warp(S, i, lane, d);\n  }\n}\n\n__device__ void scheduler(Smem& S, const Params& p, int lane) {\n  if (lane != 0) return;\n  const int nu = __ldg(p.hdr + p.nu_idx);\n  const int ks0 = PH_X1KS ? __ldg(p.hdr + 3) : nu;\n  for (int i = 0;; ++i) {\n    const int slot = i % UQ;\n    // Claim unit i only once every reader has taken unit i - 1, so a CTA holds at most one unit it has not begun.\n    if (i > 0) mbar_wait(&S.uq_empty[(i - 1) % UQ], ((i - 1) / UQ) & 1, 3u);\n#if PH_X1CLAIM\n    if (i > 0) mbar_wait(&S.need, (i - 1) & 1, 9u);\n#endif\n    const int u = PH_X1FIRST && i == 0 ? static_cast<int>(blockIdx.x)\n                                       : static_cast<int>(atomicAdd(p.ctr, 1u)) + (PH_X1FIRST ? static_cast<int>(gridDim.x) : 0);\n    int d[8] = {-1, 0, 0, 0, 0, 0, 0, 0};\n    if (first_rec(p, i, d)) {\n    } else if (u < nu) {\n      const int wv = __ldg(p.units + u);\n      const int tile = wv & 0xFFFF;\n      const int4 t0 = __ldg(reinterpret_cast<const int4*>(p.tiles + tile * 8));\n      const int tb = __ldg(p.tiles + tile * 8 + 4);\n      d[0] = wv >> 30; d[1] = (wv >> 16) & 0x3FFF; d[2] = tile;\n      d[3] = t0.x; d[4] = t0.y; d[5] = t0.z; d[6] = t0.w; d[7] = tb;\n      if (PH_X1KS && u >= ks0) d[0] |= ((1 + ((u - ks0) & 1)) << 1) | (((u - ks0) >> 1) << 3);\n    }\n#pragma unroll\n    for (int j = 0; j < 8; ++j) S.uq[slot][j] = d[j];\n    mbar_arrive(&S.uq_full[slot]);\n    if (PH_STAMPS && (PH_ST4 & 4) && i == 0) { p.stamps[ST4 + blockIdx.x * 16 + 1] = gtimer(); p.stamps[ST4 + blockIdx.x * 16 + 13] = d[4] | (d[0] << 16); }\n    if (d[0] < 0) return;\n  }\n}\n\n__device__ __forceinline__ void wait_free(unsigned long long* empty, uint32_t k, int lane, long long& tw) {\n  const long long t0 = clk();\n  if (lane == 0) mbar_wait(&empty[k & 0xFFFFu], ((k >> 16) & 1u) ^ 1u, 4u);\n  __syncwarp();\n  tw += clk() - t0;\n}\n\n// X1EPI 3, warp 3 of the producer warpgroup: a reader of the unit FIFO. For each GEMM1 unit it waits until the\n// consumers have staged its SwiGLU output in the unit\'s last ring slot, bulk-stores it to inter, frees the slot once\n// read, and releases the tile\'s ready1 count once the store has landed. Units are whole laps of the ring.\n__device__ void store_warp(Smem& S, const Params& p, int lane) {\n  static_assert(PH_X1EPI != 3 || NKS % WS == 0, "a unit\'s last stage is always ring slot WS - 1");\n  const uint32_t sbase = smem_u32(&S);\n  const uint32_t last = WS - 1;\n  int n1 = 0;\n  for (int i = 0;; ++i) {\n    int d[8];\n    uq_read_warp(S, i, lane, d);\n    if (d[0] < 0) break;\n    if (d[0] != 0 || lane != 0) continue;\n    mbar_wait(&S.staged, n1 & 1, 8u);\n    ++n1;\n    bulk_s2g(p.inter + static_cast<size_t>(d[7]) * 8192 + static_cast<size_t>(d[1]) * 256 * d[4],\n             sbase + OFF_TRING + last * static_cast<uint32_t>(TSLOT), 256u * static_cast<unsigned>(d[4]));\n    bulk_commit();\n    bulk_wait_read0();\n    arrive_count(sbase + OFF_EMPTY + 8 * last, NCONS / 32);\n    bulk_wait0();\n    fence_proxy_async_global();\n    red_release_add(p.ready1 + d[2], 1u);\n  }\n}\n\n__device__ void producer_weights(Smem& S, const Params& p, int lane) {\n  uint32_t rk = 0;\n  long long tw = 0;\n  const uint64_t pol = PH_X1EF ? policy_evict_first() : 0ull;\n  const unsigned multi = PH_X1EF >= 2 ? __ldg(p.ctr + 2) : 0u;\n  for (int i = 0;; ++i) {\n    int d[8];\n    uq_read_first(S, p, i, lane, d);\n    if (d[0] < 0) break;\n    const uint8_t* src = d[0] == 0 ? p.w13 + static_cast<size_t>(d[3] * RB1 + d[1]) * NKS * WCHUNK\n                                   : p.w2 + static_cast<size_t>(d[3] * RB2 + d[1]) * NKS * WCHUNK;\n    // NOTE: this arrive expects the token tile\'s bytes too. The tile warp\'s copy may complete on the barrier\n    // first (tx-count goes negative), but the phase cannot complete before this arrive.\n    const unsigned bytes = WCHUNK + (PH_X1GATHER && d[0] == 0 ? 0u : 256u * static_cast<unsigned>(d[4]));\n    const int k0 = unit_k0(d[0]), k1 = k0 + unit_nks(d[0]);\n    const bool single = !((multi >> d[3]) & 1u);\n    const bool ef = PH_X1EF == 1 || (PH_X1EF == 2 && single) || (PH_X1EF == 3 && d[0] != 0) || (PH_X1EF == 4 && d[0] != 0 && single);\n#if PH_X1CLAIM\n    // Negative PH_X1CLAIM: the lead by width, about 1.5 us of the weight warp\'s issue time (the claim\'s latency); the\n    // consumers still hold 3 to 4 issued stages, so a CTA claims its next unit 3 to 5 us before it needs it.\n    const int lead = PH_X1CLAIM > 0 ? PH_X1CLAIM : d[4] <= 8 ? 3 : d[4] <= 32 ? 2 : d[4] <= 48 ? 1 : 0;\n    const int kneed = k1 - lead > k0 ? k1 - lead : k0;\n#endif\n    for (int ks = k0; ks < k1; ++ks, rk = ring_next<WS>(rk)) {\n      wait_free(S.empty, rk, lane, tw);\n      const int slot = static_cast<int>(rk & 0xFFFFu);\n#if PH_X1CLAIM\n      if (lane == 0 && ks == kneed) mbar_arrive(&S.need);\n#endif\n      if (lane == 0) {\n#if PH_STAMPS && (PH_ST4 & 2)\n        {\n          const int par = static_cast<int>(rk >> 16) & 1;\n          const int32_t done = S.st_done[slot], wst = S.st_wst[slot], wt = done - wst;\n          if (done != 0 && wt > 256) {\n            const int32_t iw = S.st_iw[par ^ 1][slot], it = S.st_it[par ^ 1][slot];\n            const int32_t il = it - iw > 0 ? it : iw;\n            int32_t* a = S.st_acc;\n            a[0] += 1; a[1] += wt; a[2] += done - il; a[3] += il - wst > 0 ? il - wst : 0;\n            a[4] += it - iw > 0 ? 1 : 0; a[5] += it - iw > 0 ? wt : 0;\n          }\n          S.st_iw[par][slot] = static_cast<int32_t>(clock64());\n        }\n        if (i == 0 && ks == k0) p.stamps[ST4 + blockIdx.x * 16 + 2] = gtimer();\n#endif\n        mbar_expect_tx(&S.full[slot], bytes);\n        if (PH_X1EF && ef) bulk_g2s_hint(S.wring + slot * WCHUNK, src + static_cast<size_t>(ks) * WCHUNK, WCHUNK, &S.full[slot], pol);\n        else bulk_g2s(S.wring + slot * WCHUNK, src + static_cast<size_t>(ks) * WCHUNK, WCHUNK, &S.full[slot]);\n      }\n    }\n#if PH_X1CLAIM\n    if (lane == 0 && kneed == k1) mbar_arrive(&S.need);\n#endif\n  }\n  if (PH_STAMPS && lane == 0) p.stamps[blockIdx.x * 24 + 7] = tw;\n#if PH_STAMPS\n  if (lane == 0)\n    for (int j = 0; j < 6; ++j) p.stamps[ST4 + blockIdx.x * 16 + 7 + j] = S.st_acc[j];\n#endif\n}\n\n__device__ void wait_count(const unsigned* c, unsigned target, int lane) {\n  if (lane == 0) {\n    if (ld_acquire(c) < target) {\n      const long long t0 = clock64();\n      while (ld_acquire(c) < target) {\n        if (clock64() - t0 > TIMEOUT_CLK) hang_trap(5u);\n        __nanosleep(64);\n      }\n    }\n    // The rows were written through the generic proxy; order that before this warp\'s bulk copies.\n    fence_proxy_async_global();\n  }\n  __syncwarp();\n}\n\n__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");\n}\n__device__ __forceinline__ void cp_async_arrive_noinc(unsigned long long* bar) {\n  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(bar)) : "memory");\n}\n\n// X1 stage 3: the 32 K stages of one GEMM1 unit\'s token tile (n columns from column tb), gathered from xn rows.\n// Chunk c (16 B, 8 K values) of a column\'s K stage is chunk c of its xn row\'s K stage (norm_x1_kernel\'s order), and\n// lands at c * 16 n + (col / 8) * 128 + (col % 8) * 16 of the slot. Padding columns (token -1) are zero-filled.\nconstexpr int GCOLS = (NMAX + 31) / 32;  // columns per lane\n__device__ __noinline__ void gather_unit(Smem& S, const Params& p, int n, int tb, int lane, uint32_t& rk, long long& tw) {\n  // The lane\'s columns\' token rows, loaded once per unit (-1: padding or no column, zero-filled).\n  int tok[GCOLS];\n#pragma unroll\n  for (int j = 0; j < GCOLS; ++j) {\n    const int col = lane + 32 * j;\n    tok[j] = col < n ? __ldg(&p.colinfo[tb + col].x) : -2;\n  }\n  for (int ks = 0; ks < NKS; ++ks, rk = ring_next<WS>(rk)) {\n    wait_free(S.empty, rk, lane, tw);\n    const uint32_t slot = rk & 0xFFFFu;\n    const uint32_t dst0 = smem_u32(S.tring) + slot * static_cast<uint32_t>(TSLOT);\n#pragma unroll\n    for (int j = 0; j < GCOLS; ++j) {\n      if (tok[j] == -2) continue;\n      const int col = lane + 32 * j;\n      const __nv_bfloat16* src = p.xp + static_cast<size_t>(tok[j] < 0 ? 0 : tok[j]) * HD + ks * 128;\n      const uint32_t dst = dst0 + static_cast<uint32_t>((col >> 3) * 128 + (col & 7) * 16);\n      const uint32_t bytes = tok[j] < 0 ? 0u : 16u;\n#pragma unroll\n      for (int c = 0; c < 16; ++c) cp_async16(dst + static_cast<uint32_t>(c * 16 * n), src + c * 8, bytes);\n    }\n    cp_async_arrive_noinc(&S.full[slot]);\n  }\n}\n\n#if PH_X1TMA\n__device__ __forceinline__ int tmap_index(int n) {\n  return n == 8 ? 0 : n == 16 ? 1 : n == 32 ? 2 : n == 48 ? 3 : n == 96 ? 4 : 5;\n}\n__device__ __forceinline__ void tma_2d(uint32_t dst, uint64_t map, int c0, int c1, uint32_t bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");\n}\n#endif\n\n__device__ void producer_tiles(Smem& S, const Params& p, int lane) {\n  uint32_t rk = 0;\n  long long tw = 0, tr2 = 0;\n  bool gathered = false;\n  for (int i = 0;; ++i) {\n    int d[8];\n    uq_read_first(S, p, i, lane, d);\n    // X1 (flags 4): the narrow kernel is a PDL secondary of the scatter, so the weight ring fills under the scatter.\n    // The token tiles are the scatter output: wait for it before the first tile load (always, so that every CTA\n    // waits and the grid never completes before the scatter does).\n    if (i == 0 && (p.flags & 4)) {\n      if (lane == 0) {\n        asm volatile("griddepcontrol.wait;" ::: "memory");\n        fence_proxy_async_global();\n      }\n      __syncwarp();\n    }\n    if (d[0] < 0) break;\n    const unsigned bbytes = 256u * static_cast<unsigned>(d[4]);\n    if (PH_X1GATHER && d[0] == 0) {\n      gather_unit(S, p, d[4], d[7], lane, rk, tw);\n      continue;\n    }\n#if PH_X1TMA\n    if (d[0] == 0) {\n      const uint64_t map = reinterpret_cast<uint64_t>(&p.tmap[tmap_index(d[4])]);\n      const uint32_t half = 128u * static_cast<uint32_t>(d[4]);\n      for (int ks = 0; ks < NKS; ++ks, rk = ring_next<WS>(rk)) {\n        wait_free(S.empty, rk, lane, tw);\n        const int slot = static_cast<int>(rk & 0xFFFFu);\n        if (lane == 0) {\n          const uint32_t dst = smem_u32(S.tring + slot * TSLOT), bar = smem_u32(&S.full[slot]);\n#if PH_STAMPS && (PH_ST4 & 2)\n          S.st_it[(rk >> 16) & 1][slot] = static_cast<int32_t>(clock64());\n          if (i == 0 && ks == 0) p.stamps[ST4 + blockIdx.x * 16 + 3] = gtimer();\n#endif\n          tma_2d(dst, map, ks * 128, d[7], bar);\n          tma_2d(dst + half, map, ks * 128 + 64, d[7], bar);\n        }\n      }\n      continue;\n    }\n#endif\n    const uint8_t* src = (d[0] == 0 ? p.xg : p.inter) + static_cast<size_t>(d[7]) * 8192;\n    const int k0 = unit_k0(d[0]), k1 = k0 + unit_nks(d[0]);\n    for (int ks = k0; ks < k1; ++ks, rk = ring_next<WS>(rk)) {\n      wait_free(S.empty, rk, lane, tw);\n      if (ks == k0 && d[0] != 0) {\n        const long long t0 = clk();\n        wait_count(p.ready1 + d[2], RB1, lane);\n        tr2 += clk() - t0;\n      } else if (!PH_SEPGATHER && ks == 0 && !gathered) {\n        wait_count(p.ctr + 1, gridDim.x, lane);\n        gathered = true;\n      }\n      const int slot = static_cast<int>(rk & 0xFFFFu);\n#if PH_STAMPS && (PH_ST4 & 2)\n      if (lane == 0) {\n        S.st_it[(rk >> 16) & 1][slot] = static_cast<int32_t>(clock64());\n        if (i == 0 && ks == k0) p.stamps[ST4 + blockIdx.x * 16 + 3] = gtimer();\n      }\n#endif\n      if (lane == 0) bulk_g2s(S.tring + slot * TSLOT, src + static_cast<size_t>(ks) * bbytes, bbytes, &S.full[slot]);\n      if (PH_X1GATHER) mbar_arrive(&S.full[slot]);\n    }\n  }\n  if (PH_STAMPS && lane == 0) {\n    p.stamps[blockIdx.x * 24 + 6] = tw;\n    p.stamps[blockIdx.x * 24 + 13] = tr2;\n  }\n}\n\n// The solo producer warp: the scheduler, the weight warp and the tile warp in one loop. It claims unit i only once\n// the consumers have taken unit i - 1, and issues the weight chunk and the token tile of each stage onto one barrier.\n__device__ void producer_solo(Smem& S, const Params& p, int lane) {\n  const int nu = __ldg(p.hdr + p.nu_idx);\n  uint32_t rk = 0;\n  long long tw = 0, tr2 = 0;\n  for (int i = 0;; ++i) {\n    const int slot = i % UQ;\n    int d[8] = {-1, 0, 0, 0, 0, 0, 0, 0};\n    if (lane == 0) {\n      if (i > 0) mbar_wait(&S.uq_empty[(i - 1) % UQ], ((i - 1) / UQ) & 1, 3u);\n      const int u = static_cast<int>(atomicAdd(p.ctr, 1u));\n      if (u < nu) {\n        const int wv = __ldg(p.units + u);\n        const int tile = wv & 0xFFFF;\n        const int4 t0 = __ldg(reinterpret_cast<const int4*>(p.tiles + tile * 8));\n        d[0] = wv >> 30; d[1] = (wv >> 16) & 0x3FFF; d[2] = tile;\n        d[3] = t0.x; d[4] = t0.y; d[5] = t0.z; d[6] = t0.w; d[7] = __ldg(p.tiles + tile * 8 + 4);\n      }\n#pragma unroll\n      for (int j = 0; j < 8; ++j) S.uq[slot][j] = d[j];\n      mbar_arrive(&S.uq_full[slot]);\n    }\n#pragma unroll\n    for (int j = 0; j < 8; ++j) d[j] = __shfl_sync(0xffffffffu, d[j], 0);\n    if (d[0] < 0) break;\n    const uint8_t* wsrc = d[0] == 0 ? p.w13 + static_cast<size_t>(d[3] * RB1 + d[1]) * NKS * WCHUNK\n                                    : p.w2 + static_cast<size_t>(d[3] * RB2 + d[1]) * NKS * WCHUNK;\n    const unsigned bbytes = 256u * static_cast<unsigned>(d[4]);\n    const uint8_t* tsrc = (d[0] == 0 ? p.xg : p.inter) + static_cast<size_t>(d[7]) * 8192;\n    for (int ks = 0; ks < NKS; ++ks, rk = ring_next<WS>(rk)) {\n      wait_free(S.empty, rk, lane, tw);\n      if (ks == 0 && d[0] == 1) {\n        const long long t0 = clk();\n        wait_count(p.ready1 + d[2], RB1, lane);\n        tr2 += clk() - t0;\n      }\n      const int s2 = static_cast<int>(rk & 0xFFFFu);\n      if (lane == 0) {\n        mbar_expect_tx(&S.full[s2], WCHUNK + bbytes);\n        bulk_g2s(S.wring + s2 * WCHUNK, wsrc + static_cast<size_t>(ks) * WCHUNK, WCHUNK, &S.full[s2]);\n        bulk_g2s(S.tring + s2 * TSLOT, tsrc + static_cast<size_t>(ks) * bbytes, bbytes, &S.full[s2]);\n      }\n    }\n  }\n  if (PH_STAMPS && lane == 0) {\n    p.stamps[blockIdx.x * 24 + 7] = tw;\n    p.stamps[blockIdx.x * 24 + 13] = tr2;\n  }\n}\n\nstatic_assert(!SOLO || PH_SEPGATHER, "the solo build gathers in its own kernel");\n// NOTE: the solo build does not pay. __launch_bounds__(160, 2) caps ptxas at 168 registers, which spills MB 4\n// and serializes its wgmma (C7512, also at 185 registers with widths 40 and 48). At __maxnreg__(200) only one CTA\n// fits per SM (run4: 272 us alone at T=753 against 133 for the default build).\n#if PH_CTAS == 2\n#define PH_NARROW_BOUNDS __maxnreg__(200)\n#else\n#define PH_NARROW_BOUNDS __launch_bounds__(NTHREADS, 1)\n#endif\n__global__ void PH_NARROW_BOUNDS narrow_kernel(const PH_GC Params p) {\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  Smem& S = *reinterpret_cast<Smem*>(smem_raw);\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const long long tk0 = clk();\n  if (PH_STAMPS && tid == 0) p.stamps[blockIdx.x * 24 + 10] = gtimer();\n  // X1 stage 1: the big-tile kernel lets the narrow kernel (launched with PDL) take SMs as its CTAs retire.\n  if ((p.flags & 1) && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  if (tid == 0) {\n    for (int s = 0; s < WS; ++s) { mbar_init(&S.full[s], PH_X1GATHER ? 33 : 1); mbar_init(&S.empty[s], NCONS / 32); }\n    for (int s = 0; s < UQ; ++s) { mbar_init(&S.uq_full[s], 1); mbar_init(&S.uq_empty[s], UQ_READERS); }\n    for (int s = 0; s < 2; ++s) { mbar_init(&S.epi_full[s], 1); mbar_init(&S.epi_empty[s], 1); }\n    mbar_init(&S.staged, NCONS / 32);\n#if PH_X1CLAIM\n    mbar_init(&S.need, 1);\n#endif\n#if PH_STAMPS\n    for (int s = 0; s < 8; ++s) S.st_acc[s] = 0;\n    for (int s = 0; s < WS; ++s) { S.st_iw[0][s] = S.st_iw[1][s] = S.st_it[0][s] = S.st_it[1][s] = 0; S.st_wst[s] = S.st_done[s] = 0; }\n    p.stamps[ST4 + blockIdx.x * 16] = gtimer();\n#endif\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n  }\n  __syncthreads();\n  if (SOLO && warp == NCONS / 32) {\n    producer_solo(S, p, lane);\n  } else if (!SOLO && warp < CBASE / 32) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(PH_PROD_REGS) : "memory");\n    if (warp == 0) producer_weights(S, p, lane);\n    else if (warp == 1) producer_tiles(S, p, lane);\n    else if (warp == 2) scheduler(S, p, lane);\n    else if (PH_X1EPI == 2 && warp == 3) epi_store_warp(S, p, lane);\n    else if (PH_X1EPI == 3 && warp == 3) store_warp(S, p, lane);\n  } else {\n    if (!SOLO) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(PH_CONS_REGS) : "memory");\n    if (!PH_SEPGATHER) {\n      // The consumers gather this CTA\'s share of the token tiles while the weight ring fills.\n      const int ct = tid - CBASE, G = gridDim.x, cta = blockIdx.x;\n      const int tasks = __ldg(p.hdr + 2) * 64;\n      const int t0 = static_cast<int>(static_cast<long long>(tasks >> 5) * cta / G) << 5;\n      const int t1 = static_cast<int>(static_cast<long long>(tasks >> 5) * (cta + 1) / G) << 5;\n      for (int task = t0 + ct; task < t1; task += NCONS) gather_task(p.xp, p.colinfo, p.xg, task);\n      // The generic stores are read by bulk copies (async proxy) of every CTA.\n      fence_proxy_async_global();\n      bar_consumers();\n      if (tid == CBASE) red_release_add(p.ctr + 1, 1u);\n    }\n    const long long tgather = clk() - tk0;\n    long long ts[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};\n    uint32_t rk = 0;\n    bool failed = false;\n    int epi_seq = 0;\n    for (int i = 0;; ++i) {\n      int d[8];\n      const long long tq = clk();\n      uq_read(S, i, d, failed);\n      ts[3] += clk() - tq;\n      uq_done(S, i);\n      if (d[0] < 0 || failed) break;\n      const unsigned long long tu0 = PH_STAMPS ? gtimer() : 0ull;\n      if (PH_STAMPS && tid == CBASE && i == 0) p.stamps[ST4 + blockIdx.x * 16 + 6] = tu0;\n      unit_work(S, p, d, ts, rk, failed);\n      if (PH_STAMPS && tid == CBASE && i == 0) p.stamps[ST4 + blockIdx.x * 16 + 5] = gtimer();\n      if (PH_STAMPS && tid == CBASE) {\n        if (i == 0) p.stamps[blockIdx.x * 24 + 5] = ts[0];\n        p.stamps[132 * 24 + blockIdx.x * 4] = tu0;\n        p.stamps[132 * 24 + blockIdx.x * 4 + 1] = (d[0] & 1) | (d[4] << 8) | (static_cast<long long>(i) << 20);\n      }\n      if (PH_X1EPI == 2 && d[0] == 0 && tid == CBASE) {\n        const uint32_t cur = rk & 0xFFFFu, last = cur == 0 ? WS - 1 : cur - 1;\n        epi_post(S, epi_seq, d[2], d[7], d[1], d[4] | static_cast<int>(last << 16), failed);\n      }\n    }\n    if (PH_X1EPI == 2 && tid == CBASE) epi_post(S, epi_seq, -1, 0, 0, 0, failed);\n    if (failed) hang_trap(1u);\n    if (PH_STAMPS && tid != CBASE && ((tid - CBASE) & 127) == 0) {\n      unsigned long long* st = p.stamps + blockIdx.x * 24;\n      const int c = (tid - CBASE) >> 7;\n      st[16 + c] = ts[0];\n      st[20 + c] = ts[1];\n    }\n    if (PH_STAMPS && tid == CBASE) {\n      unsigned long long* st = p.stamps + blockIdx.x * 24;\n      st[16] = ts[0];\n      st[20] = ts[1];\n      st[8] = tgather;\n      st[0] = ts[0]; st[1] = ts[1]; st[2] = ts[2]; st[3] = ts[3]; st[4] = ts[4]; st[12] = ts[5]; st[14] = ts[6];\n      st[15] = ts[7]; st[18] = ts[8]; st[19] = ts[9]; st[22] = ts[10]; st[23] = ts[11];\n      st[9] = clk() - tk0;\n      st[11] = gtimer();\n\n    }\n  }\n  // X1 stage 1: a PDL secondary that never waited could complete before its primary; wait so the next kernel in the\n  // stream sees both grids\' outputs.\n  if ((p.flags & 2) && tid == 0) asm volatile("griddepcontrol.wait;" ::: "memory");\n}\n\nconstexpr int GATHER_THREADS = 512;\n__global__ void __launch_bounds__(GATHER_THREADS) gather_kernel(const Params p) {\n  const int tasks = __ldg(p.hdr + 2) * 64;\n  for (int task = blockIdx.x * GATHER_THREADS + threadIdx.x; task < tasks; task += gridDim.x * GATHER_THREADS)\n    gather_task(p.xp, p.colinfo, p.xg, task);\n}\n\n// X1 combine: candD\'s combine (post-expert norm of each route\'s y row, weighted sum over the token\'s routes) on\n// y rows in the X1 GEMM2 layout. Position j of a row holds feature 256 (j >> 8) + 64 (2 c + m) + 16 w + g + 8 rr for\n// r = j & 255 = 128 c + 32 w + 4 g + 2 m + rr; scale is (1 + w_post) in that order. Thread i owns positions\n// 8 i .. 8 i + 7 and 2048 + 8 i .. 2048 + 8 i + 7.\nconstexpr int CMB_THREADS = 256;\n__device__ __forceinline__ int x1_feature(int j) {\n  const int r = j & 255, c = r >> 7, w = (r >> 5) & 3, g = (r >> 2) & 7, m = (r >> 1) & 1, rr = r & 1;\n  return (j - r) + 64 * (2 * c + m) + 16 * w + g + 8 * rr;\n}\n__device__ __forceinline__ void unpack8(uint4 a, float (&v)[8]) {\n  const uint32_t u[4] = {a.x, a.y, a.z, a.w};\n#pragma unroll\n  for (int i = 0; i < 4; ++i) {\n    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));\n    v[2 * i] = f.x;\n    v[2 * i + 1] = f.y;\n  }\n}\n// Thread i owns positions 8 i .. 8 i + 7 and 2048 + 8 i .. 2048 + 8 i + 7. Pass 1: each route\'s sum of squares;\n// pass 2: the weighted sum (the rows are re-read from L1 / L2).\n__global__ void __launch_bounds__(CMB_THREADS, 4) combine_x1_kernel(const __nv_bfloat16* y, const int* pos, const float* tw,\n                                                                    const float* scale, __nv_bfloat16* out, float eps) {\n  __shared__ float red[TOPK][CMB_THREADS / 32];\n  __shared__ __align__(16) __nv_bfloat16 o[HD];\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  float sc[16];\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    const float4 s0 = __ldg(reinterpret_cast<const float4*>(scale + h * 2048) + 2 * tid);\n    const float4 s1 = __ldg(reinterpret_cast<const float4*>(scale + h * 2048) + 2 * tid + 1);\n    sc[8 * h] = s0.x; sc[8 * h + 1] = s0.y; sc[8 * h + 2] = s0.z; sc[8 * h + 3] = s0.w;\n    sc[8 * h + 4] = s1.x; sc[8 * h + 5] = s1.y; sc[8 * h + 6] = s1.z; sc[8 * h + 7] = s1.w;\n  }\n#pragma unroll 4\n  for (int k = 0; k < TOPK; ++k) {\n    const int pk = __ldg(pos + t * TOPK + k);\n    float ss = 0.f;\n    if (pk >= 0) {\n      const uint4* row = reinterpret_cast<const uint4*>(y + static_cast<size_t>(pk) * HD);\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        float v[8];\n        unpack8(__ldg(row + h * 256 + tid), v);\n#pragma unroll\n        for (int i = 0; i < 8; ++i) { const float a = v[i] * sc[8 * h + i]; ss += a * a; }\n      }\n    }\n#pragma unroll\n    for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);\n    if (lane == 0) red[k][warp] = ss;\n  }\n  __syncthreads();\n  float acc[16];\n#pragma unroll\n  for (int i = 0; i < 16; ++i) acc[i] = 0.f;\n#pragma unroll 4\n  for (int k = 0; k < TOPK; ++k) {\n    const int pk = __ldg(pos + t * TOPK + k);\n    if (pk < 0) continue;\n    float ss = 0.f;\n#pragma unroll\n    for (int i = 0; i < CMB_THREADS / 32; ++i) ss += red[k][i];\n    const float f = __ldg(tw + t * TOPK + k) * rsqrtf(ss / HD + eps);\n    const uint4* row = reinterpret_cast<const uint4*>(y + static_cast<size_t>(pk) * HD);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      float v[8];\n      unpack8(__ldg(row + h * 256 + tid), v);\n#pragma unroll\n      for (int i = 0; i < 8; ++i) acc[8 * h + i] += v[i] * sc[8 * h + i] * f;\n    }\n  }\n#pragma unroll\n  for (int h = 0; h < 2; ++h)\n#pragma unroll\n    for (int i = 0; i < 8; ++i) o[x1_feature(h * 2048 + 8 * tid + i)] = __float2bfloat16_rn(acc[8 * h + i]);\n  __syncthreads();\n  reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * HD)[tid] = reinterpret_cast<const uint4*>(o)[tid];\n  reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * HD)[tid + 256] = reinterpret_cast<const uint4*>(o)[tid + 256];\n}\n\n// X1 stage 3: the pre-expert RMSNorm ((1 + w) folded, candD\'s rounding) of each token, written once per token in the\n// B layout\'s K order: chunk c = 2 (4 sp + kk) + h of K stage ks holds K = 128 ks + 64 sp + 16 q + 4 kk + 2 h + j at\n// 2 q + j. It also writes each local route\'s column (seg[e] + rank) into pos and the token into colinfo.x.\nconstexpr int NRM_THREADS = 256;\n__global__ void __launch_bounds__(NRM_THREADS, 4) norm_x1_kernel(const __nv_bfloat16* x, const float* w, const int* ids,\n                                                              const int* rank, const int* seg, int* pos, int* colinfo,\n                                                              __nv_bfloat16* xn, float eps, int prenorm) {\n  __shared__ float red[NRM_THREADS / 32];\n  __shared__ __align__(16) __nv_bfloat16 row[HD];\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  if (tid < TOPK) {\n    const int r = __ldg(rank + t * TOPK + tid);\n    int col = -1;\n    if (r >= 0) {\n      col = __ldg(seg + __ldg(ids + t * TOPK + tid)) + r;\n      colinfo[2 * col] = t;\n    }\n    pos[t * TOPK + tid] = col;\n  }\n  float v[16], ss = 0.f;\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    float f[8];\n    unpack8(__ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * HD + h * 2048) + tid), f);\n#pragma unroll\n    for (int i = 0; i < 8; ++i) { v[8 * h + i] = f[i]; ss += f[i] * f[i]; }\n  }\n  float rstd = 1.f;\n  if (prenorm) {\n#pragma unroll\n    for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);\n    if (lane == 0) red[warp] = ss;\n    __syncthreads();\n    ss = 0.f;\n#pragma unroll\n    for (int i = 0; i < NRM_THREADS / 32; ++i) ss += red[i];\n    rstd = rsqrtf(ss / HD + eps);\n  }\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    uint32_t wd[4];\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const int k0 = h * 2048 + 8 * tid + 2 * i;\n      const float a = prenorm ? v[8 * h + 2 * i] * rstd * __ldg(w + k0) : v[8 * h + 2 * i];\n      const float b = prenorm ? v[8 * h + 2 * i + 1] * rstd * __ldg(w + k0 + 1) : v[8 * h + 2 * i + 1];\n      wd[i] = pack2(a, b);\n    }\n    reinterpret_cast<uint4*>(row)[h * 256 + tid] = make_uint4(wd[0], wd[1], wd[2], wd[3]);\n  }\n  __syncthreads();\n  const uint32_t* r32 = reinterpret_cast<const uint32_t*>(row);\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    const int oc = h * 256 + tid, ks = oc >> 4, c = oc & 15, sp = c >> 3, kk = (c >> 1) & 3, hh = c & 1;\n    const int base = 128 * ks + 64 * sp + 4 * kk + 2 * hh;\n    reinterpret_cast<uint4*>(xn + static_cast<size_t>(t) * HD)[oc] =\n        make_uint4(r32[base / 2], r32[(base + 16) / 2], r32[(base + 32) / 2], r32[(base + 48) / 2]);\n  }\n}\n\n// One GPU decode of a weight stage in the lean layout, for the dequant probe in prepare:\n// out[((c * 8 + kstep) * 4 + i) * 128 + thread] = A register i of k16 step kstep.\n__global__ void dequant_probe_kernel(const uint8_t* chunk, uint32_t* out) {\n  const int tid = threadIdx.x, c = tid >> 7, twg = tid & 127;\n  const uint4* codes = reinterpret_cast<const uint4*>(chunk) + c * 2 * 128 + twg;\n  const uint4 v0 = codes[0], v1 = codes[128];\n  const uint32_t cw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};\n  const uint32_t sw = reinterpret_cast<const uint32_t*>(chunk + CODE_BYTES)[c * 128 + twg];\n  uint32_t s0, s1;\n  lean_scales(sw, LEAN_SBIAS, s0, s1);\n  for (int k = 0; k < 8; ++k) {\n    uint32_t a[4];\n    dequant(cw[k], k < 4 ? s0 : s1, a);\n    for (int i = 0; i < 4; ++i) out[((c * 8 + k) * 4 + i) * 128 + twg] = a[i];\n  }\n}\n\n}  // namespace ph\n'
_H_HOST_SRC = '\n#include <torch/extension.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/cuda/CUDAException.h>\n\nstatic bool ph_attr_set = false;\n\n#if PH_X1TMA\nstatic PFN_cuTensorMapEncodeTiled_v12000 ph_encode = nullptr;\nstatic void ph_make_maps(ph::Params& p, const torch::Tensor& xp) {\n  if (ph_encode == nullptr) {\n    cudaDriverEntryPointQueryResult q;\n    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&ph_encode), 12000,\n                                                    cudaEnableDefault, &q));\n    TORCH_CHECK(q == cudaDriverEntryPointSuccess && ph_encode != nullptr, "cuTensorMapEncodeTiled unavailable");\n  }\n  TORCH_CHECK(xp.size(1) == ph::HD && xp.stride(1) == 1 && xp.stride(0) == ph::HD, "xp must be contiguous [rows][4096]");\n  const int widths[6] = {8, 16, 32, 48, 96, 144};\n  cuuint64_t dims[2] = {static_cast<cuuint64_t>(ph::HD), static_cast<cuuint64_t>(xp.size(0))};\n  cuuint64_t strides[1] = {static_cast<cuuint64_t>(ph::HD) * 2};\n  cuuint32_t estr[2] = {1, 1};\n  for (int i = 0; i < 6; ++i) {\n    cuuint32_t box[2] = {64, static_cast<cuuint32_t>(widths[i])};\n    const CUresult r = ph_encode(&p.tmap[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, xp.data_ptr(), dims, strides, box, estr,\n                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,\n                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r));\n  }\n}\n#endif\n\nint64_t ph_smem() { return static_cast<int64_t>(sizeof(ph::Smem)); }\n\nstd::vector<int64_t> ph_attrs() {\n  cudaFuncAttributes a;\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, ph::narrow_kernel));\n  C10_CUDA_CHECK(cudaFuncSetAttribute(ph::narrow_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(ph::Smem))));\n  int per_sm = 0;\n  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, ph::narrow_kernel, ph::NTHREADS, sizeof(ph::Smem)));\n  return {a.numRegs, static_cast<int64_t>(a.localSizeBytes), static_cast<int64_t>(a.sharedSizeBytes), per_sm};\n}\n\nvoid ph_probe(torch::Tensor chunk, torch::Tensor out) {\n  auto stream = c10::cuda::getCurrentCUDAStream();\n  ph::dequant_probe_kernel<<<1, 512, 0, stream>>>(chunk.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(out.data_ptr<int>()));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid ph_plan(torch::Tensor counts, torch::Tensor wtab, torch::Tensor seg, torch::Tensor sb1, torch::Tensor sb2, torch::Tensor tiles,\n             torch::Tensor units, torch::Tensor colinfo, torch::Tensor hdr, torch::Tensor ready1, torch::Tensor ctr,\n             int64_t tb, int64_t big_min, int64_t rem_max, int64_t m13, int64_t m2, int64_t base2, int64_t nmax,\n             torch::Tensor units_big, int64_t big_own) {\n  auto stream = c10::cuda::getCurrentCUDAStream();\n  ph::PlanArgs a{static_cast<int>(tb), static_cast<int>(big_min), static_cast<int>(rem_max), static_cast<int>(m13),\n                 static_cast<int>(m2), static_cast<int>(base2), static_cast<int>(nmax), static_cast<int>(big_own)};\n  ph::plan_kernel<<<1, ph::RT, 0, stream>>>(counts.data_ptr<int>(), wtab.data_ptr<int>(), seg.data_ptr<int>(), sb1.data_ptr<int>(),\n                                            sb2.data_ptr<int>(), tiles.data_ptr<int>(), units.data_ptr<int>(),\n                                            reinterpret_cast<int2*>(colinfo.data_ptr<int>()),\n                                            hdr.data_ptr<int>(),\n                                            reinterpret_cast<unsigned*>(ready1.data_ptr<int>()),\n                                            reinterpret_cast<unsigned*>(ctr.data_ptr<int>()), units_big.data_ptr<int>(), a);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid ph_plan_x1(torch::Tensor ids, torch::Tensor lsp, torch::Tensor local_out, torch::Tensor rank_out, torch::Tensor counts, torch::Tensor ftab, torch::Tensor seg, torch::Tensor tiles, torch::Tensor units,\n                torch::Tensor colinfo, torch::Tensor hdr, torch::Tensor ready1, torch::Tensor ctr, int64_t big_w, int64_t fill_x) {\n  auto stream = c10::cuda::getCurrentCUDAStream();\n  TORCH_CHECK(ids.dtype() == torch::kInt32 && lsp.dtype() == torch::kInt32 && local_out.dtype() == torch::kInt32 && rank_out.dtype() == torch::kInt32 && ids.is_contiguous(), "int32 routes");\n  ph::plan_x1_kernel<<<1, ph::RT, 0, stream>>>(ids.data_ptr<int>(), lsp.data_ptr<int>(), local_out.data_ptr<int>(), rank_out.data_ptr<int>(), static_cast<int>(ids.numel()), counts.data_ptr<int>(),ftab.data_ptr<int>(), seg.data_ptr<int>(), tiles.data_ptr<int>(),\n                                               units.data_ptr<int>(), reinterpret_cast<int2*>(colinfo.data_ptr<int>()), hdr.data_ptr<int>(),\n                                               reinterpret_cast<unsigned*>(ready1.data_ptr<int>()),\n                                               reinterpret_cast<unsigned*>(ctr.data_ptr<int>()), static_cast<int>(big_w),\n                                               static_cast<int>(ftab.numel()), static_cast<int>(fill_x));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid ph_narrow(torch::Tensor xp, torch::Tensor colinfo, torch::Tensor hdr, torch::Tensor xg, torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2,\n               torch::Tensor tiles, torch::Tensor units, torch::Tensor inter, torch::Tensor y, torch::Tensor ready1, torch::Tensor ctr,\n               torch::Tensor stamps, int64_t grid, int64_t gather, int64_t nu_idx, int64_t ctr_off, int64_t flags, int64_t pdl) {\n  auto stream = c10::cuda::getCurrentCUDAStream();\n  ph::Params p;\n  p.w13 = w13.data_ptr<uint8_t>();\n  p.w2 = w2.data_ptr<uint8_t>();\n  p.gs13 = gs13.data_ptr<float>();\n  p.gs2 = gs2.data_ptr<float>();\n  p.tiles = tiles.data_ptr<int>();\n  p.units = units.data_ptr<int>();\n  p.hdr = hdr.data_ptr<int>();\n  p.xp = reinterpret_cast<const __nv_bfloat16*>(xp.data_ptr());\n  p.colinfo = reinterpret_cast<const int2*>(colinfo.data_ptr<int>());\n  p.xg = xg.data_ptr<uint8_t>();\n  p.inter = inter.data_ptr<uint8_t>();\n  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());\n  p.ready1 = reinterpret_cast<unsigned*>(ready1.data_ptr<int>());\n  p.ctr = reinterpret_cast<unsigned*>(ctr.data_ptr<int>()) + ctr_off;\n  p.stamps = reinterpret_cast<unsigned long long*>(stamps.data_ptr<int64_t>());\n  p.sbias = ph::LEAN_SBIAS;\n  p.nu_idx = static_cast<int>(nu_idx);\n  p.flags = static_cast<int>(flags);\n#if PH_X1TMA\n  ph_make_maps(p, xp);\n#endif\n  if (!ph_attr_set) {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(ph::narrow_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,\n                                        static_cast<int>(sizeof(ph::Smem))));\n    ph_attr_set = true;\n  }\n  if (PH_SEPGATHER && gather) {\n    ph::gather_kernel<<<2 * static_cast<unsigned>(grid), ph::GATHER_THREADS, 0, stream>>>(p);\n    C10_CUDA_KERNEL_LAUNCH_CHECK();\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(static_cast<unsigned>(grid * ph::CTAS_PER_SM));\n  cfg.blockDim = dim3(ph::NTHREADS);\n  cfg.dynamicSmemBytes = sizeof(ph::Smem);\n  cfg.stream = stream;\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ph::narrow_kernel, p));\n}\n\nvoid ph_gather(torch::Tensor xp, torch::Tensor colinfo, torch::Tensor hdr, torch::Tensor xg, int64_t grid) {\n  auto stream = c10::cuda::getCurrentCUDAStream();\n  ph::Params p{};\n  p.hdr = hdr.data_ptr<int>();\n  p.xp = reinterpret_cast<const __nv_bfloat16*>(xp.data_ptr());\n  p.colinfo = reinterpret_cast<const int2*>(colinfo.data_ptr<int>());\n  p.xg = xg.data_ptr<uint8_t>();\n  ph::gather_kernel<<<2 * static_cast<unsigned>(grid), ph::GATHER_THREADS, 0, stream>>>(p);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid ph_combine_x1(torch::Tensor y, torch::Tensor pos, torch::Tensor tw, torch::Tensor scale, torch::Tensor out, double eps) {\n  auto stream = c10::cuda::getCurrentCUDAStream();\n  ph::combine_x1_kernel<<<static_cast<unsigned>(out.size(0)), ph::CMB_THREADS, 0, stream>>>(\n      reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), pos.data_ptr<int>(), tw.data_ptr<float>(), scale.data_ptr<float>(),\n      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), static_cast<float>(eps));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid ph_norm_x1(torch::Tensor x, torch::Tensor w, torch::Tensor ids, torch::Tensor rank, torch::Tensor seg, torch::Tensor pos,\n                torch::Tensor colinfo, torch::Tensor xn, double eps, int64_t prenorm) {\n  auto stream = c10::cuda::getCurrentCUDAStream();\n  ph::norm_x1_kernel<<<static_cast<unsigned>(x.size(0)), ph::NRM_THREADS, 0, stream>>>(\n      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr<float>(), ids.data_ptr<int>(), rank.data_ptr<int>(),\n      seg.data_ptr<int>(), pos.data_ptr<int>(), colinfo.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(xn.data_ptr()),\n      static_cast<float>(eps), static_cast<int>(prenorm));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n'
_H_CPP_DECL = '#include <torch/extension.h>\nint64_t ph_smem();\nstd::vector<int64_t> ph_attrs();\nvoid ph_probe(torch::Tensor chunk, torch::Tensor out);\nvoid ph_plan(torch::Tensor counts, torch::Tensor wtab, torch::Tensor seg, torch::Tensor sb1, torch::Tensor sb2, torch::Tensor tiles,\n             torch::Tensor units, torch::Tensor colinfo, torch::Tensor hdr, torch::Tensor ready1, torch::Tensor ctr,\n             int64_t tb, int64_t big_min, int64_t rem_max, int64_t m13, int64_t m2, int64_t base2, int64_t nmax,\n             torch::Tensor units_big, int64_t big_own);\nvoid ph_plan_x1(torch::Tensor ids, torch::Tensor lsp, torch::Tensor local_out, torch::Tensor rank_out, torch::Tensor counts, torch::Tensor ftab, torch::Tensor seg, torch::Tensor tiles, torch::Tensor units,\n                torch::Tensor colinfo, torch::Tensor hdr, torch::Tensor ready1, torch::Tensor ctr, int64_t big_w, int64_t fill_x);\nvoid ph_narrow(torch::Tensor xp, torch::Tensor colinfo, torch::Tensor hdr, torch::Tensor xg, torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2,\n               torch::Tensor tiles, torch::Tensor units, torch::Tensor inter, torch::Tensor y, torch::Tensor ready1, torch::Tensor ctr,\n               torch::Tensor stamps, int64_t grid, int64_t gather, int64_t nu_idx, int64_t ctr_off, int64_t flags, int64_t pdl);\nvoid ph_gather(torch::Tensor xp, torch::Tensor colinfo, torch::Tensor hdr, torch::Tensor xg, int64_t grid);\nvoid ph_combine_x1(torch::Tensor y, torch::Tensor pos, torch::Tensor tw, torch::Tensor scale, torch::Tensor out, double eps);\nvoid ph_norm_x1(torch::Tensor x, torch::Tensor w, torch::Tensor ids, torch::Tensor rank, torch::Tensor seg, torch::Tensor pos,\n                torch::Tensor colinfo, torch::Tensor xn, double eps, int64_t prenorm);\n'

# Builds the CUDA source of candH's narrow path from kernel.cu: the wgmma wrappers for every piece width and
# the consumer dispatch.
import pathlib

N_OPTIONS = range(8, 65, 8)


def wgmma_fn(n):
    regs = n // 2
    d_ops = ",".join(f"%{i}" for i in range(regs))
    a_ops = ",".join(f"%{regs + i}" for i in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(regs))
    return (f"__device__ __forceinline__ void wgmma_n{n}(float (&d)[{regs}], const uint32_t (&a)[4], uint64_t desc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d_ops}}}, {{{a_ops}}}, %{regs + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f'               : {outs}\n'
            f'               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}\n')


WGMMA_WIDTHS = range(8, 145, 8)


def wgmma_block():
    lines = [wgmma_fn(n) for n in WGMMA_WIDTHS]
    lines.append("template <int N> __device__ __forceinline__ void wgmma_t(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc);")
    for n in WGMMA_WIDTHS:
        lines.append(f"template <> __device__ __forceinline__ void wgmma_t<{n}>(float (&d)[{n // 2}], const uint32_t (&a)[4], uint64_t desc) {{ wgmma_n{n}(d, a, desc); }}")
    return "\n".join(lines)


def dispatch_block(options=N_OPTIONS):
    return "\n".join(f"    case {n // 8}: unit_body<{n}>(S, p, d, ts, rk, failed); break;" for n in options)


def device_source(options, kernel_src):
    src = kernel_src
    return src.replace("//@WGMMA@", wgmma_block()).replace("//@DISPATCH@", dispatch_block(options))



# ----------------------------------------------------------------------------------------------------------
# candH3 (candH2 with the v7 probe's stream structure: 2 consumer warpgroups of MB 2, a deeper ring):
# candH2 (candH with the lean stage body of v4/decode): candD's grouped QuACK GEMM keeps the big token tiles of the hot experts; every other piece (up to
# 96 routes, at the build's nearest width) runs in the hand CUDA narrow kernel below (RS wgmma on NVFP4 weights
# decoded in registers, 4 consumer warpgroups). Both share candD's row space: candD's count, one plan (CUDA),
# candD's scatter, the two paths on two streams (the narrow kernel gathers its token tiles), then candD's combine.
# ----------------------------------------------------------------------------------------------------------
import hashlib as _ph_hashlib

H_MAX_T = 4096             # calls up to this many tokens take the hybrid path; above, candD alone
FORCE_D = False            # benches: time candD's path on the same state
BIG_MIN = 120              # experts with at least this many routes get candD big tiles
REM_MAX = 96               # a hot expert's remainder above this becomes one more big tile
NARROW_GRID = None         # CTAs of the narrow kernel (None: the SM count)
H_GATHER_FIRST = True     # the separate gather kernel runs on the main stream before the two paths fork
H_ORDER = "overlap"        # big tiles and narrow pieces: "overlap" (two streams), "after" (narrow after the big tiles), "before"
# The narrow build: piece widths and kernel defines. More widths, or 128 with others, make ptxas serialize the
# wgmma (C7512); one k16 step per wgmma group (PH_KG 1) frees the registers that 96 needs.
H_WIDTHS = (16, 24, 32, 40, 48)
H_DEFINES = "#define PH_NMAX 48\n#define PH_WS 7\n"
_H_MAXTILES = 512
_H_FIRSTMAX = 264  # FIRSTMAX in the kernel: first-unit records, one per CTA
_H_WCHUNK = 18432
_H_CODE_BYTES = 16384
_H_GS_FOLD = 2.0 ** 22     # code pattern 2^-126 x scale pattern 2^104: the accumulator owes 2^22


H_BIG_N_SMALL_T = 144    # big-tile width at T * TOPK <= 8192 (plan_for's candD choice there is 192)


def h_policy(T):
    big, _small = plan_for(T)
    if T * TOPK <= 8192 and H_BIG_N_SMALL_T:
        big = (big[0], H_BIG_N_SMALL_T, big[2])
    tb = big[1]
    big_min = BIG_MIN
    return big, tb, big_min


def _h_source_bit(v, b):
    # candD's placement: bit b of the value for A register v // 2, half v % 2.
    return _POS[v // 2][3 - b] + 16 * (v % 2)


_H_SRC_BITS = [[_h_source_bit(v, b) for b in range(4)] for v in range(8)]


def _h_rot_perm():
    # a026's rot decode: dequant reads A register r bit p (p in D_PMASK) from word bit new[r](p) instead of old[r](p),
    # so each code bit moves from old[r](p) to new[r](p). Old: w, w << 3, w << 6, ((w >> 7) & D_LEFT) * 2081; new: w,
    # rotl(w, 10), rotl(w, 13), (w & 0x001B001B) * 4228 (no carries in either product). Same A registers, bit-exact.
    pm = (6, 7, 8, 15, 22, 23, 24, 31)
    old = [{p: p for p in pm}, {p: p - 3 for p in pm}, {p: p - 6 for p in pm},
           {6: 13, 7: 14, 8: 10, 15: 11, 22: 29, 23: 30, 24: 26, 31: 27}]
    new = [{p: p for p in pm}, {p: (p - 10) % 32 for p in pm}, {p: (p - 13) % 32 for p in pm},
           {6: 4, 7: 0, 8: 1, 15: 3, 22: 20, 23: 16, 24: 17, 31: 19}]
    perm = {old[r][p]: new[r][p] for r in range(4) for p in pm}
    assert sorted(perm) == list(range(32)) and sorted(perm.values()) == list(range(32))
    return perm


_H_ROT = _h_rot_perm()
_H_SRC_BITS = [[_H_ROT[bit] for bit in row] for row in _H_SRC_BITS]


def _h_encode_words(codes8):
    c = codes8.to(torch.int32)
    word = torch.zeros(c.shape[:-1], dtype=torch.int32, device=c.device)
    for v in range(8):
        for b in range(4):
            word |= ((c[..., v] >> b) & 1) << _H_SRC_BITS[v][b]
    return word.contiguous().view(torch.uint8).reshape(*c.shape[:-1], 4)


def _h_nibbles(w):
    return torch.stack((w & 15, w >> 4), dim=-1).reshape(w.shape[0], w.shape[1] * 2)


def _h_code_chunks(nib, gemm):
    # Lean layout of one (row block, K stage) chunk: uint4 (k16 steps 4 sp .. 4 sp + 3) at ((c * 2 + sp) * 128 + thread),
    # thread = 32 w + 4 g + q of consumer warpgroup c; each word holds rows g and g + 8 of its m16 block (GEMM1:
    # gate and up of one feature).
    if gemm == 1:
        # rows: hi (gate, up) x rb 32 x c 4 x w 4 x g 8
        v = nib.reshape(2, 32, 4, 4, 8, 32, 2, 4, 2, 2, 2, 2).permute(1, 5, 2, 6, 3, 4, 7, 8, 9, 10, 0, 11)
        rb = 32
    else:
        # rows: rb 16 x c 4 x w 4 x hi 2 x g 8
        v = nib.reshape(16, 4, 4, 2, 8, 32, 2, 4, 2, 2, 2, 2).permute(0, 5, 1, 6, 2, 4, 7, 8, 9, 10, 3, 11)
        rb = 16
    return _h_encode_words(v.reshape(-1, 8)).reshape(rb, 32, _H_CODE_BYTES)


def _h_scale_chunks(sf, gemm):
    # uint32 per (c, thread): bytes b0..b3 = (sp, hi), bit-placed as b0 << 4 | b1 << 20 | b3 << 12 with b2 split
    # over bits 28..31 and 0..3.
    if gemm == 1:
        v = sf.reshape(2, 32, 4, 4, 8, 32, 2, 4).permute(1, 5, 2, 3, 4, 7, 6, 0)
        rb = 32
    else:
        v = sf.reshape(16, 4, 4, 2, 8, 32, 2, 4).permute(0, 5, 1, 2, 4, 7, 6, 3)
        rb = 16
    b = v.reshape(rb, 32, 512, 4).to(torch.int64)
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    word = (b0 << 4) | (b1 << 20) | ((b2 & 15) << 28) | (b2 >> 4) | (b3 << 12)
    word = torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)
    return word.contiguous().view(torch.uint8).reshape(rb, 32, 2048)


def _h_repack(w, sf, gemm):
    e_cnt, rows = w.shape[0], w.shape[1]
    out = torch.empty((e_cnt, rows // 256, 32, _H_WCHUNK), dtype=torch.uint8, device=w.device)
    for e in range(e_cnt):
        out[e, :, :, :_H_CODE_BYTES] = _h_code_chunks(_h_nibbles(w[e]), gemm)
        out[e, :, :, _H_CODE_BYTES:] = _h_scale_chunks(sf[e].view(torch.uint8), gemm)
    return out


def _h_scales_ok(w, sf):
    # The decode is exact for E4M3 scales with a nonzero exponent field; a zero or subnormal scale is
    # fine only if its 16 codes are all zero. Negative scales are not supported.
    for e in range(w.shape[0]):
        s = sf[e].view(torch.uint8)
        if bool((s >= 128).any()):
            return False
        tiny = ((s >> 3) & 15) == 0
        if bool(tiny.any()):
            mag = (_h_nibbles(w[e]) & 7).reshape(s.shape[0], s.shape[1], 16).amax(dim=-1)
            if bool((tiny & (mag != 0)).any()):
                return False
    return True


_H_MODS = {}


# a004: narrow units (N <= PH_MMA_MAXN) run mma.sync m16n8k16 instead of RS wgmma. One warp's RS wgmma A fragment is
# the m16n8k16 A fragment and the m64nN accumulator is NB m16n8 accumulators in the same registers, so the decode and
# the epilogues are unchanged; B fragments come from the SW128 token tile by ldmatrix. A narrow wgmma stage runs 8
# groups, each waiting on the one before (AP 2), about 950 clk a stage even on 33 SMs; mma.sync has no group wait.
_MMA_SRC = r'''
#ifndef PH_MMA_MAXN
#define PH_MMA_MAXN 0
#endif
__device__ __forceinline__ void mma_bf16(float& d0, float& d1, float& d2, float& d3, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

// run_stages for narrow N on mma.sync. Matrix x = 4 t + mi of ldmatrix t (lanes 8 mi .. 8 mi + 7 give its 8 row
// addresses) is (k16 step s, n8 block j, half h) with x = 2 (s NB + j) + h: 16-byte chunk 2 (s & 3) + h of column
// 8 j + r in the stage's K-half box s >> 2 (128 N bytes), 128B-swizzled by r = column & 7. A slot is released as
// soon as its stage's mma are issued (their B registers are loaded by then); the unit's last slot is released by
// unit_body, as in run_stages.
template <int N>
__device__ __forceinline__ void run_stages_mma(Smem& S, uint32_t sbase, float (&acc)[MB][N / 2], int c, int twg, int lane, uint32_t bias,
                                               uint32_t& rk, uint32_t& last, long long& twait, bool& failed, int nks, long long& thead) {
  constexpr int NB = N / 8;
  constexpr int NL = 4 * NB;
  const uint32_t tcode = sbase + static_cast<uint32_t>(c * MB * 2 * 128 + twg) * 16u;
  const uint32_t tscale = sbase + CODE_BYTES + static_cast<uint32_t>(c * MB * 128 + twg) * 4u;
  const int r = lane & 7, mi = lane >> 3;
  uint32_t loff[NL];
#pragma unroll
  for (int t = 0; t < NL; ++t) {
    const int x = 4 * t + mi, h = x & 1, j = (x >> 1) % NB, s = (x >> 1) / NB;
    loff[t] = static_cast<uint32_t>((s >> 2) * 128 * N + (8 * j + r) * 128 + (((2 * (s & 3) + h) ^ r) << 4));
  }
#pragma unroll 1
  for (int ks = 0; ks < nks; ++ks) {
    const uint32_t slot = rk & 0xFFFFu;
    const long long tw0 = clk();
    if (!failed) failed = !wait_u32(sbase + OFF_FULL + 8 * slot, (rk >> 16) & 1u);
    twait += clk() - tw0;
    if (PH_STAMPS && ks < 4) thead += clk() - tw0;
    const uint32_t wo = slot * static_cast<uint32_t>(WCHUNK);
    uint32_t cw[MB][8], s0[MB], s1[MB];
#pragma unroll
    for (int m = 0; m < MB; ++m) {
      const uint4 v0 = lds128(tcode + wo + m * 4096), v1 = lds128(tcode + wo + m * 4096 + 2048);
      cw[m][0] = v0.x; cw[m][1] = v0.y; cw[m][2] = v0.z; cw[m][3] = v0.w;
      cw[m][4] = v1.x; cw[m][5] = v1.y; cw[m][6] = v1.z; cw[m][7] = v1.w;
      lean_scales(lds32(tscale + wo + m * 512), bias, s0[m], s1[m]);
    }
    const uint32_t tb = sbase + OFF_TRING + slot * static_cast<uint32_t>(TSLOT);
    uint32_t B[NL][4];
#pragma unroll
    for (int t = 0; t < NL; ++t) ldsm4(tb + loff[t], B[t]);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
#pragma unroll
      for (int m = 0; m < MB; ++m) {
        uint32_t A[4];
        dequant(cw[m][s], s < 4 ? s0[m] : s1[m], A);
#pragma unroll
        for (int j = 0; j < NB; ++j) {
          const int x = 2 * (s * NB + j);
          mma_bf16(acc[m][4 * j], acc[m][4 * j + 1], acc[m][4 * j + 2], acc[m][4 * j + 3], A, B[x >> 2][x & 3], B[(x + 1) >> 2][(x + 1) & 3]);
        }
      }
    }
    __syncwarp();
    if (ks + 1 < nks && lane == 0) arrive_u32(sbase + OFF_EMPTY + 8 * slot);
    last = slot;
    rk = ring_next<WS>(rk);
  }
}
'''
_RUN_STAGES_CALL = "  run_stages<N, kg_for(N), ap_for(N)>(S, sbase, acc, c, twg, lane, p.sbias, rk, last, twait, failed, unit_nks(d[0]), thead);"
_RUN_STAGES_MMA = ("#if PH_X1TMA\n  if constexpr (N <= PH_MMA_MAXN)\n    run_stages_mma<N>(S, sbase, acc, c, twg, lane, p.sbias, rk, last, twait, failed, unit_nks(d[0]), thead);\n"
                   "  else\n#endif\n" + _RUN_STAGES_CALL)
_SILU = "__device__ __forceinline__ float silu(float v)"
assert _H_KERNEL_SRC.count(_RUN_STAGES_CALL) == 1 and _H_KERNEL_SRC.count(_SILU) == 1
_H_KERNEL_SRC = _H_KERNEL_SRC.replace(_SILU, _MMA_SRC + "\n" + _SILU).replace(_RUN_STAGES_CALL, _RUN_STAGES_MMA)


def _h_build(defines=None, widths=None):
    from torch.utils.cpp_extension import load_inline

    defines = H_DEFINES if defines is None else defines
    widths = tuple(widths or H_WIDTHS)
    key = (defines, widths)
    if key in _H_MODS:
        return _H_MODS[key]
    src = defines + device_source(widths, _H_KERNEL_SRC) + _H_HOST_SRC
    tag = _ph_hashlib.md5(src.encode()).hexdigest()[:12]
    mod = load_inline(
        name="candh_ph_" + tag,
        cpp_sources=_H_CPP_DECL,
        cuda_sources=src,
        functions=["ph_plan", "ph_plan_x1", "ph_combine_x1", "ph_norm_x1", "ph_narrow", "ph_gather", "ph_smem", "ph_attrs", "ph_probe"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
        verbose=False,
    )
    _H_MODS[key] = mod
    return mod


def _h_wtab(widths, dev):
    widths = sorted(widths)
    tab = [next(w for w in widths if w >= 8 * i) for i in range(widths[-1] // 8 + 1)]
    return torch.tensor(tab + [widths[-1]] * (17 - len(tab)), dtype=torch.int32, device=dev)


try:  # at import, so the verifier's CPU pass compiles it
    _H_MOD = _h_build()
    _H_BUILD_ERROR = None
except Exception as _h_e:
    _H_MOD = None
    _H_BUILD_ERROR = f"{type(_h_e).__name__}: {str(_h_e)[-3000:]}"


def _h_scratch(dev):
    def z(*shape, dtype=torch.int32):
        return torch.zeros(shape, dtype=dtype, device=dev)

    cols = H_MAX_T * TOPK + _H_MAXTILES * 128
    return {
        "tiles": z(_H_MAXTILES * 8), "units": z(_H_MAXTILES * 48 + 8 * _H_FIRSTMAX), "units_big": z(_H_MAXTILES * 48), "colinfo": z(cols * 2), "hdr": z(4),
        "xg": z(cols * 8192, dtype=torch.uint8), "inter": z(cols * 8192, dtype=torch.uint8),
        "ready1": z(2 * _H_MAXTILES), "ctr": z(4), "stamps": z(320 * 24, dtype=torch.int64),
    }


def _h_probe_dequant(weights, st):
    """The GPU's decode of stage (expert 0, row block 0, K stage 0) of GEMM1 against nvfp4.dequantize."""
    from nvfp4 import dequantize

    dev = weights["w13"].device
    out = torch.zeros(4 * 4 * 2 * 4 * 128, dtype=torch.int32, device=dev)
    _H_MOD.ph_probe(st["w13"][0, 0, 0].contiguous(), out)
    regs = out.view(4, 4, 2, 4, 128)  # (c, pp, j, i, thread): k16 step 2 pp + j
    twg = torch.arange(128, device=dev)
    w, g, q = twg >> 5, (twg & 31) >> 2, twg & 3
    got = torch.zeros(2, 128, 128, dtype=torch.float32, device=dev)
    for c in range(4):
        for pp in range(4):
            for j in range(2):
                kidx = 2 * pp + j
                for i in range(4):
                    r = regs[c, pp, j, i]
                    for h in range(2):
                        vals = (((r >> (16 * h)) & 0xFFFF).to(torch.int32) << 16).view(torch.float32)
                        hi = i & 1
                        feat = 32 * c + 8 * w + g
                        kmma = 2 * q + h + 8 * (i >> 1)
                        K = 64 * (kidx // 4) + 16 * ((kmma % 8) // 2) + 4 * (kidx % 4) + 2 * (kmma // 8) + kmma % 2
                        got[hi, feat, K] = vals
    deq = dequantize(weights["w13"][0], weights["w13_sf"][0], 1.0)
    want = torch.stack([deq[:128, :128], deq[4096:4096 + 128, :128]]) / _H_GS_FOLD
    bad = int((got != want).sum())
    print(f"[candH] dequant probe: {bad} of {got.numel()} values differ", flush=True)
    if bad:
        raise RuntimeError(f"GPU dequant differs from nvfp4.dequantize in {bad} values")


def _h_prepare(weights):
    if _H_MOD is None:
        raise RuntimeError(f"candH CUDA build failed: {_H_BUILD_ERROR}")
    dev = weights["w13"].device
    if not (_h_scales_ok(weights["w13"], weights["w13_sf"]) and _h_scales_ok(weights["w2"], weights["w2_sf"])):
        raise RuntimeError("block scales outside the decode's exact range")
    st = {
        "w13": _h_repack(weights["w13"], weights["w13_sf"], 1),
        "w2": _h_repack(weights["w2"], weights["w2_sf"], 2),
        "gs13": (weights["w13_gs"].float().reshape(E_LOCAL) * _H_GS_FOLD).contiguous(),
        "gs2": (weights["w2_gs"].float().reshape(E_LOCAL) * _H_GS_FOLD).contiguous(),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        "scratch": _h_scratch(dev),
        "wtab": {},
    }
    torch.cuda.synchronize(dev)
    regs, local, _static, per_sm = _H_MOD.ph_attrs()
    print(f"[candH] narrow kernel: {regs} regs at launch, {local} B local, {_H_MOD.ph_smem()} B dynamic smem, grid {st['grid']}, {per_sm} CTAs per SM fit", flush=True)
    return st


class _HPlan(NamedTuple):
    T: int
    big: tuple
    tb: int
    big_min: int
    rows_cap: int
    local: torch.Tensor
    counts: torch.Tensor
    rank: torch.Tensor
    seg: torch.Tensor
    sb1: torch.Tensor
    sb2: torch.Tensor


def _h_alloc(T, dev):
    # Every buffer of candH3's plan, allocated on the calling (main) stream so the side stream can fill it.
    big, tb, big_min = h_policy(T)
    n_routes = T * TOPK
    rows_cap = _round_up(n_routes, tb) + E_LOCAL * tb
    max_big = triton.cdiv(n_routes, tb) + E_LOCAL
    sb1 = torch.empty(_sched_len(max_big), dtype=torch.int32, device=dev)
    return _HPlan(T, big, tb, big_min, rows_cap, torch.empty(n_routes, dtype=torch.int32, device=dev),
                  torch.empty(E_LOCAL, dtype=torch.int32, device=dev), torch.empty(n_routes, dtype=torch.int32, device=dev),
                  torch.empty(64, dtype=torch.int32, device=dev), sb1, torch.empty_like(sb1))


def _h_plan(plan, topk_ids, local_start, h):
    # Local ids, counts and ranks (one Triton kernel), then ph_plan: segments, big-tile schedules and the narrow
    # kernel's pieces in h's scratch. Depends only on the routes, so it runs on the router's side stream.
    widths = tuple(H_WIDTHS)
    mod = _h_build(H_DEFINES, widths)
    if widths not in h["wtab"]:
        h["wtab"][widths] = _h_wtab(widths, topk_ids.device)
    sc = h["scratch"]
    ids = topk_ids.contiguous()
    n_routes = ids.numel()
    plan.counts.zero_()
    _count_local_kernel[(triton.cdiv(n_routes, 1024),)](ids, local_start, plan.local, plan.counts, plan.rank, n_routes, BLOCK=1024)
    m13, m2, base2 = _bases(plan.big[0])
    mod.ph_plan(plan.counts, h["wtab"][widths], plan.seg, plan.sb1, plan.sb2, sc["tiles"], sc["units"], sc["colinfo"], sc["hdr"],
                sc["ready1"], sc["ctr"], plan.tb, plan.big_min, REM_MAX, m13, m2, base2, max(widths), sc["units"], 0)
    return plan


def _h_experts(x, topk_weights, topk_ids, d, h, prenorm=None, local_start=None, plan=None):
    # topk_ids are global expert ids when local_start is given, else already local (v3's convention).
    T = x.shape[0]
    dev = x.device
    widths = tuple(H_WIDTHS)
    mod = _h_build(H_DEFINES, widths)
    sc = h["scratch"]
    if plan is None:
        plan = _h_plan(_h_alloc(T, dev), topk_ids, local_start if local_start is not None else d["zero_i32"], h)
    big, tb, big_min, rows_cap = plan.big, plan.tb, plan.big_min, plan.rows_cap
    ids, rank, seg, sb1, sb2 = plan.local, plan.rank, plan.seg, plan.sb1, plan.sb2
    n_routes = T * TOPK
    tw = topk_weights.contiguous()
    x = x.contiguous()

    xp = torch.empty(rows_cap, EX_HIDDEN, dtype=torch.bfloat16, device=dev)
    pos = torch.empty(n_routes, dtype=torch.int32, device=dev)
    v13 = torch.empty(rows_cap, dtype=torch.float32, device=dev)
    v2 = torch.empty(rows_cap, dtype=torch.float32, device=dev)
    _scatter_kernel[(T,)](x, ids, rank, seg, d["gs13"], d["gs2"], xp, pos, v13, v2,
                          d["gs13"] if prenorm is None else prenorm,
                          D=EX_HIDDEN, K=TOPK, PRENORM=prenorm is not None, EPS=1e-5, num_warps=4)

    y = xp  # big tiles and narrow pieces own disjoint rows; each row's GEMM2 output replaces its own input
    any_big = big_min <= n_routes
    narrow_args = (xp, sc["colinfo"], sc["hdr"], sc["xg"], h["w13"], h["w2"], h["gs13"], h["gs2"], sc["tiles"], sc["units"],
                   sc["inter"], y, sc["ready1"], sc["ctr"], sc["stamps"], NARROW_GRID or h["grid"], 0 if H_GATHER_FIRST else 1, 1, 0, 0, 0)
    if H_GATHER_FIRST:
        mod.ph_gather(xp, sc["colinfo"], sc["hdr"], sc["xg"], h["grid"])
    if any_big and H_ORDER != "overlap":
        inter = torch.empty(rows_cap, D_FF, dtype=torch.bfloat16, device=dev)
        if H_ORDER == "before":
            mod.ph_narrow(*narrow_args)
        _ex_gemm(d, big, xp, None, v13, sb1, inter)
        _ex_gemm(d, big, inter, y, v2, sb2)
        if H_ORDER == "after":
            mod.ph_narrow(*narrow_args)
    elif any_big:
        inter = torch.empty(rows_cap, D_FF, dtype=torch.bfloat16, device=dev)
        main = torch.cuda.current_stream()
        side = _side(d["side_stream"])
        side.wait_stream(main)
        with torch.cuda.stream(side):
            mod.ph_narrow(*narrow_args)
        _ex_gemm(d, big, xp, None, v13, sb1, inter)
        _ex_gemm(d, big, inter, y, v2, sb2)
        main.wait_stream(side)
    else:
        mod.ph_narrow(*narrow_args)

    out = torch.empty(T, EX_HIDDEN, dtype=torch.bfloat16, device=dev)
    _combine_kernel[(T,)](y, pos, tw, d["pen"], out, D=EX_HIDDEN, K=TOPK, EPS=POST_NORM_EPS, num_warps=4)
    return out





# ----------------------------------------------------------------------------------------------------------
# X1 (Bet 1, agents expb and expb2): every routed-expert unit at T <= H_MAX_T in one persistent RS-wgmma kernel
# built from candH3's source, widths {8,16,32,48,96,144}. Each expert is cut by the cheapest split (run5's clk per
# stage); GEMM1 of the big tiles first, then small, then GEMM2. The plan (count, ph_plan_x1) runs on the side
# stream like candH3's split plan. prepare() checks X1 against candD and falls back to candH3, then candD.
# ----------------------------------------------------------------------------------------------------------
X1_STAGE = 18
X1_DEFINES = "#define PH_NMAX 144\n#define PH_WS 4\n#define PH_KG16 1\n#define PH_KG32 1\n#define PH_KG48 1\n#define PH_X1EPI 3\n#define PH_X1TMA 1\n#define PH_X1KS 1\n#define PH_X1CLAIM -1\n#define PH_X1FIRST 1\n#define PH_X1E1 1\n#define PH_MMA_MAXN 16\n#define PH_X1ORD 2\n"
X1_WIDTHS = (8, 16, 32, 48, 96, 144)
X1_STAGE_CLK = {8: 917, 16: 1012, 32: 1100, 48: 1243, 80: 1578, 96: 1746, 120: 2059, 144: 2372}  # run5: clk per weight
#   stage, one kernel (80 and 120 interpolated; a013's mb_w.py measured them within 1-2% of that in ratio)
X1_FIRST_W = 96            # tiles at least this wide run first
# X1W (a010): calls with T >= X1W_MIN_T (turn 4) take a second build with 80- and 120-wide tiles (standalone experts at
# T 3012: 846 us against 870). K-split (PH_X1KS) handles only N <= 48 and splits every tile narrower than first_w, so
# first_w must stay the smallest width above 48.
X1W_WIDTHS = (16, 32, 48, 80, 96, 120, 144)
X1W_FIRST_W = 80
X1W_MIN_T = 1537


def _x1_ftab(widths, n_max, dev):
    best = [0.0] * (n_max + 1)
    first = [widths[0]] * (n_max + 1)
    for r in range(1, n_max + 1):
        best[r], first[r] = min((best[max(0, r - w)] + X1_STAGE_CLK[w], w) for w in widths)
    return torch.tensor(first, dtype=torch.int32, device=dev)


try:  # at import, so the verifier's CPU pass compiles it
    _X1_MOD = _h_build(X1_DEFINES, X1_WIDTHS)
    _X1_BUILD_ERROR = None
except Exception as _x1_e:
    _X1_MOD = None
    _X1_BUILD_ERROR = f"{type(_x1_e).__name__}: {str(_x1_e)[-3000:]}"
def _x1w_build(widths):
    # X1 with its own width set: the token-tile TMA maps (one per width, box 64 K x N rows) follow the build's widths
    # instead of the base set baked into kernel and host source.
    old_n = "return n == 8 ? 0 : n == 16 ? 1 : n == 32 ? 2 : n == 48 ? 3 : n == 96 ? 4 : 5;"
    old_w = "const int widths[6] = {8, 16, 32, 48, 96, 144};"
    old_l = "for (int i = 0; i < 6; ++i) {\n    cuuint32_t box[2]"
    old_t = "CUtensorMap tmap[6];"
    ksrc, hsrc = _H_KERNEL_SRC, _H_HOST_SRC
    assert ksrc.count(old_n) == 1 and ksrc.count(old_t) == 1 and hsrc.count(old_w) == 1 and hsrc.count(old_l) == 1
    n = len(widths)
    ksrc = ksrc.replace(old_n, "return " + " : ".join(f"n == {w} ? {i}" for i, w in enumerate(widths[:-1])) + f" : {n - 1};")
    ksrc = ksrc.replace(old_t, f"CUtensorMap tmap[{n}];")
    hsrc = hsrc.replace(old_w, f"const int widths[{n}] = {{{', '.join(map(str, widths))}}};")
    hsrc = hsrc.replace(old_l, f"for (int i = 0; i < {n}; ++i) {{\n    cuuint32_t box[2]")
    src = X1_DEFINES + device_source(widths, ksrc) + hsrc
    tag = _ph_hashlib.md5(src.encode()).hexdigest()[:12]
    return load_inline(
        name="candh_ph_" + tag,
        cpp_sources=_H_CPP_DECL,
        cuda_sources=src,
        functions=["ph_plan", "ph_plan_x1", "ph_combine_x1", "ph_norm_x1", "ph_narrow", "ph_gather", "ph_smem", "ph_attrs", "ph_probe"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
        verbose=False,
    )


try:
    from torch.utils.cpp_extension import load_inline
    _X1W_MOD = _x1w_build(X1W_WIDTHS)
    _X1W_BUILD_ERROR = None
except Exception as _x1_e:
    _X1W_MOD = None
    _X1W_BUILD_ERROR = f"{type(_x1_e).__name__}: {str(_x1_e)[-3000:]}"


@triton.jit
def _x1_combine_kernel(y_ptr, pos_ptr, tw_ptr, s_ptr, out_ptr, D: tl.constexpr, K: tl.constexpr, EPS: tl.constexpr):
    # candD's combine on y rows in the X1 GEMM2 layout: position 256 rb + 128 c + 32 w + 4 g + 2 m + rr holds feature
    # 256 rb + 128 c + 64 m + 16 w + 8 rr + g; s is (1 + w_post) in position order. The sum is permuted back in registers.
    t = tl.program_id(0)
    cols = tl.arange(0, D)
    scale = tl.load(s_ptr + cols)
    acc = tl.zeros([D], dtype=tl.float32)
    for s in tl.static_range(K):
        p = tl.load(pos_ptr + t * K + s)
        if p >= 0:
            wgt = tl.load(tw_ptr + t * K + s).to(tl.float32)
            y = tl.load(y_ptr + p.to(tl.int64) * D + cols).to(tl.float32) * scale
            acc += y * (wgt / tl.sqrt(tl.sum(y * y, 0) / D + EPS))
    a = tl.reshape(tl.permute(tl.reshape(acc, [16, 2, 4, 8, 2, 2]), [0, 1, 4, 2, 5, 3]), [D])
    tl.store(out_ptr + t.to(tl.int64) * D + cols, a.to(tl.bfloat16))


def _x1_tables(d, h, dev):
    # ftab (next tile width by routes left) and the combine's (1 + w_post) in the permuted y order (epilogue2_perm:
    # r = 128 c + 32 w + 4 g + 2 m + rr). Built in prepare's check, before any capture.
    if "x1_ftab" not in h:
        h["x1_ftab"] = _x1_ftab(X1_WIDTHS, H_MAX_T, dev)
    if "x1w_ftab" not in h:
        h["x1w_ftab"] = _x1_ftab(X1W_WIDTHS, H_MAX_T, dev)
    if "x1_scale" not in h:
        j = torch.arange(EX_HIDDEN, device=dev)
        r = j % 256
        c, w, g, m, rr = r >> 7, (r >> 5) & 3, (r >> 2) & 7, (r >> 1) & 1, r & 1
        idx = (j - r) + 64 * (2 * c + m) + 16 * w + g + 8 * rr
        h["x1_scale"] = (1.0 + d["pen"][idx].float()).contiguous()


class _X1Plan(NamedTuple):
    T: int
    rows_cap: int
    local: torch.Tensor
    counts: torch.Tensor
    rank: torch.Tensor
    seg: torch.Tensor


def _x1_alloc(T, dev):
    # Every buffer of X1's plan, allocated on the calling (main) stream so the side stream can fill it.
    n_routes = T * TOPK
    rows_cap = n_routes + E_LOCAL * max(X1_WIDTHS)  # columns: each expert's routes plus its last tile's padding
    return _X1Plan(T, rows_cap, torch.empty(n_routes, dtype=torch.int32, device=dev),
                   torch.empty(E_LOCAL, dtype=torch.int32, device=dev), torch.empty(n_routes, dtype=torch.int32, device=dev),
                   torch.empty(64, dtype=torch.int32, device=dev))


def _x1_plan(plan, topk_ids, local_start, h):
    # ph_plan_x1: local ids, counts and ranks, then segments, tiles, units, columns and the
    # readiness counters in h's scratch. Depends only on the routes, so it runs on the router's side stream.
    sc = h["scratch"]
    ids = topk_ids.contiguous().to(torch.int32)
    _X1_MOD.ph_plan_x1(ids, local_start, plan.local, plan.rank, plan.counts, h["x1_ftab"], plan.seg, sc["tiles"], sc["units"], sc["colinfo"], sc["hdr"], sc["ready1"],
                       sc["ctr"], X1_FIRST_W, 1)
    return plan


def _x1_experts(x, topk_weights, topk_ids, d, h, prenorm=None, local_start=None, plan=None):
    # topk_ids are global expert ids when local_start is given, else already local (v3's convention).
    T = x.shape[0]
    dev = x.device
    sc = h["scratch"]
    if plan is None:
        plan = _x1_plan(_x1_alloc(T, dev), topk_ids, local_start if local_start is not None else d["zero_i32"], h)
    n_routes = T * TOPK
    xp = torch.empty(plan.rows_cap, EX_HIDDEN, dtype=torch.bfloat16, device=dev)
    pos = torch.empty(n_routes, dtype=torch.int32, device=dev)
    v13 = torch.empty(plan.rows_cap, dtype=torch.float32, device=dev)
    v2 = torch.empty(plan.rows_cap, dtype=torch.float32, device=dev)
    _scatter_kernel[(T,)](x.contiguous(), plan.local, plan.rank, plan.seg, d["gs13"], d["gs2"], xp, pos, v13, v2,
                          d["gs13"] if prenorm is None else prenorm,
                          D=EX_HIDDEN, K=TOPK, PRENORM=prenorm is not None, EPS=1e-5, num_warps=4)
    _X1_MOD.ph_gather(xp, sc["colinfo"], sc["hdr"], sc["xg"], h["grid"])
    _X1_MOD.ph_narrow(xp, sc["colinfo"], sc["hdr"], sc["xg"], h["w13"], h["w2"], h["gs13"], h["gs2"], sc["tiles"],
                      sc["units"], sc["inter"], xp, sc["ready1"], sc["ctr"], sc["stamps"], h["grid"], 0, 1, 0, 0, 0)
    out = torch.empty(T, EX_HIDDEN, dtype=torch.bfloat16, device=dev)
    _x1_combine_kernel[(T,)](xp, pos, topk_weights.contiguous(), h["x1_scale"], out, D=EX_HIDDEN, K=TOPK,
                             EPS=POST_NORM_EPS, num_warps=4)
    return out


def _uses_x1(state, T):
    return state.get("x1") is not None and T <= H_MAX_T


def _uses_h(state, T):
    return state.get("h") is not None and T <= H_MAX_T


def _expert_alloc(state, T, dev):
    if _uses_x1(state, T):
        return _x1_alloc(T, dev)
    return _h_alloc(T, dev) if _uses_h(state, T) else _ex_alloc(T, dev)


def _expert_plan(plan, topk_ids, local_start, state):
    if isinstance(plan, _X1Plan):
        return _x1_plan(plan, topk_ids, local_start, state["x1"])
    if isinstance(plan, _HPlan):
        return _h_plan(plan, topk_ids, local_start, state["h"])
    return _ex_plan(plan, topk_ids, local_start, state)


def _ex_experts(x, topk_weights, topk_ids, state, prenorm=None, local_start=None, plan=None):
    """X1 when prepare() verified it, else candH3 (narrow hand-CUDA pieces + candD big tiles), else candD alone."""
    if isinstance(plan, _X1Plan) or (plan is None and _uses_x1(state, x.shape[0])):
        return _x1_experts(x, topk_weights, topk_ids, state, state["x1"], prenorm, local_start, plan)
    if isinstance(plan, _HPlan) or (plan is None and _uses_h(state, x.shape[0])):
        return _h_experts(x, topk_weights, topk_ids, state, state["h"], prenorm, local_start, plan)
    return _ex_experts_d(x, topk_weights, topk_ids, state, prenorm, local_start, plan)


# X1 stage 3 (agent expb2): no gather kernel. The scatter writes each route's row with K permuted inside every 64-K
# span (position 16 kk + 8 h + 2 q + j holds K = 16 q + 4 kk + 2 h + j), and X1's tile warp loads GEMM1's token tiles
# from those rows with two 128-byte-swizzled TMA boxes per stage (PH_X1TMA).
@triton.jit
def _x1_scatter_kernel(x_ptr, ids_ptr, rank_ptr, seg_ptr, xp_ptr, pos_ptr, w_ptr, D: tl.constexpr, K: tl.constexpr,
                       PRENORM: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr):
    if PDL:
        gdc_launch_dependents()
    t = tl.program_id(0)
    cols = tl.arange(0, D)
    row = tl.load(x_ptr + t.to(tl.int64) * D + cols)
    if PRENORM:  # the pre-expert RMSNorm, (1 + w) included
        xf = row.to(tl.float32)
        row = (xf * tl.rsqrt(tl.sum(xf * xf, axis=0) / D + EPS) * tl.load(w_ptr + cols)).to(tl.bfloat16)
    row = tl.reshape(tl.permute(tl.reshape(row, [D // 64, 4, 4, 2, 2]), [0, 2, 3, 1, 4]), [D])
    for s in tl.static_range(K):
        r = tl.load(rank_ptr + t * K + s)
        e = tl.load(ids_ptr + t * K + s).to(tl.int32)
        local = r >= 0
        dest = tl.where(local, tl.load(seg_ptr + tl.where(local, e, 0)) + r, -1)
        tl.store(pos_ptr + t * K + s, dest)
        tl.store(xp_ptr + tl.where(local, dest, 0).to(tl.int64) * D + cols, row, mask=(cols < D) & local)


def _x1_experts(x, topk_weights, topk_ids, d, h, prenorm=None, local_start=None, plan=None):
    # topk_ids are global expert ids when local_start is given, else already local (v3's convention).
    T = x.shape[0]
    dev = x.device
    sc = h["scratch"]
    if plan is None:
        plan = _x1_plan(_x1_alloc(T, dev), topk_ids, local_start if local_start is not None else d["zero_i32"], h)
    n_routes = T * TOPK
    xp = torch.empty(plan.rows_cap, EX_HIDDEN, dtype=torch.bfloat16, device=dev)
    pos = torch.empty(n_routes, dtype=torch.int32, device=dev)
    pdl = bool(d.get("use", {}).get("launch_pdl", False))
    _x1_scatter_kernel[(T,)](x.contiguous(), plan.local, plan.rank, plan.seg, xp, pos, d["gs13"] if prenorm is None else prenorm,
                             D=EX_HIDDEN, K=TOPK, PRENORM=prenorm is not None, EPS=1e-5, PDL=pdl, num_warps=4)
    _x1_pick(h, T)[0].ph_narrow(xp, sc["colinfo"], sc["hdr"], sc["xg"], h["w13"], h["w2"], h["gs13"], h["gs2"], sc["tiles"],
                      sc["units"], sc["inter"], xp, sc["ready1"], sc["ctr"], sc["stamps"], h["grid"], 0, 1, 0,
                      6 if pdl else 0, 1 if pdl else 0)
    out = torch.empty(T, EX_HIDDEN, dtype=torch.bfloat16, device=dev)
    _x1_combine_kernel[(T,)](xp, pos, topk_weights.contiguous(), h["x1_scale"], out, D=EX_HIDDEN, K=TOPK,
                             EPS=POST_NORM_EPS, num_warps=4)
    return out


# X1 stage 6 (agent expb2): the last X1_KSPLIT GEMM2 units run as two K halves on two CTAs (PH_X1KS). Half A writes
# its FP32 partial, half B adds it to its own before the epilogue, so the sum is the same in every run.
X1_KSPLIT = 128
X1_KSPLIT_MIN_T = 1537  # turn 1 (T 753) measured slower with the 128-unit split (x0.989 t1s), turn 4 faster
X1_KSPLIT_SMALL = 32    # below X1_KSPLIT_MIN_T only the last 32 small-tile GEMM2 units split (a011: turn 1 x1.0043)


def _x1_pick(h, T):
    # (module, split table, first width) of the X1 build that serves T tokens.
    if T >= X1W_MIN_T and h.get("x1w_ok"):
        return _X1W_MOD, h["x1w_ftab"], X1W_FIRST_W
    return _X1_MOD, h["x1_ftab"], X1_FIRST_W


def _x1_plan(plan, topk_ids, local_start, h):
    sc = h["scratch"]
    ids = topk_ids.contiguous().to(torch.int32)
    n_routes = ids.numel()
    mod, ftab, first_w = _x1_pick(h, plan.T)
    # One launch: ph_plan_x1 also writes the local ids, ranks and counts (the zero fill and _count_local_kernel were two more
    # launches on the side chain the scatter waits for).
    mod.ph_plan_x1(ids, local_start, plan.local, plan.rank, plan.counts, ftab, plan.seg, sc["tiles"], sc["units"], sc["colinfo"], sc["hdr"], sc["ready1"],
                   sc["ctr"], first_w, 1 | ((X1_KSPLIT if n_routes >= X1_KSPLIT_MIN_T * TOPK else X1_KSPLIT_SMALL) << 8))
    return plan


# ======================================================================================================
# The decoder layer. Everything below is ours, except FA3 (sgl_kernel) for attention and SGLang's
# routing kernel (sigmoid, biased top-8, renormalize). SGLang's own modules are kept only as the
# fallback for any of our kernels that fails its self-check in prepare(), and for T <= 8.
# ======================================================================================================
import math as _math

import torch.nn.functional as F
from torch import nn
from torch.utils.cpp_extension import load_inline

L_HIDDEN = 8192
L_HQ, L_HKV, L_HD = 16, 2, 64
L_Q, L_KV = L_HQ * L_HD, L_HKV * L_HD
L_QKV = 2 * L_Q + 2 * L_KV
L_EXPERT = 4096
RMS_EPS = 1e-5
POST_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
ROUTER_FP32_MAX_TOKENS = 8
UNPOOL_SLICE = L_HIDDEN // 8
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
RESIDUAL_TEMPERATURE = 0.3
RESIDUAL_GATE_EPS = 1e-3
BUCKETS = ((1536, 753), (6144, 3012), (1 << 30, 16384))  # (largest T in the bucket, T the bucket is tuned at)
SWITCH_MARGIN = 0.98     # our GEMM replaces cuBLAS in a bucket only if at least 2% faster there
GEMM_TOL = 3e-3          # relative L2 between our GEMM and cuBLAS for the self-check
CONTIG_KV_MIN_T = 256    # full layers on page-size-1 caches with this many new tokens run FA3 on a contiguous K/V copy
SPLIT_KV_MIN_Q = 8192    # full layers with this many queries and a longer context run FA3 with num_splits

# ------------------------------------------------------------------------------------------------------
# Our dense GEMM (gemm.cu, sm_90a): C[M, N] = A[M, K] @ B[N, K]^T with TMA, wgmma and a persistent grid.
# ------------------------------------------------------------------------------------------------------
_GEMM_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
// Dense BF16 GEMM for sm_90a: C[M, N] = A[M, K] @ B[N, K]^T, FP32 accumulation, BF16 or FP32 output.
// One persistent CTA per SM, 3 warpgroups: warpgroup 0 is the producer (one thread issues TMA loads into a
// ring of S stages, 128B-swizzled), warpgroups 1 and 2 each own 64 rows of the 128-row tile and run
// wgmma.m64nBNk16 straight from shared memory. Tiles are visited in groups of GROUP_M row blocks so
// concurrent CTAs share B tiles in L2. The producer runs ahead into the next tile while the consumers
// store the previous one, so tile epilogues overlap loads.
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace pg {

constexpr int BM = 128, BK = 64, GROUP_M = 8;

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEV void mbar_wait(uint64_t* bar, int phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}
DEV void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
DEV void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
template <int R> DEV void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R)); }
template <int R> DEV void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R)); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEV void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }

// K-major operand with 128B swizzle: 8-row core groups 1024 bytes apart.
DEV uint64_t sw128_desc(const void* p) {
  uint64_t addr = smem_u32(p);
  return ((addr & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}

template <int N> DEV void wgmma_ss(float (&d)[N / 2], uint64_t da, uint64_t db, int scale_d);
template <> DEV void wgmma_ss<128>(float (&d)[64], uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db), "r"(scale_d));
}
template <> DEV void wgmma_ss<256>(float (&d)[128], uint64_t da, uint64_t db, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
               : "l"(da), "l"(db), "r"(scale_d));
}


template <int BN> DEV void tile_coords(int t, int num_m, int num_n, int& m_blk, int& n_blk) {
  int per_group = GROUP_M * num_n;
  int group = t / per_group;
  int first_m = group * GROUP_M;
  int gsize = min(num_m - first_m, GROUP_M);
  int r = t % per_group;
  m_blk = first_m + r % gsize;
  n_blk = r / gsize;
}

template <int BN, int S, bool OUT_F32>
__global__ void __launch_bounds__(384, 1) gemm_kernel(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_b,
                                                      void* __restrict__ c, int M, int N, int K, int ldc) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, STAGE = A_BYTES + B_BYTES;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * STAGE);
  uint64_t* empty = full + S;
  const int wg = threadIdx.x / 128, tid = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 2); }
    fence_barrier_init();
  }
  __syncthreads();
  const int num_m = (M + BM - 1) / BM, num_n = N / BN, tiles = num_m * num_n, kt_n = K / BK;
  if (wg == 0) {
    setmaxnreg_dec<40>();
    if (tid == 0) {
      int it = 0;
      for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        int m_blk, n_blk;
        tile_coords<BN>(t, num_m, num_n, m_blk, n_blk);
        for (int kt = 0; kt < kt_n; ++kt, ++it) {
          int s = it % S, ph = (it / S) & 1;
          mbar_wait(&empty[s], ph ^ 1);
          uint8_t* st = smem + s * STAGE;
          mbar_expect_tx(&full[s], STAGE);
          tma_load_2d(st, &tm_a, &full[s], kt * BK, m_blk * BM);
          tma_load_2d(st + A_BYTES, &tm_b, &full[s], kt * BK, n_blk * BN);
        }
      }
    }
    return;
  }
  setmaxnreg_inc<232>();
  const int cw = wg - 1, warp = tid / 32, lane = tid % 32;
  float acc[BN / 2];
  int it = 0;
  for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
    int m_blk, n_blk;
    tile_coords<BN>(t, num_m, num_n, m_blk, n_blk);
    int prev = -1;
    for (int kt = 0; kt < kt_n; ++kt, ++it) {
      int s = it % S, ph = (it / S) & 1;
      mbar_wait(&full[s], ph);
      uint8_t* st = smem + s * STAGE;
      wg_fence();
#pragma unroll
      for (int k = 0; k < BK / 16; ++k) {
        uint64_t da = sw128_desc(st + cw * 64 * 128 + k * 32);
        uint64_t db = sw128_desc(st + A_BYTES + k * 32);
        wgmma_ss<BN>(acc, da, db, (kt > 0 || k > 0) ? 1 : 0);
      }
      wg_commit();
      if (prev >= 0) {
        wg_wait1();
        if (tid == 0) mbar_arrive(&empty[prev]);
      }
      prev = s;
    }
    wg_wait0();
    if (tid == 0) mbar_arrive(&empty[prev]);
    // D fragment of m64nBN: value pair (4j, 4j+1) at row 16w + lane/4, columns 8j + 2(lane%4) + {0, 1};
    // pair (4j+2, 4j+3) at row + 8.
    const int row0 = m_blk * BM + cw * 64 + warp * 16 + lane / 4;
    const int col0 = n_blk * BN + 2 * (lane % 4);
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      int col = col0 + 8 * j;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int row = row0 + 8 * h;
        if (row < M) {
          float x0 = acc[4 * j + 2 * h], x1 = acc[4 * j + 2 * h + 1];
          if constexpr (OUT_F32) {
            *reinterpret_cast<float2*>(reinterpret_cast<float*>(c) + (size_t)row * ldc + col) = make_float2(x0, x1);
          } else {
            *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(c) + (size_t)row * ldc + col) = __floats2bfloat162_rn(x0, x1);
          }
        }
      }
    }
  }
}

template <int BN, int S> constexpr int smem_bytes() { return S * (BM * BK * 2 + BN * BK * 2) + 2 * S * 8 + 1024; }

}  // namespace pg

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static void ensure_encode() {
  if (g_encode) return;
  cudaDriverEntryPointQueryResult q;
  TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&g_encode, 12000, cudaEnableDefault, &q) == cudaSuccess && g_encode,
              "cuTensorMapEncodeTiled unavailable");
}
static CUtensorMap make_map(const void* ptr, int64_t rows, int64_t cols, int64_t row_stride_elems, int box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)(row_stride_elems * 2)};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
template <int BN, int S, bool F32>
static void launch(const torch::Tensor& a, const torch::Tensor& b, torch::Tensor& c, int grid) {
  static bool attr = false;
  constexpr int smem = pg::smem_bytes<BN, S>();
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(pg::gemm_kernel<BN, S, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem attr");
    attr = true;
  }
  int M = a.size(0), K = a.size(1), N = b.size(0);
  CUtensorMap ma = make_map(a.data_ptr(), M, K, a.stride(0), pg::BM);
  CUtensorMap mb = make_map(b.data_ptr(), N, K, b.stride(0), BN);
  int tiles = ((M + pg::BM - 1) / pg::BM) * (N / BN);
  int g = grid < tiles ? grid : tiles;
  pg::gemm_kernel<BN, S, F32><<<g, 384, smem, at::cuda::getCurrentCUDAStream()>>>(ma, mb, c.data_ptr(), M, N, K, (int)c.stride(0));
}
void dense_gemm(torch::Tensor a, torch::Tensor b, torch::Tensor c, int64_t bn, int64_t grid) {
  ensure_encode();
  TORCH_CHECK(a.dtype() == torch::kBFloat16 && b.dtype() == torch::kBFloat16, "bf16 operands");
  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && c.stride(1) == 1, "row-major operands");
  TORCH_CHECK(a.size(1) == b.size(1) && a.size(1) % 64 == 0 && c.size(0) == a.size(0) && c.size(1) == b.size(0), "shapes");
  TORCH_CHECK(b.size(0) % bn == 0, "N must be a multiple of the tile");
  bool f32 = c.dtype() == torch::kFloat32;
  if (bn == 256) { if (f32) launch<256, 4, true>(a, b, c, grid); else launch<256, 4, false>(a, b, c, grid); }
  else { if (f32) launch<128, 6, true>(a, b, c, grid); else launch<128, 6, false>(a, b, c, grid); }
}
"""
_gemm_mod = None
_gemm_error = None
try:
    _gemm_mod = load_inline("prefill_dense_gemm_v1", cpp_sources="void dense_gemm(torch::Tensor a, torch::Tensor b, torch::Tensor c, int64_t bn, int64_t grid);",
                            cuda_sources=_GEMM_CUDA, functions=["dense_gemm"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
except Exception as exc:  # the cuBLAS path takes over
    _gemm_error = f"{type(exc).__name__}: {str(exc)[-800:]}"


# ------------------------------------------------------------------------------------------------------
# Our residual boundaries (boundary.cu): one CTA per one or two 8192-wide rows, held in registers.
# ------------------------------------------------------------------------------------------------------
_BOUNDARY_CUDA = r"""
// Residual boundaries of the layer for 8192-wide rows. Each CTA owns ROWS rows and keeps them in registers
// across both RMS reductions. Row tensors stream through with evict-first loads and stores. The per-column
// vectors are read once per CTA, so ROWS = 2 halves their L2 traffic; the norm weights arrive as bf16 and
// 1 + w is formed in fp32, which is exact.
#include <cuda_bf16.h>
#include <stdint.h>

namespace bd {

constexpr int D = 8192;

struct F8 { float v[8]; };

__device__ __forceinline__ F8 f32x8(float4 x, float4 y) { return F8{{x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w}}; }
__device__ __forceinline__ F8 load_f32_stream(const float* p) {
  return f32x8(__ldcs(reinterpret_cast<const float4*>(p)), __ldcs(reinterpret_cast<const float4*>(p) + 1));
}
__device__ __forceinline__ F8 load_f32_cached(const float* p) {
  return f32x8(__ldg(reinterpret_cast<const float4*>(p)), __ldg(reinterpret_cast<const float4*>(p) + 1));
}
__device__ __forceinline__ F8 unpack_bf16(uint4 raw) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  F8 r;
#pragma unroll
  for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); r.v[2 * i] = f.x; r.v[2 * i + 1] = f.y; }
  return r;
}
__device__ __forceinline__ F8 load_bf16_stream(const __nv_bfloat16* p) { return unpack_bf16(__ldcs(reinterpret_cast<const uint4*>(p))); }
__device__ __forceinline__ F8 load_norm_weight(const __nv_bfloat16* p) {
  F8 r = unpack_bf16(__ldg(reinterpret_cast<const uint4*>(p)));
#pragma unroll
  for (int i = 0; i < 8; ++i) r.v[i] += 1.0f;
  return r;
}
__device__ __forceinline__ void store_f32_stream(float* p, const F8& x) {
  __stcs(reinterpret_cast<float4*>(p), make_float4(x.v[0], x.v[1], x.v[2], x.v[3]));
  __stcs(reinterpret_cast<float4*>(p) + 1, make_float4(x.v[4], x.v[5], x.v[6], x.v[7]));
}
__device__ __forceinline__ void store_bf16_stream(__nv_bfloat16* p, const F8& x) {
  uint4 raw;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(x.v[2 * i], x.v[2 * i + 1]);
  __stcs(reinterpret_cast<uint4*>(p), raw);
}

// Programmatic dependent launch (small lane): both boundaries wait for their predecessor before any load, so a PDL
// launch only hides the launch itself (glue.md: loads hoisted above the wait made the boundaries slower). The attention
// boundary triggers its dependents at its start (bet1_design A14: B past its wait 0.51 us after A, against 0.74 for a
// trigger at the end and 1.06 on a plain edge). The grid-level trigger fires only once every CTA has started, so the
// router's CTAs arrive during the boundary's last wave. A trigger after the loads cost 7 registers (3 to 2 CTAs per SM).
// Without a PDL launch both instructions are no-ops.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// Sums ROWS per-thread partials over the CTA in one barrier. Every thread gets every total.
template <int THREADS, int ROWS> __device__ __forceinline__ void cta_sum(float (&x)[ROWS], float (*scratch)[THREADS / 32]) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x[r] += __shfl_xor_sync(0xffffffff, x[r], o);
    if (lane == 0) scratch[r][warp] = x[r];
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    x[r] = lane < THREADS / 32 ? scratch[r][lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x[r] += __shfl_xor_sync(0xffffffff, x[r], o);
  }
}

// s1 = alpha1 s + beta1 rms(a); h = rms(s1) (1 + w). s1 is not stored: the FFN boundary recomputes it.
template <int THREADS, int ROWS> __global__ void __launch_bounds__(THREADS) attn_boundary(
    const float* __restrict__ s, const __nv_bfloat16* __restrict__ a, const float* __restrict__ al, const float* __restrict__ be,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ h, float* __restrict__ ra_out, int rows, float post_eps, float eps,
    float* __restrict__ zero_out) {
  constexpr int PACKS = D / (THREADS * 8);
  __shared__ float scratch[2][ROWS][THREADS / 32];
  const int row0 = blockIdx.x * ROWS;
  F8 av[ROWS][PACKS], sv[ROWS][PACKS];
  float sq[ROWS];
  pdl_wait();
  pdl_trigger();
  if (zero_out != nullptr) {  // the split-K router's logits rows (256 floats), which it adds into after this grid
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
      for (int e = threadIdx.x; e < 256 && row0 + r < rows; e += THREADS) zero_out[static_cast<int64_t>(row0 + r) * 256 + e] = 0.0f;
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    sq[r] = 0.0f;
    const int64_t base = static_cast<int64_t>(min(row0 + r, rows - 1)) * D;
#pragma unroll
    for (int p = 0; p < PACKS; ++p) {
      const int c = (threadIdx.x + p * THREADS) * 8;
      av[r][p] = load_bf16_stream(a + base + c);
      sv[r][p] = load_f32_stream(s + base + c);
#pragma unroll
      for (int i = 0; i < 8; ++i) sq[r] = fmaf(av[r][p].v[i], av[r][p].v[i], sq[r]);
    }
  }
  cta_sum<THREADS, ROWS>(sq, scratch[0]);
  float ra[ROWS], sq1[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) { ra[r] = rsqrtf(sq[r] / D + post_eps); sq1[r] = 0.0f; }
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    const int c = (threadIdx.x + p * THREADS) * 8;
    const F8 alv = load_f32_cached(al + c), bev = load_f32_cached(be + c);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sv[r][p].v[i] = alv.v[i] * sv[r][p].v[i] + bev.v[i] * (av[r][p].v[i] * ra[r]);
        sq1[r] = fmaf(sv[r][p].v[i], sv[r][p].v[i], sq1[r]);
      }
    }
  }
  cta_sum<THREADS, ROWS>(sq1, scratch[1]);
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    const int c = (threadIdx.x + p * THREADS) * 8;
    const F8 wv = load_norm_weight(w + c);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      if (row0 + r >= rows) continue;
      const float r1 = rsqrtf(sq1[r] / D + eps);
      F8 y;
#pragma unroll
      for (int i = 0; i < 8; ++i) y.v[i] = sv[r][p].v[i] * r1 * wv.v[i];
      store_bf16_stream(h + static_cast<int64_t>(row0 + r) * D + c, y);
    }
  }
  if (threadIdx.x == 0) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
      if (row0 + r < rows) ra_out[row0 + r] = ra[r];
  }
}

// s1 again from s and a; s2 = (alpha2 alpha1) s + (alpha2 beta1) rms(a) + beta2 rms(f (1 + w_f)); out = rms(s2) (1 + w_n).
template <int THREADS, int ROWS> __global__ void __launch_bounds__(THREADS) ffn_boundary(
    const float* __restrict__ s, const __nv_bfloat16* __restrict__ a, const float* __restrict__ ra_in, const __nv_bfloat16* __restrict__ f,
    const float* __restrict__ alpha, const float* __restrict__ beta_a, const float* __restrict__ beta_f,
    const __nv_bfloat16* __restrict__ wf, const __nv_bfloat16* __restrict__ wn, float* __restrict__ s2_out, __nv_bfloat16* __restrict__ out,
    int rows, float post_eps, float eps) {
  constexpr int PACKS = D / (THREADS * 8);
  __shared__ float scratch[2][ROWS][THREADS / 32];
  const int row0 = blockIdx.x * ROWS;
  F8 gv[ROWS][PACKS], sv[ROWS][PACKS];
  float sq[ROWS];
  pdl_wait();
#pragma unroll
  for (int r = 0; r < ROWS; ++r) sq[r] = 0.0f;
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    const int c = (threadIdx.x + p * THREADS) * 8;
    const F8 wv = load_norm_weight(wf + c), al = load_f32_cached(alpha + c), ba = load_f32_cached(beta_a + c);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const int row = min(row0 + r, rows - 1);
      const int64_t base = static_cast<int64_t>(row) * D;
      gv[r][p] = load_bf16_stream(f + base + c);
      sv[r][p] = load_f32_stream(s + base + c);
      const F8 av = load_bf16_stream(a + base + c);
      const float ra = __ldg(ra_in + row);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        gv[r][p].v[i] *= wv.v[i];
        sq[r] = fmaf(gv[r][p].v[i], gv[r][p].v[i], sq[r]);
        sv[r][p].v[i] = al.v[i] * sv[r][p].v[i] + ba.v[i] * (av.v[i] * ra);
      }
    }
  }
  cta_sum<THREADS, ROWS>(sq, scratch[0]);
  float rf[ROWS], sq2[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) { rf[r] = rsqrtf(sq[r] / D + post_eps); sq2[r] = 0.0f; }
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    const int c = (threadIdx.x + p * THREADS) * 8;
    const F8 bf = load_f32_cached(beta_f + c);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sv[r][p].v[i] += bf.v[i] * (gv[r][p].v[i] * rf[r]);
        sq2[r] = fmaf(sv[r][p].v[i], sv[r][p].v[i], sq2[r]);
      }
      if (row0 + r < rows) store_f32_stream(s2_out + static_cast<int64_t>(row0 + r) * D + c, sv[r][p]);
    }
  }
  cta_sum<THREADS, ROWS>(sq2, scratch[1]);
#pragma unroll
  for (int p = 0; p < PACKS; ++p) {
    const int c = (threadIdx.x + p * THREADS) * 8;
    const F8 wv = load_norm_weight(wn + c);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      if (row0 + r >= rows) continue;
      const float r2 = rsqrtf(sq2[r] / D + eps);
      F8 y;
#pragma unroll
      for (int i = 0; i < 8; ++i) y.v[i] = sv[r][p].v[i] * r2 * wv.v[i];
      store_bf16_stream(out + static_cast<int64_t>(row0 + r) * D + c, y);
    }
  }
}

template __global__ void attn_boundary<256, 1>(const float*, const __nv_bfloat16*, const float*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, int, float, float, float*);
template __global__ void ffn_boundary<256, 1>(const float*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, const float*, const float*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, float*, __nv_bfloat16*, int, float, float);
template __global__ void attn_boundary<512, 1>(const float*, const __nv_bfloat16*, const float*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, int, float, float, float*);
template __global__ void ffn_boundary<512, 1>(const float*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, const float*, const float*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, float*, __nv_bfloat16*, int, float, float);
template __global__ void attn_boundary<256, 2>(const float*, const __nv_bfloat16*, const float*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, int, float, float, float*);
template __global__ void ffn_boundary<256, 2>(const float*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, const float*, const float*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, float*, __nv_bfloat16*, int, float, float);
template __global__ void attn_boundary<512, 2>(const float*, const __nv_bfloat16*, const float*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, int, float, float, float*);
template __global__ void ffn_boundary<512, 2>(const float*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, const float*, const float*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, float*, __nv_bfloat16*, int, float, float);
template __global__ void attn_boundary<1024, 2>(const float*, const __nv_bfloat16*, const float*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, int, float, float, float*);
template __global__ void ffn_boundary<1024, 2>(const float*, const __nv_bfloat16*, const float*, const __nv_bfloat16*, const float*, const float*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, float*, __nv_bfloat16*, int, float, float);

// Persistent attn_boundary<256, 1>: one CTA per SM walks rows blockIdx.x, + gridDim.x, ... Each row's s (32 KB) and
// a (16 KB) arrive by cp.async.bulk into one of STAGES shared-memory slots, so the next row streams in while this one
// is reduced and written; attn_boundary<256, 1> loads, then computes, so DRAM idles between its waves. A slot is
// refilled right after the second sum's barrier (every thread has read it by then), under the h stores. The
// per-column vectors stay in L1: the carveout is the smallest that holds the slots (3 slots, 92 KB of L1, ran
// slower than 2 slots and 156 KB). Same column split, summation order and expressions as attn_boundary<256, 1>,
// so h and ra match it bit for bit.
constexpr int PP_THREADS = 256;
constexpr int PP_STAGES = 2;
constexpr int PP_SLOT = D * 4 + D * 2;
__device__ __forceinline__ void pp_load(uint32_t dst, const void* src, int bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void pp_load_row(uint32_t slot, uint32_t bar, const float* s, const __nv_bfloat16* a, int row) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(PP_SLOT) : "memory");
  pp_load(slot, s + static_cast<int64_t>(row) * D, D * 4, bar);
  pp_load(slot + D * 4, a + static_cast<int64_t>(row) * D, D * 2, bar);
}
__device__ __forceinline__ void pp_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred P;\n"
      "PP_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n\t"
      "@!P bra PP_WAIT;\n}" :: "r"(bar), "r"(parity) : "memory");
}
template <int STAGES> __global__ void __launch_bounds__(PP_THREADS, 1) attn_boundary_pp(
    const float* __restrict__ s, const __nv_bfloat16* __restrict__ a, const float* __restrict__ al, const float* __restrict__ be,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ h, float* __restrict__ ra_out, int rows, float post_eps, float eps,
    float* __restrict__ zero_out) {
  constexpr int PACKS = D / (PP_THREADS * 8), STEP = PP_THREADS * 8;
  extern __shared__ __align__(128) unsigned char pp_smem[];
  __shared__ __align__(8) uint64_t bar[STAGES];
  __shared__ float scratch[2][1][PP_THREADS / 32];
  const int grid = gridDim.x;
  const uint32_t buf0 = static_cast<uint32_t>(__cvta_generic_to_shared(pp_smem));
  const uint32_t bar0 = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < STAGES; ++k) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar0 + 8 * k) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n\tfence.proxy.async.shared::cta;" ::: "memory");
  }
  pdl_wait();
  pdl_trigger();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < STAGES; ++k)
      if (blockIdx.x + k * grid < rows) pp_load_row(buf0 + k * PP_SLOT, bar0 + 8 * k, s, a, blockIdx.x + k * grid);
  }
  __syncthreads();  // the barriers' init before anyone waits on them
  const float* const alt = al + threadIdx.x * 8;
  const float* const bet = be + threadIdx.x * 8;
  const __nv_bfloat16* const wt = w + threadIdx.x * 8;
  for (int it = 0;; ++it) {
    const int row = blockIdx.x + it * grid;
    if (row >= rows) break;
    const int k = it % STAGES;
    if (zero_out != nullptr) zero_out[static_cast<int64_t>(row) * 256 + threadIdx.x] = 0.0f;  // 256 threads, 256 logits
    pp_wait(bar0 + 8 * k, (it / STAGES) & 1);
    const float* const ssl = reinterpret_cast<const float*>(pp_smem + k * PP_SLOT) + threadIdx.x * 8;
    const __nv_bfloat16* const asl = reinterpret_cast<const __nv_bfloat16*>(pp_smem + k * PP_SLOT + D * 4) + threadIdx.x * 8;
    F8 av[PACKS], sv[PACKS];
    float sq[1] = {0.0f};
#pragma unroll
    for (int p = 0; p < PACKS; ++p) {
      av[p] = unpack_bf16(*reinterpret_cast<const uint4*>(asl + p * STEP));
#pragma unroll
      for (int i = 0; i < 8; ++i) sq[0] = fmaf(av[p].v[i], av[p].v[i], sq[0]);
    }
    cta_sum<PP_THREADS, 1>(sq, scratch[0]);
    const float ra = rsqrtf(sq[0] / D + post_eps);
    float sq1[1] = {0.0f};
#pragma unroll
    for (int p = 0; p < PACKS; ++p) {
      const float4* sp = reinterpret_cast<const float4*>(ssl + p * STEP);
      sv[p] = f32x8(sp[0], sp[1]);
      const F8 alv = load_f32_cached(alt + p * STEP), bev = load_f32_cached(bet + p * STEP);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sv[p].v[i] = alv.v[i] * sv[p].v[i] + bev.v[i] * (av[p].v[i] * ra);
        sq1[0] = fmaf(sv[p].v[i], sv[p].v[i], sq1[0]);
      }
    }
    cta_sum<PP_THREADS, 1>(sq1, scratch[1]);  // past its barrier every thread has read slot k
    if (threadIdx.x == 0) {
      if (row + STAGES * grid < rows) pp_load_row(buf0 + k * PP_SLOT, bar0 + 8 * k, s, a, row + STAGES * grid);
      ra_out[row] = ra;
    }
    const float r1 = rsqrtf(sq1[0] / D + eps);
    __nv_bfloat16* const hr = h + static_cast<int64_t>(row) * D + threadIdx.x * 8;
#pragma unroll
    for (int p = 0; p < PACKS; ++p) {
      const F8 wv = load_norm_weight(wt + p * STEP);
      F8 y;
#pragma unroll
      for (int i = 0; i < 8; ++i) y.v[i] = sv[p].v[i] * r1 * wv.v[i];
      store_bf16_stream(hr + p * STEP, y);
    }
  }
}
template __global__ void attn_boundary_pp<PP_STAGES>(const float*, const __nv_bfloat16*, const float*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float*, int, float, float, float*);

}  // namespace bd

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

static const __nv_bfloat16* bf(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()); }
static __nv_bfloat16* bf_out(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr()); }

static cudaLaunchConfig_t bd_config(int ctas, int threads, bool pdl, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  return cfg;
}
template <int TH, int R> static void attn_go(torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor w,
                                             torch::Tensor h, torch::Tensor ra, double post_eps, double eps, bool pdl, torch::Tensor zero) {
  const int rows = s.size(0);
  cudaLaunchAttribute attr[1];
  const cudaLaunchConfig_t cfg = bd_config((rows + R - 1) / R, TH, pdl, attr);
  float* z = zero.numel() > 0 ? zero.data_ptr<float>() : nullptr;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, bd::attn_boundary<TH, R>, s.data_ptr<float>(), bf(a), al.data_ptr<float>(), be.data_ptr<float>(),
                                    bf(w), bf_out(h), ra.data_ptr<float>(), rows, (float)post_eps, (float)eps, z));
}
template <int TH, int R> static void ffn_go(torch::Tensor s, torch::Tensor a, torch::Tensor ra, torch::Tensor f, torch::Tensor alpha,
                                            torch::Tensor beta_a, torch::Tensor beta_f, torch::Tensor wf, torch::Tensor wn,
                                            torch::Tensor s2, torch::Tensor out, double post_eps, double eps, bool pdl) {
  const int rows = s.size(0);
  cudaLaunchAttribute attr[1];
  const cudaLaunchConfig_t cfg = bd_config((rows + R - 1) / R, TH, pdl, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, bd::ffn_boundary<TH, R>, s.data_ptr<float>(), bf(a), ra.data_ptr<float>(), bf(f),
                                    alpha.data_ptr<float>(), beta_a.data_ptr<float>(), beta_f.data_ptr<float>(), bf(wf), bf(wn),
                                    s2.data_ptr<float>(), bf_out(out), rows, (float)post_eps, (float)eps));
}
#define BD_PICK(GO, ...) \
  if (threads == 256 && rows_per_cta == 1) GO<256, 1>(__VA_ARGS__); \
  else if (threads == 512 && rows_per_cta == 1) GO<512, 1>(__VA_ARGS__); \
  else if (threads == 256 && rows_per_cta == 2) GO<256, 2>(__VA_ARGS__); \
  else if (threads == 512 && rows_per_cta == 2) GO<512, 2>(__VA_ARGS__); \
  else GO<1024, 2>(__VA_ARGS__);

void attn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor w, torch::Tensor h,
                   torch::Tensor ra, double post_eps, double eps, int64_t threads, int64_t rows_per_cta, bool pdl, torch::Tensor zero) {
  TORCH_CHECK(s.is_contiguous() && a.is_contiguous() && s.size(1) == bd::D && a.size(1) == bd::D && h.is_contiguous(), "attn boundary rows");
  TORCH_CHECK(zero.numel() == 0 || (zero.dtype() == torch::kFloat32 && zero.is_contiguous() && zero.size(0) == s.size(0) && zero.size(1) == 256),
              "router logits to zero: [T, 256] fp32");
  BD_PICK(attn_go, s, a, al, be, w, h, ra, post_eps, eps, pdl, zero)
}
void attn_boundary_pp(torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor w, torch::Tensor h,
                      torch::Tensor ra, double post_eps, double eps, bool pdl, torch::Tensor zero) {
  TORCH_CHECK(s.is_contiguous() && a.is_contiguous() && s.size(1) == bd::D && a.size(1) == bd::D && h.is_contiguous(), "attn boundary rows");
  TORCH_CHECK(zero.numel() == 0 || (zero.dtype() == torch::kFloat32 && zero.is_contiguous() && zero.size(0) == s.size(0) && zero.size(1) == 256),
              "router logits to zero: [T, 256] fp32");
  const int rows = s.size(0);
  if (rows == 0) return;
  constexpr int smem = bd::PP_STAGES * bd::PP_SLOT;
  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaFuncSetAttribute(bd::attn_boundary_pp<bd::PP_STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    // the smallest carveout that holds the slots (percent of 228 KB, rounded up), so the rest stays L1
    C10_CUDA_CHECK(cudaFuncSetAttribute(bd::attn_boundary_pp<bd::PP_STAGES>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        (smem + 2048) * 100 / (228 * 1024) + 1));
  }
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = bd_config(std::min(rows, sms), bd::PP_THREADS, pdl, attr);
  cfg.dynamicSmemBytes = smem;
  float* z = zero.numel() > 0 ? zero.data_ptr<float>() : nullptr;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, bd::attn_boundary_pp<bd::PP_STAGES>, s.data_ptr<float>(), bf(a), al.data_ptr<float>(),
                                    be.data_ptr<float>(), bf(w), bf_out(h), ra.data_ptr<float>(), rows, (float)post_eps, (float)eps, z));
}
void ffn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor ra, torch::Tensor f, torch::Tensor alpha, torch::Tensor beta_a,
                  torch::Tensor beta_f, torch::Tensor wf, torch::Tensor wn, torch::Tensor s2, torch::Tensor out,
                  double post_eps, double eps, int64_t threads, int64_t rows_per_cta, bool pdl) {
  TORCH_CHECK(s.is_contiguous() && a.is_contiguous() && f.is_contiguous() && s.size(1) == bd::D && f.size(1) == bd::D, "ffn boundary rows");
  BD_PICK(ffn_go, s, a, ra, f, alpha, beta_a, beta_f, wf, wn, s2, out, post_eps, eps, pdl)
}

"""
_BOUNDARY_DECLS = """void attn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor w, torch::Tensor h, torch::Tensor ra, double post_eps, double eps, int64_t threads, int64_t rows_per_cta, bool pdl, torch::Tensor zero);
void ffn_boundary(torch::Tensor s, torch::Tensor a, torch::Tensor ra, torch::Tensor f, torch::Tensor alpha, torch::Tensor beta_a, torch::Tensor beta_f, torch::Tensor wf, torch::Tensor wn, torch::Tensor s2, torch::Tensor out, double post_eps, double eps, int64_t threads, int64_t rows_per_cta, bool pdl);
void attn_boundary_pp(torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor w, torch::Tensor h, torch::Tensor ra, double post_eps, double eps, bool pdl, torch::Tensor zero);"""
ATTN_BOUNDARY_LAUNCH = (256, 1)  # (threads, rows per CTA), measured best at 753 to 16384 tokens (a017: 512x1 loses
                                 # 1 to 10 us on every turn shape)
FFN_BOUNDARY_LAUNCH = (512, 2)
ATTN_BD_PP_MIN_T = 512  # bd::attn_boundary_pp from here up (isolated, after a 512 MB flush: T 753 22.5 vs 23.5 us,
                        # 3012 60.5 vs 63.6, 16384 277 vs 292; T 300 14.9 vs 13.7, too few rows for 132 CTAs)
_bd_mod = None
_bd_error = None
try:
    _bd_mod = load_inline("prefill_boundary_v4",cpp_sources=_BOUNDARY_DECLS, cuda_sources=_BOUNDARY_CUDA,
                          functions=["attn_boundary", "ffn_boundary", "attn_boundary_pp"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
except Exception as exc:  # the Triton boundaries take over
    _bd_error = f"{type(exc).__name__}: {str(exc)[-800:]}"


# ------------------------------------------------------------------------------------------------------
# cuBLASLt with an explicit algorithm (epi, card D): prepare() asks cuBLASLt's heuristic for its top candidates
# per (GEMM, bucket), times them in a sustained graph and keeps the fastest. At run time the tuned algorithm is
# applied to the actual token count after cublasLtMatmulAlgoCheck; a refused check falls back to cuBLAS.
# ------------------------------------------------------------------------------------------------------
_LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace lt {
using Key = std::tuple<int64_t, int64_t, int64_t, int>;  // tuned M, N, K, f32 output
struct Descs { cublasLtMatmulDesc_t op = nullptr; cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr; };
static cublasLtHandle_t handle_ = nullptr;
static std::map<Key, std::vector<cublasLtMatmulHeuristicResult_t>> table_;

static cublasStatus_t make_descs(Descs& d, int64_t M, int64_t N, int64_t K, bool f32) {
  cublasStatus_t st = cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (st != CUBLAS_STATUS_SUCCESS) return st;
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  // column-major view: C^T [N, M] = W [K, N]^T x A^T [K, M]
  if ((st = cublasLtMatrixLayoutCreate(&d.la, CUDA_R_16BF, K, N, K)) != CUBLAS_STATUS_SUCCESS) return st;
  if ((st = cublasLtMatrixLayoutCreate(&d.lb, CUDA_R_16BF, K, M, K)) != CUBLAS_STATUS_SUCCESS) return st;
  return cublasLtMatrixLayoutCreate(&d.lc, f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
}
static void free_descs(Descs& d) {
  if (d.lc) cublasLtMatrixLayoutDestroy(d.lc);
  if (d.lb) cublasLtMatrixLayoutDestroy(d.lb);
  if (d.la) cublasLtMatrixLayoutDestroy(d.la);
  if (d.op) cublasLtMatmulDescDestroy(d.op);
}
static std::string describe(const cublasLtMatmulHeuristicResult_t& r) {
  int id = 0, tile = 0, splitk = 0, red = 0, swz = 0, stages = 0, cluster = 0;
  size_t w = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &w);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &w);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &w);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &w);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz), &w);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages), &w);
  cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster), &w);
  char buf[160];
  snprintf(buf, sizeof(buf), "tile%d sk%d red%d swz%d st%d cl%d waves%.2f ws%zu", tile, splitk, red, swz, stages, cluster,
           r.wavesCount, r.workspaceSize);
  return buf;
}
}  // namespace lt

std::vector<std::string> lt_find(int64_t M, int64_t N, int64_t K, bool f32, int64_t max_algos, int64_t ws_bytes) {
  if (!lt::handle_ && cublasLtCreate(&lt::handle_) != CUBLAS_STATUS_SUCCESS) return {"error cublasLtCreate"};
  lt::Descs d;
  cublasStatus_t st = lt::make_descs(d, M, N, K, f32);
  std::vector<cublasLtMatmulHeuristicResult_t> res(max_algos);
  int n = 0;
  cublasLtMatmulPreference_t pref = nullptr;
  size_t ws = (size_t)ws_bytes;
  if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceCreate(&pref);
  if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulAlgoGetHeuristic(lt::handle_, d.op, d.la, d.lb, d.lc, d.lc, pref, (int)max_algos, res.data(), &n);
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  lt::free_descs(d);
  if (st != CUBLAS_STATUS_SUCCESS) return {"error heuristic " + std::to_string((int)st)};
  res.resize(n);
  lt::table_[lt::Key{M, N, K, f32 ? 1 : 0}] = res;
  std::vector<std::string> out;
  for (const auto& r : res) out.push_back(lt::describe(r));
  return out;
}

// Runs candidate idx found for tuned_m on a's real row count. Returns 0, or a nonzero status with nothing launched.
int64_t lt_mm(torch::Tensor a, torch::Tensor w, torch::Tensor c, torch::Tensor ws, int64_t tuned_m, int64_t idx) {
  TORCH_CHECK(a.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && a.is_contiguous() && w.is_contiguous() && c.is_contiguous(),
              "bf16 contiguous operands");
  const int64_t M = a.size(0), N = w.size(0), K = a.size(1);
  TORCH_CHECK(w.size(1) == K && c.size(0) == M && c.size(1) == N, "shapes");
  const bool f32 = c.dtype() == torch::kFloat32;
  auto it = lt::table_.find(lt::Key{tuned_m, N, K, f32 ? 1 : 0});
  if (it == lt::table_.end() || idx < 0 || idx >= (int64_t)it->second.size()) return -1;
  const cublasLtMatmulAlgo_t* algo = &it->second[idx].algo;
  lt::Descs d;
  cublasStatus_t st = lt::make_descs(d, M, N, K, f32);
  const size_t ws_bytes = (size_t)(ws.numel() * ws.element_size());
  if (st == CUBLAS_STATUS_SUCCESS) {
    cublasLtMatmulHeuristicResult_t check;
    st = cublasLtMatmulAlgoCheck(lt::handle_, d.op, d.la, d.lb, d.lc, d.lc, algo, &check);
    if (st == CUBLAS_STATUS_SUCCESS && check.workspaceSize > ws_bytes) st = CUBLAS_STATUS_NOT_SUPPORTED;
  }
  const float alpha = 1.0f, beta = 0.0f;
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmul(lt::handle_, d.op, &alpha, w.data_ptr(), d.la, a.data_ptr(), d.lb, &beta, c.data_ptr(), d.lc, c.data_ptr(), d.lc,
                        algo, ws.data_ptr(), ws_bytes, at::cuda::getCurrentCUDAStream());
  lt::free_descs(d);
  return (int64_t)st;
}
"""


def _lt_flags():
    import glob
    import os
    import site
    roots = [d for d in site.getsitepackages()] + ["/opt/sglang/lib/python3.12/site-packages"]
    libs = sorted({p for r in roots for p in glob.glob(r + "/nvidia/*/lib/libcublasLt.so.*")})
    libs = libs or sorted(glob.glob("/usr/local/cuda/lib64/libcublasLt.so.*"))
    incs = sorted({os.path.dirname(p) for r in roots for p in glob.glob(r + "/nvidia/*/include/cublasLt.h")})
    if not libs:
        return [], incs
    lib_dir, lib = os.path.dirname(libs[-1]), os.path.basename(libs[-1])
    return [f"-L{lib_dir}", f"-l:{lib}", f"-Wl,-rpath,{lib_dir}"], incs


LT_MAX_ALGOS = 16
LT_WS_BYTES = 32 << 20
LT_BUCKETS = (2,)         # 16384 tokens only. At 753 the picks lost 3 us at turn 1; at 3012 they read +0.2% then -0.1% (noise).
# Fixed cuBLASLt algorithms per 16K GEMM (agent pin), by descriptor, first one present and correct wins, else cuBLAS's
# default. Chosen from 12 prepares in two containers (spread.py): timing in prepare() picked a different pooler or
# unpooler algorithm almost every time (candidates within 0.5%), which moved first-turn readings by about 0.2%.
# Interleaved, cooled timings ranked these first in both containers. The router stays on cuBLAS (Lt ties it).
LT_PINS = {"qkv": ("tile24 sk1 red0 swz0 st35 cl0",),
           "o": ("tile201 sk1 red0 swz0 st35 cl0", "tile197 sk1 red0 swz0 st35 cl0"),
           "pooler": ("tile24 sk1 red0 swz0 st35 cl0", "tile29 sk1 red0 swz0 st35 cl0"),
           "unpooler": ("tile201 sk1 red0 swz0 st35 cl0", "tile197 sk1 red0 swz0 st35 cl0")}
_lt_mod = None
_lt_error = None
try:
    _LT_LDF, _LT_INC = _lt_flags()
    # NOTE: no device code, so g++ builds it (nvcc's front end has hit an internal error on the STL maps).
    _lt_mod = load_inline("prefill_lt_epi_v1", cpp_sources=_LT_SRC, functions=["lt_find", "lt_mm"], with_cuda=True,
                          extra_cflags=["-O2"], extra_ldflags=_LT_LDF, extra_include_paths=_LT_INC, verbose=False)
except Exception as exc:  # cuBLAS's default pick takes over
    _lt_error = f"{type(exc).__name__}: {str(exc)[-800:]}"

# ------------------------------------------------------------------------------------------------------
# GEMM picks (small lane, fix 1). Lane D measured these in the layer (batch1/D_tiling/gpu_run.json): its keep set
# (753: unpooler QuACK 256x192; 3012: router Lt tile33) and the members of its best set whose paired in-layer gain
# cleared its noise check (753: pooler Lt tile32; 3012: qkv Lt tile496, unpooler QuACK 256x192). Algorithm ids and
# heuristic orders can move between machines (pin.md), so prepare() rebuilds each Lt pick from its full descriptor
# (id, tile, stages, split-K, reduction, swizzle, custom option, inner shape, cluster), runs it against the GEMM's
# current choice, and keeps it only if it matches (and, for the router, picks the same experts). A refused
# cublasLtMatmulAlgoCheck at run time falls back to the current choice.
# ------------------------------------------------------------------------------------------------------
GEMM_PICKS = {("pooler", 0): "lt:a66t32s35k1r0w0c5i0cl3", ("unpooler", 0): "quack256x192x1x1x0", ("o", 0): "quack128x192x2x1x1",
              ("qkv", 1): "lt:a66t496s35k1r0w0c5i0cl2", ("router", 1): "lt:a66t33s35k1r0w0c3i0cl5",
              ("unpooler", 1): "quack256x192x1x1x0",
              ("qkv", 2): "quack256x192x1x2x0", ("unpooler", 2): "quack256x192x2x1x0"}
PICK_MAX_T = (1536, 3072, 1 << 30)  # largest T a bucket's picks run at (lane D: the 3012 router pick loses 4% at 6144)
PICK_ROUTER_TOL = 1e-4
import re as _re

_LTP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <vector>

namespace ltp {
static cublasLtHandle_t handle_ = nullptr;
struct Descs { cublasLtMatmulDesc_t op = nullptr; cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr; };

static cublasStatus_t make_descs(Descs& d, int64_t M, int64_t N, int64_t K, bool f32) {
  cublasStatus_t st = cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (st != CUBLAS_STATUS_SUCCESS) return st;
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  // column-major view: C^T [N, M] = W [K, N]^T x A^T [K, M], as in lt_find
  if ((st = cublasLtMatrixLayoutCreate(&d.la, CUDA_R_16BF, K, N, K)) != CUBLAS_STATUS_SUCCESS) return st;
  if ((st = cublasLtMatrixLayoutCreate(&d.lb, CUDA_R_16BF, K, M, K)) != CUBLAS_STATUS_SUCCESS) return st;
  return cublasLtMatrixLayoutCreate(&d.lc, f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
}
static void free_descs(Descs& d) {
  if (d.lc) cublasLtMatrixLayoutDestroy(d.lc);
  if (d.lb) cublasLtMatrixLayoutDestroy(d.lb);
  if (d.la) cublasLtMatrixLayoutDestroy(d.la);
  if (d.op) cublasLtMatmulDescDestroy(d.op);
}
template <typename T> static T get(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoConfigAttributes_t attr) {
  T v{};
  size_t w = 0;
  cublasLtMatmulAlgoConfigGetAttribute(&a, attr, &v, sizeof(v), &w);
  return v;
}
template <typename T> static void put(cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoConfigAttributes_t attr, int64_t v) {
  const T x = static_cast<T>(v);
  cublasLtMatmulAlgoConfigSetAttribute(&a, attr, &x, sizeof(x));
}
// The descriptor lane D's labels spell: id, tile, stages, split-K, reduction, swizzle, custom option, inner shape, cluster.
static std::vector<int64_t> key_of(const cublasLtMatmulAlgo_t& a) {
  return {get<int32_t>(a, CUBLASLT_ALGO_CONFIG_ID), get<uint32_t>(a, CUBLASLT_ALGO_CONFIG_TILE_ID), get<uint32_t>(a, CUBLASLT_ALGO_CONFIG_STAGES_ID),
          get<int32_t>(a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM), get<uint32_t>(a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME),
          get<uint32_t>(a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING), get<uint32_t>(a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION),
          get<uint16_t>(a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID), get<uint16_t>(a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)};
}
static void apply(cublasLtMatmulAlgo_t& a, const std::vector<int64_t>& key) {
  put<uint32_t>(a, CUBLASLT_ALGO_CONFIG_TILE_ID, key[1]);
  put<uint32_t>(a, CUBLASLT_ALGO_CONFIG_STAGES_ID, key[2]);
  put<int32_t>(a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, key[3]);
  put<uint32_t>(a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, key[4]);
  put<uint32_t>(a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, key[5]);
  put<uint32_t>(a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, key[6]);
  put<uint16_t>(a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, key[7]);
  put<uint16_t>(a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, key[8]);
}
static bool usable(const Descs& d, const cublasLtMatmulAlgo_t& a, const std::vector<int64_t>& key, size_t ws) {
  if (key_of(a) != key) return false;
  cublasLtMatmulHeuristicResult_t r;
  std::memset(&r, 0, sizeof(r));
  return cublasLtMatmulAlgoCheck(handle_, d.op, d.la, d.lb, d.lc, d.lc, &a, &r) == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= ws;
}
static std::vector<int64_t> words(int64_t how, const cublasLtMatmulAlgo_t& a) {
  std::vector<int64_t> out(9);
  out[0] = how;
  std::memcpy(out.data() + 1, a.data, sizeof(a.data));
  return out;
}
}  // namespace ltp

// {how, 8 algo words}: how 0 is a heuristic result as it is, 1 a heuristic result of the same id with the descriptor
// applied, 2 cublasLtMatmulAlgoInit with the descriptor applied. {-1}: no usable algorithm has this descriptor.
std::vector<int64_t> ltp_find(int64_t M, int64_t N, int64_t K, bool f32, std::vector<int64_t> key, int64_t ws_bytes) {
  TORCH_CHECK(key.size() == 9, "9 descriptor fields");
  if (!ltp::handle_ && cublasLtCreate(&ltp::handle_) != CUBLAS_STATUS_SUCCESS) return {-1};
  ltp::Descs d;
  std::vector<int64_t> found = {-1};
  const size_t ws = (size_t)ws_bytes;
  if (ltp::make_descs(d, M, N, K, f32) == CUBLAS_STATUS_SUCCESS) {
    std::vector<cublasLtMatmulHeuristicResult_t> res(32);
    int n = 0;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasStatus_t st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulAlgoGetHeuristic(ltp::handle_, d.op, d.la, d.lb, d.lc, d.lc, pref, 32, res.data(), &n);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS) n = 0;
    for (int i = 0; i < n && found[0] < 0; ++i)
      if (ltp::usable(d, res[i].algo, key, ws)) found = ltp::words(0, res[i].algo);
    for (int i = 0; i < n && found[0] < 0; ++i) {
      if (ltp::get<int32_t>(res[i].algo, CUBLASLT_ALGO_CONFIG_ID) != key[0]) continue;
      cublasLtMatmulAlgo_t a = res[i].algo;
      ltp::apply(a, key);
      if (ltp::usable(d, a, key, ws)) found = ltp::words(1, a);
    }
    if (found[0] < 0) {
      const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;
      cublasLtMatmulAlgo_t a;
      if (cublasLtMatmulAlgoInit(ltp::handle_, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)key[0], &a) == CUBLAS_STATUS_SUCCESS) {
        ltp::apply(a, key);
        if (ltp::usable(d, a, key, ws)) found = ltp::words(2, a);
      }
    }
  }
  ltp::free_descs(d);
  return found;
}

// Runs the algorithm in algo_words on a's real row count. Returns 0, or a nonzero status with nothing launched.
int64_t ltp_mm(torch::Tensor a, torch::Tensor w, torch::Tensor c, torch::Tensor ws, std::vector<int64_t> algo_words) {
  TORCH_CHECK(a.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && a.is_contiguous() && w.is_contiguous() && c.is_contiguous(),
              "bf16 contiguous operands");
  TORCH_CHECK(algo_words.size() == 8, "8 algo words");
  if (!ltp::handle_ && cublasLtCreate(&ltp::handle_) != CUBLAS_STATUS_SUCCESS) return -2;
  const int64_t M = a.size(0), N = w.size(0), K = a.size(1);
  TORCH_CHECK(w.size(1) == K && c.size(0) == M && c.size(1) == N, "shapes");
  const bool f32 = c.dtype() == torch::kFloat32;
  cublasLtMatmulAlgo_t algo;
  std::memcpy(algo.data, algo_words.data(), sizeof(algo.data));
  ltp::Descs d;
  cublasStatus_t st = ltp::make_descs(d, M, N, K, f32);
  const size_t ws_bytes = (size_t)(ws.numel() * ws.element_size());
  if (st == CUBLAS_STATUS_SUCCESS) {
    cublasLtMatmulHeuristicResult_t check;
    st = cublasLtMatmulAlgoCheck(ltp::handle_, d.op, d.la, d.lb, d.lc, d.lc, &algo, &check);
    if (st == CUBLAS_STATUS_SUCCESS && check.workspaceSize > ws_bytes) st = CUBLAS_STATUS_NOT_SUPPORTED;
  }
  const float alpha = 1.0f, beta = 0.0f;
  if (st == CUBLAS_STATUS_SUCCESS)
    st = cublasLtMatmul(ltp::handle_, d.op, &alpha, w.data_ptr(), d.la, a.data_ptr(), d.lb, &beta, c.data_ptr(), d.lc, c.data_ptr(), d.lc,
                        &algo, ws.data_ptr(), ws_bytes, at::cuda::getCurrentCUDAStream());
  ltp::free_descs(d);
  return (int64_t)st;
}
"""
_ltp_mod = None
_ltp_error = None
try:
    _LTP_LDF, _LTP_INC = _lt_flags()
    # NOTE: no device code, so g++ builds it, as for prefill_lt_epi_v1.
    _ltp_mod = load_inline("small_ltpick_v1", cpp_sources=_LTP_SRC, functions=["ltp_find", "ltp_mm"], with_cuda=True,
                           extra_cflags=["-O2"], extra_ldflags=_LTP_LDF, extra_include_paths=_LTP_INC, verbose=False)
except Exception as exc:  # the current choices stay
    _ltp_error = f"{type(exc).__name__}: {str(exc)[-800:]}"


def _pick_spec(label):
    if label.startswith("quack"):
        tile_m, tile_n, cluster_m, cluster_n, pingpong = (int(v) for v in label[len("quack"):].split("x"))
        return "q", (tile_m, tile_n, cluster_m, cluster_n, bool(pingpong))
    fields = _re.fullmatch(r"lt:a(\d+)t(\d+)s(\d+)k(\d+)r(\d+)w(\d+)c(\d+)i(\d+)cl(\d+)", label).groups()
    return "lt", [int(v) for v in fields]


def _picked(state, name, x, T):
    b = _bucket(T)
    pick = state["gemm_pick"].get((name, b)) if T <= PICK_MAX_T[b] else None
    if pick is None:
        return None
    kind, arg = pick
    w = state["gemm_w"][name]
    if kind == "q":
        return _quack(x, w, arg)
    f32 = name == "router"
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    ws = state["lt_ws"]["side" if f32 else "main"]
    return out if _ltp_mod.ltp_mm(x.contiguous(), w, out, ws, arg) == 0 else None


# ------------------------------------------------------------------------------------------------------
# Router (small lane, fix 2): at T <= SRT_MAX_T the router is one cluster split-K kernel that writes the [T, 256]
# logits, with the split-K reduce and the hi + lo add done in the cluster. cuBLAS runs this GEMM at 753 tokens as
# nvjet 64x96 split-K 2 plus cublasLt's splitKreduce, then the hi + lo add: 15.1 us on the main path against a
# 7.7 us floor (lane A). Sean's pf-b2 v1 showed that split 2 over K halves [0, K/2) and [K/2, K) reproduces
# cuBLAS's logits bit for bit at 753 (and not at 1506, where cuBLAS splits differently), so this kernel keeps
# split 2 and that order: (hi_k0 + hi_k1) + (lo_k0 + lo_k1).
# Tiles are 64 rows by 52 experts. B is the router repacked per 52 experts as [hi rows; lo rows] (104 rows, 5 blocks,
# the last padded with zero rows), so the 753-token case is 12 x 5 tiles x 2 K halves = 120 CTAs in one wave
# (Sean's 64 x 64 tiles gave 96 CTAs). A cluster is 2 K halves x SRT_MS m tiles. With SRT_MS > 1 the CTAs of one
# K half share their B tile by TMA multicast, each loading a slice of whole 8-row swizzle atoms. Each CTA stages its
# FP32 partial in its own (drained) stage ring; after a cluster barrier the two CTAs of a K pair each sum half the
# rows over both partials (DSMEM) and store the logits. The producer thread waits on griddepcontrol before its first
# load, so a PDL launch hides the launch and the barrier setup behind the attention boundary's tail.
# prepare() checks each cluster shape bit for bit against cuBLAS at 753 tokens, times it against cuBLAS's split-K
# GEMM, and keeps the fastest only if it is at least SRT_MARGIN faster.
# ------------------------------------------------------------------------------------------------------
SRT_MAX_T = 1024        # Sean's split 2 changed 2 routes at 1506 (cuBLAS splits differently there)
SRT_E = 52              # experts per tile; B tile 2 x 52 rows
SRT_BLOCKS = (N_EXPERTS + SRT_E - 1) // SRT_E
SRT_VARIANTS = (2, 4, 1)  # m tiles per cluster (cluster 2 x m); prepare() keeps the fastest that fits one wave
SRT_MARGIN = 0.9
SRT_CHECK_T = 753


def _srt_wgmma(n):
    regs = n // 2
    d_ops = ", ".join(f"%{i}" for i in range(regs))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(regs))
    return (f"DEV void wgmma_n{n}(float (&d)[{regs}], uint64_t da, uint64_t db, int scale_d) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{regs + 2}, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d_ops}}}, %{regs}, %{regs + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
            f'               : {outs}\n'
            f'               : "l"(da), "l"(db), "r"(scale_d));\n}}\n')


_SRT_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cudaTypedefs.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace srt {

constexpr int BM = 64, BK = 64, E = @E@, BN = 2 * E, NE = 256, ST = 8, THREADS = 256;
constexpr int NBLK = (NE + E - 1) / E;
constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, STAGE = A_BYTES + B_BYTES;
constexpr int RED_STRIDE = BN + 4;  // floats per staged partial row: 16-byte rows, rows on different banks
constexpr int SMEM = ST * STAGE + 2 * ST * 8 + 1024;
static_assert(STAGE % 1024 == 0, "stages stay 1024-byte aligned for the 128B swizzle");
static_assert(E % 4 == 0 && (NE - (NBLK - 1) * E) % 4 == 0, "float4 expert groups never straddle the last expert");
static_assert(BM * RED_STRIDE * 4 <= ST * STAGE, "the staged partial fits in the stage ring");

// The B slice each m tile of a K half loads and multicasts: whole 8-row swizzle atoms, the first one larger.
template <int MS> struct Slice {
  static constexpr int OTHER = MS == 1 ? BN : (MS == 2 ? 48 : 24);
  static constexpr int FIRST = BN - (MS - 1) * OTHER;
  static_assert(FIRST > 0 && FIRST <= 256 && FIRST % 8 == 0 && OTHER % 8 == 0, "slices of whole swizzle atoms");
  static __host__ __device__ constexpr int offset(int ms) { return ms == 0 ? 0 : FIRST + (ms - 1) * OTHER; }
};

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEV void mbar_wait(uint64_t* bar, int phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}
DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_arrive_remote(uint64_t* bar, uint32_t rank) {
  // CUTLASS's consumer_release form: no .release.cluster, which ptxas lowers to a MEMBAR.ALL.GPU per stage (41 us -> ? at 753)
  asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [ra];\n}"
               :: "r"(smem_u32(bar)), "r"(rank) : "memory");
}
DEV void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
DEV void tma_load_2d_mc(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%4, %5}], [%2], %3;"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "h"(mask), "r"(c0), "r"(c1) : "memory");
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEV void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV float4 ld_cluster4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEV void st_shared2(uint32_t addr, float a, float b) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}
DEV uint64_t sw128_desc(const void* p) {
  uint64_t addr = smem_u32(p);
  return ((addr & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
//@WGMMA@

// grid (2 MS, m groups x NBLK), cluster (2 MS, 1, 1). Rank r is K half r / MS and m tile r % MS of the group's MS
// m tiles; blockIdx.y is m group y / NBLK and n block y % NBLK. Warpgroup 0's thread 0 is the TMA producer;
// warpgroup 1 runs wgmma m64nBNk16 over this CTA's K half.
template <int MS>
__global__ void __launch_bounds__(THREADS, 2) router_kernel(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_b0,
                                                            const __grid_constant__ CUtensorMap tm_b1, float* __restrict__ out, int M, int K) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + ST * STAGE);
  uint64_t* empty = full + ST;
  const int rank = blockIdx.x, kh = rank / MS, ms = rank % MS;
  const int n_blk = blockIdx.y % NBLK, m_blk = (blockIdx.y / NBLK) * MS + ms;
  const int nk = K / (2 * BK), kb0 = kh * nk;
  // an m tile wholly past M (its group's last tiles) loads the last real tile and stores nothing
  const int a_row = min(m_blk, (M + BM - 1) / BM - 1) * BM;
  const int wg = threadIdx.x / 128, tid = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], MS); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_sync();
  if (wg == 0) {
    if (tid == 0) {
      pdl_wait();  // h comes from the attention boundary just before
      const uint16_t mask = static_cast<uint16_t>(((1u << MS) - 1u) << (kh * MS));
      const int slice = Slice<MS>::offset(ms);
      for (int i = 0; i < nk; ++i) {
        const int s = i % ST, ph = (i / ST) & 1;
        mbar_wait(&empty[s], ph ^ 1);
        uint8_t* st = smem + s * STAGE;
        mbar_expect_tx(&full[s], STAGE);
        const int k0 = (kb0 + i) * BK;
        tma_load_2d(st, &tm_a, &full[s], k0, a_row);
        if (MS == 1) tma_load_2d(st + A_BYTES, &tm_b0, &full[s], k0, n_blk * BN);
        else tma_load_2d_mc(st + A_BYTES + slice * 128, ms == 0 ? &tm_b0 : &tm_b1, &full[s], k0, n_blk * BN + slice, mask);
      }
    }
    __syncwarp();
    cluster_sync();
    cluster_sync();
    return;
  }
  const int warp = tid / 32, lane = tid % 32;
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) acc[i] = 0.0f;
  int prev = -1;
  for (int i = 0; i < nk; ++i) {
    const int s = i % ST, ph = (i / ST) & 1;
    mbar_wait(&full[s], ph);
    uint8_t* st = smem + s * STAGE;
    wg_fence();
#pragma unroll
    for (int k = 0; k < BK / 16; ++k)
      wgmma_n@BN@(acc, sw128_desc(st + k * 32), sw128_desc(st + A_BYTES + k * 32), (i > 0 || k > 0) ? 1 : 0);
    wg_commit();
    if (prev >= 0) {
      wg_wait1();
      // every producer of this K half multicasts into slot prev, so each needs every consumer's release
      if (tid < MS) mbar_arrive_remote(&empty[prev], kh * MS + tid);
    }
    prev = s;
  }
  wg_wait0();
  // NOTE: every K block this CTA was sent is consumed, so no peer writes this ring again and the partial may overwrite it.
  const uint32_t red = smem_u32(smem);
  const int r0 = warp * 16 + lane / 4;
#pragma unroll
  for (int j = 0; j < BN / 8; ++j) {
    const int c = 8 * j + 2 * (lane % 4);
    st_shared2(red + static_cast<uint32_t>((r0 * RED_STRIDE + c) * 4), acc[4 * j], acc[4 * j + 1]);
    st_shared2(red + static_cast<uint32_t>(((r0 + 8) * RED_STRIDE + c) * 4), acc[4 * j + 2], acc[4 * j + 3]);
  }
  cluster_sync();
  constexpr int Q = E / 4;
  const uint32_t rank_k0 = ms, rank_k1 = MS + ms;
  for (int it = tid; it < (BM / 2) * Q; it += 128) {
    const int row = kh * (BM / 2) + it / Q, q = it % Q;
    const int grow = m_blk * BM + row, e = n_blk * E + 4 * q;
    if (grow >= M || e >= NE) continue;
    const uint32_t hi = red + static_cast<uint32_t>((row * RED_STRIDE + 4 * q) * 4), lo = hi + E * 4;
    const float4 h0 = ld_cluster4(mapa(hi, rank_k0)), h1 = ld_cluster4(mapa(hi, rank_k1));
    const float4 l0 = ld_cluster4(mapa(lo, rank_k0)), l1 = ld_cluster4(mapa(lo, rank_k1));
    *reinterpret_cast<float4*>(out + static_cast<size_t>(grow) * NE + e) =
        make_float4((h0.x + h1.x) + (l0.x + l1.x), (h0.y + h1.y) + (l0.y + l1.y), (h0.z + h1.z) + (l0.z + l1.z), (h0.w + h1.w) + (l0.w + l1.w));
  }
  // no CTA leaves while a peer may still read its partial
  cluster_sync();
}

}  // namespace srt

static PFN_cuTensorMapEncodeTiled_v12000 srt_encode = nullptr;
static CUtensorMap srt_map(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  if (srt_encode == nullptr) {
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&srt_encode, 12000, cudaEnableDefault, &q) == cudaSuccess && srt_encode,
                "cuTensorMapEncodeTiled unavailable");
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)(cols * 2)};
  cuuint32_t box[2] = {(cuuint32_t)srt::BK, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = srt_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

static int srt_groups(int64_t M, int ms) {
  const int m_tiles = (int)((M + srt::BM - 1) / srt::BM);
  return (m_tiles + ms - 1) / ms * srt::NBLK;
}

template <int MS> static cudaLaunchConfig_t srt_config(int groups, bool pdl, cudaLaunchAttribute* attr) {
  static bool smem_set = false;
  if (!smem_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(srt::router_kernel<MS>, cudaFuncAttributeMaxDynamicSharedMemorySize, srt::SMEM));
    smem_set = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2 * MS, groups, 1);
  cfg.blockDim = dim3(srt::THREADS);
  cfg.dynamicSmemBytes = srt::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2 * MS;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 2 : 1;
  return cfg;
}

template <int MS> static void srt_launch(torch::Tensor h, torch::Tensor w, torch::Tensor out, bool pdl) {
  const int64_t M = h.size(0), K = h.size(1), rows = w.size(0);
  const CUtensorMap ma = srt_map(h.data_ptr(), M, K, srt::BM);
  const CUtensorMap mb0 = srt_map(w.data_ptr(), rows, K, srt::Slice<MS>::FIRST);
  const CUtensorMap mb1 = srt_map(w.data_ptr(), rows, K, srt::Slice<MS>::OTHER);
  cudaLaunchAttribute attr[2];
  const cudaLaunchConfig_t cfg = srt_config<MS>(srt_groups(M, MS), pdl, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, srt::router_kernel<MS>, ma, mb0, mb1, out.data_ptr<float>(), (int)M, (int)K));
}

void router_logits(torch::Tensor h, torch::Tensor w, torch::Tensor out, int64_t ms, bool pdl) {
  TORCH_CHECK(h.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && out.dtype() == torch::kFloat32, "dtypes");
  TORCH_CHECK(h.is_contiguous() && w.is_contiguous() && out.is_contiguous(), "contiguous operands");
  TORCH_CHECK(h.size(0) > 0 && w.size(0) == srt::NBLK * srt::BN && h.size(1) == w.size(1) && h.size(1) % (2 * srt::BK) == 0, "shapes");
  TORCH_CHECK(out.size(0) == h.size(0) && out.size(1) == srt::NE, "out [T, 256]");
  if (ms == 1) srt_launch<1>(h, w, out, pdl);
  else if (ms == 2) srt_launch<2>(h, w, out, pdl);
  else if (ms == 4) srt_launch<4>(h, w, out, pdl);
  else TORCH_CHECK(false, "m tiles per cluster: 1, 2 or 4");
}

// Clusters of this shape that can be resident at once, and the clusters a T-token call launches.
std::vector<int64_t> router_fit(int64_t ms, int64_t T) {
  cudaLaunchAttribute attr[2];
  int n = 0;
  const int groups = srt_groups(T, (int)ms);
  if (ms == 1) { const cudaLaunchConfig_t cfg = srt_config<1>(groups, false, attr); C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, srt::router_kernel<1>, &cfg)); }
  else if (ms == 2) { const cudaLaunchConfig_t cfg = srt_config<2>(groups, false, attr); C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, srt::router_kernel<2>, &cfg)); }
  else if (ms == 4) { const cudaLaunchConfig_t cfg = srt_config<4>(groups, false, attr); C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, srt::router_kernel<4>, &cfg)); }
  else TORCH_CHECK(false, "m tiles per cluster: 1, 2 or 4");
  return {n, groups};
}
"""
_srt_mod = None
_srt_error = None
try:
    _srt_mod = load_inline("small_router_v1",
                           cpp_sources="void router_logits(torch::Tensor h, torch::Tensor w, torch::Tensor out, int64_t ms, bool pdl);\n"
                                       "std::vector<int64_t> router_fit(int64_t ms, int64_t T);",
                           cuda_sources=_SRT_CUDA.replace("@E@", str(SRT_E)).replace("@BN@", str(2 * SRT_E)).replace("//@WGMMA@", _srt_wgmma(2 * SRT_E)),
                           functions=["router_logits", "router_fit"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
except Exception as exc:  # cuBLAS's split-K router stays
    _srt_error = f"{type(exc).__name__}: {str(exc)[-800:]}"


def _srt_weights(hilo):
    # per block of SRT_E experts: their hi rows, zero rows up to SRT_E, their lo rows, zero rows up to SRT_E
    hi, lo = hilo[:N_EXPERTS], hilo[N_EXPERTS:]
    parts = []
    for n in range(SRT_BLOCKS):
        e0, e1 = n * SRT_E, min((n + 1) * SRT_E, N_EXPERTS)
        pad = hilo.new_zeros(SRT_E - (e1 - e0), hilo.shape[1])
        parts += [hi[e0:e1], pad, lo[e0:e1], pad]
    return torch.cat(parts).contiguous()


def _srt_logits(state, h, ms=None, pdl=None):
    out = torch.empty(h.shape[0], N_EXPERTS, dtype=torch.float32, device=h.device)
    _srt_mod.router_logits(h, state["srt_w"], out, state["srt_ms"] if ms is None else ms,
                           state["use"].get("launch_pdl", False) if pdl is None else pdl)
    return out


def _srt_clusters(T, ms):
    m_tiles = -(-T // 64)
    return -(-m_tiles // ms) * SRT_BLOCKS


def _uses_srt(state, T):
    ms = state.get("srt_ms", 0)
    return ms > 0 and T <= SRT_MAX_T and _srt_clusters(T, ms) <= state["srt_fit"]  # one wave of clusters


# ------------------------------------------------------------------------------------------------------
# Router, wide-tile split-K (a019): srt's split 2 over 64 x 104 tiles makes every SM take in about 1.4 MB at 753
# tokens, so it is bound by each SM's L2 intake (18-22 us measured, cuBLAS split-K 12.6 + 2.9 us reduce + the hi + lo
# add). Bytes taken in scale with 1/BM + 1/BN, so this kernel uses 128 x 256 tiles (128 experts' hi rows then their lo
# rows), splits K so the tiles fill every SM (12 tiles x 11 splits at 753) and sums hi + lo in registers before a
# red.global.add of each split's partial into logits that the attention boundary zeroed. The adds land in any order,
# so the logits are not bitwise repeatable (about 1e-7 relative); prepare() checks them against cuBLAS's and times them.
# ------------------------------------------------------------------------------------------------------
RT2_MAX_T = 1536        # the router-first path's range (ROUTER_FIRST_MAX_T)
RT2_MARGIN = 0.95
_RT2_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cudaTypedefs.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace rt2 {

constexpr int BM = 128, BK = 64, E = 128, BN = 2 * E, NE = 256, NBLK = NE / E, ST = 4, THREADS = 384;
constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, STAGE = A_BYTES + B_BYTES;
constexpr int SMEM = ST * STAGE + 2 * ST * 8 + 1024;
static_assert(STAGE % 1024 == 0, "stages stay 1024-byte aligned for the 128B swizzle");

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEV void mbar_wait(uint64_t* bar, int phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}
DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEV void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEV void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void red_add2(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b) : "memory");
}
DEV uint64_t sw128_desc(const void* p) {
  uint64_t addr = smem_u32(p);
  return ((addr & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
//@WGMMA@

// grid (split, m tiles, NBLK). Warpgroup 0's thread 0 is the TMA producer; warpgroups 1 and 2 each run wgmma
// m64n256k16 over 64 of the tile's 128 rows, for this CTA's K blocks [kb0, kb1).
__global__ void __launch_bounds__(THREADS, 1) router_kernel(const __grid_constant__ CUtensorMap tm_a, const __grid_constant__ CUtensorMap tm_b,
                                                            float* __restrict__ out, int M, int K, int split) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + ST * STAGE);
  uint64_t* empty = full + ST;
  const int ks = blockIdx.x, m_blk = blockIdx.y, n_blk = blockIdx.z;
  const int nkb = K / BK;
  const int kb0 = static_cast<int>(static_cast<long long>(ks) * nkb / split);
  const int n = static_cast<int>(static_cast<long long>(ks + 1) * nkb / split) - kb0;
  const int wg = threadIdx.x / 128, tid = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (n <= 0) return;
  if (wg == 0) {
    if (tid == 0) {
      pdl_wait();  // h comes from the attention boundary just before, which also zeroed out
      for (int i = 0; i < n; ++i) {
        const int s = i % ST, ph = (i / ST) & 1;
        mbar_wait(&empty[s], ph ^ 1);
        uint8_t* st = smem + s * STAGE;
        mbar_expect_tx(&full[s], STAGE);
        const int k0 = (kb0 + i) * BK;
        tma_load_2d(st, &tm_a, &full[s], k0, m_blk * BM);
        tma_load_2d(st + A_BYTES, &tm_b, &full[s], k0, n_blk * BN);
      }
    }
    return;
  }
  const int cw = wg - 1;
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) acc[i] = 0.0f;
  int prev = -1;
  for (int i = 0; i < n; ++i) {
    const int s = i % ST, ph = (i / ST) & 1;
    mbar_wait(&full[s], ph);
    uint8_t* st = smem + s * STAGE;
    wg_fence();
#pragma unroll
    for (int k = 0; k < BK / 16; ++k)
      wgmma_n@BN@(acc, sw128_desc(st + cw * (64 * 128) + k * 32), sw128_desc(st + A_BYTES + k * 32), (i > 0 || k > 0) ? 1 : 0);
    wg_commit();
    if (prev >= 0) {
      wg_wait1();
      if (tid == 0) mbar_arrive(&empty[prev]);
    }
    prev = s;
  }
  wg_wait0();
  // accumulator d[4j + 2r + c]: row warp*16 + lane/4 + 8r, column 8j + 2(lane%4) + c; columns 0..127 are the hi
  // products of experts n_blk*128 + column, columns 128..255 the lo products of the same experts (j + 16)
  const int warp = tid / 32, lane = tid % 32;
  const int row0 = m_blk * BM + cw * 64 + warp * 16 + lane / 4;
#pragma unroll
  for (int j = 0; j < E / 8; ++j) {
    const int e = n_blk * E + 8 * j + 2 * (lane % 4);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = row0 + 8 * r;
      if (row < M)
        red_add2(out + static_cast<size_t>(row) * NE + e, acc[4 * j + 2 * r] + acc[4 * (j + E / 8) + 2 * r],
                 acc[4 * j + 2 * r + 1] + acc[4 * (j + E / 8) + 2 * r + 1]);
    }
  }
}

}  // namespace rt2

static PFN_cuTensorMapEncodeTiled_v12000 rt2_encode = nullptr;
static CUtensorMap rt2_map(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  if (rt2_encode == nullptr) {
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&rt2_encode, 12000, cudaEnableDefault, &q) == cudaSuccess && rt2_encode,
                "cuTensorMapEncodeTiled unavailable");
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)(cols * 2)};
  cuuint32_t box[2] = {(cuuint32_t)rt2::BK, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = rt2_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

// out must hold zeros: every split adds its partial into it.
void router_logits2(torch::Tensor h, torch::Tensor w, torch::Tensor out, int64_t sms, bool pdl) {
  TORCH_CHECK(h.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && out.dtype() == torch::kFloat32, "dtypes");
  TORCH_CHECK(h.is_contiguous() && w.is_contiguous() && out.is_contiguous(), "contiguous operands");
  TORCH_CHECK(h.size(0) > 0 && w.size(0) == rt2::NBLK * rt2::BN && h.size(1) == w.size(1) && h.size(1) % rt2::BK == 0, "shapes");
  TORCH_CHECK(out.size(0) == h.size(0) && out.size(1) == rt2::NE, "out [T, 256]");
  static bool smem_set = false;
  if (!smem_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(rt2::router_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, rt2::SMEM));
    smem_set = true;
  }
  const int64_t M = h.size(0), K = h.size(1);
  const CUtensorMap ma = rt2_map(h.data_ptr(), M, K, rt2::BM);
  const CUtensorMap mb = rt2_map(w.data_ptr(), w.size(0), K, rt2::BN);
  const int m_tiles = (int)((M + rt2::BM - 1) / rt2::BM), nkb = (int)(K / rt2::BK);
  const int split = std::max(1, std::min(nkb, (int)sms / (m_tiles * rt2::NBLK)));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(split, m_tiles, rt2::NBLK);
  cfg.blockDim = dim3(rt2::THREADS);
  cfg.dynamicSmemBytes = rt2::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, rt2::router_kernel, ma, mb, out.data_ptr<float>(), (int)M, (int)K, split));
}
"""
_rt2_mod = None
_rt2_error = None
try:
    _rt2_mod = load_inline("small_router_rt2_v1",
                           cpp_sources="void router_logits2(torch::Tensor h, torch::Tensor w, torch::Tensor out, int64_t sms, bool pdl);",
                           cuda_sources=_RT2_CUDA.replace("@BN@", "256").replace("//@WGMMA@", _srt_wgmma(256)),
                           functions=["router_logits2"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
except Exception as exc:  # cuBLAS's split-K router stays
    _rt2_error = f"{type(exc).__name__}: {str(exc)[-800:]}"


def _rt2_weights(hilo):
    # per block of 128 experts: their hi rows, then their lo rows
    hi, lo = hilo[:N_EXPERTS], hilo[N_EXPERTS:]
    return torch.cat([t for e0 in range(0, N_EXPERTS, 128) for t in (hi[e0:e0 + 128], lo[e0:e0 + 128])]).contiguous()


def _uses_rt2(state, T):
    return state["use"].get("rt2", False) and T <= min(RT2_MAX_T, ROUTER_FIRST_MAX_T)


def _rt2_logits(state, h, zeroed, pdl=None):
    _rt2_mod.router_logits2(h, state["rt2_w"], zeroed, _SM_COUNT[0], state["use"].get("launch_pdl", False) if pdl is None else pdl)
    return zeroed


# ------------------------------------------------------------------------------------------------------
# The expert routing glue in one kernel (glue.cu): local ids, counts and ranks, segments, tile schedules,
# each route's destination row and the per-row scales, all from one CTA on the router's side stream.
# ------------------------------------------------------------------------------------------------------
_GLUE_CUDA = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace gl {

constexpr int E = 32, THREADS = 1024, VEC = 4, CHUNK = THREADS * VEC * 4;  // each thread holds 4 int4 of ids per chunk

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// Expert e's slice of a schedule: entries [first[e], first[e] + n[e]). Returns the e holding entry i.
__device__ __forceinline__ int owner(const int* incl, int i) {
  int e = 0;
  while (e < E - 1 && i >= incl[e]) ++e;
  return e;
}

// Same math as v3's _count_kernel, _plan_kernel and _write_schedule, and the destination rows of _scatter_kernel.
// Ranks come from per-warp counters (contention only inside a warp), offset by the earlier warps' counts.
__global__ void __launch_bounds__(THREADS, 1) ex_plan_kernel(
    const int* __restrict__ ids, const int* __restrict__ local_start, int n, int* __restrict__ seg, int* __restrict__ sb1,
    int* __restrict__ sb2, int* __restrict__ ss1, int* __restrict__ ss2, int* __restrict__ pos, int tb, int ts, int ns_up,
    int single, int m13, int m2, int base2, int m13s, int m2s, int base2s) {
  constexpr int WARPS = THREADS / 32;
  __shared__ int wcnt[WARPS][E + 1];
  __shared__ int cnt[E], seg_s[E], nb_s[E], nb_incl[E], ns_incl[E], small_unit[E];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  wcnt[warp][lane] = 0;
  pdl_wait();  // ids come from the routing kernel just before
  __syncthreads();
  const int ls = *local_start;
  const int4* ids4 = reinterpret_cast<const int4*>(ids);
  int4* pos4 = reinterpret_cast<int4*>(pos);
  for (int c0 = 0; c0 < n; c0 += CHUNK) {
    int4 v[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const int q = (c0 >> 2) + j * THREADS + tid;
      if (q * 4 < n) v[j] = ids4[q];
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const int q = (c0 >> 2) + j * THREADS + tid;
      if (q * 4 >= n) continue;
      const int x[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
      int r[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int e = (x[k] - ls) & 255;  // == (id - local_start) % 256, the non-negative remainder torch computes
        r[k] = e < E ? atomicAdd(&wcnt[warp][e], 1) : -1;
      }
      pos4[q] = make_int4(r[0], r[1], r[2], r[3]);
    }
  }
  __syncthreads();
  if (tid < E) {
    int running = 0;
    for (int w = 0; w < WARPS; ++w) {
      const int c = wcnt[w][tid];
      wcnt[w][tid] = running;
      running += c;
    }
    cnt[tid] = running;
  }
  __syncthreads();
  if (tid < E) {
    const int c = cnt[tid];
    int nb, ns;
    if (single) {
      nb = (c + tb - 1) / tb;
      ns = 0;
    } else {
      nb = c / tb;
      ns = (c - nb * tb + ts - 1) / ts;
      if (ns >= ns_up) { nb += 1; ns = 0; }
    }
    const int rows = ((nb * tb + ns * ts + tb - 1) / tb) * tb;
    int end = rows, nbi = nb, nsi = ns;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, end, o), b = __shfl_up_sync(0xffffffffu, nbi, o), d = __shfl_up_sync(0xffffffffu, nsi, o);
      if (tid >= o) { end += a; nbi += b; nsi += d; }
    }
    const int start = end - rows;
    seg_s[tid] = start;
    nb_s[tid] = nb;
    nb_incl[tid] = nbi;
    ns_incl[tid] = nsi;
    small_unit[tid] = (start + nb * tb) / ts - (nsi - ns);
    seg[tid] = start;
    // the expert's padding rows inside its computed tiles, which the scatter zeroes
    seg[64 + 2 * tid] = start + c;
    seg[65 + 2 * tid] = start + nb * tb + ns * ts;
    if (tid == E - 1) {
      seg[E] = end;
      sb1[0] = nbi; sb1[1] = m13; sb1[2] = 0;
      sb2[0] = nbi; sb2[1] = m2; sb2[2] = 0;
      if (!single) {
        ss1[0] = nsi; ss1[1] = m13s; ss1[2] = 0;
        ss2[0] = nsi; ss2[1] = m2s; ss2[2] = 0;
      }
    }
  }
  __syncthreads();
  const int total_b = nb_incl[E - 1], total_s = single ? 0 : ns_incl[E - 1];
  for (int i = tid; i < total_b; i += THREADS) {
    const int e = owner(nb_incl, i);
    const int unit = seg_s[e] / tb + (i - (nb_incl[e] - nb_s[e]));
    sb1[4 + 2 * i] = unit; sb1[5 + 2 * i] = e * m13;
    sb2[4 + 2 * i] = unit; sb2[5 + 2 * i] = base2 + e * m2;
  }
  for (int i = tid; i < total_s; i += THREADS) {
    const int e = owner(ns_incl, i);
    const int unit = small_unit[e] + i;
    ss1[4 + 2 * i] = unit; ss1[5 + 2 * i] = e * m13s;
    ss2[4 + 2 * i] = unit; ss2[5 + 2 * i] = base2s + e * m2s;
  }
  for (int c0 = 0; c0 < n; c0 += CHUNK) {
    int4 v[VEC], rk[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const int q = (c0 >> 2) + j * THREADS + tid;
      if (q * 4 < n) { v[j] = ids4[q]; rk[j] = pos4[q]; }
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      const int q = (c0 >> 2) + j * THREADS + tid;
      if (q * 4 >= n) continue;
      const int x[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
      int r[4] = {rk[j].x, rk[j].y, rk[j].z, rk[j].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int e = (x[k] - ls) & 255;
        if (r[k] >= 0) r[k] += seg_s[e] + wcnt[warp][e];
      }
      pos4[q] = make_int4(r[0], r[1], r[2], r[3]);
    }
  }
  pdl_launch_dependents();
}

}  // namespace gl

void ex_plan(torch::Tensor ids, torch::Tensor local_start, torch::Tensor seg, torch::Tensor sb1,
             torch::Tensor sb2, torch::Tensor ss1, torch::Tensor ss2, torch::Tensor pos,
             int64_t tb, int64_t ts, int64_t ns_up, bool single, int64_t m13, int64_t m2, int64_t base2, int64_t m13s, int64_t m2s,
             int64_t base2s, bool pdl) {
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && local_start.scalar_type() == torch::kInt32 && ids.numel() % 4 == 0 &&
              reinterpret_cast<uintptr_t>(ids.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(pos.data_ptr()) % 16 == 0, "ex_plan ids");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(gl::THREADS);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gl::ex_plan_kernel, (const int*)ids.data_ptr<int>(), (const int*)local_start.data_ptr<int>(),
      (int)ids.numel(), seg.data_ptr<int>(), sb1.data_ptr<int>(), sb2.data_ptr<int>(),
      ss1.data_ptr<int>(), ss2.data_ptr<int>(), pos.data_ptr<int>(), (int)tb, (int)ts,
      (int)ns_up, (int)single, (int)m13, (int)m2, (int)base2, (int)m13s, (int)m2s, (int)base2s));
}
"""
_GLUE_DECLS = ("void ex_plan(torch::Tensor ids, torch::Tensor local_start, torch::Tensor seg, "
               "torch::Tensor sb1, torch::Tensor sb2, torch::Tensor ss1, torch::Tensor ss2, torch::Tensor pos, int64_t tb, int64_t ts, int64_t ns_up, bool single, int64_t m13, int64_t m2, int64_t base2, "
               "int64_t m13s, int64_t m2s, int64_t base2s, bool pdl);")
_glue_mod = None
_glue_error = None
try:
    _glue_mod = load_inline("prefill_glue_v4", cpp_sources=_GLUE_DECLS, cuda_sources=_GLUE_CUDA, functions=["ex_plan"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
except Exception as exc:  # v3's Triton glue takes over
    _glue_error = f"{type(exc).__name__}: {str(exc)[-800:]}"

# ------------------------------------------------------------------------------------------------------
# Our FP8 prefill attention (attnb.cu, sm_90a): a prep pass writes 16 KB K / V^T tiles per (request, KV head,
# 128-key block); a persistent kernel (3 consumer warpgroups at 160 registers, 128-key tiles, FP32 S, the
# row sum as FP32 adds of the unrounded FP32 exponentials, as FA3, 6 bulk-copy stages) runs either a dynamic queue
# of 24-token m-blocks or one stream-K wave with an in-kernel merge of FP32 partials. The epilogue is v3's
# norm-gate (BF16 [T, 1024]). Row sums are FP32 register sums of the unrounded exps.
# ------------------------------------------------------------------------------------------------------
_ATTNB_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>

namespace attnb {
#define DEV __device__ __forceinline__
#ifndef ATTNB_NST
#define ATTNB_NST 6
#endif
constexpr int D = 64, HQ = 16, HKV = 2, GQ = 8, BN = 128, NWG = 3, NST = ATTNB_NST;
constexpr int TOK = 8 * NWG;      // tokens per m-block
constexpr int ROWS = 64 * NWG;    // packed rows per m-block (token x 8 query heads)
constexpr int KT = BN * D;        // K tile bytes
constexpr int VTS = 8 * 1024;     // V^T stage: 64 dim rows
constexpr int TILE = 2 * BN * D;  // prebuilt K tile then V^T tile
constexpr float NEG_INF = -__builtin_huge_valf();
constexpr long long SPIN_LIMIT = 4000000000ll;
constexpr int REG_PROD = 32, REG_CONS = 160;
constexpr int BAR_PROD = 9, BAR_PREP = 10;
constexpr int GATE_T0 = 32;       // producer threads from here on load the gate rows and take their sigmoid
constexpr int MAXM = 4096;        // m-blocks the stream-K schedule holds in shared memory
constexpr int MAXG = 160;         // CTAs the stream-K schedule supports
#ifndef ATTNB_PROF
#define ATTNB_PROF 0              // 1: per-CTA clock64 stamps, tile and rescale counts into Params::prof
#endif
#ifndef ATTNB_OPT
#define ATTNB_OPT 0               // consumer step: 1 the vote and alpha after the exps, 2 P packed during the exps
#endif                            // (a second P), 4 the next stage's full barrier probed during the exps
#ifndef ATTNB_MIT
#define ATTNB_MIT 0               // 1: attn_sk's unmasked tiles take S in FP16 and P as bit-level (Mitchell) E4M3 codes,
#endif                            // all its row sums from a ones-column wgmma of P
#ifndef ATTNB_POPT
#define ATTNB_POPT 0              // the pair kernel's consumer step options (as ATTNB_OPT)
#endif

struct Params {
  const uint8_t* q;            // [T, 16, 64] e4m3
  const uint8_t* kc;           // paged cache rows [*, 2, 64] e4m3
  const uint8_t* vc;
  const int* page_table;       // [batch, pt_stride]
  const int* seqlen_k;         // [batch]
  const int* cu_q;             // [batch + 1]
  const float* k_scale;
  const float* v_scale;
  const __nv_bfloat16* gate;   // qkv rows [T, gate_stride], gate at column 1280; nullptr: plain O out
  __nv_bfloat16* o;            // [T, 16, 64] plain, or [T, 1024] norm-gated
  uint8_t* tiles;              // [batch, 2, ws_blocks, TILE]
  float* part;                 // stream-K partials [grid][2][NWG][PART_F / 4][128] float4, FP32
  int* counter;                // stage 1: [2] claim and exit counters; stage 2: [MAXM * NWG] merge counters
  int* abort_flag;
  long long* prof;             // nullable: [grid][8]
  int batch, pt_stride, page_shift, window, ws_blocks, qlen, n_qblocks, gate_stride;
  int w_mb;                    // stream-K units charged per m-block (a tile is W_TILE = 2 units)
  float scale_log2;            // softmax scale * log2(e); k_scale is applied on top
};

struct __align__(1024) Smem {
  uint8_t k[NST][KT];
  uint8_t vt[NST][VTS];
  uint8_t q[2][ROWS * D];
  uint8_t gate[2][TOK * GQ * D * 2];  // the m-block's gate rows (BF16 [24 tokens][8 heads][64]), prefetched with Q
  unsigned long long full[NST], kempty[NST], vempty[NST], qfull[2], qempty[2], gfull[2];
  int task[2];
  int claimed[2];
  int wsum[16];
  int flag[NWG];
  int starts[MAXG + 1];      // first stream-K unit of each CTA
  int prefix[MAXM + 1];
#if ATTNB_MIT
  __align__(1024) uint8_t ones[2048];  // E4M3 1.0: the ones-column B operand of the row sums
#endif
};

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
DEV bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
// A wait that gives up (and tells every other wait to give up) instead of hanging the GPU.
// NOTE: the abort flag is read only after a million cycles of waiting, so the spin stays tight.
DEV void mbar_wait(uint32_t bar, uint32_t parity, int* abort_flag) {
  if (mbar_try(bar, parity)) return;
  const long long t0 = clock64();
  while (!mbar_try(bar, parity)) {
    const long long waited = clock64() - t0;
    if (waited > (1ll << 20)) {
      if (*reinterpret_cast<volatile int*>(abort_flag) != 0) return;
      if (waited > SPIN_LIMIT) {
        *reinterpret_cast<volatile int*>(abort_flag) = 1;
        return;
      }
    }
  }
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV uint4 ldg128(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEV void cp_async_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
DEV void bar_sync(int id, int count) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory"); }
DEV void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
template <int OFF> DEV uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1+%2];" : "=r"(v) : "r"(addr), "n"(OFF) : "memory");
  return v;
}
template <int OFF> DEV void sts32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.b32 [%0+%1], %2;" ::"r"(addr), "n"(OFF), "r"(v) : "memory");
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEV float ex2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
DEV uint32_t pack4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  uint32_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
  asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi));
  return r;
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int N> DEV void fence_regs(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(x[i])::"memory");
}
template <int N> DEV void fence_regs(uint32_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(x[i])::"memory");
}
DEV long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return static_cast<long long>(t);
}
DEV uint64_t make_desc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (static_cast<uint64_t>(lbo >> 4) << 16) |
         (static_cast<uint64_t>(sbo >> 4) << 32) | (static_cast<uint64_t>(layout) << 62);
}
__device__ __noinline__ void never_called(int* p) { p[0] = 1; }

// Programmatic dependent launch: the prologue (barriers, the stream-K schedule from inputs only) runs
// while the previous kernel drains; this waits for its results. A no-op without PDL.
DEV void grid_dep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void grid_dep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }


DEV void wgmma_qk(float (&d)[64], uint64_t da, uint64_t db, uint32_t acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(acc));
}
DEV void wgmma_pv64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
// ---------------------------------------------------------------------------------------------
// Tile prep: one (request, kv head, 128-key block) per CTA of 128 threads. K goes out in the 64-byte
// swizzled K-major layout, V transposed to [64 d][128 keys] (no swizzle, K-major) with v4's key
// permutation inside each 32-key group, so the QK accumulators are already PV's A operand.
// ---------------------------------------------------------------------------------------------
DEV uint32_t row_chunk_offset(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }

DEV void transpose_v(uint32_t stg, uint32_t vt, int tid) {
  const int w = tid >> 5, lane = tid & 31, t = lane & 3;
  const int u0 = (lane >> 2) & 1, u1 = (lane >> 3) & 1, u2 = (lane >> 4) & 1;
  const uint32_t rbase = stg + (16 * u2 + 2 * t) * 64 + ((w ^ t) << 4) + 8 * u1 + 4 * u0;
  const uint32_t rd_even = rbase + 64 * u2, rd_odd = rbase + 64 * (1 - u2);
  const int rot = 2 * u2 + u1;
  const uint32_t wbase = vt + 2048 * w + 1024 * u1 + 128 * u2 + 64 * u0 + 4 * t;
  const int f0 = rot & 3, f1 = (rot + 1) & 3, f2 = (rot + 2) & 3, f3 = (rot + 3) & 3;
  const uint32_t wr0 = wbase + 16 * f0, wr1 = wbase + 16 * f1, wr2 = wbase + 16 * f2, wr3 = wbase + 16 * f3;
  const uint32_t o0 = u2 ? 4 : 0, o1 = u2 ? 0 : 4;
  const uint32_t sel0 = (o0 + f0) | ((o1 + f0) << 4) | ((o0 + f1) << 8) | ((o1 + f1) << 12);
  const uint32_t sel1 = (o0 + f2) | ((o1 + f2) << 4) | ((o0 + f3) << 8) | ((o1 + f3) << 12);
#define ATTNB_TRANSPOSE_KB(KB)                                                                 \
  {                                                                                            \
    const uint32_t w0 = lds32<2048 * KB>(rd_even), w1 = lds32<2048 * KB>(rd_odd);              \
    const uint32_t w2 = lds32<2048 * KB + 512>(rd_even), w3 = lds32<2048 * KB + 512>(rd_odd);  \
    const uint32_t x0 = prmt(w0, w1, sel0), x1 = prmt(w0, w1, sel1);                           \
    const uint32_t y0 = prmt(w2, w3, sel0), y1 = prmt(w2, w3, sel1);                           \
    sts32<256 * KB>(wr0, prmt(x0, y0, 0x5410));                                                \
    sts32<256 * KB>(wr1, prmt(x0, y0, 0x7632));                                                \
    sts32<256 * KB>(wr2, prmt(x1, y1, 0x5410));                                                \
    sts32<256 * KB>(wr3, prmt(x1, y1, 0x7632));                                                \
  }
  ATTNB_TRANSPOSE_KB(0)
  ATTNB_TRANSPOSE_KB(1)
  ATTNB_TRANSPOSE_KB(2)
  ATTNB_TRANSPOSE_KB(3)
#undef ATTNB_TRANSPOSE_KB
}

// First 128-key block a request's tiles start at (sliding layers skip blocks before every window).
DEV int base_block(const Params& p, int L, int qlen) {
  return p.window > 0 ? max(0, L - qlen - p.window + 1) / BN : 0;
}

__global__ void __launch_bounds__(128) prep_kernel(const __grid_constant__ Params p) {
  __shared__ __align__(1024) uint8_t scratch[TILE];
  const int tid = threadIdx.x;
  const int i = blockIdx.x % p.ws_blocks, bh = blockIdx.x / p.ws_blocks, h = bh % HKV, b = bh / HKV;
  const int L = __ldg(p.seqlen_k + b);
  const int qlen = __ldg(p.cu_q + b + 1) - __ldg(p.cu_q + b);
  const int blk = base_block(p, L, qlen) + i;
  grid_dep_launch();
  if (blk * BN >= L) return;
  grid_dep_wait();
  uint8_t* dst = p.tiles + (static_cast<long long>(bh) * p.ws_blocks + i) * TILE;
  const uint32_t stg = smem_u32(scratch), vt = stg + BN * D;
  const int c = tid & 3;
  const int pmask = (1 << p.page_shift) - 1;
  uint4 kr[4], vr[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int kp = blk * BN + (tid >> 2) + 32 * k;
    if (kp < L) {
      const int page = __ldg(p.page_table + static_cast<long long>(b) * p.pt_stride + (kp >> p.page_shift));
      const long long off = (static_cast<long long>(page << p.page_shift) + (kp & pmask)) * (HKV * D) + h * D + c * 16;
      kr[k] = ldg128(p.kc + off);
      vr[k] = ldg128(p.vc + off);
    } else {
      kr[k] = make_uint4(0, 0, 0, 0);
      vr[k] = make_uint4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = (tid >> 2) + 32 * k;
    *reinterpret_cast<uint4*>(dst + row_chunk_offset(r, c)) = kr[k];
    const uint32_t a = stg + row_chunk_offset(r, c);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(vr[k].x), "r"(vr[k].y), "r"(vr[k].z), "r"(vr[k].w) : "memory");
  }
  __syncthreads();
  transpose_v(stg, vt, tid);
  __syncthreads();
#pragma unroll
  for (int i2 = 0; i2 < 4; ++i2) {
    const int o = (tid + 128 * i2) * 16;
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(vt + o) : "memory");
    *reinterpret_cast<uint4*>(dst + BN * D + o) = v;
  }
}

// ---------------------------------------------------------------------------------------------
// An m-block: 24 tokens of one request and one kv head (192 packed rows: row = 8 token + head).
// Its key blocks run from the diagonal block hi - 1 down to lo.
// ---------------------------------------------------------------------------------------------
struct MBlock {
  int b, kvh, q0, t0, ntok, qmin, lo, hi, base;
};

DEV MBlock decode_mblock(const Params& p, int b, int kvh, int qb) {
  MBlock m;
  m.b = b;
  m.kvh = kvh;
  m.q0 = __ldg(p.cu_q + b);
  const int qlen = __ldg(p.cu_q + b + 1) - m.q0;
  const int L = __ldg(p.seqlen_k + b);
  m.t0 = qb * TOK;
  m.ntok = min(max(qlen - m.t0, 0), TOK);
  m.qmin = L - qlen + m.t0;
  m.base = base_block(p, L, qlen);
  m.hi = m.lo = 0;
  if (m.ntok > 0) {
    m.hi = (m.qmin + m.ntok - 1) / BN + 1;
    m.lo = p.window > 0 ? max(0, m.qmin - p.window + 1) / BN : 0;
  }
  return m;
}

// ---------------------------------------------------------------------------------------------
// Consumer state and steps. Thread (warp w of its warpgroup, lane 4 g + t) owns rows A = 16 w + g
// (token 2 w, head g) and B = A + 8 (token 2 w + 1). S element 4 j + e (e < 2) is row A, key 8 j + 2 t + e;
// 4 j + 2 + e is row B. O element 4 j + e is row A, dim 8 j + 2 t + e. The thread's FP32 row sums are r[0], r[1]
// (row A, its even and odd keys) and r[2], r[3] (row B); O[32], O[34] get the quad's full row sums at the end.
// ---------------------------------------------------------------------------------------------
struct RowState {
  float mA, mB;     // running max of raw S, -inf until a row sees a key
  float alA, alB;
  bool resc;
};

struct Limits {
  int qA, loA;            // row A sees keys [loA, qA]; row B [loA + 1, qA + 1]
  int causal_from, window_to;
};

DEV void mask_tile(float (&s)[64], int kbase, const Limits& lim) {
  const unsigned spanA = static_cast<unsigned>(lim.qA - lim.loA);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int k0 = kbase + 8 * j;
    if (static_cast<unsigned>(k0 - lim.loA) > spanA) s[4 * j + 0] = NEG_INF;
    if (static_cast<unsigned>(k0 + 1 - lim.loA) > spanA) s[4 * j + 1] = NEG_INF;
    if (static_cast<unsigned>(k0 - lim.loA - 1) > spanA) s[4 * j + 2] = NEG_INF;
    if (static_cast<unsigned>(k0 - lim.loA) > spanA) s[4 * j + 3] = NEG_INF;
  }
}

// The tile's new row maxima nA, nB and exp offsets oA, oB (P = 2^(S c + o)); RowState is not changed.
template <bool GUARD>
DEV void row_max(const float (&s)[64], const RowState& st, float c, float& nA, float& nB, float& oA, float& oB) {
  float a0 = s[0], a1 = s[1], a2 = s[4], a3 = s[5];
  float b0 = s[2], b1 = s[3], b2 = s[6], b3 = s[7];
#pragma unroll
  for (int j = 2; j < 16; j += 2) {
    a0 = fmaxf(a0, s[4 * j]);
    a1 = fmaxf(a1, s[4 * j + 1]);
    a2 = fmaxf(a2, s[4 * j + 4]);
    a3 = fmaxf(a3, s[4 * j + 5]);
    b0 = fmaxf(b0, s[4 * j + 2]);
    b1 = fmaxf(b1, s[4 * j + 3]);
    b2 = fmaxf(b2, s[4 * j + 6]);
    b3 = fmaxf(b3, s[4 * j + 7]);
  }
  float mA = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), mB = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
  mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 1));
  mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 1));
  mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 2));
  mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 2));
  nA = fmaxf(st.mA, mA);
  nB = fmaxf(st.mB, mB);
  // P = 2^(S c - m c + 8) in (0, 256], as FA3's FP8 path.
  oA = 8.f - nA * c;
  oB = 8.f - nB * c;
  if constexpr (GUARD) {
    oA = nA == NEG_INF ? 0.f : oA;
    oB = nB == NEG_INF ? 0.f : oB;
  }
}

// row_max<false> on the integer pipe's 3-input max: the signed max of FP32 bit patterns equals the FP32 max
// whenever one value is >= 0 (non-negative floats order as their bits, negatives below them). With +0 in the
// chain the result is exactly max(tile max, 0), so the running max becomes max(row max, 0): still an FP32 value
// at or above every S of the row, so P <= 2^8, and O, l and the split-KV merges use it consistently.
DEV int imax3(int a, int b, int c) { return __vimax3_s32(a, b, c); }
DEV float rowmax_i3(const float (&s)[64], int e) {  // max of s[4 j + e], s[4 j + e + 1], j < 16
  int v[32];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    v[2 * j] = __float_as_int(s[4 * j + e]);
    v[2 * j + 1] = __float_as_int(s[4 * j + e + 1]);
  }
  int c0 = imax3(v[0], v[1], v[2]), c1 = imax3(v[3], v[4], v[5]), c2 = imax3(v[6], v[7], v[8]);
#pragma unroll
  for (int i = 9; i + 5 < 32; i += 6) {
    c0 = imax3(c0, v[i], v[i + 1]);
    c1 = imax3(c1, v[i + 2], v[i + 3]);
    c2 = imax3(c2, v[i + 4], v[i + 5]);
  }
  // i = 27: v[27..31] left, and +0
  c0 = imax3(c0, v[27], v[28]);
  c1 = imax3(c1, v[29], v[30]);
  c2 = imax3(c2, v[31], 0);
  return __int_as_float(imax3(c0, c1, c2));
}
DEV void row_max_i3(const float (&s)[64], const RowState& st, float c, float& nA, float& nB, float& oA, float& oB) {
  float mA = rowmax_i3(s, 0), mB = rowmax_i3(s, 2);
  mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 1));
  mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 1));
  mA = fmaxf(mA, __shfl_xor_sync(0xffffffffu, mA, 2));
  mB = fmaxf(mB, __shfl_xor_sync(0xffffffffu, mB, 2));
  nA = fmaxf(st.mA, mA);
  nB = fmaxf(st.mB, mB);
  oA = 8.f - nA * c;
  oB = 8.f - nB * c;
}

// Whether some row max of the warp rose (then alpha = 2^((m_old - m_new) c), exactly 1 for rows whose max
// did not rise), and the running maxima move to nA, nB.
template <bool GUARD>
DEV void row_alpha(RowState& st, float c, float nA, float nB) {
  st.resc = __any_sync(0xffffffffu, (nA != st.mA) || (nB != st.mB));
  // A row with no key yet (only on masked tiles) has its max and all its S at -inf.
  if (st.resc) {
    if constexpr (GUARD) {
      st.alA = nA == st.mA ? 1.f : ex2((st.mA - nA) * c);
      st.alB = nB == st.mB ? 1.f : ex2((st.mB - nB) * c);
    } else {
      st.alA = ex2((st.mA - nA) * c);
      st.alB = ex2((st.mB - nB) * c);
    }
  }
  st.mA = nA;
  st.mB = nB;
}

template <bool GUARD>
DEV void tile_max(float (&s)[64], RowState& st, float c, float& oA, float& oB) {
  float nA, nB;
  row_max<GUARD>(s, st, c, nA, nB, oA, oB);
  row_alpha<GUARD>(st, c, nA, nB);
}

DEV void tile_exp(float (&s)[64], float c, float oA, float oB) {
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    s[4 * j + 0] = ex2(fmaf(s[4 * j + 0], c, oA));
    s[4 * j + 1] = ex2(fmaf(s[4 * j + 1], c, oA));
    s[4 * j + 2] = ex2(fmaf(s[4 * j + 2], c, oB));
    s[4 * j + 3] = ex2(fmaf(s[4 * j + 3], c, oB));
  }
}

// The row sums: r = r * alpha (when the warp rescales) plus the tile's FP32 exponentials, unrounded, in FP32.
DEV void add_rowsum(float (&r)[4], const float (&s)[64], const RowState& st) {
  if (st.resc) {
    r[0] *= st.alA;
    r[1] *= st.alA;
    r[2] *= st.alB;
    r[3] *= st.alB;
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    r[0] += s[4 * j + 0];
    r[1] += s[4 * j + 1];
    r[2] += s[4 * j + 2];
    r[3] += s[4 * j + 3];
  }
}

template <bool GUARD>
DEV void softmax_tile(float (&s)[64], float (&r)[4], RowState& st, float c) {
  float oA, oB;
  tile_max<GUARD>(s, st, c, oA, oB);
  tile_exp(s, c, oA, oB);
  add_rowsum(r, s, st);
}

// The exps of each 32-key block, then its four P words (P is free: the previous PV has its own copy).
DEV void tile_exp_pack(float (&s)[64], float c, float oA, float oB, uint32_t (&P)[16]) {
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int x = 16 * kb;
#pragma unroll
    for (int i = 0; i < 16; ++i) s[x + i] = ex2(fmaf(s[x + i], c, (i & 2) ? oB : oA));
    P[4 * kb + 0] = pack4(s[x + 0], s[x + 1], s[x + 4], s[x + 5]);
    P[4 * kb + 1] = pack4(s[x + 2], s[x + 3], s[x + 6], s[x + 7]);
    P[4 * kb + 2] = pack4(s[x + 8], s[x + 9], s[x + 12], s[x + 13]);
    P[4 * kb + 3] = pack4(s[x + 10], s[x + 11], s[x + 14], s[x + 15]);
  }
}

DEV void pack_tile(const float (&s)[64], uint32_t (&P)[16]) {
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int x = 16 * kb;
    P[4 * kb + 0] = pack4(s[x + 0], s[x + 1], s[x + 4], s[x + 5]);
    P[4 * kb + 1] = pack4(s[x + 2], s[x + 3], s[x + 6], s[x + 7]);
    P[4 * kb + 2] = pack4(s[x + 8], s[x + 9], s[x + 12], s[x + 13]);
    P[4 * kb + 3] = pack4(s[x + 10], s[x + 11], s[x + 14], s[x + 15]);
  }
}

// Descriptors from a low word (address >> 4 | LBO >> 4 << 16) and a constant high word (SBO, layout).
constexpr uint32_t HI_SW64 = (512u >> 4) | (2u << 30);  // Q and K: SBO 512, 64-byte swizzle
constexpr uint32_t HI_PLAIN = 1024u >> 4;               // V^T: SBO 1024, no swizzle
DEV uint64_t desc64(uint32_t lo, uint32_t hi) { return (static_cast<uint64_t>(hi) << 32) | lo; }
// NOTE: in a cluster launch a CTA's shared::cta addresses carry its rank above bit 24, so the address
// field takes only the low 18 bits (unmasked, rank 1's bits land in the LBO field).
DEV uint32_t lo_sw64(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
DEV uint32_t lo_plain(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (8u << 16); }
DEV void issue_qk(float (&s)[64], uint32_t qlo, uint32_t klo) {
  wgmma_qk(s, desc64(qlo, HI_SW64), desc64(klo, HI_SW64), 0);
  wgmma_qk(s, desc64(qlo + 2, HI_SW64), desc64(klo + 2, HI_SW64), 1);
}
DEV void issue_pv(float (&o)[36], const uint32_t (&P)[16], uint32_t vlo) {
#pragma unroll
  for (int kb = 0; kb < 4; ++kb)
    wgmma_pv64(o, P[4 * kb], P[4 * kb + 1], P[4 * kb + 2], P[4 * kb + 3], desc64(vlo + 16 * kb, HI_PLAIN));
}
DEV void rescale_o(float (&o)[36], const RowState& st) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    o[4 * j + 0] *= st.alA;
    o[4 * j + 1] *= st.alA;
    o[4 * j + 2] *= st.alB;
    o[4 * j + 3] *= st.alB;
  }
}
// The piece's last PV is done: the quad's FP32 row sums into o[32] (row A) and o[34] (row B).
DEV void final_rowsum(float (&o)[36], const float (&r)[4]) {
  float lA = r[0] + r[1], lB = r[2] + r[3];
  lA += __shfl_xor_sync(0xffffffffu, lA, 1);
  lB += __shfl_xor_sync(0xffffffffu, lB, 1);
  lA += __shfl_xor_sync(0xffffffffu, lA, 2);
  lB += __shfl_xor_sync(0xffffffffu, lB, 2);
  o[32] = lA;
  o[33] = lA;
  o[34] = lB;
  o[35] = lB;
}

#if ATTNB_MIT
// ---- MIT: S of an unmasked tile in FP16 (QK accumulates in FP16), P's E4M3 code from bits ----
// h[2 j] is row A (keys 8 j + 2 t, + 1), h[2 j + 1] row B, as s[4 j..4 j + 3] in FP32.
// t = S (8 c) + 1536 + K rounds to an integer in [1024, 2048), so t's low byte is round(8 (S c) + K):
// Mitchell's E4M3 code of 2^(S c + (K - 56) / 8), with 2^f read as 1 + f. Clamped at 1536 (code 0, P = 0).
// K = floor(120.25 - 8 c m) keeps every code <= 120 (P <= 256); the row's reference becomes m_eff = (120 - K) / (8 c).
constexpr float MIT_BIAS = 0.05729f;  // log2 of Mitchell's mean bias 1.0406: exact-exp tiles weigh the same
DEV void wgmma_qk16(uint32_t (&d)[32], uint64_t da, uint64_t db, uint32_t acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "l"(da), "l"(db), "r"(acc));
}
DEV void wgmma_ones(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
DEV void issue_qk16(uint32_t (&h)[32], uint32_t qlo, uint32_t klo) {
  wgmma_qk16(h, desc64(qlo, HI_SW64), desc64(klo, HI_SW64), 0);
  wgmma_qk16(h, desc64(qlo + 2, HI_SW64), desc64(klo + 2, HI_SW64), 1);
}
// PV plus the row sums: o[32], o[33] (row A) and o[34], o[35] (row B) accumulate P against a column of ones.
DEV void issue_pv_ones(float (&o)[36], const uint32_t (&P)[16], uint32_t vlo, uint32_t olo) {
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    wgmma_pv64(o, P[4 * kb], P[4 * kb + 1], P[4 * kb + 2], P[4 * kb + 3], desc64(vlo + 16 * kb, HI_PLAIN));
    wgmma_ones(o + 32, P[4 * kb], P[4 * kb + 1], P[4 * kb + 2], P[4 * kb + 3], desc64(olo, HI_PLAIN));
  }
}
DEV void rescale_o36(float (&o)[36], const RowState& st) {
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    o[4 * j + 0] *= st.alA;
    o[4 * j + 1] *= st.alA;
    o[4 * j + 2] *= st.alB;
    o[4 * j + 3] *= st.alB;
  }
}
DEV uint32_t vmax3h(uint32_t a, uint32_t b, uint32_t c) { return __vimax3_s16x2(a, b, c); }
// max(row max, 0) of rows A and B on the integer pipe (signed 16-bit order of FP16 bits, +0 in the chain).
DEV void row_max_h(const uint32_t (&h)[32], float& mA, float& mB) {
  uint32_t r[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    uint32_t a0 = vmax3h(h[e], h[e + 2], h[e + 4]), a1 = vmax3h(h[e + 6], h[e + 8], h[e + 10]);
    a0 = vmax3h(a0, h[e + 12], h[e + 14]);
    a1 = vmax3h(a1, h[e + 16], h[e + 18]);
    a0 = vmax3h(a0, h[e + 20], h[e + 22]);
    a1 = vmax3h(a1, h[e + 24], h[e + 26]);
    a0 = vmax3h(a0, h[e + 28], h[e + 30]);
    r[e] = vmax3h(a0, a1, 0u);
  }
  uint32_t m = __vmaxs2(prmt(r[0], r[1], 0x5410), prmt(r[0], r[1], 0x7632));
  m = __vmaxs2(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = __vmaxs2(m, __shfl_xor_sync(0xffffffffu, m, 2));
  mA = __half2float(__ushort_as_half(static_cast<unsigned short>(m & 0xffffu)));
  mB = __half2float(__ushort_as_half(static_cast<unsigned short>(m >> 16)));
}
DEV uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
DEV uint32_t hsub2u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DEV uint32_t hmax2u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DEV uint32_t h2pair(float x) {  // x (an integer below 2048) in both halves
  const uint32_t u = __half_as_ushort(__float2half_rn(x));
  return u | (u << 16);
}

#endif

DEV uint32_t clk32() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(r));
  return r;
}
#ifndef ATTNB_STAMPS
#define ATTNB_STAMPS 0x7f         // PROF 2: which of the 7 stamps are taken
#endif
#if ATTNB_PROF == 2
// Phase stamps per tile (consumer_step): 0 entry, 1 after the full wait, 2 after QK's wait, 3 after the max,
// 4 after the exps, 5 after PV's wait, 6 end. CTAs below TL_CTAS log tiles TL_FROM.. of lane 0 of each
// warpgroup's warp 0 (all three on SMSP 0) as 32-bit clocks. Only a tile counter stays in registers.
constexpr int TL_BASE = 132 * 64, TL_CTAS = 4, TL_TILES = 256, TL_FROM = 64;
struct Prof {
  long long cyc;
  int tiles, rescales;
  int n;
  DEV void rescale(bool r) { rescales += r ? 1 : 0; }
  DEV void add_tiles(int k) { tiles += k; }
  DEV void stamp(int i, long long* tl) {
    if (((ATTNB_STAMPS >> i) & 1) == 0) {
      if (i == 6) ++n;
      return;
    }
    const uint32_t now = clk32();
    const int k = n - TL_FROM;
    if (tl != nullptr && blockIdx.x < TL_CTAS && (threadIdx.x & 127) == 0 && static_cast<unsigned>(k) < TL_TILES) {
      const int wg = (threadIdx.x >> 7) - 1;
      reinterpret_cast<uint32_t*>(tl + TL_BASE)[((blockIdx.x * NWG + wg) * TL_TILES + k) * 8 + i] = now;
    }
    if (i == 6) ++n;
  }
};
#elif ATTNB_PROF
struct Prof {
  long long cyc;
  int tiles, rescales;
  DEV void rescale(bool r) { rescales += r ? 1 : 0; }
  DEV void add_tiles(int n) { tiles += n; }
  DEV void stamp(int, long long*) {}
};
#else
struct Prof {
  DEV void rescale(bool) {}
  DEV void add_tiles(int) {}
  DEV void stamp(int, long long*) {}
};
#endif

// One key block after the first: S_j = Q K_j^T issued with PV_{j-1}; the max and exps of block j run
// while PV_{j-1} is in flight. O and P are touched only after wait_group 0 (C7514 otherwise).
// Stage ring position of a consumer: the stage of the next key block and that block's barrier phase.
struct Ring {
  int stage;
  uint32_t phase;
  DEV void advance() {
    if (++stage == NST) {
      stage = 0;
      phase ^= 1u;
    }
  }
};
DEV int prev_stage(int stage) { return stage == 0 ? NST - 1 : stage - 1; }

// UD: the K/V descriptor low words kd, vd are carried across steps and stepped by a uniform compare,
// so ptxas keeps them in uniform registers (no per-step R2UR from the vector-held stage).
template <bool MASK, int OPT, bool UD, bool MIT = false>
DEV void consumer_step(Smem& sm, const Params& p, Ring& ring, int nb, uint32_t qlo, uint32_t klo0, uint32_t vlo0, float c,
                       float (&s)[64], float (&o)[36], float (&r)[4], uint32_t (&P)[16], RowState& st, const Limits& lim,
                       int kbase_lane, bool& ready, Prof& pf, uint32_t& kd, uint32_t& vd, uint32_t olo = 0) {
  const int ks = ring.stage, vs = prev_stage(ks);
  const int lane = threadIdx.x & 31;
  const uint32_t klo = UD ? kd : klo0 + ks * (KT >> 4), vlo = UD ? vd : vlo0 + vs * (VTS >> 4);
  if constexpr (UD) {
    kd = kd == klo0 + (NST - 1) * (KT >> 4) ? klo0 : kd + (KT >> 4);
    vd = vd == vlo0 + (NST - 1) * (VTS >> 4) ? vlo0 : vd + (VTS >> 4);
  }
  pf.stamp(0, p.prof);
  if (!(OPT & 4) || !ready) mbar_wait(smem_u32(&sm.full[ks]), ring.phase, p.abort_flag);
  pf.stamp(1, p.prof);
  ring.advance();
  wg_fence();
  issue_qk(s, qlo, klo);
  wg_commit();
#if ATTNB_MIT
  if constexpr (MIT) {
    issue_pv_ones(o, P, vlo, olo);
  } else
#endif
  issue_pv(o, P, vlo);
  wg_commit();
  wg_wait<1>();
  fence_regs(s);
  pf.stamp(2, p.prof);
  if (lane == 0) mbar_arrive(smem_u32(&sm.kempty[ks]));
  if constexpr (MASK) mask_tile(s, nb * BN + kbase_lane, lim);
  float nA, nB, oA, oB;
  if constexpr (!MASK) {
    row_max_i3(s, st, c, nA, nB, oA, oB);
  } else {
    row_max<MASK>(s, st, c, nA, nB, oA, oB);
  }
  if constexpr (!(OPT & 1)) row_alpha<MASK>(st, c, nA, nB);
#if ATTNB_MIT
  if constexpr (MIT) {
    oA += MIT_BIAS;
    oB += MIT_BIAS;
  }
#endif
  pf.stamp(3, p.prof);
  uint32_t Pn[16];
  if constexpr (OPT & 2) {
    tile_exp_pack(s, c, oA, oB, Pn);
  } else {
    tile_exp(s, c, oA, oB);
  }
  if constexpr (!(OPT & 1) && !MIT) add_rowsum(r, s, st);
  if constexpr (OPT & 4) ready = __all_sync(0xffffffffu, mbar_try(smem_u32(&sm.full[ring.stage]), ring.phase));
  // NOTE: ptxas hoists wgmma.wait_group above the exps unless a register fence and a never-taken
  // branch end the basic block here.
  if constexpr (OPT & 2) {
    fence_regs(Pn);
  } else {
    fence_regs(s);
  }
  if constexpr (!(OPT & 1)) fence_regs(r);
  pf.stamp(4, p.prof);
  if (__float_as_uint(c) == 0u) never_called(p.abort_flag);
  wg_wait<0>();
  fence_regs(o);
  fence_regs(P);
  pf.stamp(5, p.prof);
  if (lane == 0) mbar_arrive(smem_u32(&sm.vempty[vs]));
  if constexpr (OPT & 1) {
    row_alpha<MASK>(st, c, nA, nB);
    add_rowsum(r, s, st);
  }
#if ATTNB_MIT
  if constexpr (MIT) {
    if (st.resc) rescale_o36(o, st);
  } else
#endif
  if (st.resc) rescale_o(o, st);
  pf.rescale(st.resc);
  if constexpr (OPT & 2) {
    // NOTE: an opaque copy; a plain one is sunk past the next wgmma.fence and serializes (C7513).
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(P[i]) : "r"(Pn[i]));
  } else {
    pack_tile(s, P);
  }
  pf.stamp(6, p.prof);
}

#if ATTNB_MIT
template <bool UD>
DEV void consumer_step_mit(Smem& sm, const Params& p, Ring& ring, uint32_t qlo, uint32_t klo0, uint32_t vlo0, float c, float c8, float ic8,
                           float (&o)[36], uint32_t (&P)[16], RowState& st, Prof& pf, uint32_t& kd, uint32_t& vd, uint32_t olo) {
  const int ks = ring.stage, vs = prev_stage(ks);
  const int lane = threadIdx.x & 31;
  const uint32_t klo = UD ? kd : klo0 + ks * (KT >> 4), vlo = UD ? vd : vlo0 + vs * (VTS >> 4);
  if constexpr (UD) {
    kd = kd == klo0 + (NST - 1) * (KT >> 4) ? klo0 : kd + (KT >> 4);
    vd = vd == vlo0 + (NST - 1) * (VTS >> 4) ? vlo0 : vd + (VTS >> 4);
  }
  pf.stamp(0, p.prof);
  mbar_wait(smem_u32(&sm.full[ks]), ring.phase, p.abort_flag);
  pf.stamp(1, p.prof);
  ring.advance();
  uint32_t h[32];
  wg_fence();
  issue_qk16(h, qlo, klo);
  wg_commit();
  issue_pv_ones(o, P, vlo, olo);
  wg_commit();
  wg_wait<1>();
  fence_regs(h);
  pf.stamp(2, p.prof);
  if (lane == 0) mbar_arrive(smem_u32(&sm.kempty[ks]));
  float tA, tB;
  row_max_h(h, tA, tB);
  const float nA = fmaxf(st.mA, tA), nB = fmaxf(st.mB, tB);
  uint32_t aA, aB;
  float eA, eB;
  if (__any_sync(0xffffffffu, fmaxf(nA, nB) * c8 >= 60000.f)) {
    // 1536 + K would leave FP16's range (never with QK-normed q and k): codes from S - n, n rounded up to FP16.
    const __half hA = __float2half_ru(nA), hB = __float2half_ru(nB);
    const uint32_t sA = __half_as_ushort(hA) * 0x10001u, sB = __half_as_ushort(hB) * 0x10001u;
#pragma unroll
    for (int i = 0; i < 32; ++i) h[i] = hsub2u(h[i], (i & 1) ? sB : sA);
    aA = aB = h2pair(1656.f);
    eA = __half2float(hA);
    eB = __half2float(hB);
  } else {
    // A = 1536 + K rounded down to FP16 (exact while |A| < 2048), so codes stay <= 120 and m_eff matches A.
    const __half hA = __float2half_rd(1536.f + floorf(fmaf(-c8, nA, 120.25f)));
    const __half hB = __float2half_rd(1536.f + floorf(fmaf(-c8, nB, 120.25f)));
    aA = __half_as_ushort(hA) * 0x10001u;
    aB = __half_as_ushort(hB) * 0x10001u;
    eA = (1656.f - __half2float(hA)) * ic8;
    eB = (1656.f - __half2float(hB)) * ic8;
  }
  row_alpha<false>(st, c, eA, eB);
  pf.stamp(3, p.prof);
  const uint32_t c8x2 = h2pair(c8), lo = h2pair(1536.f);
#pragma unroll
  for (int i = 0; i < 32; ++i) h[i] = hmax2u(hfma2u(h[i], c8x2, (i & 1) ? aB : aA), lo);
  fence_regs(h);
  pf.stamp(4, p.prof);
  if (__float_as_uint(c) == 0u) never_called(p.abort_flag);
  wg_wait<0>();
  fence_regs(o);
  fence_regs(P);
  pf.stamp(5, p.prof);
  if (lane == 0) mbar_arrive(smem_u32(&sm.vempty[vs]));
  if (st.resc) rescale_o36(o, st);
  pf.rescale(st.resc);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    P[4 * kb + 0] = prmt(h[8 * kb + 0], h[8 * kb + 2], 0x6420);
    P[4 * kb + 1] = prmt(h[8 * kb + 1], h[8 * kb + 3], 0x6420);
    P[4 * kb + 2] = prmt(h[8 * kb + 4], h[8 * kb + 6], 0x6420);
    P[4 * kb + 3] = prmt(h[8 * kb + 5], h[8 * kb + 7], 0x6420);
  }
  pf.stamp(6, p.prof);
}
#endif

// Runs key blocks [j0, j1) of an m-block (block index nb = hi - 1 - j). On return O holds the
// unnormalized sum and o[32], o[34] the FP32 row sums, in units of st.mA, st.mB. blk counts stages.
template <int OPT, bool UD = false, bool MIT = false>
DEV void run_blocks(Smem& sm, const Params& p, const MBlock& m0, int j0, int j1, Ring& ring, uint32_t qaddr, float c,
                    float (&o)[36], RowState& st, int tokA, Prof& pf) {
  const int lane = threadIdx.x & 31;
  // NOTE: the bounds (from shared memory), the Q address (from the warpgroup index) and the stage are
  // warp-uniform but ptxas cannot see it; redux.sync writes a uniform register, so the loops' control
  // flow and the stage ring stay in the uniform datapath and every wgmma descriptor is built there
  // (no per-step R2UR). A shuffle from lane 0 does not do it.
  MBlock m;
  m.qmin = __reduce_max_sync(0xffffffffu, m0.qmin);
  m.ntok = __reduce_max_sync(0xffffffffu, m0.ntok);
  m.hi = __reduce_max_sync(0xffffffffu, m0.hi);
  j0 = __reduce_max_sync(0xffffffffu, j0);
  j1 = __reduce_max_sync(0xffffffffu, j1);
  ring.stage = __reduce_max_sync(0xffffffffu, ring.stage);
  qaddr = __reduce_max_sync(0xffffffffu, qaddr);
  ring.phase = __reduce_max_sync(0xffffffffu, ring.phase);
  Limits lim;
  lim.qA = m.qmin + tokA;
  lim.loA = p.window > 0 ? lim.qA - p.window + 1 : -(1 << 30);
  lim.causal_from = (m.qmin + 1) / BN;
  {
    const int x = m.qmin + m.ntok - p.window;
    lim.window_to = p.window > 0 && x > 0 ? (x - 1) / BN : -1;
  }
  const int kbase_lane = 2 * (lane & 3);
  bool ready = false;
  float s[64];
  uint32_t P[16];
  float r[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t qlo = lo_sw64(qaddr), klo0 = __reduce_max_sync(0xffffffffu, lo_sw64(smem_u32(sm.k[0]))),
                 vlo0 = __reduce_max_sync(0xffffffffu, lo_plain(smem_u32(sm.vt[0])));
  {
    const int nb = m.hi - 1 - j0;
    const int ks = ring.stage;
    mbar_wait(smem_u32(&sm.full[ks]), ring.phase, p.abort_flag);
    ring.advance();
    wg_fence();
    issue_qk(s, qlo, klo0 + ks * (KT >> 4));
    wg_commit();
    wg_wait<0>();
    fence_regs(s);
    if (lane == 0) mbar_arrive(smem_u32(&sm.kempty[ks]));
    if (nb >= lim.causal_from || nb <= lim.window_to) mask_tile(s, nb * BN + kbase_lane, lim);
#if ATTNB_MIT
    if constexpr (MIT) {
      float oA, oB;
      tile_max<true>(s, st, c, oA, oB);
      tile_exp(s, c, oA + MIT_BIAS, oB + MIT_BIAS);
      if (st.resc) rescale_o36(o, st);
    } else
#endif
    {
      softmax_tile<true>(s, r, st, c);
      if (st.resc) rescale_o(o, st);
    }
    pack_tile(s, P);
  }
  // NOTE: three loops, not a per-block test, or ptxas if-converts the mask into every block.
  // NOTE: each loop's end is precomputed and made uniform, or the exit tests stay vector and ptxas
  // keeps the loop-carried stage in a vector register.
  uint32_t kd = klo0 + ring.stage * (KT >> 4), vd = vlo0 + prev_stage(ring.stage) * (VTS >> 4);
  const int e1 = __reduce_min_sync(0xffffffffu, min(j1, m.hi - lim.causal_from));
  const int e2 = __reduce_min_sync(0xffffffffu, min(j1, m.hi - 1 - lim.window_to));
  int j = j0 + 1;
#if ATTNB_MIT
  if constexpr (MIT) {
    const uint32_t olo = __reduce_max_sync(0xffffffffu, lo_plain(smem_u32(sm.ones)));
    const float c8 = 8.f * c, ic8 = 1.f / c8;
    for (; j < e1; ++j)
      consumer_step<true, OPT, UD, true>(sm, p, ring, m.hi - 1 - j, qlo, klo0, vlo0, c, s, o, r, P, st, lim, kbase_lane, ready, pf, kd, vd, olo);
    for (; j < e2; ++j)
      consumer_step_mit<UD>(sm, p, ring, qlo, klo0, vlo0, c, c8, ic8, o, P, st, pf, kd, vd, olo);
    for (; j < j1; ++j)
      consumer_step<true, OPT, UD, true>(sm, p, ring, m.hi - 1 - j, qlo, klo0, vlo0, c, s, o, r, P, st, lim, kbase_lane, ready, pf, kd, vd, olo);
    const int last = prev_stage(ring.stage);
    wg_fence();
    issue_pv_ones(o, P, UD ? vd : vlo0 + last * (VTS >> 4), olo);
    wg_commit();
    wg_wait<0>();
    fence_regs(o);
    if (lane == 0) mbar_arrive(smem_u32(&sm.vempty[last]));
    pf.add_tiles(j1 - j0);
    return;
  }
#endif
  for (; j < e1; ++j)
    consumer_step<true, OPT, UD>(sm, p, ring, m.hi - 1 - j, qlo, klo0, vlo0, c, s, o, r, P, st, lim, kbase_lane, ready, pf, kd, vd);
  for (; j < e2; ++j)
    consumer_step<false, OPT, UD>(sm, p, ring, m.hi - 1 - j, qlo, klo0, vlo0, c, s, o, r, P, st, lim, kbase_lane, ready, pf, kd, vd);
  for (; j < j1; ++j)
    consumer_step<true, OPT, UD>(sm, p, ring, m.hi - 1 - j, qlo, klo0, vlo0, c, s, o, r, P, st, lim, kbase_lane, ready, pf, kd, vd);
  const int last = prev_stage(ring.stage);
  wg_fence();
  issue_pv(o, P, UD ? vd : vlo0 + last * (VTS >> 4));
  wg_commit();
  wg_wait<0>();
  fence_regs(o);
  final_rowsum(o, r);
  if (lane == 0) mbar_arrive(smem_u32(&sm.vempty[last]));
  pf.add_tiles(j1 - j0);
}

// The queue's run_blocks: all key blocks of a task, the last PV left pending. When pend, the previous
// task's last PV (P, V stage vlast) is issued in the same batch as this task's first QK, then its row sums
// are finished and epi(o) writes it out before o restarts at zero. Returns the pending PV's V stage.
template <int OPT, class Epi>
DEV int run_blocks_q(Smem& sm, const Params& p, const MBlock& m0, Ring& ring, uint32_t qaddr, float c, float (&o)[36],
                     uint32_t (&P)[16], float (&r)[4], RowState& st, int tokA, Prof& pf, bool pend, int vlast, const Epi& epi) {
  const int lane = threadIdx.x & 31;
  MBlock m;
  m.qmin = __reduce_max_sync(0xffffffffu, m0.qmin);
  m.ntok = __reduce_max_sync(0xffffffffu, m0.ntok);
  m.hi = __reduce_max_sync(0xffffffffu, m0.hi);
  const int j0 = 0, j1 = __reduce_max_sync(0xffffffffu, m0.hi - m0.lo);
  ring.stage = __reduce_max_sync(0xffffffffu, ring.stage);
  qaddr = __reduce_max_sync(0xffffffffu, qaddr);
  ring.phase = __reduce_max_sync(0xffffffffu, ring.phase);
  Limits lim;
  lim.qA = m.qmin + tokA;
  lim.loA = p.window > 0 ? lim.qA - p.window + 1 : -(1 << 30);
  lim.causal_from = (m.qmin + 1) / BN;
  {
    const int x = m.qmin + m.ntok - p.window;
    lim.window_to = p.window > 0 && x > 0 ? (x - 1) / BN : -1;
  }
  const int kbase_lane = 2 * (lane & 3);
  bool ready = false;
  float s[64];
  const uint32_t qlo = lo_sw64(qaddr), klo0 = __reduce_max_sync(0xffffffffu, lo_sw64(smem_u32(sm.k[0]))),
                 vlo0 = __reduce_max_sync(0xffffffffu, lo_plain(smem_u32(sm.vt[0])));
  {
    const int nb = m.hi - 1 - j0;
    const int ks = ring.stage;
    mbar_wait(smem_u32(&sm.full[ks]), ring.phase, p.abort_flag);
    ring.advance();
    if (pend) {
      wg_fence();
      issue_qk(s, qlo, klo0 + ks * (KT >> 4));
      wg_commit();
      issue_pv(o, P, vlo0 + vlast * (VTS >> 4));
      wg_commit();
      wg_wait<0>();
      fence_regs(s);
      fence_regs(o);
      if (lane == 0) {
        mbar_arrive(smem_u32(&sm.kempty[ks]));
        mbar_arrive(smem_u32(&sm.vempty[vlast]));
      }
      final_rowsum(o, r);
      epi(o);
#pragma unroll
      for (int i = 0; i < 36; ++i) o[i] = 0.f;
    } else {
      wg_fence();
      issue_qk(s, qlo, klo0 + ks * (KT >> 4));
      wg_commit();
      wg_wait<0>();
      fence_regs(s);
      if (lane == 0) mbar_arrive(smem_u32(&sm.kempty[ks]));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = 0.f;
    if (nb >= lim.causal_from || nb <= lim.window_to) mask_tile(s, nb * BN + kbase_lane, lim);
    softmax_tile<true>(s, r, st, c);
    pack_tile(s, P);
  }
  const int e1 = __reduce_min_sync(0xffffffffu, min(j1, m.hi - lim.causal_from));
  const int e2 = __reduce_min_sync(0xffffffffu, min(j1, m.hi - 1 - lim.window_to));
  uint32_t kd = 0, vd = 0;
  int j = j0 + 1;
  for (; j < e1; ++j)
    consumer_step<true, OPT, false>(sm, p, ring, m.hi - 1 - j, qlo, klo0, vlo0, c, s, o, r, P, st, lim, kbase_lane, ready, pf, kd, vd);
  for (; j < e2; ++j)
    consumer_step<false, OPT, false>(sm, p, ring, m.hi - 1 - j, qlo, klo0, vlo0, c, s, o, r, P, st, lim, kbase_lane, ready, pf, kd, vd);
  for (; j < j1; ++j)
    consumer_step<true, OPT, false>(sm, p, ring, m.hi - 1 - j, qlo, klo0, vlo0, c, s, o, r, P, st, lim, kbase_lane, ready, pf, kd, vd);
  pf.add_tiles(j1 - j0);
  return prev_stage(ring.stage);
}

// Normalizes rows A and B and writes them: BF16 O [T, 16, 64], or the per-head RMS norm times
// sigmoid(gate), BF16 [T, 1024] (exactly v3's norm-gate on FA3's BF16 output).
// vs: *p.v_scale, loaded when the consumer starts (not a global load on the epilogue's critical path).
DEV void write_rows(const Params& p, const MBlock& m, int tokA, const float (&o)[36], const __nv_bfloat16* gsm, float vs) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tok = tokA + half;
    if (tok >= m.ntok) continue;
    const float l = o[32 + 2 * half];
    const float inv = l > 0.f ? __fdividef(vs, l) : 0.f;
    const long long token = m.q0 + m.t0 + tok;
    const int head = m.kvh * GQ + g;
    float v[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const __nv_bfloat162 x = __floats2bfloat162_rn(o[4 * j + 2 * half] * inv, o[4 * j + 2 * half + 1] * inv);
      v[2 * j] = __low2float(x);
      v[2 * j + 1] = __high2float(x);
    }
    if (p.gate == nullptr) {
      __nv_bfloat16* dst = p.o + (token * HQ + head) * D + 2 * t4;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
    } else {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat16* gp = gsm + (tok * GQ + g) * D + 2 * t4;
      __nv_bfloat16* dst = p.o + token * (HQ * D) + head * D + 2 * t4;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 sg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 8 * j));  // sigmoid(gate)
        *reinterpret_cast<__nv_bfloat162*>(dst + 8 * j) = __floats2bfloat162_rn(v[2 * j] * r * sg.x, v[2 * j + 1] * r * sg.y);
      }
    }
  }
}

DEV void smem_init(Smem& sm) {
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) {
      mbar_init(smem_u32(&sm.full[s]), 1);
      mbar_init(smem_u32(&sm.kempty[s]), 4 * NWG);
      mbar_init(smem_u32(&sm.vempty[s]), 4 * NWG);
    }
    for (int s = 0; s < 2; ++s) {
      mbar_init(smem_u32(&sm.qfull[s]), 129);
      mbar_init(smem_u32(&sm.qempty[s]), 4 * NWG);
      mbar_init(smem_u32(&sm.gfull[s]), 128 - GATE_T0);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  fence_proxy_async();
}

// Producer side of one m-block piece: Q into slot (all 128 threads), then tid 0 streams the tiles of
// key blocks [j0, j1).
DEV void produce_piece(const Params& p, Smem& sm, const MBlock& m, int j0, int j1, Ring& ring, uint32_t& npiece,
                       int task_tag, bool load_gate = true) {
  const int tid = threadIdx.x & 127;
  const int slot = npiece & 1;
  mbar_wait(smem_u32(&sm.qempty[slot]), ((npiece >> 1) & 1) ^ 1, p.abort_flag);
  ++npiece;
  const uint32_t qs = smem_u32(sm.q[slot]);
#pragma unroll 1
  for (int i = 0; i < ROWS * 4 / 128; ++i) {
    const int c = tid + 128 * i, r = c >> 2, ch = c & 3, tok = r >> 3, h = r & 7;
    const bool ok = tok < m.ntok;
    const uint8_t* src = p.q + ((static_cast<long long>(m.q0 + m.t0 + (ok ? tok : 0)) * HQ + m.kvh * GQ + h) * D + ch * 16);
    cp_async16(qs + row_chunk_offset(r, ch), src, ok ? 16 : 0);
  }
  // NOTE: Q completes on qfull and the gate rows on gfull, so the first tile does not wait for the gate.
  cp_async_arrive_noinc(smem_u32(&sm.qfull[slot]));
  // Warps 1-3 load the gate rows and turn them into sigmoid(gate) in place (BF16, as the reference's
  // torch.sigmoid of the BF16 gate), off the epilogue's critical path; warp 0 goes on to the tiles.
  if (tid >= GATE_T0) {
    if (p.gate != nullptr && load_gate) {
      const uint32_t gs = smem_u32(sm.gate[slot]);
#pragma unroll 1
      for (int c = tid - GATE_T0; c < TOK * 64; c += 128 - GATE_T0) {
        const int tok = c >> 6, ch = c & 63;
        const bool ok = tok < m.ntok;
        const __nv_bfloat16* src = p.gate + static_cast<long long>(m.q0 + m.t0 + (ok ? tok : 0)) * p.gate_stride + 1280 + m.kvh * GQ * D + ch * 8;
        cp_async16(gs + c * 16, src, ok ? 16 : 0);
      }
      asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll 1
      for (int c = tid - GATE_T0; c < TOK * 64; c += 128 - GATE_T0) {
        uint4 v;
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(gs + c * 16) : "memory");
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
          const __nv_bfloat162 s2 = __floats2bfloat162_rn(__fdividef(1.f, 1.f + __expf(-g2.x)), __fdividef(1.f, 1.f + __expf(-g2.y)));
          w[k] = *reinterpret_cast<const uint32_t*>(&s2);
        }
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(gs + c * 16), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
      }
    }
    mbar_arrive(smem_u32(&sm.gfull[slot]));
  }
  if (tid == 0) {
    sm.task[slot] = task_tag;
    mbar_arrive(smem_u32(&sm.qfull[slot]));
    const uint8_t* tiles = p.tiles + static_cast<long long>(m.b * HKV + m.kvh) * p.ws_blocks * TILE;
    for (int j = j0; j < j1; ++j) {
      const uint8_t* src = tiles + static_cast<long long>(m.hi - 1 - j - m.base) * TILE;
      const int s = ring.stage;
      const uint32_t ph = ring.phase ^ 1u;
      mbar_wait(smem_u32(&sm.kempty[s]), ph, p.abort_flag);
      mbar_wait(smem_u32(&sm.vempty[s]), ph, p.abort_flag);
      mbar_expect_tx(smem_u32(&sm.full[s]), TILE);
      bulk_g2s(smem_u32(sm.k[s]), src, KT, smem_u32(&sm.full[s]));
      bulk_g2s(smem_u32(sm.vt[s]), src + KT, KT, smem_u32(&sm.full[s]));
      ring.advance();
    }
  }
}

DEV void producer_finish(const Params& p, Smem& sm, uint32_t npiece) {
  const int tid = threadIdx.x & 127;
  const int slot = npiece & 1;
  mbar_wait(smem_u32(&sm.qempty[slot]), ((npiece >> 1) & 1) ^ 1, p.abort_flag);
  if (tid == 0) sm.task[slot] = -1;
  mbar_arrive(smem_u32(&sm.qfull[slot]));
  if (tid == 0) mbar_arrive(smem_u32(&sm.qfull[slot]));
}

// ---------------------------------------------------------------------------------------------
// Stage 1 kernel: persistent, a dynamic queue of whole m-blocks, heaviest first.
// task -> (query block from the last; request; kv head).
// ---------------------------------------------------------------------------------------------
DEV MBlock decode_task(const Params& p, int task) {
  const int kvh = task % HKV;
  const int b = (task / HKV) % p.batch;
  const int qb = p.n_qblocks - 1 - task / (HKV * p.batch);
  return decode_mblock(p, b, kvh, qb);
}

__global__ void __launch_bounds__(512, 1) attn_queue_kernel(const __grid_constant__ Params p, int num_tasks) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
#if ATTNB_PROF
  const long long g_entry = gtime();
  long long g_firstq = 0, g_first_loop = 0, epi_ns = 0;
  int pieces = 0;
#endif
  smem_init(sm);
  __syncthreads();
  grid_dep_wait();
#if ATTNB_PROF
  const long long k_start = clock64();
#endif
  const int warp = threadIdx.x >> 5;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REG_PROD) : "memory");
    const int tid = threadIdx.x;
    uint32_t npiece = 0;
    Ring ring{0, 0u};
    for (int k = 0;; ++k) {
      if (tid == 0) sm.claimed[k & 1] = atomicAdd(p.counter, 1);
      bar_sync(BAR_PROD, 128);
      const int task = sm.claimed[k & 1];
      if (task >= num_tasks) break;
      const MBlock m = decode_task(p, task);
      produce_piece(p, sm, m, 0, m.hi - m.lo, ring, npiece, task);
    }
    producer_finish(p, sm, npiece);
    if (tid == 0 && atomicAdd(p.counter + 1, 1) == static_cast<int>(gridDim.x) - 1) {
      p.counter[0] = 0;
      p.counter[1] = 0;
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REG_CONS) : "memory");
  const int wg = warp / 4 - 1, wwarp = warp & 3, lane = threadIdx.x & 31;
  const int tokA = 8 * wg + 2 * wwarp;
  const float c = p.scale_log2 * __ldg(p.k_scale);
  const float vsc = __ldg(p.v_scale);
  uint32_t npiece = 0;
  Ring ring{0, 0u};
  Prof pf{};
  // The previous task, its last PV still pending: m-block, Q slot and phase, V stage.
  float o[36];
  uint32_t P[16];
  float r[4];
  bool pend = false;
  MBlock mp{};
  int slotp = 0, vlast = 0;
  uint32_t qphp = 0;
  auto epi = [&](const float (&oo)[36]) {
    mbar_wait(smem_u32(&sm.gfull[slotp]), qphp, p.abort_flag);
    write_rows(p, mp, tokA, oo, reinterpret_cast<const __nv_bfloat16*>(sm.gate[slotp]), vsc);
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(&sm.qempty[slotp]));
  };
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  while (true) {
    const int slot = npiece & 1;
    const uint32_t qph = (npiece >> 1) & 1;
    mbar_wait(smem_u32(&sm.qfull[slot]), qph, p.abort_flag);
    ++npiece;
    const int task = sm.task[slot];
    if (task < 0) break;
    const MBlock m = decode_task(p, task);
#if ATTNB_PROF
    if (g_firstq == 0) g_firstq = gtime();
    const long long t0 = clock64();
#endif
    RowState st{NEG_INF, NEG_INF, 1.f, 1.f, false};
    vlast = run_blocks_q<ATTNB_OPT>(sm, p, m, ring, smem_u32(sm.q[slot]) + 4096 * wg, c, o, P, r, st, tokA, pf, pend, vlast, epi);
#if ATTNB_PROF
    pf.cyc += clock64() - t0;
    ++pieces;
#endif
    pend = true;
    mp = m;
    slotp = slot;
    qphp = qph;
  }
  if (pend) {
    const uint32_t vlo0 = __reduce_max_sync(0xffffffffu, lo_plain(smem_u32(sm.vt[0])));
    wg_fence();
    issue_pv(o, P, vlo0 + vlast * (VTS >> 4));
    wg_commit();
    wg_wait<0>();
    fence_regs(o);
    final_rowsum(o, r);
    if (lane == 0) mbar_arrive(smem_u32(&sm.vempty[vlast]));
    epi(o);
  }
#if ATTNB_PROF
  if (p.prof != nullptr && warp == 4 && lane == 0) {
    long long* w = p.prof + blockIdx.x * 16;
    w[0] = pf.cyc;
    w[1] = pf.tiles;
    w[2] = pf.rescales;
    w[3] = clock64() - k_start;
    w[4] = g_entry;
    w[5] = g_entry;
    w[6] = g_firstq;
    w[7] = g_first_loop;
    w[8] = epi_ns;
    w[9] = pieces;
    w[10] = gtime();
  }
#endif
#if ATTNB_PROF == 2
  if (p.prof != nullptr && (warp & 3) == 0 && lane == 0) {
    long long* w = p.prof + blockIdx.x * 64 + 16 + 8 * wg;
    w[6] = pf.n;
    w[7] = pf.rescales;
  }
#endif
}

// ---------------------------------------------------------------------------------------------
// Stage 2 kernel: one persistent wave, stream-K. The work is the ordered list of m-blocks
// mb = (b * 2 + kvh) * n_qblocks + qb, each worth W_MB + W_TILE * tiles units. CTA c takes units
// [N c / G, N (c + 1) / G) and owns tile j of an m-block when the tile's unit A + W_MB + W_TILE j
// falls in that range. A CTA's first piece may start mid m-block and its last may end mid m-block.
// Partial pieces write O, the row sums and the row maxima to a slot fixed by (CTA, first or last);
// the warpgroup that completes an m-block merges its pieces in CTA order and runs the epilogue.
// ---------------------------------------------------------------------------------------------
constexpr int W_TILE = 2;
constexpr int PART_F = 36;  // floats per thread per partial: O / l as 32 FP32, then lA, lB, mA, mB (9 float4)
constexpr int PART_V = PART_F / 4;

#if ATTNB_PROF
struct EpiProf {
  long long store, atom, merge, write;
};
#define EPI_STAMP(field, since) ep.field += gtime() - since
#else
struct EpiProf {};
#define EPI_STAMP(field, since)
#endif

// A partial's 9 float4 of thread t sit at base + i * 128 + t (each warp's stores coalesce).
DEV void pack_partial(const float (&o)[36], const RowState& st, float4 (&v)[PART_V]) {
  const float iA = o[32] > 0.f ? __fdividef(1.f, o[32]) : 0.f, iB = o[34] > 0.f ? __fdividef(1.f, o[34]) : 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = make_float4(o[4 * i] * iA, o[4 * i + 1] * iA, o[4 * i + 2] * iB, o[4 * i + 3] * iB);
  v[8] = make_float4(o[32], o[34], st.mA, st.mB);
}
// o = o * (aOld, bOld) + x * (aNew, bNew) over the 8 O float4 of a partial (FP32 throughout).
DEV void combine_partial(float (&o)[36], const float4 (&v)[PART_V], float aOld, float bOld, float aNew, float bNew) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o[4 * i + 0] = fmaf(v[i].x, aNew, o[4 * i + 0] * aOld);
    o[4 * i + 1] = fmaf(v[i].y, aNew, o[4 * i + 1] * aOld);
    o[4 * i + 2] = fmaf(v[i].z, bNew, o[4 * i + 2] * bOld);
    o[4 * i + 3] = fmaf(v[i].w, bNew, o[4 * i + 3] * bOld);
  }
}

DEV int mblock_tiles(const Params& p, int mb, MBlock& m) {
  const int qb = mb % p.n_qblocks, bh = mb / p.n_qblocks;
  m = decode_mblock(p, bh / HKV, bh % HKV, qb);
  return m.hi - m.lo;
}
DEV int units_of(int tiles, int w_mb) { return tiles > 0 ? w_mb + W_TILE * tiles : 0; }
DEV int ceil_div2(int x) { return (x + 1) >> 1; }  // ceil(x / 2) for any sign (W_TILE = 2)

// All threads: sm.prefix[mb] = first unit of m-block mb, sm.prefix[M] = N.
DEV void build_prefix(const Params& p, Smem& sm, int M) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int per = (M + blockDim.x - 1) / blockDim.x;
  const int lo = min(M, tid * per), hi = min(M, lo + per);
  MBlock m;
  int sum = 0;
  for (int mb = lo; mb < hi; ++mb) sum += units_of(mblock_tiles(p, mb, m), p.w_mb);
  int x = sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  if (lane == 31) sm.wsum[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = lane < 16 ? sm.wsum[lane] : 0;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, w, d);
      if (lane >= d) w += y;
    }
    if (lane < 16) sm.wsum[lane] = w;  // inclusive
  }
  __syncthreads();
  int excl = (warp > 0 ? sm.wsum[warp - 1] : 0) + x - sum;
  for (int mb = lo; mb < hi; ++mb) {
    sm.prefix[mb] = excl;
    excl += units_of(mblock_tiles(p, mb, m), p.w_mb);
  }
  if (tid == 0) sm.prefix[M] = sm.wsum[15];
  __syncthreads();
  const long long n = sm.prefix[M];
  for (int c = tid; c <= static_cast<int>(gridDim.x); c += blockDim.x) sm.starts[c] = static_cast<int>(n * c / gridDim.x);
}

// NOTE: CTA boundaries come from Smem::starts (filled once), since a 64-bit division costs a few
// hundred cycles and the epilogue would need about twenty.
struct Range {
  const int* starts;  // [g + 1]
  int g;              // CTAs
  int w_mb;
  DEV int start(int c) const { return starts[c]; }
  DEV int cta_of(int u) const {  // last CTA whose first unit is at most u
    int lo = 0, hi = g;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      if (starts[mid] <= u) lo = mid;
      else hi = mid;
    }
    return lo;
  }
  // Tiles [j0, j1) of an m-block (first unit a, tiles t) owned by CTA c.
  DEV void piece(int c, int a, int t, int& j0, int& j1) const {
    j0 = max(0, ceil_div2(start(c) - a - w_mb));
    j1 = min(t, ceil_div2(start(c + 1) - a - w_mb));
  }
};

DEV int first_mblock(const Smem& sm, int M, int s0) {
  int lo = 0, hi = M;  // last mb with prefix[mb] <= s0
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (sm.prefix[mid] <= s0) lo = mid;
    else hi = mid;
  }
  return lo;
}

DEV float4* part_ptr(const Params& p, int cta, int slotp, int wg) {
  return reinterpret_cast<float4*>(p.part + (static_cast<long long>(cta * 2 + slotp) * NWG + wg) * 128 * PART_F) + (threadIdx.x & 127);
}

// The merging warpgroup: O and the row sums of every piece, rescaled to the largest row max, summed in
// CTA order (deterministic).
DEV void merge_pieces(const Params& p, const Range& rg, int a, int t, int wg, float c, float (&o)[36], RowState& st) {
  const int c_first = rg.cta_of(a + rg.w_mb), c_last = rg.cta_of(a + rg.w_mb + W_TILE * (t - 1));
  // One pass, online: the sum so far is rescaled when a piece raises the row max. The first two pieces'
  // loads are issued together (most m-blocks have two or three).
  float MA = NEG_INF, MB = NEG_INF;
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  float4 nxt[PART_V];
  int cur = c_first;  // the first piece's CTA always owns the m-block's first tile
  {
    int j0, j1;
    rg.piece(cur, a, t, j0, j1);
    const float4* src = part_ptr(p, cur, j0 > 0 ? 0 : 1, wg);
#pragma unroll
    for (int i = 0; i < PART_V; ++i) nxt[i] = __ldcg(src + 128 * i);
  }
  float lA = 0.f, lB = 0.f;
  while (cur <= c_last) {
    float4 v[PART_V];
#pragma unroll
    for (int i = 0; i < PART_V; ++i) v[i] = nxt[i];
    int nx = cur + 1;
    for (; nx <= c_last; ++nx) {  // the next CTA that owns a piece; its loads go out before this combine
      int j0, j1;
      rg.piece(nx, a, t, j0, j1);
      if (j0 >= j1) continue;
      const float4* src = part_ptr(p, nx, j0 > 0 ? 0 : 1, wg);
#pragma unroll
      for (int i = 0; i < PART_V; ++i) nxt[i] = __ldcg(src + 128 * i);
      break;
    }
    cur = nx;
    const float pl_A = v[8].x, pl_B = v[8].y, pm_A = v[8].z, pm_B = v[8].w;
    const float nA = fmaxf(MA, pm_A), nB = fmaxf(MB, pm_B);
    const float aOld = MA == NEG_INF ? 0.f : ex2((MA - nA) * c), bOld = MB == NEG_INF ? 0.f : ex2((MB - nB) * c);
    const float aNew = pm_A == NEG_INF ? 0.f : ex2((pm_A - nA) * c) * pl_A;
    const float bNew = pm_B == NEG_INF ? 0.f : ex2((pm_B - nB) * c) * pl_B;
    combine_partial(o, v, aOld, bOld, aNew, bNew);
    lA = fmaf(lA, aOld, aNew);
    lB = fmaf(lB, bOld, bNew);
    MA = nA;
    MB = nB;
  }
  o[32] = lA;
  o[34] = lB;
  st.mA = MA;
  st.mB = MB;
}

// Writes this warpgroup's partial and counts it. True for the warpgroup that brings the count to the
// m-block's number of pieces; it resets the counter for the next launch.
DEV bool finish_partial(const Params& p, Smem& sm, const Range& rg, int mb, int a, int t, int j0, int wg,
                        const float (&o)[36], const RowState& st, EpiProf& ep) {
#if ATTNB_PROF
  const long long e0 = gtime();
#endif
  float4* dst = part_ptr(p, blockIdx.x, j0 > 0 ? 0 : 1, wg);
  float4 v[PART_V];
  pack_partial(o, st, v);
#pragma unroll
  for (int i = 0; i < PART_V; ++i) dst[128 * i] = v[i];
  bar_sync(1 + wg, 128);
  EPI_STAMP(store, e0);
#if ATTNB_PROF
  const long long e1 = gtime();
#endif
  if ((threadIdx.x & 127) == 0) {
    const int c_first = rg.cta_of(a + rg.w_mb), c_last = rg.cta_of(a + rg.w_mb + W_TILE * (t - 1));
    int pieces = 0;
    for (int cc = c_first; cc <= c_last; ++cc) {
      int x0, x1;
      rg.piece(cc, a, t, x0, x1);
      pieces += x0 < x1 ? 1 : 0;
    }
    int* cnt = p.counter + mb * NWG + wg;
    // NOTE: acq_rel at GPU scope releases the warpgroup's partial stores (ordered before it by the barrier,
    // cumulatively) and, for the last arrival, acquires every other piece's.
    int old;
    asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt) : "memory");
    const bool last = old == pieces - 1;
    if (last) *cnt = 0;
    sm.flag[wg] = last ? 1 : 0;
  }
  bar_sync(1 + wg, 128);
  EPI_STAMP(atom, e1);
  return sm.flag[wg] != 0;
}

// attn_sk's exp2 scale: under MIT 8 c is an FP16 value (the HFMA2's factor) and every tile and merge uses it.
DEV float sk_scale(const Params& p) {
  const float c = p.scale_log2 * __ldg(p.k_scale);
#if ATTNB_MIT
  return __half2float(__float2half_rn(8.f * c)) * 0.125f;
#else
  return c;
#endif
}
DEV void piece_epilogue(const Params& p, Smem& sm, int mb, int wg, const float (&acc)[36], const RowState& st0,
                        const __nv_bfloat16* gsm, uint32_t gbar, uint32_t gph, EpiProf& ep) {
  // NOTE: the epilogue works on a copy; writing the wgmma accumulators on a divergent path makes ptxas
  // serialize every wgmma (C7520).
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = acc[i];
  fence_regs(o);
  RowState st = st0;
  const int M = p.batch * HKV * p.n_qblocks;
  const Range rg{sm.starts, static_cast<int>(gridDim.x), p.w_mb};
  const int a = sm.prefix[mb];
  MBlock m;
  const int t = mblock_tiles(p, mb, m);
  int j0, j1;
  rg.piece(blockIdx.x, a, t, j0, j1);
  const int tokA = 8 * wg + 2 * ((threadIdx.x >> 5) & 3);
  if (j0 == 0 && j1 == t) {
#if ATTNB_PROF
    const long long e0 = gtime();
#endif
    mbar_wait(gbar, gph, p.abort_flag);
    write_rows(p, m, tokA, o, gsm, __ldg(p.v_scale));
    EPI_STAMP(write, e0);
  } else if (finish_partial(p, sm, rg, mb, a, t, j0, wg, o, st, ep)) {
#if ATTNB_PROF
    const long long e0 = gtime();
#endif
    merge_pieces(p, rg, a, t, wg, sk_scale(p), o, st);
    EPI_STAMP(merge, e0);
#if ATTNB_PROF
    const long long e1 = gtime();
#endif
    mbar_wait(gbar, gph, p.abort_flag);
    write_rows(p, m, tokA, o, gsm, __ldg(p.v_scale));
    EPI_STAMP(write, e1);
  }
}

__global__ void __launch_bounds__(512, 1) attn_sk_kernel(const __grid_constant__ Params p, int M) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
#if ATTNB_PROF
  const long long g_entry = gtime();
#endif
#if ATTNB_MIT
  reinterpret_cast<uint32_t*>(sm.ones)[threadIdx.x] = 0x38383838u;  // 512 threads x 4 bytes
#endif
  smem_init(sm);
  build_prefix(p, sm, M);
  __syncthreads();
  grid_dep_wait();
#if ATTNB_PROF
  const long long k_start = clock64();
  const long long g_prefix = gtime();
  long long g_firstq = 0, g_first_loop = 0, epi_ns = 0;
  int pieces = 0;
#endif
  Range rg{sm.starts, static_cast<int>(gridDim.x), p.w_mb};
  const int s0 = rg.start(blockIdx.x), s1 = rg.start(blockIdx.x + 1);
  const int mb_first = first_mblock(sm, M, s0);
  const int warp = threadIdx.x >> 5;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REG_PROD) : "memory");
    uint32_t npiece = 0;
    Ring ring{0, 0u};
    for (int mb = mb_first; mb < M && sm.prefix[mb] < s1; ++mb) {
      const int a = sm.prefix[mb];
      MBlock m;
      const int t = mblock_tiles(p, mb, m);
      int j0, j1;
      rg.piece(blockIdx.x, a, t, j0, j1);
      if (j0 >= j1) continue;
      produce_piece(p, sm, m, j0, j1, ring, npiece, mb);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REG_CONS) : "memory");
  const int wg = warp / 4 - 1, lane = threadIdx.x & 31;
  uint32_t npiece = 0;
  Ring ring{0, 0u};
  Prof pf{};
  EpiProf ep{};
#if ATTNB_PROF
  long long cyc = 0;
#endif
  for (int mb = mb_first; mb < M; ++mb) {
    {
      const int a = sm.prefix[mb];
      if (a >= s1) break;
      MBlock m;
      const int t = mblock_tiles(p, mb, m);
      int j0, j1;
      rg.piece(blockIdx.x, a, t, j0, j1);
      if (j0 >= j1) continue;
      const int slot = npiece & 1;
      const uint32_t qph = (npiece >> 1) & 1;
      mbar_wait(smem_u32(&sm.qfull[slot]), qph, p.abort_flag);
      ++npiece;
#if ATTNB_PROF
      if (g_firstq == 0) g_firstq = gtime();
      const long long t0 = clock64();
#endif
      float o[36];
#pragma unroll
      for (int i = 0; i < 36; ++i) o[i] = 0.f;
      RowState st{NEG_INF, NEG_INF, 1.f, 1.f, false};
      const float c = sk_scale(p);
      run_blocks<ATTNB_OPT, true, ATTNB_MIT != 0>(sm, p, m, j0, j1, ring, smem_u32(sm.q[slot]) + 4096 * wg, c, o, st, 8 * wg + 2 * (warp & 3), pf);
#if ATTNB_PROF
      cyc += clock64() - t0;
      const long long e0 = gtime();
      if (g_first_loop == 0) g_first_loop = e0;
      ++pieces;
#endif
      // NOTE: the piece's bookkeeping is re-derived here (the tile loop's memory clobbers force the
      // reloads), so none of it is live across the loop.
      piece_epilogue(p, sm, mb, wg, o, st, reinterpret_cast<const __nv_bfloat16*>(sm.gate[slot]), smem_u32(&sm.gfull[slot]), qph, ep);
#if ATTNB_PROF
      epi_ns += gtime() - e0;
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&sm.qempty[slot]));
    }
  }
#if ATTNB_PROF
  if (p.prof != nullptr && warp == 4 && lane == 0) {
    long long* w = p.prof + blockIdx.x * 16;
    w[0] = cyc;
    w[1] = pf.tiles;
    w[2] = pf.rescales;
    w[3] = clock64() - k_start;
    w[4] = g_entry;
    w[5] = g_prefix;
    w[6] = g_firstq;
    w[7] = g_first_loop;
    w[8] = epi_ns;
    w[9] = pieces;
    w[10] = gtime();
    w[11] = ep.store;
    w[12] = ep.atom;
    w[13] = ep.merge;
    w[14] = ep.write;
  }
#endif
#if ATTNB_PROF == 2
  if (p.prof != nullptr && (warp & 3) == 0 && lane == 0) {
    long long* w = p.prof + blockIdx.x * 64 + 16 + 8 * wg;
    w[6] = pf.n;
    w[7] = pf.rescales;
  }
#endif
}

// ---------------------------------------------------------------------------------------------
// Turn-1 sliding kernel: one 2-CTA cluster per m-block. Rank 0 runs the newer half of the m-block's
// key blocks (from the diagonal), rank 1 the older half. Rank 1 pushes its normalized partial into
// rank 0's shared memory (DSMEM) and arrives on rank 0's per-warpgroup barrier; rank 0 merges and
// writes the norm-gated rows. No schedule, no global partials, no counters.
// ---------------------------------------------------------------------------------------------
constexpr int PAIR_OFF = (static_cast<int>(offsetof(Smem, starts)) + 127) & ~127;  // xfer barriers, then partials
constexpr int PAIR_XFER = NWG * 128 * PART_F * 4;
constexpr int PAIR_SMEM = PAIR_OFF + 128 + PAIR_XFER;
static_assert(PAIR_SMEM <= 232448, "pair kernel shared memory");

DEV uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEV uint32_t mapa_rank(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV void st_cluster_v4(uint32_t addr, uint4 v) {
  asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
constexpr int PAIR_WG_BYTES = 128 * PART_F * 4;  // one warpgroup's partial
DEV void st_async_v4(uint32_t addr, uint4 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(remote_bar) : "memory");
}
DEV void mbar_arrive_cluster(uint32_t remote_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote_bar) : "memory");
}
DEV bool mbar_try_acq_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
DEV void mbar_wait_cluster(uint32_t bar, uint32_t parity, int* abort_flag) {
  const long long t0 = clock64();
  while (!mbar_try_acq_cluster(bar, parity)) {
    const long long waited = clock64() - t0;
    if (waited > (1ll << 20)) {
      if (*reinterpret_cast<volatile int*>(abort_flag) != 0) return;
      if (waited > SPIN_LIMIT) {
        *reinterpret_cast<volatile int*>(abort_flag) = 1;
        return;
      }
    }
  }
}
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

DEV MBlock pair_mblock(const Params& p, int mb) {
  const int qb = mb % p.n_qblocks, bh = mb / p.n_qblocks;
  return decode_mblock(p, bh / HKV, bh % HKV, qb);
}
// Rank 0 takes key blocks [0, split), rank 1 [split, t). One block goes to rank 0.
DEV int pair_split(int t) { return t == 1 ? 1 : t >> 1; }

// Rank 1: its partial (O / l as FP32, then lA, lB, mA, mB) into rank 0's xfer slot, then one arrival.
DEV void pair_push(const Params& p, uint32_t xfer, uint32_t xbar, int wg, const float (&acc)[36], const RowState& st) {
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = acc[i];
  fence_regs(o);
  float4 v[PART_V];
  pack_partial(o, st, v);
  const uint32_t dst = mapa_rank(xfer + (wg * 128 * PART_V + (threadIdx.x & 127)) * 16, 0);
  const uint32_t rbar = mapa_rank(xbar + 8 * wg, 0);
  // NOTE: st.async completes its bytes on rank 0's barrier (armed there by one expect_tx of PAIR_WG_BYTES),
  // so no release fence waits on the remote stores here.
#pragma unroll
  for (int i = 0; i < PART_V; ++i)
    st_async_v4(dst + 128 * 16 * i, make_uint4(__float_as_uint(v[i].x), __float_as_uint(v[i].y), __float_as_uint(v[i].z), __float_as_uint(v[i].w)), rbar);
}

// Rank 0: waits for its warpgroup's partner partial, merges it into its own and writes the rows.
DEV void pair_merge_write(const Params& p, Smem& sm, const MBlock& m, uint32_t xfer, uint32_t xbar, int wg, int tokA, float c,
                          float vs, const float (&acc)[36], const RowState& st) {
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = acc[i];
  fence_regs(o);
  mbar_wait_cluster(xbar + 8 * wg, 0, p.abort_flag);
  const float4* src = reinterpret_cast<const float4*>(reinterpret_cast<const uint8_t*>(&sm) + PAIR_OFF + 128) + wg * 128 * PART_V + (threadIdx.x & 127);
  float4 v[PART_V];
#pragma unroll
  for (int i = 0; i < PART_V; ++i) v[i] = src[128 * i];
  const float pl_A = v[8].x, pl_B = v[8].y, pm_A = v[8].z, pm_B = v[8].w;
  const float nA = fmaxf(st.mA, pm_A), nB = fmaxf(st.mB, pm_B);
  const float aOld = st.mA == NEG_INF ? 0.f : ex2((st.mA - nA) * c), bOld = st.mB == NEG_INF ? 0.f : ex2((st.mB - nB) * c);
  const float aNew = pm_A == NEG_INF ? 0.f : ex2((pm_A - nA) * c) * pl_A;
  const float bNew = pm_B == NEG_INF ? 0.f : ex2((pm_B - nB) * c) * pl_B;
  combine_partial(o, v, aOld, bOld, aNew, bNew);
  o[32] = fmaf(o[32], aOld, aNew);
  o[34] = fmaf(o[34], bOld, bNew);
  mbar_wait(smem_u32(&sm.gfull[0]), 0, p.abort_flag);
  write_rows(p, m, tokA, o, reinterpret_cast<const __nv_bfloat16*>(sm.gate[0]), vs);
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(512, 1) attn_pair_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
#if ATTNB_PROF
  const long long g_entry = gtime();
  long long g_firstq = 0, g_loop = 0, g_xfer = 0;
#endif
  const uint32_t rank = cluster_rank();
  const int mb = blockIdx.x >> 1;
  const uint32_t xbar = smem_u32(smem_raw + PAIR_OFF), xfer = xbar + 128;
  if (threadIdx.x == 0)
    for (int w = 0; w < NWG; ++w) mbar_init(xbar + 8 * w, 1);
  smem_init(sm);  // its fence.mbarrier_init also publishes the xfer barriers to the cluster
  __syncthreads();
  // Rank 0 arms each xfer barrier before the cluster barrier, so before any of rank 1's st.async lands.
  if (rank == 0 && threadIdx.x == 0)
    for (int w = 0; w < NWG; ++w) mbar_expect_tx(xbar + 8 * w, PAIR_WG_BYTES);
  cluster_arrive();
  grid_dep_wait();
  const MBlock m = pair_mblock(p, mb);
  const int t = m.hi - m.lo, split = pair_split(t);
  const int j0 = rank == 0 ? 0 : split, j1 = rank == 0 ? min(split, t) : t;
  const int warp = threadIdx.x >> 5;
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REG_PROD) : "memory");
    uint32_t npiece = 0;
    Ring ring{0, 0u};
    if (j0 < j1 || rank == 0) produce_piece(p, sm, m, j0, max(j0, j1), ring, npiece, mb, rank == 0);
    cluster_wait();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REG_CONS) : "memory");
  const int wg = warp / 4 - 1;
  const int tokA = 8 * wg + 2 * (warp & 3);
  const float c = p.scale_log2 * __ldg(p.k_scale);
  const float vsc = __ldg(p.v_scale);
  Ring ring{0, 0u};
  Prof pf{};
  float o[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) o[i] = 0.f;
  RowState st{NEG_INF, NEG_INF, 1.f, 1.f, false};
  for (int it = j0 < j1 ? 0 : 1; it < 1; ++it) {
    mbar_wait(smem_u32(&sm.qfull[0]), 0, p.abort_flag);
#if ATTNB_PROF
    g_firstq = gtime();
#endif
    run_blocks<ATTNB_POPT>(sm, p, m, j0, j1, ring, smem_u32(sm.q[0]) + 4096 * wg, c, o, st, tokA, pf);
  }
#if ATTNB_PROF
  g_loop = gtime();
#endif
  cluster_wait();
  if (rank != 0) {
    pair_push(p, xfer, xbar, wg, o, st);
  } else {
    pair_merge_write(p, sm, m, xfer, xbar, wg, tokA, c, vsc, o, st);
  }
#if ATTNB_PROF
  g_xfer = gtime();
  if (p.prof != nullptr && warp == 4 && (threadIdx.x & 31) == 0) {
    long long* w = p.prof + blockIdx.x * 16;
    w[1] = j1 - j0;
    w[4] = g_entry;
    w[6] = g_firstq;
    w[7] = g_loop;
    w[10] = g_xfer;
  }
#endif
}

}  // namespace attnb
"""
_ATTNB_LAUNCH = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static attnb::Params make_params(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqk,
                                 torch::Tensor cuq, torch::Tensor ks, torch::Tensor vs, torch::Tensor gate, torch::Tensor out,
                                 torch::Tensor tiles, torch::Tensor part, torch::Tensor counter, torch::Tensor prof,
                                 int64_t page_shift, int64_t window, int64_t ws_blocks, int64_t qlen, double scale_log2) {
  attnb::Params p;
  p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.kc = reinterpret_cast<const uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<const uint8_t*>(vc.data_ptr());
  p.page_table = pt.data_ptr<int>();
  p.seqlen_k = seqk.data_ptr<int>();
  p.cu_q = cuq.data_ptr<int>();
  p.k_scale = ks.data_ptr<float>();
  p.v_scale = vs.data_ptr<float>();
  p.gate = gate.numel() ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr;
  p.gate_stride = gate.numel() ? static_cast<int>(gate.stride(0)) : 0;
  p.o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.tiles = reinterpret_cast<uint8_t*>(tiles.data_ptr());
  p.part = part.numel() ? part.data_ptr<float>() : nullptr;
  p.counter = counter.data_ptr<int>();
  p.abort_flag = counter.data_ptr<int>() + (counter.numel() - 1);
  p.prof = prof.numel() ? reinterpret_cast<long long*>(prof.data_ptr()) : nullptr;
  p.batch = static_cast<int>(pt.size(0));
  p.pt_stride = static_cast<int>(pt.stride(0));
  p.page_shift = static_cast<int>(page_shift);
  p.window = static_cast<int>(window);
  p.ws_blocks = static_cast<int>(ws_blocks);
  p.qlen = static_cast<int>(qlen);
  p.n_qblocks = static_cast<int>((qlen + attnb::TOK - 1) / attnb::TOK);
  p.scale_log2 = static_cast<float>(scale_log2);
  return p;
}

void attnb_run(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqk, torch::Tensor cuq,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor gate, torch::Tensor out, torch::Tensor tiles, torch::Tensor part,
               torch::Tensor counter, torch::Tensor prof, int64_t page_shift, int64_t window, int64_t ws_blocks, int64_t qlen,
               double scale_log2, int64_t grid, int64_t mode, int64_t w_mb) {
  attnb::Params p = make_params(q, kc, vc, pt, seqk, cuq, ks, vs, gate, out, tiles, part, counter, prof, page_shift, window,
                                ws_blocks, qlen, scale_log2);
  p.w_mb = static_cast<int>(w_mb);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = (mode & 8) ? 1 : 0;
  if (mode & 1) {
    cfg.gridDim = dim3(p.batch * attnb::HKV * p.ws_blocks);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = 0;
    cudaLaunchKernelEx(&cfg, attnb::prep_kernel, p);
  }
  if (mode & 16) {
    static bool init_pair = false;
    if (!init_pair) {
      cudaFuncSetAttribute(attnb::attn_pair_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, attnb::PAIR_SMEM);
      init_pair = true;
    }
    cfg.gridDim = dim3(2 * p.batch * attnb::HKV * p.n_qblocks);
    cfg.blockDim = dim3(512);
    cfg.dynamicSmemBytes = attnb::PAIR_SMEM;
    cudaLaunchKernelEx(&cfg, attnb::attn_pair_kernel, p);
    return;
  }
  if (mode & 2) {
    static bool init = false;
    const int smem = sizeof(attnb::Smem);
    if (!init) {
      cudaFuncSetAttribute(attnb::attn_queue_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      init = true;
    }
    const int tasks = p.batch * attnb::HKV * p.n_qblocks;
    if (mode & 4) {
      static bool init_sk = false;
      if (!init_sk) {
        cudaFuncSetAttribute(attnb::attn_sk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        init_sk = true;
      }
      cfg.gridDim = dim3(static_cast<int>(grid));
      cfg.blockDim = dim3(512);
      cfg.dynamicSmemBytes = smem;
      cudaLaunchKernelEx(&cfg, attnb::attn_sk_kernel, p, tasks);
    } else {
      cfg.gridDim = dim3(static_cast<int>(grid));
      cfg.blockDim = dim3(512);
      cfg.dynamicSmemBytes = smem;
      cudaLaunchKernelEx(&cfg, attnb::attn_queue_kernel, p, tasks);
    }
  }
}
"""
_ATTNB_DECLS = ("void attnb_run(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqk, "
               "torch::Tensor cuq, torch::Tensor ks, torch::Tensor vs, torch::Tensor gate, torch::Tensor out, torch::Tensor tiles, "
               "torch::Tensor part, torch::Tensor counter, torch::Tensor prof, int64_t page_shift, int64_t window, int64_t ws_blocks, "
               "int64_t qlen, double scale_log2, int64_t grid, int64_t mode, int64_t w_mb);")
_attnb_mod = None
_attnb_error = None
try:
    _attnb_mod = load_inline("prefill_attnb2_c32o0n6g1uq_mit1", cpp_sources=_ATTNB_DECLS, cuda_sources=_ATTNB_CUDA + _ATTNB_LAUNCH,
                             functions=["attnb_run"], verbose=False,
                             extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DATTNB_PROF=0", "-DATTNB_OPT=0", "-DATTNB_NST=6", "-DATTNB_MIT=1"])
except Exception as exc:  # FA3 takes over
    _attnb_error = f"{type(exc).__name__}: {str(exc)[-800:]}"
ATTNB_W_MB = 16          # stream-K units per m-block (a 128-key tile is 2)
ATTNB_MAX_M = 4096       # m-blocks the stream-K schedule holds in shared memory
ATTNB_SLIDING_T1 = "fa3"  # sliding layers with fewer m-blocks than SMs and no pair kernel: "queue", "sk" or "fa3"
ATTNB_PAIR_MAX_T = 1024  # sliding layers up to this many tokens, in one wave of 2-CTA clusters, run the pair kernel
ATTNB_TILE_KEYS = 8      # old window rows per program when qkv_post builds the pair kernel's tiles
ATTNB_PDL = 8            # mode bit 8: every attnb launch (prep, queue, sk, pair) is a PDL launch; each kernel's prologue
                         # reads only layer inputs before griddepcontrol.wait (a008: bit-exact, x1.0016 overall)
ATTNB_TOL = 3e-2        # relative L2 of our gated attention against FA3 + norm-gate in the self-check
_LOG2E = 1.4426950408889634

# NOTE: SGLang's modules import after our CUDA builds, so a CPU-only build pass still compiles it.
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


def _cublas(x, w, out_f32=False):
    return torch.mm(x, w.T, out_dtype=torch.float32) if out_f32 else _bf16_gemm_dispatch_impl(x, w, None)


def _own(x, w, bn, out_f32=False):
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32 if out_f32 else torch.bfloat16, device=x.device)
    _gemm_mod.dense_gemm(x, w, out, bn, _SM_COUNT[0])
    return out


_SM_COUNT = [132]


def _bucket(T):
    return next(i for i, (hi, _) in enumerate(BUCKETS) if T <= hi)


def _lt(state, x, w, b, idx, f32, name):
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    ws = state["lt_ws"]["side" if name == "router" else "main"]
    if _lt_mod.lt_mm(x.contiguous(), w, out, ws, BUCKETS[b][1], idx) == 0:
        return out
    return _cublas(x, w, f32)


# QuACK's dense GemmSm90 (PDL on, its default) for o, pooler and unpooler at 1536 < T <= QUACK_MAX_T (agent gemm,
# Bet D). At 3012 tokens its 128x192 2x1-cluster o GEMM ran 64.4 us against cuBLAS's 72.2 (kt.py). At 753 it saved
# 2 us over the five GEMMs, so turn 1 keeps cuBLAS. prepare() times each config against cuBLAS (sustained) and
# checks it against cuBLAS's output; cuBLAS stays unless a config is at least 2% faster.
QUACK_MAX_T = 3072
QUACK_BUCKETS = (1,)
QUACK_CFGS = {"o": ((128, 192, 2, 1, True), (128, 192, 1, 2, True)),
              "pooler": ((256, 192, 1, 1, False), (128, 192, 2, 1, True)),
              "unpooler": ((256, 192, 1, 1, False), (128, 192, 2, 1, True))}
try:
    import quack.gemm as _qgemm
except Exception:  # cuBLAS takes over
    _qgemm = None


def _quack(x, w, cfg):
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16, device=x.device)
    tile_m, tile_n, cluster_m, cluster_n, pingpong = cfg
    _qgemm.gemm(x.contiguous(), w, out, None, None, tile_m, tile_n, cluster_m, cluster_n, pingpong=pingpong, persistent=True)
    return out


def _dense(state, name, x, T):
    out = _picked(state, name, x, T)
    if out is not None:
        return out
    b = _bucket(T)
    choice = state["gemm_choice"].get((name, b), "cublas")
    w = state["gemm_w"][name]
    f32 = name == "router"
    if choice == "cublas":
        return _cublas(x, w, f32)
    if choice.startswith("q"):
        return _quack(x, w, QUACK_CFGS[name][int(choice[1:])]) if T <= QUACK_MAX_T else _cublas(x, w, f32)
    if choice.startswith("lt"):
        return _lt(state, x, w, b, int(choice[2:]), f32, name)
    return _own(x, w, int(choice[3:]), f32)


# ------------------------------------------------------------------------------------------------------
# Triton kernels: qkv post-processing, the per-head output norm with its gate, the two residual boundaries.
# ------------------------------------------------------------------------------------------------------
@triton.jit
def _qkv_post_kernel(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, inv_ptr, q_ptr,
                     ROPE: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr = False):
    # One token: QK RMSNorm (no weight), interleaved RoPE on sliding layers, q to FP8, k and v scaled and
    # written as FP8 straight into their cache row. Rounds once, from FP32 (SGLang rounds to BF16 first).
    t = tl.program_id(0)
    d = tl.arange(0, 64)
    hq = tl.arange(0, 16)
    hk = tl.arange(0, 2)
    if ROPE:  # positions are a layer input, so the angles are formed before the PDL wait
        ang = tl.load(pos_ptr + t).to(tl.float32) * tl.load(inv_ptr + tl.arange(0, 32))
        c = tl.cos(ang)[None, :]
        s = tl.sin(ang)[None, :]
    if PDL:
        gdc_wait()
    base = qkv_ptr + t.to(tl.int64) * 2304
    q = tl.load(base + hq[:, None] * 64 + d[None, :]).to(tl.float32)
    k = tl.load(base + 1024 + hk[:, None] * 64 + d[None, :]).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=1) / 64 + EPS)[:, None]
    k = k * tl.rsqrt(tl.sum(k * k, axis=1) / 64 + EPS)[:, None]
    if ROPE:
        q_even, q_odd = tl.split(tl.reshape(q, [16, 32, 2]))
        k_even, k_odd = tl.split(tl.reshape(k, [2, 32, 2]))
        q = tl.reshape(tl.join(q_even * c - q_odd * s, q_odd * c + q_even * s), [16, 64])
        k = tl.reshape(tl.join(k_even * c - k_odd * s, k_odd * c + k_even * s), [2, 64])
    tl.store(q_ptr + t.to(tl.int64) * 1024 + hq[:, None] * 64 + d[None, :], q.to(tl.float8e4nv))
    v = tl.load(base + 1152 + hk[:, None] * 64 + d[None, :]).to(tl.float32)
    row = tl.load(loc_ptr + t).to(tl.int64)
    off = row * 128 + hk[:, None] * 64 + d[None, :]
    tl.store(kc_ptr + off, (k / tl.load(ks_ptr)).to(tl.float8e4nv))
    tl.store(vc_ptr + off, (v / tl.load(vs_ptr)).to(tl.float8e4nv))


@triton.jit
def _kv_gather_kernel(pt_ptr, n_ptr, kc_ptr, vc_ptr, kd_ptr, vd_ptr, LMAX, ROWS: tl.constexpr):
    # Copies each request's cached K and V rows (128 B each, page size 1) into a contiguous [B, LMAX] buffer,
    # so FA3 can load K/V by TMA. Rows at or past cache_seqlens are left unwritten; FA3 never reads them.
    b = tl.program_id(1)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    m = rows < tl.load(n_ptr + b)
    slot = tl.load(pt_ptr + b * LMAX + rows, mask=m, other=0).to(tl.int64)
    c = tl.arange(0, 16)
    src = slot[:, None] * 16 + c[None, :]
    dst = (b * LMAX + rows).to(tl.int64)[:, None] * 16 + c[None, :]
    mm = m[:, None]
    tl.store(kd_ptr + dst, tl.load(kc_ptr + src, mask=mm), mask=mm)
    tl.store(vd_ptr + dst, tl.load(vc_ptr + src, mask=mm), mask=mm)


@triton.jit
def _qkv_post_tiles_kernel(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, inv_ptr, q_ptr, kc8_ptr, vc8_ptr, pt_ptr,
                           seq_ptr, tiles_ptr, NX, QL, WIN, WSB, PT_STRIDE, NOLD: tl.constexpr, NCH: tl.constexpr,
                           KEYS: tl.constexpr, ROPE: tl.constexpr, EPS: tl.constexpr):
    # The first NX programs copy each request's old window rows from the cache into the pair kernel's tiles
    # (K 64-byte swizzled, V transposed and key-permuted, as attnb's prep_kernel), then zero the keys past
    # the last one in its tile. They go first because their loads are a chain of cold misses. The programs
    # after them are _qkv_post_kernel's tokens, which also write their own K and V bytes into the tiles.
    pid = tl.program_id(0)
    t = pid - NX
    if t >= 0:
        d = tl.arange(0, 64)
        hq = tl.arange(0, 16)
        hk = tl.arange(0, 2)
        base = qkv_ptr + t.to(tl.int64) * 2304
        q = tl.load(base + hq[:, None] * 64 + d[None, :]).to(tl.float32)
        k = tl.load(base + 1024 + hk[:, None] * 64 + d[None, :]).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=1) / 64 + EPS)[:, None]
        k = k * tl.rsqrt(tl.sum(k * k, axis=1) / 64 + EPS)[:, None]
        if ROPE:
            ang = tl.load(pos_ptr + t).to(tl.float32) * tl.load(inv_ptr + tl.arange(0, 32))
            c = tl.cos(ang)[None, :]
            s = tl.sin(ang)[None, :]
            q_even, q_odd = tl.split(tl.reshape(q, [16, 32, 2]))
            k_even, k_odd = tl.split(tl.reshape(k, [2, 32, 2]))
            q = tl.reshape(tl.join(q_even * c - q_odd * s, q_odd * c + q_even * s), [16, 64])
            k = tl.reshape(tl.join(k_even * c - k_odd * s, k_odd * c + k_even * s), [2, 64])
        tl.store(q_ptr + t.to(tl.int64) * 1024 + hq[:, None] * 64 + d[None, :], q.to(tl.float8e4nv))
        v = tl.load(base + 1152 + hk[:, None] * 64 + d[None, :]).to(tl.float32)
        row = tl.load(loc_ptr + t).to(tl.int64)
        off = row * 128 + hk[:, None] * 64 + d[None, :]
        kq = (k / tl.load(ks_ptr)).to(tl.float8e4nv)
        vq = (v / tl.load(vs_ptr)).to(tl.float8e4nv)
        tl.store(kc_ptr + off, kq)
        tl.store(vc_ptr + off, vq)
        p = tl.load(pos_ptr + t).to(tl.int64)
        first = tl.maximum(p - t % QL - WIN + 1, 0) // 128
        r = p % 128
        tile = tiles_ptr + ((t // QL) * 2 + hk[:, None]).to(tl.int64) * WSB * 16384 + (p // 128 - first) * 16384
        koff = r * 64 + (((d // 16) ^ ((r >> 1) & 3)) * 16) + d % 16
        tl.store(tile + koff[None, :], kq.to(tl.uint8, bitcast=True))
        kk = 32 * (r >> 5) + 16 * (((r >> 3) & 3) >> 1) + 4 * ((r >> 1) & 3) + 2 * ((r >> 3) & 1) + (r & 1)
        voff = 8192 + (d >> 3) * 1024 + (kk >> 4) * 128 + (d & 7) * 16 + (kk & 15)
        tl.store(tile + voff[None, :], vq.to(tl.uint8, bitcast=True))
    else:
        x_b = pid // NCH
        x_ch = pid % NCH
        x_n = tl.load(seq_ptr + x_b)
        x_ctx = x_n - QL
        x_first = tl.maximum(x_ctx - WIN + 1, 0) // 128
        x_old = x_ch < NOLD
        x_kp = tl.where(x_old, x_first * 128 + KEYS * x_ch, x_n + KEYS * (x_ch - NOLD)) + tl.arange(0, KEYS)
        x_valid = tl.where(x_old, x_kp < x_ctx, x_kp < (x_n + 127) // 128 * 128)
        x_ld = x_valid & x_old
        x_slot = tl.load(pt_ptr + x_b.to(tl.int64) * PT_STRIDE + x_kp, mask=x_ld, other=0).to(tl.int64)
        x_col = tl.arange(0, 128)
        x_h = x_col // 64
        x_d = x_col % 64
        x_src = x_slot[:, None] * 128 + x_col[None, :]
        x_kb = tl.load(kc8_ptr + x_src, mask=x_ld[:, None], other=0)
        x_vb = tl.load(vc8_ptr + x_src, mask=x_ld[:, None], other=0)
        x_r = (x_kp % 128)[:, None]
        x_tile = tiles_ptr + ((x_b * 2 + x_h[None, :]).to(tl.int64) * WSB + (x_kp // 128 - x_first)[:, None]) * 16384
        x_koff = x_r * 64 + (((x_d[None, :] // 16) ^ ((x_r >> 1) & 3)) * 16) + x_d[None, :] % 16
        x_kk = 32 * (x_r >> 5) + 16 * (((x_r >> 3) & 3) >> 1) + 4 * ((x_r >> 1) & 3) + 2 * ((x_r >> 3) & 1) + (x_r & 1)
        x_voff = 8192 + (x_d[None, :] >> 3) * 1024 + (x_kk >> 4) * 128 + (x_d[None, :] & 7) * 16 + (x_kk & 15)
        tl.store(x_tile + x_koff, x_kb, mask=x_valid[:, None])
        tl.store(x_tile + x_voff, x_vb, mask=x_valid[:, None])


@triton.jit
def _norm_gate_kernel(o_ptr, qkv_ptr, out_ptr, EPS: tl.constexpr, PDL: tl.constexpr = False):
    # rms over each 64-wide head of the attention output, times sigmoid(gate); BF16 out [T, 1024].
    t = tl.program_id(0)
    d = tl.arange(0, 64)
    h = tl.arange(0, 16)
    g = tl.load(qkv_ptr + t.to(tl.int64) * 2304 + 1280 + h[:, None] * 64 + d[None, :]).to(tl.float32)
    gate = tl.sigmoid(g)  # the gate comes from the qkv GEMM, two kernels before FA3, so it loads before the PDL wait
    if PDL:
        gdc_wait()
    o = tl.load(o_ptr + t.to(tl.int64) * 1024 + h[:, None] * 64 + d[None, :]).to(tl.float32)
    r = tl.rsqrt(tl.sum(o * o, axis=1) / 64 + EPS)
    y = o * r[:, None] * gate
    tl.store(out_ptr + t.to(tl.int64) * 1024 + h[:, None] * 64 + d[None, :], y.to(tl.bfloat16))


@triton.jit
def _attn_boundary_kernel(s_ptr, a_ptr, al_ptr, be_ptr, w_ptr, h_ptr, ra_ptr, D: tl.constexpr, POST: tl.constexpr, EPS: tl.constexpr):
    # s1 = alpha1 s + beta1 rms(a); h = rms(s1) (1 + w). s1 is not stored: the FFN boundary recomputes it.
    t = tl.program_id(0)
    c = tl.arange(0, D)
    off = t.to(tl.int64) * D + c
    a = tl.load(a_ptr + off).to(tl.float32)
    ra = tl.rsqrt(tl.sum(a * a, axis=0) / D + POST)
    s1 = tl.load(al_ptr + c) * tl.load(s_ptr + off) + tl.load(be_ptr + c) * (a * ra)
    r1 = tl.rsqrt(tl.sum(s1 * s1, axis=0) / D + EPS)
    tl.store(h_ptr + off, (s1 * r1 * tl.load(w_ptr + c)).to(tl.bfloat16))
    tl.store(ra_ptr + t, ra)


@triton.jit
def _ffn_boundary_kernel(s_ptr, a_ptr, ra_ptr, f_ptr, al1_ptr, be1_ptr, wf_ptr, al2_ptr, be2_ptr, wn_ptr, s2_ptr, out_ptr,
                         D: tl.constexpr, POST: tl.constexpr, EPS: tl.constexpr):
    # s1 again from s and a; s2 = alpha2 s1 + beta2 rms(f (1 + w_f)); out = rms(s2) (1 + w_n).
    t = tl.program_id(0)
    c = tl.arange(0, D)
    off = t.to(tl.int64) * D + c
    a = tl.load(a_ptr + off).to(tl.float32)
    s1 = tl.load(al1_ptr + c) * tl.load(s_ptr + off) + tl.load(be1_ptr + c) * (a * tl.load(ra_ptr + t))
    g = tl.load(f_ptr + off).to(tl.float32) * tl.load(wf_ptr + c)
    rf = tl.rsqrt(tl.sum(g * g, axis=0) / D + POST)
    s2 = tl.load(al2_ptr + c) * s1 + tl.load(be2_ptr + c) * (g * rf)
    tl.store(s2_ptr + off, s2)
    r2 = tl.rsqrt(tl.sum(s2 * s2, axis=0) / D + EPS)
    tl.store(out_ptr + off, (s2 * r2 * tl.load(wn_ptr + c)).to(tl.bfloat16))



def _attn_boundary(state, s, a, T, zero=None):
    # zero: the split-K router's [T, 256] FP32 logits, zeroed here (needs our CUDA boundary)
    h = torch.empty(T, L_HIDDEN, dtype=torch.bfloat16, device=a.device)
    ra = torch.empty(T, dtype=torch.float32, device=a.device)
    if _bd_mod is not None and state["use"].get("attn_bd_pp", False) and T >= ATTN_BD_PP_MIN_T:
        _bd_mod.attn_boundary_pp(s, a, state["al1"], state["be1"], state["w_pre_ffn_bf16"], h, ra, POST_EPS, RMS_EPS,
                                 state["use"].get("launch_pdl", False), state["attnb"]["none_f32"] if zero is None else zero)
    elif _bd_mod is not None:
        _bd_mod.attn_boundary(s, a, state["al1"], state["be1"], state["w_pre_ffn_bf16"], h, ra, POST_EPS, RMS_EPS, *ATTN_BOUNDARY_LAUNCH,
                              state["use"].get("launch_pdl", False), state["attnb"]["none_f32"] if zero is None else zero)
    else:
        _attn_boundary_kernel[(T,)](s, a, state["al1"], state["be1"], state["w_pre_ffn"], h, ra,
                                    D=L_HIDDEN, POST=POST_EPS, EPS=RMS_EPS, num_warps=16)
    return h, ra


def _ffn_boundary(state, s, a, ra, f, T):
    s2 = torch.empty(T, L_HIDDEN, dtype=torch.float32, device=a.device)
    out = torch.empty(T, L_HIDDEN, dtype=torch.bfloat16, device=a.device)
    if _bd_mod is not None:
        _bd_mod.ffn_boundary(s, a, ra, f, state["ffn_alpha"], state["ffn_beta_a"], state["be2"], state["w_post_ffn_bf16"],
                             state["w_next_bf16"], s2, out, POST_EPS, RMS_EPS, *FFN_BOUNDARY_LAUNCH, state["use"].get("launch_pdl", False))
    else:
        _ffn_boundary_kernel[(T,)](s, a, ra, f, state["al1"], state["be1"], state["w_post_ffn"], state["al2"], state["be2"],
                                   state["w_next"], s2, out, D=L_HIDDEN, POST=POST_EPS, EPS=RMS_EPS, num_warps=16)
    return out, s2

def _coefficients(gate):
    w = gate.float() / RESIDUAL_TEMPERATURE
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=RESIDUAL_GATE_EPS))
    return alpha.contiguous(), beta.contiguous()


def _rope_inv(theta, device):
    return (1.0 / (theta ** (torch.arange(0, L_HD, 2, device=device).float() / L_HD))).contiguous()


# ------------------------------------------------------------------------------------------------------
# SGLang's modules: the fallback for each stage, and the T <= 8 path.
# ------------------------------------------------------------------------------------------------------
def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _sgl_norm(cls, w, size, eps, **kw):
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _sgl_residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(L_HIDDEN, temperature=RESIDUAL_TEMPERATURE)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def _sgl_modules(weights):
    device = weights["qkv_gate"].device
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _sgl_norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], L_HIDDEN, RMS_EPS)
    next_pre_attn = _sgl_norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], L_HIDDEN, RMS_EPS)
    post_attn = _sgl_norm(MuseSpark1xRMSNorm, None, L_HIDDEN, POST_EPS, is_post_norm=True, post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _sgl_norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], L_HIDDEN, POST_EPS,
                         is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    mods = {
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _sgl_residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _sgl_residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _sgl_norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], L_EXPERT, RMS_EPS),
        "_keep": (pre_ffn, next_pre_attn, post_attn, post_ffn),
    }
    del freqs
    return mods


# ------------------------------------------------------------------------------------------------------
# Stage implementations (ours first, SGLang's when ours is off).
# ------------------------------------------------------------------------------------------------------
def _qk_and_cache(data, state, qkv):
    cfg = data["config"]
    T = cfg["tokens"]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    if state["use"]["qkv_post"]:
        q8 = torch.empty(T, L_HQ, L_HD, dtype=FP8, device=qkv.device)
        theta = cfg["rope_theta"]
        inv = state["rope_inv"].get(theta) if theta else state["rope_inv"][ROPE_THETA]
        if inv is None:
            inv = _rope_inv(theta, qkv.device)
        _qkv_post_kernel[(T,)](qkv, data["positions"], data["cache_loc"], k_cache.view(-1, L_KV), v_cache.view(-1, L_KV),
                               data["k_scale"], data["v_scale"], inv, q8, ROPE=bool(theta), EPS=RMS_EPS, PDL=PDL, num_warps=1,
                               launch_pdl=PDL)
        return q8
    mods = state["sgl"]
    if cfg["rope_theta"]:
        q, k = mods["qk_norm"](qkv, data["positions"], mods["cos_sin"])
    else:
        q, k = mods["qk_norm"](qkv)
    v = qkv[:, L_Q + L_KV: L_Q + 2 * L_KV]
    k = k.reshape(T, L_KV)
    if cfg["kv_scale"] != 1.0:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8), k_cache.view(-1, L_KV).view(torch.uint8),
                v_cache.view(-1, L_KV).view(torch.uint8), data["cache_loc"], reserved_skip_index=-1)
    return q.view(T, L_HQ, L_HD).to(FP8)


def _attention(data, q8):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, L_HKV), v_descale=data["v_scale"].reshape(1, 1).expand(batch, L_HKV))
    softmax_scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    if not window and cfg["page_size"] == 1 and cfg["tokens"] >= CONTIG_KV_MIN_T:
        pt = data["page_table"]
        lmax = pt.shape[1]
        k = torch.empty(batch, lmax, L_HKV, L_HD, dtype=FP8, device=q8.device)
        v = torch.empty_like(k)
        rows = 64
        _kv_gather_kernel[(triton.cdiv(lmax, rows), batch)](
            pt, data["cache_seqlens"], data["k_cache"].view(torch.int64).view(-1, 16), data["v_cache"].view(torch.int64).view(-1, 16),
            k.view(torch.int64).view(-1, 16), v.view(torch.int64).view(-1, 16), lmax, ROWS=rows, num_warps=4)
        # NOTE: on contiguous K/V one split is best at 16K queries (ctx 32K and 64K); the default (0) picks 1 at
        # turn 4 and several at turn 1, where 1 split would double the time.
        out = flash_attn_with_kvcache(q=q8, k_cache=k, v_cache=v, cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"],
                                      max_seqlen_q=length, softmax_scale=softmax_scale, causal=True, **descale,
                                      num_splits=1 if length >= SPLIT_KV_MIN_Q else 0)
        return out[0] if isinstance(out, tuple) else out
    extra = {}
    if not window and length >= SPLIT_KV_MIN_Q and data["page_table"].shape[1] > length:
        extra["num_splits"] = 4
    out = flash_attn_with_kvcache(q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
                                  cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
                                  softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                                  window_size=(window - 1, 0) if window else (-1, -1),
                                  scheduler_metadata=None if extra else data["scheduler_metadata"], **descale, **extra)
    return out[0] if isinstance(out, tuple) else out


def _norm_gate(state, attn, qkv, T):
    o = attn.reshape(T, L_Q)
    if state["use"]["norm_gate"]:
        out = torch.empty(T, L_Q, dtype=torch.bfloat16, device=qkv.device)
        _norm_gate_kernel[(T,)](o.contiguous(), qkv, out, EPS=RMS_EPS, PDL=PDL, num_warps=4, launch_pdl=PDL)
        return out
    return state["sgl"]["o_norm_gate"](o.to(torch.bfloat16), qkv[:, L_Q + 2 * L_KV:])


def _attnb_kind(data):
    """Which of our kernels runs this shape: "sk" (stream-K), "queue", or None (FA3)."""
    cfg = data["config"]
    if _attnb_mod is None or cfg["page_size"] != 1:
        return None
    ql, window = cfg["q_len"], cfg["window"]
    m_blocks = cfg["batch"] * L_HKV * ((ql + 23) // 24)
    if m_blocks > ATTNB_MAX_M:
        return None
    if window:
        if cfg["tokens"] <= ATTNB_PAIR_MAX_T and 2 * m_blocks <= _SM_COUNT[0]:
            return "pair"
        if m_blocks >= _SM_COUNT[0]:
            return "queue"
        return None if ATTNB_SLIDING_T1 == "fa3" else ATTNB_SLIDING_T1
    return "sk" if data["page_table"].shape[1] > ql else "queue"


def _attnb_ws_blocks(cfg, pt):
    ql, window = cfg["q_len"], cfg["window"]
    return (ql + window) // 128 + 2 if window else (pt.shape[1] * cfg["page_size"] + 127) // 128


def _attnb_tiles(data):
    cfg = data["config"]
    blocks = _attnb_ws_blocks(cfg, data["page_table"])
    return torch.empty(cfg["batch"] * L_HKV * blocks * 16384, dtype=torch.uint8, device=data["k_cache"].device)


def _qk_and_cache_tiles(data, state, qkv, force=False):
    """q8, and the pair kernel's K/V tiles when the t1s path builds them in qkv_post (else None)."""
    cfg = data["config"]
    use = state["use"]
    if not force and not (use["qkv_post"] and use["attnb_post_tiles"] and _attnb_kind(data) == "pair" and use["attnb_pair"]):
        return _qk_and_cache(data, state, qkv), None
    T, window = cfg["tokens"], cfg["window"]
    q8 = torch.empty(T, L_HQ, L_HD, dtype=FP8, device=qkv.device)
    theta = cfg["rope_theta"]
    inv = state["rope_inv"].get(theta) if theta else state["rope_inv"][ROPE_THETA]
    if inv is None:
        inv = _rope_inv(theta, qkv.device)
    tiles = _attnb_tiles(data)
    kc, vc, pt = data["k_cache"], data["v_cache"], data["page_table"]
    keys = ATTNB_TILE_KEYS
    old = (window + 126 + keys - 1) // keys  # chunks of keys covering the old rows from the window's first tile on
    tail = 128 // keys
    extra = cfg["batch"] * (old + tail)
    _qkv_post_tiles_kernel[(extra + T,)](
        qkv, data["positions"], data["cache_loc"], kc.view(-1, L_KV), vc.view(-1, L_KV), data["k_scale"], data["v_scale"], inv, q8,
        kc.view(torch.uint8).view(-1, L_KV), vc.view(torch.uint8).view(-1, L_KV), pt, data["cache_seqlens"], tiles, extra, cfg["q_len"],
        window, _attnb_ws_blocks(cfg, pt), pt.stride(0), NOLD=old, NCH=old + tail, KEYS=keys, ROPE=bool(theta), EPS=RMS_EPS, num_warps=1)
    return q8, tiles


def _attnb_run(data, state, q8, qkv, kind, tiles=None):
    cfg = data["config"]
    T, ql, window = cfg["tokens"], cfg["q_len"], cfg["window"]
    pt = data["page_table"]
    ws_blocks = _attnb_ws_blocks(cfg, pt)
    prebuilt = tiles is not None
    if not prebuilt:
        tiles = _attnb_tiles(data)
    out = torch.empty(T, L_Q, dtype=torch.bfloat16, device=q8.device)
    ws = state["attnb"]
    _attnb_mod.attnb_run(q8, data["k_cache"], data["v_cache"], pt, data["cache_seqlens"], data["cu_seqlens_q"], data["k_scale"],
                         data["v_scale"], qkv, out, tiles, ws["part"], ws["counters"], ws["none"], int(cfg["page_size"]).bit_length() - 1,
                         window, ws_blocks, ql, cfg["sm_scale"] * cfg["qk_scale_factor"] * _LOG2E, _SM_COUNT[0],
                         ({"sk": 7, "queue": 3, "pair": 17}[kind] & (~1 if prebuilt else ~0)) | ATTNB_PDL, ATTNB_W_MB)
    return out


def _attention_gated(data, state, q8, qkv, T, tiles=None):
    """Attention, then the per-head RMS norm times sigmoid(gate): BF16 [T, 1024]."""
    kind = _attnb_kind(data)
    if kind is not None and state["use"].get("attnb_" + kind, False):
        return _attnb_run(data, state, q8, qkv, kind, tiles)
    return _norm_gate(state, _attention(data, q8), qkv, T)


@triton.jit
def _route_hilo_kernel(l_ptr, b_ptr, w_ptr, i_ptr, T, MULT: tl.constexpr, EPS: tl.constexpr, ROWS: tl.constexpr):
    # SGLang's routing on the [T, 512] hi | lo router output: logits = hi + lo, s = sigmoid(MULT * logits), the top 8
    # of s + bias, their s renormalized by sum + EPS. Replaces the elementwise add, which waits for the pooler's SMs.
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, 256)
    k = tl.arange(0, 8)
    ok = r < T
    base = l_ptr + r[:, None].to(tl.int64) * 512 + c[None, :]
    lg = tl.load(base, mask=ok[:, None], other=0.0) + tl.load(base + 256, mask=ok[:, None], other=0.0)
    s = 1.0 / (1.0 + tl.exp(-(lg * MULT)))
    b = s + tl.load(b_ptr + c)[None, :]
    ids = tl.zeros([ROWS, 8], dtype=tl.int32)
    ws = tl.zeros([ROWS, 8], dtype=tl.float32)
    for j in tl.static_range(8):
        mx = tl.max(b, axis=1)
        idx = tl.min(tl.where(b == mx[:, None], c[None, :], 256), axis=1)
        sel = c[None, :] == idx[:, None]
        sv = tl.sum(tl.where(sel, s, 0.0), axis=1)
        ids = tl.where(k[None, :] == j, idx[:, None], ids)
        ws = tl.where(k[None, :] == j, sv[:, None], ws)
        b = tl.where(sel, -float("inf"), b)
    ws = ws / (tl.sum(ws, axis=1) + EPS)[:, None]
    out = r[:, None] * 8 + k[None, :]
    tl.store(w_ptr + out, ws, mask=ok[:, None])
    tl.store(i_ptr + out, ids, mask=ok[:, None])


def _route(state, h, T):
    logits2 = _dense(state, "router", h, T)
    if ROUTE_HILO and state["use"].get("route_hilo"):
        tw = torch.empty(T, TOP_K, dtype=torch.float32, device=h.device)
        ids = torch.empty(T, TOP_K, dtype=torch.int32, device=h.device)
        _route_hilo_kernel[(triton.cdiv(T, 16),)](logits2, state["routing"].expert_bias, tw, ids, T, MULT=0.1767766952966369,
                                                  EPS=1e-15, ROWS=16, num_warps=4)
        return tw, ids
    logits = logits2[:, :N_EXPERTS] + logits2[:, N_EXPERTS:]
    return state["routing"](None, logits, TOP_K, True)


def _sgl_kernel_fn(data, state):
    """SGLang's layer with our experts, for T <= 8 and as the last-resort path."""
    cfg = data["config"]
    T = cfg["tokens"]
    mods = state["sgl"]
    dense = state["gemm_w"]
    qkv = _cublas(data["attn_input"], dense["qkv"])
    use = state["use"]
    saved = use["qkv_post"], use["norm_gate"]
    use["qkv_post"] = use["norm_gate"] = False
    try:
        q8 = _qk_and_cache(data, state, qkv)
        attn = _attention(data, q8)
        o = _norm_gate(state, attn, qkv, T)
    finally:
        use["qkv_post"], use["norm_gate"] = saved
    attn_output = _cublas(o, dense["o"])
    split_router = T > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = mods["attn_boundary"](data["stream"], attn_output, branch_dtype=torch.bfloat16,
                                                            router_dtype=None if split_router else torch.float32)
    main, side = torch.cuda.current_stream(), _side(state["side_stream"])
    side.wait_stream(main)
    expert_input = _cublas(ffn_input, dense["pooler"])
    with torch.cuda.stream(side):
        if split_router:
            both = torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32)
            logits = both[:, :N_EXPERTS] + both[:, N_EXPERTS:]
        else:
            logits = F.linear(router_input, state["router_f32"])
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
    main.wait_stream(side)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main)
    local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
    expert_output = _ex_experts(mods["pre_expert_norm"](expert_input), topk_weights, local_ids, state["experts"])
    if T <= 8:
        ffn_output = F.pad(_cublas(expert_output, dense["unpooler"][:UNPOOL_SLICE]), (0, L_HIDDEN - UNPOOL_SLICE))
    else:
        ffn_output = _cublas(expert_output, dense["unpooler"])
    next_attn_input, stream, _ = mods["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids


def kernel_fn(data, state):
    cfg = data["config"]
    T = cfg["tokens"]
    if T <= ROUTER_FP32_MAX_TOKENS or not state["use"]["boundaries"]:
        return _sgl_kernel_fn(data, state)
    dev = data["stream"].device
    qkv = _dense(state, "qkv", data["attn_input"], T)
    q8, tiles = _qk_and_cache_tiles(data, state, qkv)
    o = _attention_gated(data, state, q8, qkv, T, tiles)
    a = _dense(state, "o", o, T)
    rt2 = T <= ROUTER_FIRST_MAX_T and _uses_rt2(state, T)
    zeroed = torch.empty(T, N_EXPERTS, dtype=torch.float32, device=dev) if rt2 else None
    h, ra = _attn_boundary(state, data["stream"], a, T, zeroed)
    main, side = torch.cuda.current_stream(), _side(state["side_stream"])
    plan = _expert_alloc(state["experts"], T, dev)
    if T <= ROUTER_FIRST_MAX_T:
        # The router GEMM gets the whole GPU (about 20 us at T = 753) instead of the pooler's 4 spare SMs, and
        # the routing and the expert plan run on the side stream under the pooler.
        own_router = rt2 or _uses_srt(state, T)
        if rt2:
            logits2 = _rt2_logits(state, h, zeroed)
        else:
            logits2 = _srt_logits(state, h) if own_router else _dense(state, "router", h, T)
        side.wait_stream(main)
        pooled = _dense(state, "pooler", h, T)
        with torch.cuda.stream(side):
            logits = logits2 if own_router else logits2[:, :N_EXPERTS] + logits2[:, N_EXPERTS:]
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
            plan = _expert_plan(plan, topk_ids, data["local_start"], state["experts"])
    else:
        side.wait_stream(main)
        pooled = _dense(state, "pooler", h, T)
        with torch.cuda.stream(side):
            topk_weights, topk_ids = _route(state, h, T)
            plan = _expert_plan(plan, topk_ids, data["local_start"], state["experts"])
    main.wait_stream(side)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids, h, *(t for t in (plan.rank, plan.local) if t is not None)):
            tensor.record_stream(main)
    if state["use"]["prenorm_fold"]:
        expert_output = _ex_experts(pooled, topk_weights, None, state["experts"], prenorm=state["w_pre_expert"], plan=plan)
    else:
        expert_output = _ex_experts(state["sgl"]["pre_expert_norm"](pooled), topk_weights, None, state["experts"], plan=plan)
    f = _dense(state, "unpooler", expert_output, T)
    out, s2 = _ffn_boundary(state, data["stream"], a, ra, f, T)
    return out, s2, topk_ids


# ------------------------------------------------------------------------------------------------------
# prepare(): weights, SGLang's fallback modules, then a self-check of each of our kernels against a torch
# reference (the kernel is used only if it passes) and the per-bucket choice between our GEMM and cuBLAS.
# ------------------------------------------------------------------------------------------------------
def _rel(x, ref):
    return float((x.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-30))


def _time_us(fn, flush, reps=5):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return sorted(ts)[reps // 2]


def _tune_gemms(state, log):
    flush = torch.empty((512 << 20) // 8, dtype=torch.int64, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(17)
    for name, w in state["gemm_w"].items():
        f32 = name == "router"
        for b, (_, T) in enumerate(BUCKETS):
            x = (torch.randn(T, w.shape[1], device="cuda", generator=gen)).to(torch.bfloat16)
            ref = _cublas(x, w, f32)
            if b in LT_BUCKETS:
                best, pin_line = _pin_lt(state, name, w, x, ref, T, f32)
                state["gemm_choice"][(name, b)] = best
                log.append(f"{name}@{T}: pinned{pin_line} -> {best}")
                del x, ref
                continue
            best, best_us = "cublas", _time_us(lambda: _cublas(x, w, f32), flush)
            line = f"{name}@{T}: cublas {best_us:.0f}"
            if _gemm_mod is not None:
                for bn in (256, 128):
                    if w.shape[0] % bn:
                        continue
                    try:
                        err = _rel(_own(x, w, bn, f32), ref)
                        us = _time_us(lambda: _own(x, w, bn, f32), flush) if err < GEMM_TOL else float("inf")
                    except Exception as exc:
                        err, us = float("nan"), float("inf")
                        line += f" own{bn} failed {type(exc).__name__}"
                    line += f" own{bn} {us:.0f} (err {err:.1e})"
                    if us < best_us * SWITCH_MARGIN:
                        best, best_us = f"own{bn}", us
            best, q_line = _tune_quack(name, w, x, ref, b, flush, best)
            state["gemm_choice"][(name, b)] = best
            log.append(line + q_line + f" -> {best}")
            del x, ref
    del flush


def _time_sustained_us(fn, flush, copies=3, reps=5):
    # NOTE: GEMMs back to back with an L2 flush before each, in one graph replay, net of the flushes alone:
    # the clock sits at its power-capped level as it does inside the layer.
    def graph_of(body):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        return g

    def both():
        for _ in range(copies):
            flush.sum()
            fn()

    def flushes():
        for _ in range(copies):
            flush.sum()

    g_both, g_flush = graph_of(both), graph_of(flushes)
    torch.cuda.synchronize()
    totals = {id(g_both): [], id(g_flush): []}
    for _ in range(reps):
        for g in (g_both, g_flush):
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            e.record()
            torch.cuda.synchronize()
            totals[id(g)].append(a.elapsed_time(e) * 1e3)
    med = lambda v: sorted(v)[len(v) // 2]
    us = (med(totals[id(g_both)]) - med(totals[id(g_flush)])) / copies
    del g_both, g_flush
    return us


def _pin_lt(state, name, w, x, ref, T, f32):
    if _lt_mod is None or name not in LT_PINS:
        return "cublas", ""
    N, K = w.shape
    descs = _lt_mod.lt_find(T, N, K, f32, LT_MAX_ALGOS, LT_WS_BYTES)
    if descs and descs[0].startswith("error"):
        return "cublas", f" | lt {descs[0]}"
    ws = state["lt_ws"]["side" if name == "router" else "main"]
    out = torch.empty(T, N, dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    line = ""
    for want in LT_PINS[name]:
        i = next((i for i, d in enumerate(descs) if d.startswith(want + " ")), None)
        if i is None:
            line += f" | {want} missing"
            continue
        try:
            status = _lt_mod.lt_mm(x, w, out, ws, T, i)
        except Exception as exc:
            status = f"{type(exc).__name__}"
        if status != 0:
            line += f" | {want} refused {status}"
            continue
        err = _rel(out, ref)
        if err >= (1e-4 if f32 else GEMM_TOL):
            line += f" | {want} err {err:.1e}"
            continue
        return f"lt{i}", line + f" | {descs[i]} (err {err:.1e})"
    return "cublas", line


def _tune_quack(name, w, x, ref, b, flush, best):
    if _qgemm is None or best != "cublas" or b not in QUACK_BUCKETS or name not in QUACK_CFGS:
        return best, ""
    base_us = _time_sustained_us(lambda: _cublas(x, w), flush)
    line = f" | sustained cublas {base_us:.1f}, quack"
    pick, pick_us = best, base_us * SWITCH_MARGIN
    for i, cfg in enumerate(QUACK_CFGS[name]):
        try:
            err = _rel(_quack(x, w, cfg), ref)
            us = _time_sustained_us(lambda: _quack(x, w, cfg), flush) if err < GEMM_TOL else float("inf")
        except Exception as exc:
            err, us = float("nan"), float("inf")
            line += f" {cfg} failed {type(exc).__name__}: {str(exc)[:200]}"
        line += f" {cfg[:4]} {us:.1f} (err {err:.1e})"
        if us < pick_us:
            pick, pick_us = f"q{i}", us
    return pick, line


def _check_kernels(state, weights, log):
    use = state["use"]
    dev = weights["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(5)
    T = 300
    # qkv post: against the reference math (rms per head, interleaved RoPE, FP8, cache rows).
    try:
        qkv = torch.randn(T, L_QKV, device=dev, generator=gen).to(torch.bfloat16)
        pos = torch.randint(0, 90000, (T,), device=dev, generator=gen)
        loc = torch.randperm(4 * T, device=dev, generator=gen)[:T]
        kc = torch.zeros(4 * T, 1, 2, 64, dtype=FP8, device=dev)
        vc = torch.zeros_like(kc)
        ks = torch.tensor(1.0, device=dev)
        q8 = torch.empty(T, L_HQ, L_HD, dtype=FP8, device=dev)
        inv = state["rope_inv"][ROPE_THETA]
        _qkv_post_kernel[(T,)](qkv, pos, loc, kc.view(-1, L_KV), vc.view(-1, L_KV), ks, ks, inv, q8, ROPE=True, EPS=RMS_EPS, num_warps=1)
        x = qkv.float()
        q = x[:, :L_Q].view(T, L_HQ, L_HD)
        k = x[:, L_Q:L_Q + L_KV].view(T, L_HKV, L_HD)
        v = x[:, L_Q + L_KV:L_Q + 2 * L_KV].view(T, L_HKV, L_HD)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        ang = pos.float()[:, None] * inv
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        def rope(z):
            e, o = z[..., 0::2], z[..., 1::2]
            return torch.stack([e * cos - o * sin, e * sin + o * cos], -1).flatten(-2)
        q, k = rope(q), rope(k)
        e_q = _rel(q8.float(), q)
        e_k = _rel(kc.view(-1, L_HKV, L_HD)[loc].float(), k)
        e_v = _rel(vc.view(-1, L_HKV, L_HD)[loc].float(), v)
        use["qkv_post"] = max(e_q, e_k, e_v) < 0.05
        log.append(f"qkv_post: q {e_q:.1e} k {e_k:.1e} v {e_v:.1e} -> {use['qkv_post']}")
    except Exception as exc:
        use["qkv_post"] = False
        log.append(f"qkv_post failed: {type(exc).__name__}: {str(exc)[:300]}")
    # norm-gate
    try:
        o = torch.randn(T, L_Q, device=dev, generator=gen).to(torch.bfloat16)
        qkv = torch.randn(T, L_QKV, device=dev, generator=gen).to(torch.bfloat16)
        out = torch.empty(T, L_Q, dtype=torch.bfloat16, device=dev)
        _norm_gate_kernel[(T,)](o, qkv, out, EPS=RMS_EPS, num_warps=4)
        of = o.float().view(T, L_HQ, L_HD)
        ref = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + RMS_EPS)).view(T, L_Q) * torch.sigmoid(qkv[:, L_Q + 2 * L_KV:].float())
        e = _rel(out, ref)
        use["norm_gate"] = e < 1e-2
        log.append(f"norm_gate: {e:.1e} -> {use['norm_gate']}")
    except Exception as exc:
        use["norm_gate"] = False
        log.append(f"norm_gate failed: {type(exc).__name__}: {str(exc)[:300]}")
    # boundaries
    try:
        s = torch.randn(T, L_HIDDEN, device=dev, generator=gen)
        a = torch.randn(T, L_HIDDEN, device=dev, generator=gen).to(torch.bfloat16)
        f = torch.randn(T, L_HIDDEN, device=dev, generator=gen).to(torch.bfloat16)
        h, ra = _attn_boundary(state, s, a, T)
        out, s2 = _ffn_boundary(state, s, a, ra, f, T)
        def rms(z, eps):
            return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
        s1r = state["al1"] * s + state["be1"] * rms(a.float(), POST_EPS)
        hr = rms(s1r, RMS_EPS) * state["w_pre_ffn"]
        s2r = state["al2"] * s1r + state["be2"] * rms(f.float() * state["w_post_ffn"], POST_EPS)
        outr = rms(s2r, RMS_EPS) * state["w_next"]
        e_h, e_s, e_o = _rel(h, hr), _rel(s2, s2r), _rel(out, outr)
        use["boundaries"] = e_h < 1e-2 and e_s < 1e-5 and e_o < 1e-2
        log.append(f"boundaries: h {e_h:.1e} s2 {e_s:.1e} out {e_o:.1e} -> {use['boundaries']}")
    except Exception as exc:
        use["boundaries"] = False
        log.append(f"boundaries failed: {type(exc).__name__}: {str(exc)[:300]}")
    # glue::ex_plan against v3's Triton glue: identical segments and schedules, and identical expert outputs.
    ex = state["experts"]
    ex["glue_fused"] = False
    if GLUE_FUSED and _glue_mod is not None:
        try:
            worst, same = 0.0, True
            for Tg in (753, 3012):
                ls = torch.tensor([64], dtype=torch.int32, device=dev)
                u = torch.rand(Tg, TOP_K, device=dev, generator=gen)
                spread = torch.randint(-16, 48, (Tg, TOP_K), device=dev, generator=gen)
                ids = torch.where(u < 0.3, 3, torch.where(u < 0.4, 7, spread))
                ids = ((ids + 64) % N_EXPERTS).to(torch.int32)
                p = torch.randn(Tg, L_EXPERT, device=dev, generator=gen).to(torch.bfloat16)
                tw = torch.rand(Tg, TOP_K, device=dev, generator=gen)
                plans = [_ex_plan(_ex_alloc(Tg, dev), ids, ls, ex, fused) for fused in (True, False)]
                for name in ("seg", "sb1", "sb2", "ss1", "ss2"):
                    a_, b_ = getattr(plans[0], name), getattr(plans[1], name)
                    n_ = 33 if name == "seg" else 4 + 2 * int(b_[0])
                    if name.startswith("ss") and plans[1].small is None:
                        continue
                    idx = torch.cat([torch.arange(3, device=dev), torch.arange(4, n_, device=dev)]) if name != "seg" else torch.arange(33, device=dev)
                    same = same and bool(torch.equal(a_[idx], b_[idx]))
                got = _ex_experts_d(p, tw, ids, ex, local_start=ls, fused=True)
                ref = _ex_experts_d(p, tw, ids, ex, local_start=ls, fused=False)
                worst = max(worst, _rel(got, ref))
            ex["glue_fused"] = same and worst < 2e-3
            log.append(f"glue ex_plan: schedules equal {same}, experts {worst:.1e} -> {ex['glue_fused']} (PDL {PDL}, router first to T {ROUTER_FIRST_MAX_T})")
        except Exception as exc:
            ex["glue_fused"] = False
            log.append(f"glue ex_plan failed: {type(exc).__name__}: {str(exc)[:300]}")
    else:
        log.append(f"glue ex_plan off: {_glue_error}")
    # pre-expert norm folded into the experts' gather: against the experts on a pre-normed input.
    try:
        Tm = 256
        p = torch.randn(Tm, L_EXPERT, device=dev, generator=gen).to(torch.bfloat16)
        ids = torch.randint(0, 40, (Tm, TOP_K), device=dev, generator=gen).to(torch.int32)
        tw = torch.rand(Tm, TOP_K, device=dev, generator=gen)
        pn = (p.float() * torch.rsqrt(p.float().pow(2).mean(-1, keepdim=True) + RMS_EPS) * state["w_pre_expert"]).to(torch.bfloat16)
        ref = _ex_experts(pn, tw, ids, state["experts"])
        got = _ex_experts(p, tw, ids, state["experts"], prenorm=state["w_pre_expert"])
        e = _rel(got, ref)
        use["prenorm_fold"] = e < 1e-2
        log.append(f"prenorm_fold: {e:.1e} -> {use['prenorm_fold']}")
    except Exception as exc:
        use["prenorm_fold"] = False
        log.append(f"prenorm_fold failed: {type(exc).__name__}: {str(exc)[:300]}")


def _try_h_prepare(weights):
    try:
        return _h_prepare(weights), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:300]}"


def _check_experts_h(state, log):
    h, err = state["experts_h"]
    d = state["experts"]
    d["h"] = None
    if h is None:
        log.append(f"experts: candD (candH3 unavailable: {err})")
        return
    dev = d["blob"].device
    gen = torch.Generator(device=dev).manual_seed(7)
    pick = 1.0 / torch.arange(1, 41, device=dev, dtype=torch.float32) ** 1.3  # skewed routing: big, narrow and empty experts
    ls = torch.tensor([64], dtype=torch.int32, device=dev)
    errs = []
    try:
        for T in (200, 753, 3012):
            p = torch.randn(T, L_EXPERT, device=dev, generator=gen).to(torch.bfloat16)
            local = torch.multinomial(pick.expand(T, -1), TOP_K, generator=gen) - 4  # local -4 to 35: 8 of 40 not ours
            ids = ((local + 64) % N_EXPERTS).to(torch.int32)  # global ids, local_start 64 (the split plan's id math)
            tw = torch.rand(T, TOP_K, device=dev, generator=gen)
            ref = _ex_experts_d(p, tw, ids, d, prenorm=state["w_pre_expert"], local_start=ls, fused=False)
            got = _h_experts(p, tw, ids, d, h, prenorm=state["w_pre_expert"], local_start=ls)
            errs.append(_rel(got, ref))
        ok = all(e < 1e-2 for e in errs)
    except Exception as exc:
        ok = False
        log.append(f"experts: candH3 failed {type(exc).__name__}: {str(exc)[:300]}")
    if ok:
        d["h"] = h
    log.append("experts: " + ("candH3, split plan" if ok else "candD") + " (candH3 vs candD at T 200/753/3012: "
               + " ".join(f"{e:.1e}" for e in errs) + ")")



def _check_experts_x1(state, log):
    d = state["experts"]
    h = d.get("h")
    d["x1"] = None
    if h is None or _X1_MOD is None:
        log.append(f"experts: X1 unavailable (candH3 {'off' if h is None else 'on'}, build: {_X1_BUILD_ERROR})")
        return
    dev = d["blob"].device
    _x1_tables(d, h, dev)
    gen = torch.Generator(device=dev).manual_seed(11)
    pick = 1.0 / torch.arange(1, 41, device=dev, dtype=torch.float32) ** 1.3  # skewed routing: big, narrow and empty experts
    ls = torch.tensor([64], dtype=torch.int32, device=dev)
    errs = []
    try:
        for T in (200, 753, 3012, 4096):
            p = torch.randn(T, L_EXPERT, device=dev, generator=gen).to(torch.bfloat16)
            local = torch.multinomial(pick.expand(T, -1), TOP_K, generator=gen) - 4  # local -4 to 35: 8 of 40 not ours
            ids = ((local + 64) % N_EXPERTS).to(torch.int32)  # global ids, local_start 64 (the split plan's id math)
            tw = torch.rand(T, TOP_K, device=dev, generator=gen)
            ref = _ex_experts_d(p, tw, ids, d, prenorm=state["w_pre_expert"], local_start=ls, fused=False)
            got = _x1_experts(p, tw, ids, d, h, prenorm=state["w_pre_expert"], local_start=ls)
            errs.append(_rel(got, ref))
        ok = all(e < 1e-2 for e in errs)
    except Exception as exc:
        ok = False
        log.append(f"experts: X1 failed {type(exc).__name__}: {str(exc)[:300]}")
    if ok:
        d["x1"] = h
        regs, local_b, _static, per_sm = _X1_MOD.ph_attrs()
        log.append(f"experts: X1 stage {X1_STAGE} kernel {regs} regs, {local_b} B local, {per_sm} CTA/SM")
    log.append(f"experts: {'X1 stage ' + str(X1_STAGE) if ok else 'no X1'} (X1 vs candD at T 200/753/3012/4096: "
               + " ".join(f"{e:.1e}" for e in errs) + ")")
    h["x1w_ok"] = False
    if not ok or _X1W_MOD is None:
        log.append(f"experts: X1W off (build: {_X1W_BUILD_ERROR})")
        return
    errs = []
    try:
        h["x1w_ok"] = True
        for T in (1600, 3012, 4096):
            p = torch.randn(T, L_EXPERT, device=dev, generator=gen).to(torch.bfloat16)
            local = torch.multinomial(pick.expand(T, -1), TOP_K, generator=gen) - 4
            ids = ((local + 64) % N_EXPERTS).to(torch.int32)
            tw = torch.rand(T, TOP_K, device=dev, generator=gen)
            ref = _ex_experts_d(p, tw, ids, d, prenorm=state["w_pre_expert"], local_start=ls, fused=False)
            got = _x1_experts(p, tw, ids, d, h, prenorm=state["w_pre_expert"], local_start=ls)
            errs.append(_rel(got, ref))
        h["x1w_ok"] = all(e < 1e-2 for e in errs)
    except Exception as exc:
        h["x1w_ok"] = False
        log.append(f"experts: X1W failed {type(exc).__name__}: {str(exc)[:300]}")
    log.append(f"experts: X1W {h['x1w_ok']} from T {X1W_MIN_T} (X1W vs candD at T 1600/3012/4096: "
               + " ".join(f"{e:.1e}" for e in errs) + ")")


def _attnb_case(dev, gen, batch, ctx, ql, window):
    L = ctx + ql
    rows = batch * L
    k_cache = (torch.randn(rows, 1, L_HKV, L_HD, device=dev, generator=gen)).to(FP8)
    v_cache = (torch.randn(rows, 1, L_HKV, L_HD, device=dev, generator=gen)).to(FP8)
    pt = torch.randperm(rows, device=dev, generator=gen).to(torch.int32).view(batch, L).contiguous()
    T = batch * ql
    q = torch.randn(T, L_HQ, L_HD, device=dev, generator=gen)
    q8 = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(FP8)
    qkv = torch.randn(T, L_QKV, device=dev, generator=gen).to(torch.bfloat16)
    one = torch.tensor(1.0, device=dev)
    data = {"k_cache": k_cache, "v_cache": v_cache, "page_table": pt, "scheduler_metadata": None,
            "cache_seqlens": torch.full((batch,), L, dtype=torch.int32, device=dev),
            "cu_seqlens_q": torch.arange(0, T + 1, ql, dtype=torch.int32, device=dev), "k_scale": one, "v_scale": one.clone(),
            "config": {"batch": batch, "q_len": ql, "tokens": T, "window": window, "page_size": 1, "kv_scale": 1.0,
                       "sm_scale": L_HD ** -0.5, "qk_scale_factor": 5.4730064863875}}
    return data, q8, qkv


def _check_attnb(state, log):
    use = state["use"]
    use["attnb_sk"] = use["attnb_queue"] = use["attnb_pair"] = False
    if _attnb_mod is None:
        log.append(f"attnb did not build: {_attnb_error}")
        return
    dev = state["gemm_w"]["qkv"].device
    gen = torch.Generator(device=dev).manual_seed(11)
    cases = {"sk": ((2, 3000, 300, 0), (1, 0, 600, 0), (2, 3000, 300, 2048)),
             "queue": ((2, 3000, 300, 0), (1, 0, 600, 0), (2, 3000, 300, 2048)),
             "pair": ((2, 3000, 300, 2048), (1, 5000, 753, 2048), (1, 0, 300, 2048))}
    for kind in ("sk", "queue", "pair"):
        try:
            errs = []
            for batch, ctx, ql, window in cases[kind]:
                data, q8, qkv = _attnb_case(dev, gen, batch, ctx, ql, window)
                T = batch * ql
                of = _attention(data, q8).float().view(T, L_HQ, L_HD)
                ref = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + RMS_EPS)).view(T, L_Q) * torch.sigmoid(qkv[:, L_Q + 2 * L_KV:].float())
                got = _attnb_run(data, state, q8, qkv, kind)
                torch.cuda.synchronize()
                errs.append(_rel(got, ref) if bool(torch.isfinite(got).all()) else float("inf"))
            use["attnb_" + kind] = max(errs) < ATTNB_TOL and int(state["attnb"]["counters"][-1]) == 0
            log.append(f"attnb {kind}: " + " ".join(f"{e:.1e}" for e in errs) + f" -> {use['attnb_' + kind]}")
        except Exception as exc:
            use["attnb_" + kind] = False
            log.append(f"attnb {kind} failed: {type(exc).__name__}: {str(exc)[:300]}")


def _attnb_prep(data, state, tiles):
    cfg = data["config"]
    ws = state["attnb"]
    _attnb_mod.attnb_run(ws["none8"], data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"], data["cu_seqlens_q"],
                         data["k_scale"], data["v_scale"], ws["none16"], ws["none16"], tiles, ws["part"], ws["counters"], ws["none"],
                         int(cfg["page_size"]).bit_length() - 1, cfg["window"], _attnb_ws_blocks(cfg, data["page_table"]), cfg["q_len"], 1.0,
                         _SM_COUNT[0], 1, ATTNB_W_MB)


def _check_attnb_post_tiles(state, log):
    """The t1s tiles from qkv_post must equal prep_kernel's byte for byte, with q8 and the cache unchanged."""
    use = state["use"]
    use["attnb_post_tiles"] = False
    if _attnb_mod is None or not use["qkv_post"] or not use["attnb_pair"]:
        return
    try:
        dev = state["gemm_w"]["qkv"].device
        gen = torch.Generator(device=dev).manual_seed(13)
        bad = []
        for batch, ctx, ql in ((2, 3000, 300), (1, 5000, 753), (1, 0, 300), (1, 2100, 200)):
            data, _, qkv = _attnb_case(dev, gen, batch, ctx, ql, 2048)
            pos = (ctx + torch.arange(ql, device=dev)).repeat(batch)
            data["positions"] = pos
            data["cache_loc"] = torch.gather(data["page_table"].long(), 1, pos.view(batch, ql)).reshape(-1)
            data["config"]["rope_theta"] = ROPE_THETA
            kc0, vc0 = data["k_cache"].clone(), data["v_cache"].clone()
            q_ref = _qk_and_cache(data, state, qkv)
            want = torch.zeros(batch * L_HKV * _attnb_ws_blocks(data["config"], data["page_table"]) * 16384, dtype=torch.uint8, device=dev)
            _attnb_prep(data, state, want)
            kc1, vc1 = data["k_cache"].clone(), data["v_cache"].clone()
            data["k_cache"].copy_(kc0)
            data["v_cache"].copy_(vc0)
            q8, tiles = _qk_and_cache_tiles(data, state, qkv, force=True)
            got = _attnb_run(data, state, q8, qkv, "pair", tiles)
            ref = _attnb_run(data, state, q_ref, qkv, "pair")
            torch.cuda.synchronize()
            n = ctx + ql
            first = max(ctx - 2048 + 1, 0) // 128
            used = (n + 127) // 128 - first
            tv = tiles.view(batch * L_HKV, -1, 16384)[:, :used]
            wv = want.view(batch * L_HKV, -1, 16384)[:, :used]
            bad.append(int((tv != wv).sum()) + int((q8.view(torch.uint8) != q_ref.view(torch.uint8)).sum())
                       + int((data["k_cache"].view(torch.uint8) != kc1.view(torch.uint8)).sum())
                       + int((data["v_cache"].view(torch.uint8) != vc1.view(torch.uint8)).sum()) + int(not torch.equal(got, ref)))
        use["attnb_post_tiles"] = max(bad) == 0
        log.append(f"attnb post tiles: bytes differing {bad} -> {use['attnb_post_tiles']}")
    except Exception as exc:
        use["attnb_post_tiles"] = False
        log.append(f"attnb post tiles failed: {type(exc).__name__}: {str(exc)[:300]}")


def _route_ids(state, logits2):
    logits = logits2[:, :N_EXPERTS] + logits2[:, N_EXPERTS:] if logits2.shape[1] > N_EXPERTS else logits2
    return state["routing"](None, logits, TOP_K, True)[1].sort(1).values


def _install_picks(state, log):
    # Each pick against the GEMM's current choice at its bucket's tuned T and at one more T of the bucket.
    dev = state["gemm_w"]["qkv"].device
    gen = torch.Generator(device=dev).manual_seed(23)
    check_ts = {0: (753, 300), 1: (3012, 2048), 2: (16384, 8192)}
    for (name, b), label in GEMM_PICKS.items():
        T = BUCKETS[b][1]
        w = state["gemm_w"][name]
        f32 = name == "router"
        try:
            kind, spec = _pick_spec(label)
            if kind == "lt":
                if _ltp_mod is None:
                    log.append(f"pick {name}@{T} {label}: no helper ({_ltp_error})")
                    continue
                ws = state["lt_ws"]["side" if f32 else "main"]
                found = _ltp_mod.ltp_find(T, w.shape[0], w.shape[1], f32, spec, ws.numel())
                if found[0] < 0:
                    log.append(f"pick {name}@{T} {label}: no algorithm has this descriptor")
                    continue
                how, pick = int(found[0]), ("lt", list(found[1:]))
            else:
                if _qgemm is None:
                    log.append(f"pick {name}@{T} {label}: no QuACK")
                    continue
                how, pick = "q", ("q", spec)
            worst, moved, refused = 0.0, 0, False
            for Tc in check_ts[b]:
                x = torch.randn(Tc, w.shape[1], device=dev, generator=gen).to(torch.bfloat16)
                ref = _dense(state, name, x, Tc)
                state["gemm_pick"][(name, b)] = pick
                try:
                    got = _picked(state, name, x, Tc)
                finally:
                    del state["gemm_pick"][(name, b)]
                if got is None:
                    refused = True
                    break
                worst = max(worst, _rel(got, ref))
                if f32:
                    moved += int((_route_ids(state, got) != _route_ids(state, ref)).any(1).sum())
            ok = not refused and (worst < PICK_ROUTER_TOL and moved == 0 if f32 else worst < GEMM_TOL)
            if ok:
                state["gemm_pick"][(name, b)] = pick
            log.append(f"pick {name}@{T} {label}: found by {how}, refused {refused}, err {worst:.1e}, routes moved {moved} -> {ok}")
        except Exception as exc:
            state["gemm_pick"].pop((name, b), None)
            log.append(f"pick {name}@{T} {label} failed: {type(exc).__name__}: {str(exc)[:300]}")


def _check_route_hilo(state, log):
    # _route_hilo_kernel against SGLang's routing of hi + lo on real-scale logits: the same experts per token, weights
    # within 1e-5.
    state["use"]["route_hilo"] = False
    if not ROUTE_HILO:
        return
    try:
        dev = state["gemm_w"]["router"].device
        gen = torch.Generator(device=dev).manual_seed(37)
        T = 4099
        hi = 3.0 * torch.randn(T, N_EXPERTS, device=dev, generator=gen)
        logits2 = torch.cat([hi, 1e-3 * torch.randn(T, N_EXPERTS, device=dev, generator=gen)], 1).contiguous()
        rw, ri = state["routing"](None, logits2[:, :N_EXPERTS] + logits2[:, N_EXPERTS:], TOP_K, True)
        tw = torch.empty(T, TOP_K, dtype=torch.float32, device=dev)
        ids = torch.empty(T, TOP_K, dtype=torch.int32, device=dev)
        _route_hilo_kernel[(triton.cdiv(T, 16),)](logits2, state["routing"].expert_bias, tw, ids, T, MULT=0.1767766952966369,
                                                  EPS=1e-15, ROWS=16, num_warps=4)
        ro, oo = ri.long().sort(1), ids.long().sort(1)
        same = bool((ro.values == oo.values).all())
        err = float((rw.float().gather(1, ro.indices) - tw.gather(1, oo.indices)).abs().max())
        state["use"]["route_hilo"] = same and err < 1e-5
        log.append(f"route hilo: same experts {same}, weight err {err:.1e} -> {state['use']['route_hilo']}")
    except Exception as exc:
        log.append(f"route hilo check failed: {type(exc).__name__}: {str(exc)[:300]}")


def _check_router(state, log):
    # Bit for bit against cuBLAS's split-K logits at 753 tokens (two inputs); within 1e-5 at 300 and SRT_MAX_T, where
    # cuBLAS may split differently (the routes that move there are logged). Then the fastest shape that fits one wave.
    state["srt_ms"] = 0
    if _srt_mod is None:
        return
    try:
        hilo = state["gemm_w"]["router"]
        dev = hilo.device
        state["srt_w"] = _srt_weights(hilo)
        gen = torch.Generator(device=dev).manual_seed(31)

        def h_like(T):
            x = torch.randn(T, L_HIDDEN, device=dev, generator=gen)
            return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS) * state["w_pre_ffn"]).to(torch.bfloat16)

        def today(h):
            logits2 = _dense(state, "router", h, h.shape[0])
            return logits2[:, :N_EXPERTS] + logits2[:, N_EXPERTS:]

        exact = [h_like(SRT_CHECK_T), torch.randn(SRT_CHECK_T, L_HIDDEN, device=dev, generator=gen).to(torch.bfloat16)]
        near = [h_like(300), h_like(SRT_MAX_T)]
        refs = [today(h) for h in exact + near]
        flush = torch.empty((512 << 20) // 8, dtype=torch.int64, device=dev)
        today_us = _time_sustained_us(lambda: _dense(state, "router", exact[0], SRT_CHECK_T), flush)
        line = f"router: cuBLAS split-K {today_us:.1f} us"
        best, best_us = 0, today_us * SRT_MARGIN
        for ms in SRT_VARIANTS:
            fit, need = _srt_mod.router_fit(ms, SRT_CHECK_T)
            if need > fit:
                line += f" | m{ms}: {need} clusters > {fit} resident"
                continue
            outs = [_srt_logits(state, h, ms, False) for h in exact + near]
            bits = sum(int((o.view(torch.int32) != r.view(torch.int32)).sum()) for o, r in zip(outs[:2], refs[:2]))
            err = max(_rel(o, r) for o, r in zip(outs, refs))
            moved = sum(int((_route_ids(state, o) != _route_ids(state, r)).any(1).sum()) for o, r in zip(outs[2:], refs[2:]))
            line += f" | m{ms}: {bits} bits differ at {SRT_CHECK_T}, err {err:.1e}, routes moved at 300/{SRT_MAX_T} {moved}"
            if bits or err > 1e-5:
                continue
            us = _time_sustained_us(lambda: _srt_logits(state, exact[0], ms, False), flush)
            line += f", {us:.1f} us"
            if us < best_us:
                best, best_us = ms, us
                state["srt_fit"] = fit
        state["srt_ms"] = best
        log.append(line + f" -> m{best}")
        del flush
    except Exception as exc:
        state["srt_ms"] = 0
        log.append(f"router check failed: {type(exc).__name__}: {str(exc)[:300]}")


def _check_rt2(state, log):
    # The wide-tile split-K router against cuBLAS's split-K logits (the layer's path when it is off): within 1e-5 and
    # at most T/200 tokens with a different top 8, at 300 to 1536 tokens; then through the attention boundary's zeroing
    # (a NaN-filled buffer, PDL as the layer launches it); then timed at 753 against cuBLAS with its hi + lo add.
    use = state["use"]
    use["rt2"] = False
    if _rt2_mod is None or _bd_mod is None or not use["boundaries"]:
        return
    try:
        hilo = state["gemm_w"]["router"]
        dev = hilo.device
        state["rt2_w"] = _rt2_weights(hilo)
        gen = torch.Generator(device=dev).manual_seed(41)

        def h_like(T):
            x = torch.randn(T, L_HIDDEN, device=dev, generator=gen)
            return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS) * state["w_pre_ffn"]).to(torch.bfloat16)

        def today(h):
            logits2 = _dense(state, "router", h, h.shape[0])
            return logits2[:, :N_EXPERTS] + logits2[:, N_EXPERTS:]

        ok = True
        line = "rt2 router:"
        for T in (300, SRT_CHECK_T, 1024, RT2_MAX_T):
            h = h_like(T)
            got = _rt2_logits(state, h, torch.zeros(T, N_EXPERTS, dtype=torch.float32, device=dev), False)
            want = today(h)
            err = _rel(got, want)
            moved = int((_route_ids(state, got) != _route_ids(state, want)).any(1).sum())
            line += f" T{T} err {err:.1e} moved {moved}"
            ok = ok and err <= 1e-5 and moved <= max(2, T // 200)
        T = SRT_CHECK_T
        s = torch.randn(T, L_HIDDEN, device=dev, generator=gen)
        a = torch.randn(T, L_HIDDEN, device=dev, generator=gen).to(torch.bfloat16)
        buf = torch.full((T, N_EXPERTS), float("nan"), dtype=torch.float32, device=dev)
        h, _ = _attn_boundary(state, s, a, T, buf)
        got = _rt2_logits(state, h, buf)
        want = today(h)
        err = _rel(got, want)
        line += f" | zeroed by the boundary: err {err:.1e}"
        ok = ok and bool(torch.isfinite(got).all()) and err <= 1e-5
        if ok:
            flush = torch.empty((512 << 20) // 8, dtype=torch.int64, device=dev)
            h = h_like(T)
            cub_us = _time_sustained_us(lambda: today(h), flush)
            out = torch.zeros(T, N_EXPERTS, dtype=torch.float32, device=dev)
            our_us = _time_sustained_us(lambda: _rt2_logits(state, h, out, False), flush)
            line += f" | cuBLAS + add {cub_us:.1f} us, ours {our_us:.1f} us"
            ok = our_us < RT2_MARGIN * cub_us
            del flush
        use["rt2"] = ok
        log.append(line + f" -> {ok}")
    except Exception as exc:
        use["rt2"] = False
        log.append(f"rt2 router check failed: {type(exc).__name__}: {str(exc)[:300]}")


def _check_attn_bd_pp(state, log):
    # bd::attn_boundary_pp against bd::attn_boundary<256, 1>: h and ra bit for bit, and the router logits it zeroes.
    use = state["use"]
    use["attn_bd_pp"] = False
    if _bd_mod is None or not use["boundaries"]:
        return
    try:
        dev = state["al1"].device
        gen = torch.Generator(device=dev).manual_seed(41)
        worst = 0
        for T in (ATTN_BD_PP_MIN_T, SRT_CHECK_T, 1000, 3012):
            s = torch.randn(T, L_HIDDEN, device=dev, generator=gen) * 3
            a = (torch.randn(T, L_HIDDEN, device=dev, generator=gen) * 5).to(torch.bfloat16)
            h0, ra0 = _attn_boundary(state, s, a, T)
            use["attn_bd_pp"] = True
            try:
                buf = torch.full((T, N_EXPERTS), float("nan"), dtype=torch.float32, device=dev)
                h1, ra1 = _attn_boundary(state, s, a, T, buf)
            finally:
                use["attn_bd_pp"] = False
            worst += int((h0.view(torch.int16) != h1.view(torch.int16)).sum()) + int((ra0 != ra1).sum()) + int((buf != 0).sum())
        use["attn_bd_pp"] = worst == 0
        log.append(f"attn_boundary_pp: values differing {worst} -> {use['attn_bd_pp']}")
    except Exception as exc:
        use["attn_bd_pp"] = False
        log.append(f"attn_boundary_pp check failed: {type(exc).__name__}: {str(exc)[:300]}")


def _check_pdl(state, log):
    # The o GEMM, the attention boundary, the router, the unpooler and the FFN boundary with PDL launches, eager and in
    # three graph replays, bit for bit against the same chain without PDL, at 753 and 3012 tokens.
    use = state["use"]
    use["launch_pdl"] = False
    if _bd_mod is None or not use["boundaries"]:
        return
    try:
        dev = state["gemm_w"]["o"].device
        gen = torch.Generator(device=dev).manual_seed(37)
        worst = 0
        for T in (SRT_CHECK_T, 3012):
            o_in = torch.randn(T, L_Q, device=dev, generator=gen).to(torch.bfloat16)
            y = torch.randn(T, L_EXPERT, device=dev, generator=gen).to(torch.bfloat16)
            s = torch.randn(T, L_HIDDEN, device=dev, generator=gen)

            def chain():
                a = _dense(state, "o", o_in, T)
                h, ra = _attn_boundary(state, s, a, T)
                logits = _srt_logits(state, h) if _uses_srt(state, T) else ra[:, None]
                f = _dense(state, "unpooler", y, T)
                out, s2 = _ffn_boundary(state, s, a, ra, f, T)
                return h, ra, logits, out, s2

            ref = [t.clone() for t in chain()]
            use["launch_pdl"] = True
            try:
                runs = [[t.clone() for t in chain()]]
                side = torch.cuda.Stream(dev)
                side.wait_stream(torch.cuda.current_stream())
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(side):
                    chain()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(g, stream=side):
                        outs = chain()
                torch.cuda.current_stream().wait_stream(side)
                for _ in range(3):
                    g.replay()
                    torch.cuda.synchronize()
                    runs.append([t.clone() for t in outs])
                del g
            finally:
                use["launch_pdl"] = False
            for run in runs:
                for got, want in zip(run, ref):
                    worst = max(worst, int((got.contiguous().view(torch.uint8) != want.contiguous().view(torch.uint8)).sum()))
        use["launch_pdl"] = worst == 0
        log.append(f"PDL on the boundaries and the router: bytes differing {worst} -> {use['launch_pdl']}")
    except Exception as exc:
        use["launch_pdl"] = False
        log.append(f"PDL check failed: {type(exc).__name__}: {str(exc)[:300]}")


def prepare(weights):
    dev = weights["qkv_gate"].device
    _SM_COUNT[0] = torch.cuda.get_device_properties(dev).multi_processor_count
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    hilo = torch.cat([hi, lo], dim=0).contiguous()  # [512, 8192]: the rules allow the router as a BF16 hi + lo pair
    al1, be1 = _coefficients(weights["attn_residual_gate"])
    al2, be2 = _coefficients(weights["ffn_residual_gate"])
    state = {
        "gemm_w": {"qkv": weights["qkv_gate"].contiguous(), "o": weights["o"].contiguous(), "pooler": weights["pooler"].contiguous(),
                   "unpooler": weights["unpooler"].contiguous(), "router": hilo},
        "router_hilo_t": hilo.t().contiguous(),
        "router_f32": router.contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369, router_score_division_eps=1e-15),
        "al1": al1, "be1": be1, "al2": al2, "be2": be2,
        "ffn_alpha": (al2 * al1).contiguous(), "ffn_beta_a": (al2 * be1).contiguous(),
        "w_pre_ffn_bf16": weights["pre_ffn_norm"].to(torch.bfloat16).contiguous(),
        "w_post_ffn_bf16": weights["post_ffn_norm"].to(torch.bfloat16).contiguous(),
        "w_next_bf16": weights["next_pre_attn_norm"].to(torch.bfloat16).contiguous(),
        "w_pre_ffn": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
        "w_post_ffn": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
        "w_next": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
        "w_pre_expert": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "rope_inv": {ROPE_THETA: _rope_inv(ROPE_THETA, dev)},
        "side_stream": _side_streams(dev),
        "sgl": _sgl_modules(weights),
        "experts": _ex_prepare(weights),
        "experts_h": _try_h_prepare(weights),
        "gemm_choice": {},
        "gemm_pick": {},
        "srt_ms": 0,
        "lt_ws": {"main": torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=dev),
                  "side": torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=dev)},
        "use": {"qkv_post": False, "norm_gate": False, "boundaries": False, "prenorm_fold": False, "attnb_sk": False,
                "attnb_queue": False, "attnb_pair": False, "attnb_post_tiles": False},
        "attnb": {"part": torch.empty(_SM_COUNT[0] * 2 * 3 * 128 * 40, dtype=torch.float32, device=dev),
                  "counters": torch.zeros(ATTNB_MAX_M * 3 + 8, dtype=torch.int32, device=dev),
                  "none": torch.empty(0, dtype=torch.int64, device=dev),
                  "none8": torch.empty(16, dtype=torch.uint8, device=dev).view(FP8),
                  "none16": torch.empty(0, dtype=torch.bfloat16, device=dev),
                  "none_f32": torch.empty(0, dtype=torch.float32, device=dev)},
        "log": [],
    }
    log = state["log"]
    if _gemm_error:
        log.append(f"our GEMM did not build: {_gemm_error}")
    if _bd_error:
        log.append(f"our CUDA boundaries did not build: {_bd_error}")
    if _lt_error:
        log.append(f"cuBLASLt helper did not build: {_lt_error}")
    if _ltp_error:
        log.append(f"GEMM pick helper did not build: {_ltp_error}")
    if _srt_error:
        log.append(f"cluster split-K router did not build: {_srt_error}")
    if _rt2_error:
        log.append(f"wide-tile split-K router did not build: {_rt2_error}")
    _check_experts_h(state, log)
    _check_experts_x1(state, log)
    _check_kernels(state, weights, log)
    _check_attnb(state, log)
    _check_attnb_post_tiles(state, log)
    _tune_gemms(state, log)
    _install_picks(state, log)
    _check_router(state, log)
    _check_attn_bd_pp(state, log)
    _check_pdl(state, log)
    _check_rt2(state, log)
    _check_route_hilo(state, log)
    torch.cuda.synchronize()
    print("[prefill] " + "\n[prefill] ".join(log), flush=True)
    return state
