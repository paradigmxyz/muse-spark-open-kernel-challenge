"""Muse Spark's routed experts, NVFP4 weights x BF16 activations (W4A16), on SM90 as CuTe DSL kernels.

Per token under EP (32 local experts, hidden = intermediate = 4096): the sum over local routes of
topk_weight * rmsnorm(norm_weight * W2 (silu(W1 x) * W3 x)). Kernels: count, gather, gemm (2-CTA clusters), combine.
Numerics are Marlin's: exact e2m1 x e4m3 products in BF16, FP32 accumulation, BF16 intermediate; no atomics.
"""

import dataclasses
import gc
import itertools
from functools import cache

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Constexpr, Float32, Int32, Int64, Uint8, Uint32, const_expr, range_constexpr, select_
from cutlass._mlir.dialects import llvm
from cutlass.cute import arch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.attention.muse_spark_verify_attention_cutedsl import (
    _addr, _asm, _asm_s, _asm_v, _fake, _fence_proxy_async, _ir, _ldg_cg_f32, _ldg_cg_i32, _ldg_cg_v4, _lds32,
    _mbar_arrive, _mbar_init, _mbar_wait, _num_sms, _op, _pack_bf16x2, _shfl_up, _stmt, _stream, _sts32, _sts_f32,
    _unpack)

_D = 4096  # hidden and intermediate size
_TOPK = 8
_LOCAL = 32  # local experts: one per lane of the gather's scans
_BM, _BN, _BK = 128, 128, 64  # weight rows per CTA unit, routes per chunk, k per pipeline stage
_KB = _D // _BK  # 64 k-blocks
_PX = 8  # pipeline stages (the two-tile and tiny loops index them statically)
_HB = _BM // 16  # 16-row blocks per CTA unit
_UNIT_BYTES, _UNIT_SBYTES = 512, 64  # a 16-row block x BK of e2m1 codes (16 B per lane), and its scales
_W_STAGE, _S_STAGE = _HB * _UNIT_BYTES, _HB * _UNIT_SBYTES
_W13_UNITS, _W2_UNITS = 2 * _D // 16, _D // 16  # 16-row blocks per expert
_CLUSTER = 2
_BW = 2 * _BN  # routes per wide unit: two chunks back to back, a k-block on two stages
# wgmma N per build; besides 256, N of 16/32/96 or 160-224 run ptxas out of registers (C7512).
_NARROW, _WIDE = (16, 32, 48, 64, 96, 128), (64, 128, 256)
_WIDE_MIN_TOKENS = 1536  # the wide build from here on
_CU1, _CU2 = _W13_UNITS // _HB // _CLUSTER, _W2_UNITS // _HB // _CLUSTER  # cluster units per chunk: 32, 16
_T1 = _W13_UNITS // _HB  # GEMM1 CTA units per chunk: GEMM2 of a chunk waits for this many
_GEMM_THREADS = 384  # warpgroup 0: producer (warp 0) and copy warp (warp 2); warpgroups 1, 2: consumers
_GT_LOADS = 4  # 16-byte loads of topk_ids in flight per gather thread
_NG_THREADS = 256  # gather: 16 columns of a token per thread
_NG_TOKENS = 2  # tokens per gather CTA
_CT_THREADS = 1024  # count kernel
_CT_LOADS = 8  # 16-byte loads of topk_ids in flight per count thread
_CT_BLOCKS = 256  # token blocks the count kernel takes prefix counts for (32 slots; 64: half, the same smem)
_COUNT_MIN_TOKENS = 1024  # above this, the count kernel replaces each gather CTA's scan of all topk_ids
# meta[]: chunks, route rows, next unit, table units, tiny GEMM2 units; GEMM1 done per chunk, Y tiles per block
_M_NQ, _M_NR, _M_NEXT, _M_NU, _M_NT2, _M_CNT = 0, 1, 2, 3, 4, 8
_KS_OFF = 32 * 1024  # K-split: rank 0's partial sums at staging box 32 (narrow build)
_UT = 4  # the unit table starts at chunks[_UT * max_chunks] (16-byte aligned)
_XS = 272  # bytes between a tiny unit's activation rows in a stage
_XT = 8 * _XS  # tiny units: a stage's activation rows, then three weight blocks
_UQ = 4  # slots of the ring that passes a cluster's units to its warps
_T2 = 64  # chunks of 9.._T2 routes (an expert's last) run two-tile units
_XW2 = _T2 * _BK * 2  # two-tile stage: the second tile's weight k-block, after the routes' rows
_EB2 = _T2 // 4  # two-tile unit: its second tile's staging boxes from this one on
_EBOX = 62  # staging boxes of 8 route rows x 128 bytes: 248 Y routes or 256 inter routes
_EB_FULL, _EB_FREE, _EB_THREADS = 4, 5, 288  # named barriers of the consumers and the copy warp
_FC_R = 12  # combine: ring slots of 8 KB (Y rows) in shared memory
_FC_S = 8  # token stages in flight per CTA
_FC_G = 2  # consumer groups, each on its own tokens
_FC_GW = 4  # warps per consumer group
_FC_NW = _FC_G * _FC_GW  # consumer warps (and one producer warp)
_FC_CPS = 2  # CTAs per SM
_FC_C = _D // (_FC_GW * 256)  # 16-byte chunks of a row per consumer thread
_FC_FULL, _FC_EMPTY, _FC_INFO, _FC_WTS, _FC_PART, _FC_SMEM = 98304, 98368, 98432, 98464, 98720, 99744


def _fake_rows(width):
    """A BF16 [T, width] tensor with a symbolic T and a symbolic 16-byte-multiple row stride."""
    return _fake(BFloat16, (cute.sym_int(), width), (cute.sym_int64(divisibility=8), 1))


def _copy_atom():
    return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)


# Inline PTX.


_lds128 = _op((Int32, 4), "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", Int32, se=True)
_lds64 = _op((Int32, 2), "ld.shared.v2.u32 {$0, $1}, [$2];", "=r,=r,r", Int32, se=True)


def _dequant_ptx(sel: str) -> str:
    """$0..$3: one m16n8k16 A fragment from code word $4, scale word $5, $6 = 16: code (v 2^-126) x s 2^119, exact."""
    return (
        "{\n\t.reg .b32 s, sg, sg8, v0, v1, v2, v3, t0, t1;\n\t.reg .b16 sl, sh;\n\t"
        f"prmt.b32 s, $5, 0, {sel};\n\t"
        "mad.lo.u32 s, s, $6, 0x76807680;\n\t"
        "mov.b32 {sl, sh}, s;\n\t"
        "mov.b32 sg, {sl, sl};\n\t"
        "mov.b32 sg8, {sh, sh};\n\t"
        "and.b32 v0, $4, 0x81C081C0;\n\t"
        "shf.l.wrap.b32 t0, $4, $4, 10;\n\tand.b32 v1, t0, 0x81C081C0;\n\t"
        "shf.l.wrap.b32 t0, $4, $4, 13;\n\tand.b32 v2, t0, 0x81C081C0;\n\t"
        "and.b32 t1, $4, 0x001B001B;\n\tmul.lo.u32 t1, t1, 4228;\n\tand.b32 v3, t1, 0x81C081C0;\n\t"
        "mul.rn.bf16x2 $0, v0, sg;\n\tmul.rn.bf16x2 $1, v1, sg8;\n\t"
        "mul.rn.bf16x2 $2, v2, sg;\n\tmul.rn.bf16x2 $3, v3, sg8;\n\t}"
    )


@dsl_user_op
def _dequant(q, s, mul, high, *, loc=None):
    return _asm_v(
        Int32, 4, [_ir(q, Int32), _ir(s, Int32), _ir(mul, Int32)], _dequant_ptx("0x4342" if high else "0x4140"),
        "=r,=r,=r,=r,r,r,r")


@dsl_user_op
def _dequant_t(q, s, mul, m26, high, *, loc=None):
    """_dequant with opaque register multipliers (16, 4228): its integer ops stay FMA-pipe IMADs; high None: _spair."""
    ptx = _dequant_ptx("0x4342" if high else "0x4140").replace("mul.lo.u32 t1, t1, 4228;", "mul.lo.u32 t1, t1, $7;")
    if high is None:
        ptx = ptx.replace("prmt.b32 s, $5, 0, 0x4140;\n\t", "").replace("mad.lo.u32 s, s, $6, 0x76807680;", "mov.b32 s, $5;")
    st = _asm(llvm.StructType.get_literal([T.i32()] * 4),
              [_ir(q, Int32), _ir(s, Int32), _ir(mul, Int32), _ir(m26, Int32)], ptx, "=r,=r,=r,=r,r,r,r,r")
    return _unpack(st, Int32, 4)


@dsl_user_op
def _spair(w, mul, high, *, loc=None):
    """The bf16 scale pair (rows g, g + 8) of a k-step, as _dequant_ptx makes it."""
    return _asm_s(Int32, [_ir(w, Int32), _ir(mul, Int32)], "{\n\t.reg .b32 s;\n\tprmt.b32 s, $1, 0, " + (
        "0x4342" if high else "0x4140") + ";\n\tmad.lo.u32 $0, s, $2, 0x76807680;\n\t}", "=r,r,r")


_arrive_expect_tx = _stmt("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};")
# Counts nbytes of the barrier's expected transaction bytes as arrived, with no copy.
_complete_tx = _stmt("mbarrier.complete_tx.shared::cta.b64 [{$r0}], {$r1};")
_bulk_g2s = _stmt("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];")


# _bulk_g2s for weights and scales: an L2 evict_first policy (read once per call).
_bulk_g2s_ef = _op(None, "{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t"
    "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], pol;"
    "\n\t}", "r,l,r,r", Int32, Int64, Int32, Int32)


@dsl_user_op
def _ld_acquire(addr, scope="gpu", *, loc=None):
    return _asm_s(Int32, [_ir(addr, Int64)], f"ld.acquire.{scope}.global.s32 $0, [$1];", "=r,l", True)


@cute.jit
def _red_release_add(addr, v, scope="gpu"):
    arch.inline_ptx(f"red.release.{scope}.global.add.s32 [{{$r0}}], {{$r1}};", read_only_args=[addr, v])


_ldcg_i64 = _op(Int64, "ld.global.cg.b64 $0, [$1];", "=l,l", Int64, se=True)
_shfl_i64 = _op(Int64, "{\n\t.reg .b32 l, h;\n\tmov.b64 {l, h}, $1;\n\tshfl.sync.idx.b32 l, l, $2, 31, -1;\n\t"
    "shfl.sync.idx.b32 h, h, $2, 31, -1;\n\tmov.b64 $0, {l, h};\n\t}", "=l,l,r", Int64, Int32, se=True)


_fence_sys = _stmt("fence.acq_rel.sys;")
_nanosleep = _stmt("nanosleep.u32 {$r0};")
_shfl_idx = _op(Int32, "shfl.sync.idx.b32 $0, $2, $3, 0x1f, $1;", "=r,r,r,r", Int32, Int32, Int32, se=True)
# gt / (1 + exp(-gt)) * up: the PTX nvcc --use_fast_math emits for silu_and_mul's x / (1 + expf(-x)) * up.
_silu_mul = _op(Float32, "{\n\t.reg .f32 e, d;\n\t"
    "mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"  # exp(-gt) = 2^(-gt log2 e)
    "add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t"
    "mul.ftz.f32 $0, $0, $2;\n\t}", "=f,f,f", Float32, Float32)
_fmul = _op(Float32, "mul.rn.f32 $0, $1, $2;", "=f,f,f", Float32, Float32)
_fadd = _op(Float32, "add.rn.f32 $0, $1, $2;", "=f,f,f", Float32, Float32)
_ffma = _op(Float32, "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", Float32, Float32, Float32)
# Marlin's NVFP4 epilogue: BF16(acc) x gs (global scale x 2^7) is exact in FP32, so rounding to BF16 gives Marlin's.
_marlin_scale = _op(Float32, "{\n\t.reg .b16 h;\n\t.reg .f32 a;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 a, h;\n\t"
    "mul.rn.f32 $0, a, $2;\n\t}", "=f,f,f", Float32, Float32)
# $2, $3 rounded to BF16 and back by one packed F2FP (not two F2F on the quarter-rate conversion pipe).
_rn_pair = _op((Float32, 2), "{\n\t.reg .b32 p, t;\n\tcvt.rn.bf16x2.f32 p, $3, $2;\n\tshl.b32 t, p, 16;\n\t"
    "mov.b32 $0, t;\n\tand.b32 t, p, 0xffff0000;\n\tmov.b32 $1, t;\n\t}", "=f,=f,f,f", Float32, Float32)
# rsqrt(ss / H + eps) with the stock Triton finalize's instructions.
_rms_rsqrt = _op(Float32, "{\n\t.reg .f32 v;\n\tdiv.full.f32 v, $1, 0f45800000;\n\tadd.rn.f32 v, $2, v;\n\t"
    "rsqrt.approx.ftz.f32 $0, v;\n\t}", "=f,f,f", Float32, Float32)
_prmt = _op(Int32, "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", Int32, Int32, Int32)
# Next cluster unit: rank 0 lane 0 takes it from the counter, st.async's it to rank 1's slot (barrier: cluster release).
_unit_next = _op(Int32, "{\n\t.reg .pred p, q;\n\t.reg .b32 v, a, b;\n\t"
    "setp.ne.u32 p, $1, 0;\n\t@p bra.uni TAKE;\n\t"
    "setp.eq.u32 q, $2, 0;\n\tmov.u32 v, 0;\n\t"
    "@q atom.global.add.u32 v, [$3], 1;\n\t"
    "@q mapa.shared::cluster.u32 a, $5, 1;\n\t@q mapa.shared::cluster.u32 b, $4, 1;\n\t"
    "@q st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [a], v, [b];\n\t"
    "shfl.sync.idx.b32 $0, v, 0, 0x1f, 0xffffffff;\n\tbra.uni DONE;\n\t"
    "TAKE:\n\tsetp.eq.u32 q, $2, 0;\n\t@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [$4], 4;\n\t"
    "WAIT:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$4], $6;\n\t"
    "@!q bra WAIT;\n\tld.shared.u32 $0, [$5];\n\t"
    "DONE:\n\t}", "=r,r,r,l,r,r,r", Int32, Int32, Int64, Int32, Int32, Int32, se=True)


# K-split: this thread's 8 partial sums to the same shared address in rank 0, completing 32 bytes of rank 0's barrier.
_ks_push = _op(
    None, "{\n\t.reg .b32 a, b;\n\tmapa.shared::cluster.u32 a, $0, 0;\n\tmapa.shared::cluster.u32 b, $1, 0;\n\t"
    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$2, $3, $4, $5}, [b];\n\tadd.u32 a, a, 16;\n\t"
    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$6, $7, $8, $9}, [b];\n\t}",
    "r,r,f,f,f,f,f,f,f,f", Int32, Int32, *[Float32] * 8)
# K-split: wait for the barrier's phase (rank 1's sums landed), acquire at cluster scope.
_ks_wait = _op(None, "{\n\t.reg .pred q;\n\tWAIT:\n\t"
    "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$0], $1;\n\t"
    "@!q bra WAIT;\n\t}", "r,r", Int32, Int32)
# A unit rank 0's producer posted: wait for the slot barrier's phase, then read the slot.
_unit_take = _op(Int32, "{\n\t.reg .pred q;\n\tWAIT:\n\t"
    "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$1], $3;\n\t"
    "@!q bra WAIT;\n\tld.shared.u32 $0, [$2];\n\t}", "=r,r,r,r", Int32, Int32, Int32, se=True)
# The producer's lane 0 hands its CTA's consumers the unit and its entry (expert, first row, routes).
_unit_post = _op(None, "{\n\t.reg .pred p;\n\tsetp.eq.u32 p, $2, 0;\n\t"
    "@p st.shared.v4.u32 [$1], {$3, $4, $5, $6};\n\t"
    "@p mbarrier.arrive.shared::cta.b64 _, [$0];\n\t}", "r,r,r,r,r,r,r", Int32, Int32, Int32, Int32, Int32, Int32, Int32)
# The number of lanes of the (full) warp whose v is at most x.
_count_le = _op(Int32, "{\n\t.reg .pred p;\n\t.reg .b32 b;\n\tsetp.le.s32 p, $1, $2;\n\t"
    "vote.sync.ballot.b32 b, p, 0xffffffff;\n\tpopc.b32 $0, b;\n\t}", "=r,r,r", Int32, Int32, se=True)
# The number of lanes below this one (of the full warp) whose v equals this lane's.
_rank_eq = _op(Int32, "{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $1, 0xffffffff;\n\t"
    "mov.u32 l, %lanemask_lt;\n\tand.b32 m, m, l;\n\tpopc.b32 $0, m;\n\t}", "=r,r", Int32, se=True)
# v plus %nsmid >> 16 (0): ptxas can neither fold nor recompute it, so it stays in a register.
_opaque_i32 = _op(Int32, "{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\t"
    "shr.u32 n, n, 16;\n\tadd.u32 $0, n, $1;\n\t}", "=r,r", Int32, se=True)


@cute.jit
def _g2key(rows, bw):
    """A chunk's class by unit time (larger: longer) per build (bw 128 / 256); GEMM1, GEMM2 units run longest first."""
    k = Int32(0)
    if const_expr(bw == _BN):
        k = select_(rows <= 8, Int32(2), select_(rows <= 16, Int32(6), select_(
            rows <= 32, Int32(7), select_(rows <= 64, Int32(8), select_(rows <= 96, Int32(3), Int32(5))))))
    else:
        k = select_(rows <= 8, Int32(1), select_(rows <= _T2, Int32(3), select_(rows <= 128, Int32(2), Int32(4))))
    return k


_unpack_bf16x2 = _op(
    (Float32, 2), "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.f32.bf16 $0, l;\n\tcvt.f32.bf16 $1, h;\n\t}",
    "=f,=f,r", Int32)
_st_b32 = _stmt("st.global.b32 [{$r0}], {$r1};")
_st_v4 = _stmt("st.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};")
_ldsm4 = _op(
    (Int32, 4), "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", Int32, se=True)


_mma16816 = _op((Float32, 4), "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, "
                "{$8, $9}, {$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", *[Int32] * 6, *[Float32] * 4)
_laneid = _op(Int32, "mov.u32 $0, %laneid;", "=r", se=True)
_as_f32 = _op(Float32, "mov.b32 $0, $1;", "=f,r", Int32)


_sts_v4 = _stmt("st.shared.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};")
# Four 8x8 bf16 mma-layout matrices stored transposed: lane 8k + i gives matrix k's column i address.
_stsm4t = _stmt("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};")
# _stsm4t for two matrices (lanes 0-15 give the addresses).
_stsm2t = _stmt("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [{$r0}], {{$r1}, {$r2}};")
# Waits until this thread's bulk copies have written.
_bulk_wait = _stmt("cp.async.bulk.wait_group 0;")
# Waits until this thread's bulk copies have read their shared memory.
_bulk_wait_read = _stmt("cp.async.bulk.wait_group.read 0;")


@cute.jit
def _push_rows(se, ydst, r, n, col, lane):
    """Staged Y rows r .. r + n - 1 (n <= 248) to ydst: lanes 16 h + q store chunk q of rows 2 i + h."""
    hh = lane // 16
    q = lane % 16
    co = Int64(col + q * 8) * 2
    nxt = Int64(0)
    if lane < n:
        nxt = _ldcg_i64(ydst + Int64(r + lane) * 8)
    for g in cutlass.range((n + 31) // 32, unroll=1):
        cur = nxt
        if (g + 1) * 32 + lane < n:
            nxt = _ldcg_i64(ydst + Int64(r + (g + 1) * 32 + lane) * 8)
        for i in range_constexpr(16):
            a = _shfl_i64(cur, 2 * i + hh)
            w = 2 * (i % 4) + hh
            if g * 32 + 2 * i + hh < n:
                v = _lds128(se + (8 * g + 2 * (i // 4) + q // 8) * 1024 + w * 128 + ((q % 8) ^ w) * 16)
                _st_v4(a + co, v[0], v[1], v[2], v[3])


@cute.jit
def _copy_out(dsc, atom_y, ys, yg, atom_i, is_, ig, meta, lane, se, mDst, mFlags, push):
    """Copy warp: TMA-store each handoff, free its boxes, count the unit (dsc tile +0x10000: Y, +0x20000: two-tile)."""
    cpasync.prefetch_descriptor(atom_y)
    cpasync.prefetch_descriptor(atom_i)
    arch.barrier_arrive(barrier_id=_EB_FREE, number_of_threads=_EB_THREADS)
    n = Int32(0)
    while n >= 0:
        arch.barrier(barrier_id=_EB_FULL, number_of_threads=_EB_THREADS)
        r, n, tg, q = _lds128(dsc)
        nt = 1 + (tg >> 17)  # 128-row tiles: 2 for a two-tile unit (tile field + 0x20000)
        tg = tg & 0x1FFFF
        if n >= 0:
            for t in cutlass.range(nt, unroll=1):  # tile tg + t, staged from box t * _EB2 on
                if tg >= 0x10000:  # Y: box 2k + c holds routes 8k.. of the CTA's h 64c..64c + 63
                    if const_expr(push):
                        _push_rows(se + t * (_EB2 * 1024), _addr(mDst), r, cutlass.min(n, _EBOX // 2 * 8),
                                   (tg - 0x10000 + t) * _BM, lane)
                    else:
                        for k in cutlass.range(cutlass.min((n + 7) // 8, _EBOX // 2), unroll=1):
                            for c in range_constexpr(2):
                                cute.copy(atom_y, ys[(None, t * _EB2 + 2 * k + c)],
                                          yg[(None, r // 8 + k, 2 * (tg - 0x10000 + t) + c)])
                else:  # inter: box k holds routes 8k.. of the CTA's 64 features
                    for k in cutlass.range((n + 7) // 8, unroll=1):
                        cute.copy(atom_i, is_[(None, t * _EB2 + k)], ig[(None, r // 8 + k, tg + t)])
            arch.cp_async_bulk_commit_group()
            _bulk_wait_read()
            arch.sync_warp()
            arch.barrier_arrive(barrier_id=_EB_FREE, number_of_threads=_EB_THREADS)
            if q >= 0:  # a GEMM1 chunk count, or (Y) the first of the unit's Y-done block counts
                _bulk_wait()
                arch.fence_proxy("async.global")
                arch.sync_warp()
                if lane == 0:
                    _red_release_add(meta + Int64(_M_CNT + q) * 4, Int32(nt))
                    if (tg >= 0x10000) & (n > 128):  # Y of a wide unit: its second 128-row block too
                        _red_release_add(meta + Int64(_M_CNT + q + 1) * 4, Int32(1))
    _bulk_wait()
    if const_expr(push):  # every Y row of the CTA is out (the consumers fenced theirs): count the CTA at each owner
        _fence_sys()
        arch.sync_warp()
        if lane < mFlags.shape[0]:
            _red_release_add(_ldcg_i64(_addr(mFlags) + Int64(lane) * 8), Int32(1), "sys")


# 16 bytes of ids through the read-only path when ok != 0, else four -1s (no local expert).
_ldg_v4_or_none = _op(
    (Int32, 4), "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, -1;\n\tmov.b32 $1, -1;\n\t"
    "mov.b32 $2, -1;\n\tmov.b32 $3, -1;\n\t@p ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];\n\t}",
    "=r,=r,=r,=r,l,r", Int64, Int32, se=True)
_red_shared_add = _stmt("red.shared.add.u32 [{$r0}], {$r1};")


# count and gather: a route's row is its expert's padded offset plus the expert's earlier routes (route order);
# CTA 0 writes the chunk table and meta. Padding rows are never written: the GEMM masks them.


@cute.jit
def _load_expert_map(mMap, smap, tidx, nthreads):
    for i in cutlass.range(tidx, mMap.shape[0], nthreads, unroll=1):
        _sts32(smap + i * 4, _ldg_cg_i32(_addr(mMap) + Int64(i) * 4))


@cute.jit
def _local_slot(smap, n_map, expert):
    ok = (expert >= 0) & (expert < n_map)
    return select_(ok, _lds32(smap + select_(ok, expert, Int32(0)) * 4), Int32(-1))


@cute.jit
def _split_copies(mBal, mRep, mWin, smap, sx, rank, lane, nl: Constexpr):
    """One warp: expert mRep[E + 2 j] keeps routes [0, a_j) on its rank, the rest go to rank mRep[E + 2 j + 1]; a_j by
    integer coordinate descent on the ranks' loads (the same on every rank). Slot s takes [mWin[2 s], mWin[2 s + 1])."""
    n_e = mBal.shape[0]
    n_c = (mRep.shape[0] - n_e) // 2
    _sts32(sx + lane * 4, Int32(0))  # rank loads, every route on its expert's rank
    arch.sync_warp()
    owned = [(mRep[cutlass.min(i * 32 + lane, n_e - 1)], select_(i * 32 + lane < n_e, Int32(
        mBal[cutlass.min(i * 32 + lane, n_e - 1)]), Int32(0))) for i in range(8)]
    for o, c in owned:
        _red_shared_add(sx + o * 4, c)
    e, r = mRep[n_e + 2 * cutlass.min(lane, n_c - 1)], mRep[n_e + 2 * cutlass.min(lane, n_c - 1) + 1]  # copy lane
    ok = (lane < n_c) & (e >= 0)
    es = select_(ok, e, Int32(0))
    q, c, x = select_(ok, mRep[es], r), select_(ok, Int32(mBal[es]), Int32(0)), Int32(0)
    arch.sync_warp()
    ld = _lds32(sx + lane * 4)  # lane k: rank k's load
    j = Int32(0)
    for _ in cutlass.range(8 * n_c, unroll=1):
        qj = _shfl_idx(Int32(-1), q, j)
        rj = _shfl_idx(Int32(-1), r, j)
        cj = _shfl_idx(Int32(-1), c, j)
        xj = _shfl_idx(Int32(-1), x, j)
        lq = _shfl_idx(Int32(-1), ld, qj) - cj + xj
        lr = _shfl_idx(Int32(-1), ld, rj) - xj
        xn = cutlass.min(cutlass.max((lq + cj - lr) // 2, Int32(0)), cj)
        ld = select_(lane == qj, lq + cj - xn, select_(lane == rj, lr + xn, ld))
        x = select_(lane == j, xn, x)
        j = select_(j + 1 == n_c, Int32(0), j + 1)
    sl = select_(ok, _lds32(smap + es * 4), Int32(-1))  # the copied expert's slot here
    lo0, hi0, lo1, hi1 = Int32(0), Int32(0x7FFFFFFF), Int32(0), Int32(0x7FFFFFFF)  # slots lane, lane + 32 (nl 64)
    for i in cutlass.range(n_c, unroll=1):
        sj = _shfl_idx(Int32(-1), sl, i)
        qi = _shfl_idx(Int32(-1), q, i)
        aj = _shfl_idx(Int32(-1), c - x, i)
        lo0 = select_((sj == lane) & (qi != rank), aj, lo0)
        hi0 = select_((sj == lane) & (qi == rank), aj, hi0)
        lo1 = select_((sj == lane + 32) & (qi != rank), aj, lo1)
        hi1 = select_((sj == lane + 32) & (qi == rank), aj, hi1)
    mWin[2 * lane] = lo0
    mWin[2 * lane + 1] = hi0
    mWin[2 * lane + 64] = lo1
    mWin[2 * lane + 65] = hi1


@cute.jit
def _pick_copies(rep, n_c, touched, win, sx, smap, rank, lane, n_e, nl: Constexpr):
    """One warp: copied experts the batch touches leave the rank with most touched experts while that lowers it."""
    _sts32(sx + lane * 4, Int32(0))
    arch.sync_warp()
    for i in range_constexpr(256 // 32):
        e = i * 32 + lane
        if e < n_e:
            if _lds32(touched + e * 4) != 0:
                _red_shared_add(sx + _lds32(rep + e * 4) * 4, Int32(1))
    arch.sync_warp()
    d = _lds32(sx + lane * 4)  # lane k: rank k's touched experts
    jc = cutlass.min(lane, n_c - 1)  # copy lane
    e = _lds32(rep + (n_e + 2 * jc) * 4)
    ok = (lane < n_c) & (e >= 0)
    es = select_(ok, e, Int32(0))
    at, other = _lds32(rep + es * 4), _lds32(rep + (n_e + 2 * jc + 1) * 4)  # the rank running it, its other holder
    hit = ok & (_lds32(touched + es * 4) != 0)
    move = Int32(1)
    while move != 0:
        top = d * 32 + 31 - lane  # ties: the lowest rank
        for o in (16, 8, 4, 2, 1):
            top = cutlass.max(top, arch.shuffle_sync_bfly(top, offset=o))
        dmax, src = top // 32, 31 - top % 32
        dot = _shfl_idx(Int32(-1), d, other)
        key = select_(hit & (at == src) & (dot + 1 < dmax), dot * 32 + lane, Int32(1 << 30))
        for o in (16, 8, 4, 2, 1):
            key = cutlass.min(key, arch.shuffle_sync_bfly(key, offset=o))
        move = select_(key < (1 << 30), Int32(1), Int32(0))
        j = key % 32
        dst = _shfl_idx(Int32(-1), other, j)
        if move != 0:
            d = d + select_(lane == dst, Int32(1), Int32(0)) - select_(lane == src, Int32(1), Int32(0))
            at, other = select_(lane == j, other, at), select_(lane == j, at, other)
    for g in range_constexpr(nl // 32):
        _sts32(win + (g * 32 + lane) * 8, Int32(0))
        _sts32(win + (g * 32 + lane) * 8 + 4, Int32(0x7FFFFFFF))
    arch.sync_warp()
    sl = select_(ok, _lds32(smap + es * 4), Int32(-1))  # its slot here
    if (sl >= 0) & (at != rank):
        _sts32(win + sl * 8 + 4, Int32(0))
    arch.sync_warp()


@cute.kernel
def _count_kernel(
        mIds: cute.Tensor, mMap: cute.Tensor, mCnt: cute.Tensor, blk_tokens: Int32, mBal: cute.Tensor,
        mRep: cute.Tensor, mWin: cute.Tensor, rank: Int32, nl: Constexpr):
    """mCnt[e]: local slot e's routes; mCnt[nl * (1 + b) + e]: its routes in token blocks before block b."""
    tidx, _, _ = arch.thread_idx()
    lane = arch.lane_idx()
    warp = arch.warp_idx()
    smem = cutlass.utils.SmemAllocator()
    nb = const_expr(_CT_BLOCKS * _LOCAL // nl)
    hist = smem.allocate_tensor(Int32, cute.make_layout(nl * nb), byte_alignment=16)  # [slot, block]
    smap = smem.allocate_tensor(Int32, cute.make_layout(256), byte_alignment=16).iterator.toint()
    for i in cutlass.range(tidx, nl * nb, _CT_THREADS, unroll=1):
        hist[i] = 0
    arch.griddepcontrol_wait()
    arch.griddepcontrol_launch_dependents()
    _load_expert_map(mMap, smap, tidx, _CT_THREADS)
    arch.barrier()
    ids = _addr(mIds)
    n_map = mMap.shape[0]
    h = hist.iterator.toint()
    n4 = mIds.shape[0] // 4  # T * 8 ids: whole 16-byte groups, 2 per token
    nt = const_expr(_CT_THREADS - 32 if nl > _LOCAL else _CT_THREADS)
    if tidx < nt:
        for i0 in cutlass.range(tidx, n4, nt * _CT_LOADS, unroll=1):
            vs = [_ldg_v4_or_none(ids + Int64(i0 + k * nt) * 16, select_(i0 + k * nt < n4, Int32(1), Int32(0)))
                  for k in range(_CT_LOADS)]
            for k in range_constexpr(_CT_LOADS):
                blk = (i0 + k * nt) // (2 * blk_tokens)
                for j in range_constexpr(4):
                    le = _local_slot(smap, n_map, vs[k][j])
                    if le >= 0:
                        _red_shared_add(h + (le * nb + blk) * 4, Int32(1))
    if const_expr(nl > _LOCAL):
        sx = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16).iterator.toint()
        if tidx >= nt:
            _split_copies(mBal, mRep, mWin, smap, sx, rank, lane, nl)
    arch.barrier()
    # Warp w: exclusive prefix sums of slot w + 32 g's counts over the blocks, nb // 32 per lane.
    per = const_expr(nb // 32)
    for g in range_constexpr(nl // 32):
        sl = warp + 32 * g
        vals = [hist[sl * nb + lane * per + j] for j in range(per)]
        s = Int32(0)
        for j in range_constexpr(per):
            s = s + vals[j]
        run = s
        for o in range_constexpr(5):
            a = _shfl_up(run, Int32(1 << o))
            if lane >= (1 << o):
                run = run + a
        run = run - s
        for j in range_constexpr(per):
            mCnt[nl * (1 + lane * per + j) + sl] = run
            run = run + vals[j]
        if lane == 31:
            mCnt[sl] = run


def _pick(vs, i):
    """Slot i's value of a per-slot quantity held as vs[g] by lane i % 32 (slot 32 g + lane)."""
    v = _shfl_idx(Int32(-1), vs[0], i)
    for g in range(1, len(vs)):
        v = select_(i >= 32 * g, _shfl_idx(Int32(-1), vs[g], i), v)
    return v


@cute.kernel
def _gather_kernel(
        mX: cute.Tensor, mIds: cute.Tensor, mMap: cute.Tensor, mCnt: cute.Tensor, mPair: cute.Tensor,
        mMeta: cute.Tensor, mChunks: cute.Tensor, mXg: cute.Tensor, mDst: cute.Tensor, mPeers: cute.Tensor,
        mXp: cute.Tensor, mWin: cute.Tensor, max_chunks: Int32, blk_tokens: Int32, shard: Int32, mRep: cute.Tensor,
        rank: Int32, bw: Constexpr, counted: Constexpr, pull: Constexpr, nl: Constexpr):
    """pull: token t's row from rank t // shard's rows at mXp (mX: only its T); nl > 32: slot s: mWin[2 s:2 s + 2]."""
    tidx, _, _ = arch.thread_idx()
    lane = arch.lane_idx()
    warp = arch.warp_idx()
    bidx, _, _ = arch.block_idx()
    n_tok = mX.shape[0]
    smem = cutlass.utils.SmemAllocator()
    route_rows = smem.allocate_tensor(Int32, cute.make_layout((_TOPK, _NG_TOKENS)), byte_alignment=16)
    hist = smem.allocate_tensor(Int32, cute.make_layout((4 if nl > _LOCAL else 2) * nl), byte_alignment=16)
    smap = smem.allocate_tensor(Int32, cute.make_layout(256), byte_alignment=16).iterator.toint()
    pick = const_expr(nl > _LOCAL and not counted)
    touched = sx = rep = Int32(0)
    if const_expr(pick):
        touched = smem.allocate_tensor(Int32, cute.make_layout(256), byte_alignment=16).iterator.toint()
        sx = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16).iterator.toint()
        rep = smem.allocate_tensor(Int32, cute.make_layout(256 + 64), byte_alignment=16).iterator.toint()
        _sts32(touched + tidx * 4, Int32(0))
        for i in cutlass.range(tidx, mRep.shape[0], _NG_THREADS, unroll=1):
            _sts32(rep + i * 4, mRep[i])
    xrow = Int32(0)
    xbar = Int32(0)
    if const_expr(pull):
        xrow = smem.allocate_tensor(Int64, cute.make_layout(_NG_TOKENS * _D // 4), byte_alignment=128).iterator.toint()
        xbar = smem.allocate_tensor(Int64, cute.make_layout(1), byte_alignment=8).iterator.toint()
        if tidx == 0:
            _mbar_init(xbar, Int32(1))
            arch.mbarrier_init_fence()
    if const_expr(not counted):
        if tidx < 2 * nl:
            hist[tidx] = 0
    arch.griddepcontrol_wait()
    arch.griddepcontrol_launch_dependents()
    atom = _copy_atom()
    thr = cute.make_tiled_copy_tv(atom, cute.make_layout(_NG_THREADS), cute.make_layout(8)).get_slice(tidx)
    # x: ((8, 1), 2) per thread, columns 8 v, 2048 + 8 v. A token past the end (odd count) reads the last, no routes.
    xs = []
    for r in range_constexpr(0 if pull else _NG_TOKENS):
        tXgX = thr.partition_S(mX[cutlass.min(bidx * _NG_TOKENS + r, n_tok - 1), None])
        tXrX = cute.make_rmem_tensor_like(tXgX)
        cute.copy(atom, tXgX, tXrX)
        xs.append(tXrX)
    _load_expert_map(mMap, smap, tidx, _NG_THREADS)
    ids = _addr(mIds)
    n_map = mMap.shape[0]
    g_own = bidx * (_NG_TOKENS * _TOPK // 4)  # the CTA's first 16-byte group of ids
    g_lo = Int32(0)
    g_hi = mIds.shape[0] // 4
    if const_expr(counted):
        blk = (bidx * _NG_TOKENS) // blk_tokens
        g_lo = blk * blk_tokens * 2
        g_hi = g_own
        if tidx < nl:
            hist[tidx] = _ldg_cg_i32(_addr(mCnt) + Int64(tidx) * 4)
            hist[nl + tidx] = _ldg_cg_i32(_addr(mCnt) + Int64(nl * (1 + blk) + tidx) * 4)
    if const_expr(nl > _LOCAL and counted):
        if tidx < 2 * nl:
            hist[2 * nl + tidx] = _ldg_cg_i32(_addr(mWin) + Int64(tidx) * 4)
    arch.barrier()
    if const_expr(pull):
        if tidx == 0:  # over NVLink: only tokens with a local route
            hits = []
            for r in range_constexpr(_NG_TOKENS):
                tk = cutlass.min(bidx * _NG_TOKENS + r, n_tok - 1)
                hit = Int32(0)
                for gj in range_constexpr(2):
                    for v in _ldg_v4_or_none(ids + Int64(tk * 2 + gj) * 16, Int32(1)):
                        hit = hit | select_(_local_slot(smap, n_map, v) >= 0, Int32(1), Int32(0))
                hits.append(hit)
            _arrive_expect_tx(xbar, (hits[0] + hits[1]) * (_D * 2))
            for r in range_constexpr(_NG_TOKENS):
                tk = cutlass.min(bidx * _NG_TOKENS + r, n_tok - 1)
                if hits[r] != 0:
                    _bulk_g2s(xrow + r * (_D * 2), mXp[tk // shard] + Int64(tk % shard) * (_D * 2), Int32(_D * 2), xbar)
    rid = bidx * (_NG_TOKENS * _TOPK) + lane  # warp 0, lane 8 r + s: route (token r, slot s) of the CTA
    own = Int32(-1)
    if (warp == 0) & (lane < _NG_TOKENS * _TOPK) & (rid < mIds.shape[0]):
        own = _ldg_cg_i32(ids + Int64(rid) * 4)
    h = hist.iterator.toint()
    for i0 in cutlass.range(g_lo + tidx, g_hi, _NG_THREADS * _GT_LOADS, unroll=1):
        vs = [_ldg_v4_or_none(ids + Int64(i0 + gk * _NG_THREADS) * 16,
                              select_(i0 + gk * _NG_THREADS < g_hi, Int32(1), Int32(0))) for gk in range(_GT_LOADS)]
        for gk in range_constexpr(_GT_LOADS):
            for gj in range_constexpr(4):
                le = _local_slot(smap, n_map, vs[gk][gj])
                if const_expr(pick):
                    if vs[gk][gj] >= 0:
                        _sts32(touched + vs[gk][gj] * 4, Int32(1))
                if le >= 0:
                    if const_expr(not counted):
                        _red_shared_add(h + le * 4, Int32(1))
                    if i0 + gk * _NG_THREADS < g_own:
                        _red_shared_add(h + (nl + le) * 4, Int32(1))
    arch.barrier()

    if warp == 0:
        if const_expr(pick):
            _pick_copies(rep, (mRep.shape[0] - n_map) // 2, touched, h + 2 * nl * 4, sx, smap, rank, lane, n_map, nl)
        # Slot 32 g + lane (group g): routes, padded route offset and first chunk by exclusive scans, GEMM1 units.
        cs, nes, r_offs, q_offs = [], [], [], []
        tr = tq = tu = Int32(0)
        t256 = const_expr(_T2)  # routes up to which a chunk runs 256-row units
        for g in range_constexpr(nl // 32):
            c = hist[g * 32 + lane]
            if const_expr(nl > _LOCAL):
                c = cutlass.min(c, hist[2 * nl + 2 * (g * 32 + lane) + 1]) - cutlass.min(
                    c, hist[2 * nl + 2 * (g * 32 + lane)])
            pc = (c + _BN - 1) // _BN * _BN
            ne = (c + bw - 1) // bw  # entries: bw routes each
            u1 = ne * _CU1 - select_((ne > 0) & (c - (ne - 1) * bw <= t256), Int32(_CU1 // 2), Int32(0))
            rc, qc, uc = pc, ne, u1
            for o in range_constexpr(5):
                a = _shfl_up(rc, Int32(1 << o))
                b = _shfl_up(qc, Int32(1 << o))
                d = _shfl_up(uc, Int32(1 << o))
                if lane >= (1 << o):
                    rc = rc + a
                    qc = qc + b
                    uc = uc + d
            cs.append(c)
            nes.append(ne)
            r_offs.append(tr + rc - pc)
            q_offs.append(tq + qc - ne)
            tr = tr + _shfl_idx(Int32(-1), rc, Int32(31))
            tq = tq + _shfl_idx(Int32(-1), qc, Int32(31))
            tu = tu + _shfl_idx(Int32(-1), uc, Int32(31))
        # Lane 8 r + s: slot s of the CTA's token r.
        slot = lane % _TOPK
        t = bidx * _NG_TOKENS + lane // _TOPK
        mine = (lane < _TOPK * _NG_TOKENS) & (t < n_tok)
        e = Int32(-1)
        if mine:
            e = _local_slot(smap, n_map, own)
        local = e >= 0
        es = select_(local, e, Int32(0))
        p = hist[nl + es] + _rank_eq(e)  # the route's place among its expert's routes
        if const_expr(nl > _LOCAL):
            local = local & (p >= hist[2 * nl + 2 * es]) & (p < hist[2 * nl + 2 * es + 1])
            p = p - hist[2 * nl + 2 * es]
        off = _pick(r_offs, es)
        pos = Int32(-1)
        if local:
            pos = off + p
        if mine:
            mPair[t * _TOPK + slot] = pos
            if (shard > 0) & local:  # pushed Y: the route's row in its token's owner's receive rows
                mDst[pos] = mPeers[t // shard] + Int64(t % shard * _TOPK + slot) * (_D * 2)
        if lane < _TOPK * _NG_TOKENS:
            route_rows[slot, lane // _TOPK] = pos
        # Unit table at chunks[_UT * max_chunks]: 16 bytes (unit, expert, first row, routes) per cluster unit, GEMM1
        # units, then GEMM2, each in _g2key order. unit = chunk << 8 | GEMM2 << 7 | 256 rows << 6 | the tile pair.
        n1 = tu
        nt2 = Int32(0)  # K-split candidates
        nf2s, kl2s, ul2s = [], [], []
        for g in range_constexpr(nl // 32):
            c, ne = cs[g], nes[g]
            nf2 = cutlass.max(ne - 1, Int32(0))  # the slot's full chunks: all but its last
            nf2s.append(nf2)
            kl2s.append(_g2key(c - nf2 * bw, bw))  # its last chunk's class and GEMM2 units
            ul2s.append(select_(ne > 0, select_(c - nf2 * bw <= t256, Int32(_CU2 // 2), Int32(_CU2)), Int32(0)))
            nt2 = nt2 + select_((ne > 0) & (c - nf2 * bw <= 8), Int32(_CU2 // 2), Int32(0))
        for o in (16, 8, 4, 2, 1):
            nt2 = nt2 + arch.shuffle_sync_bfly(nt2, offset=o)
        utab = _addr(mChunks) + Int64(max_chunks) * (_UT * 4)
        gdim, _, _ = arch.grid_dim()
        for qq in cutlass.range(bidx, tq, gdim, unroll=1):
            ee = Int32(0)
            for g in range_constexpr(nl // 32):
                ee = ee + _count_le(q_offs[g] + nes[g], qq)
            k = qq - _pick(q_offs, ee)
            rq = cutlass.min(bw, _pick(cs, ee) - k * bw)
            r0q = _pick(r_offs, ee) + k * bw
            nu = select_(rq <= t256, Int32(_CU1 // 2), Int32(_CU1))
            ent = (qq << 8) | select_(rq <= t256, Int32(0x40), Int32(0))
            # GEMM2 order = GEMM1 order (longer classes first), so a long GEMM2 chunk's inputs are done early
            kq = _g2key(rq, bw)
            kmax = _g2key(Int32(bw), bw)
            ct = Int32(0)
            for g in range_constexpr(nl // 32):
                q_off, nf2, kl2 = q_offs[g], nf2s[g], kl2s[g]
                ct = ct + select_(
                    kmax > kq, nf2,
                    select_(kmax == kq, cutlass.min(cutlass.max(qq - q_off, Int32(0)), nf2), Int32(0))) * _CU2
                ct = ct + select_((kl2 > kq) | ((kl2 == kq) & (q_off + nes[g] - 1 < qq)), ul2s[g], Int32(0))
            for o in (16, 8, 4, 2, 1):
                ct = ct + arch.shuffle_sync_bfly(ct, offset=o)
            if lane < nu:
                _st_v4(utab + Int64(2 * ct + lane) * 16, ent | lane, ee, r0q, rq)
            if lane < nu // 2:
                _st_v4(utab + Int64(n1 + ct + lane) * 16, ent | 0x80 | lane, ee, r0q, rq)
        if bidx == 0:
            for g in range_constexpr(nl // 32):
                for k in cutlass.range(nes[g], unroll=1):
                    mChunks[q_offs[g] + k] = g * 32 + lane
                    mChunks[max_chunks + q_offs[g] + k] = r_offs[g] + k * bw
                    mChunks[2 * max_chunks + q_offs[g] + k] = cutlass.min(bw, cs[g] - k * bw)
            if lane == 31:
                mMeta[_M_NQ] = tq
                mMeta[_M_NR] = tr
                mMeta[_M_NEXT] = 0
                mMeta[_M_NU] = tu + tu // 2
                mMeta[_M_NT2] = nt2
    if bidx == 0:
        # GEMM1 units done per chunk, then GEMM2 Y tiles done per 128-row block of route rows (the combine's flags)
        for q in cutlass.range(tidx, 2 * max_chunks, _NG_THREADS, unroll=1):
            mMeta[_M_CNT + q] = 0
    arch.barrier()
    if const_expr(pull):
        _mbar_wait(xbar, Int32(0))
    for r in range_constexpr(_NG_TOKENS):
        for s in range_constexpr(_TOPK):
            row = route_rows[s, r]
            if row >= 0:
                if const_expr(pull):
                    xa = _addr(mXg) + Int64(row) * (_D * 2) + Int64(tidx) * 16
                    _st_v4(xa, *_lds128(xrow + r * (_D * 2) + tidx * 16))
                    _st_v4(xa + 2048 * 2, *_lds128(xrow + r * (_D * 2) + 2048 * 2 + tidx * 16))
                else:
                    cute.copy(atom, xs[r], thr.partition_D(mXg[row, None]))
    arch.fence_proxy("async.global")  # xg is the GEMM's TMA source


@cute.jit
def _count_launch(
        mIds: cute.Tensor, mMap: cute.Tensor, mCnt: cute.Tensor, blk_tokens: Int32, mBal: cute.Tensor,
        mRep: cute.Tensor, mWin: cute.Tensor, rank: Int32, stream, nl: Constexpr):
    _count_kernel(mIds, mMap, mCnt, blk_tokens, mBal, mRep, mWin, rank, nl).launch(
        grid=(1, 1, 1), block=(_CT_THREADS, 1, 1), stream=stream, use_pdl=True)


@cute.jit
def _gather_launch(
        mX: cute.Tensor, mIds: cute.Tensor, mMap: cute.Tensor, mCnt: cute.Tensor, mPair: cute.Tensor,
        mMeta: cute.Tensor, mChunks: cute.Tensor, mXg: cute.Tensor, mDst: cute.Tensor, mPeers: cute.Tensor,
        mXp: cute.Tensor, mWin: cute.Tensor, max_chunks: Int32, blk_tokens: Int32, shard: Int32, n_ctas: Int32,
        mRep: cute.Tensor, rank: Int32, stream, bw: Constexpr, counted: Constexpr, pull: Constexpr, nl: Constexpr):
    # 4 CTAs per SM: 64 registers.
    _gather_kernel(mX, mIds, mMap, mCnt, mPair, mMeta, mChunks, mXg, mDst, mPeers, mXp, mWin, max_chunks, blk_tokens,
                   shard, mRep, rank, bw, counted, pull, nl).launch(
        grid=(n_ctas, 1, 1), block=(_NG_THREADS, 1, 1), min_blocks_per_mp=4, stream=stream, use_pdl=True)


# gemm: GEMM1 and GEMM2 units on persistent 2-CTA clusters.


def _tiled_mma(n):
    return sm90_utils.make_trivial_tiled_mma(
        BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K, Float32, (2, 1, 1), (64, n),
        warpgroup.OperandSource.RMEM)


def _load_wblock(dst, wq, ws, blk, bar):
    """One weight stage: the codes and scales of the 16-row blocks from blk, into dst on barrier bar."""
    _bulk_g2s_ef(dst, wq + blk * _UNIT_BYTES, Int32(_W_STAGE), bar)
    _bulk_g2s_ef(dst + _W_STAGE, ws + blk * _UNIT_SBYTES, Int32(_S_STAGE), bar)


def _lds_block(base, rb, lane, g):
    """A lane's code words and scale words of 16-row block rb in the weight stage at base."""
    return _lds128(base + rb * _UNIT_BYTES + lane * 16), _lds64(base + _W_STAGE + rb * _UNIT_SBYTES + g * 8)


def _dequant_kblock(a32, w, sv, mul):
    """a32 (an A fragment as Uint32) from a k-block's code words w and scale words sv."""
    for ks in range(4):
        regs = _dequant(w[ks], sv[ks // 2], mul, ks % 2 == 1)
        for r in range(4):
            a32[r + 4 * ks] = Uint32(regs[r])


def _wgmma_kblock(tiled_mma, acc, tCrA, tCrB, stage):
    """acc += A x B (stage) over a k-block as one commit group, leaving one group in flight."""
    warpgroup.fence()
    for ks in range(4):
        cute.gemm(tiled_mma, acc, tCrA[(None, None, ks)], tCrB[(None, None, ks, stage)], acc)
    warpgroup.commit_group()
    warpgroup.wait_group(1)


@cute.kernel
def _gemm_kernel(
        atom_xg: cute.CopyAtom, tXg: cute.Tensor, atom_in: cute.CopyAtom, tIn: cute.Tensor, atom_xg2: cute.CopyAtom,
        tXg2: cute.Tensor, atom_in2: cute.CopyAtom, tIn2: cute.Tensor, mXg: cute.Tensor, mW13q: cute.Tensor,
        mW13s: cute.Tensor, mW2q: cute.Tensor, mW2s: cute.Tensor, mGs13: cute.Tensor, mGs2: cute.Tensor,
        mInter: cute.Tensor, mY: cute.Tensor, mMeta: cute.Tensor, mChunks: cute.Tensor, mDst: cute.Tensor,
        mFlags: cute.Tensor, max_chunks: Int32, sB_layout_staged: cute.ComposedLayout,
        sBw_layout_staged: cute.ComposedLayout, atom_ys: cute.CopyAtom, tYs: cute.Tensor, atom_is: cute.CopyAtom,
        tIs: cute.Tensor, sE_layout: cute.ComposedLayout, storage_cls: Constexpr, widths: Constexpr, push: Constexpr,
        lean: Constexpr):
    """lean (narrow, no push): tiny units take scale pairs from the warp's slot, counted by the copy warp."""
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    warp = arch.make_warp_uniform(arch.warp_idx())
    lane = arch.lane_idx()
    cta_rank = arch.make_warp_uniform(arch.block_idx_in_cluster())
    if warp == 0:
        cpasync.prefetch_descriptor(atom_xg)
        cpasync.prefetch_descriptor(atom_in)
        cpasync.prefetch_descriptor(atom_xg2)
        cpasync.prefetch_descriptor(atom_in2)

    smem = cutlass.memory.SmemAllocator()
    storage = smem.allocate(storage_cls)
    sB = storage.sB.get_tensor(sB_layout_staged.outer, swizzle=sB_layout_staged.inner)
    sBw = storage.sB.get_tensor(sBw_layout_staged.outer, swizzle=sBw_layout_staged.inner)  # stage j = stages 2j, 2j + 1
    sW_base = storage.sW.data_ptr().toint()
    sB_base = storage.sB.data_ptr().toint()
    if tidx == 0:
        for i in range_constexpr(_UQ):
            arch.mbarrier_init(storage.ubar.data_ptr() + i, 1)
            arch.mbarrier_init(storage.ibar.data_ptr() + i, 1)
        arch.mbarrier_init(storage.kbar.data_ptr(), 1)
        arch.mbarrier_init_fence()
    ubar = storage.ubar.data_ptr().toint()
    ibar = storage.ibar.data_ptr().toint()
    uinf = storage.uinf.data_ptr().toint()
    ucu = storage.ucu.data_ptr().toint()
    kbar = storage.kbar.data_ptr().toint()
    pipe = pipeline.PipelineTmaAsync.create(
        barrier_storage=storage.mbar.data_ptr(), num_stages=_PX,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _CLUSTER * 8),
        tx_count=_BN * _BK * 2 + _W_STAGE + _S_STAGE, cta_layout_vmnk=cute.make_layout((1, _CLUSTER, 1, 1)),
        defer_sync=True)
    pipeline.pipeline_init_arrive(cluster_shape_mn=(_CLUSTER, 1), is_relaxed=True)
    arch.griddepcontrol_wait()  # the gather's chunk table and xg
    arch.griddepcontrol_launch_dependents()  # the combine may launch; it waits for this kernel
    pipeline.pipeline_init_wait(cluster_shape_mn=(_CLUSTER, 1))
    meta = _addr(mMeta)
    chunks = _addr(mChunks)
    n_cu = _ldg_cg_i32(meta + _M_NU * 4)
    n_sp = Int32(0)  # K-split: the last n_sp cluster units (tiny GEMM2) run as two K-split halves each
    if const_expr(widths[-1] <= _BN):
        gdim_k, _, _ = arch.grid_dim()
        n_sp = cutlass.min(_ldg_cg_i32(meta + _M_NT2 * 4), gdim_k // _CLUSTER)
    utab = chunks + Int64(max_chunks) * (_UT * 4)

    if warp < 4:
        arch.warpgroup_reg_dealloc(40)
        if warp == 2:
            sE = storage.sE.get_tensor(sE_layout.outer, swizzle=sE_layout.inner)
            ys, yg = cpasync.tma_partition(
                atom_ys, 0, cute.make_layout(1), cute.group_modes(sE, 0, 2),
                cute.group_modes(cute.local_tile(tYs, (8, 64), (None, None)), 0, 2))
            is_, ig = cpasync.tma_partition(
                atom_is, 0, cute.make_layout(1), cute.group_modes(sE, 0, 2),
                cute.group_modes(cute.local_tile(tIs, (8, 64), (None, None)), 0, 2))
            _copy_out(storage.edsc.data_ptr().toint(), atom_ys, ys, yg, atom_is, is_, ig, meta, lane,
                      storage.sE.data_ptr().toint(), mDst, mFlags, push)
        if warp == 0:
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, _PX)
            seq = Int32(0)
            n_cl = arch.grid_dim()[0] // _CLUSTER
            cu = bidx // _CLUSTER  # the first wave without the counter: cluster c takes unit c, the rest after it
            while cu < n_cu + n_sp:
                cuk = cu  # K-split: position cu >= n_cu - n_sp is half cs % 2 of table entry n_cu - n_sp + cs // 2
                cs = cu - (n_cu - n_sp)
                cu = select_(cs >= 0, n_cu - n_sp + (cs >> 1), cu)
                ent, e, r0, nrows_p = _ldg_cg_v4(utab + Int64(cu) * 16)
                cu = cuk
                ent = select_(cs >= 0, (ent & -64) | 0x20 | ((ent & 0x3F) * 2 + (cs & 1)), ent)
                ksp = (ent & 0xA0) == 0xA0  # a K-split half: both CTAs on CTA tile ent & 0x1F
                g2 = (ent & 0x80) != 0
                q = ent >> 8
                tile = select_(ksp, ent & 0x1F, (ent & 0x3F) * _CLUSTER + cta_rank)
                _unit_post(ibar + (seq % _UQ) * 8, uinf + (seq % _UQ) * 16, lane, ent, e, r0, nrows_p)
                if g2:  # the activations are the entry's GEMM1 output: wait until all of its units are counted
                    while _ld_acquire(meta + Int64(_M_CNT + q) * 4) < _T1:
                        _nanosleep(Int32(128))
                    arch.fence_proxy("async.global")
                units = _W13_UNITS
                wq = _addr(mW13q)
                ws = _addr(mW13s)
                if g2:
                    units = _W2_UNITS
                    wq = _addr(mW2q)
                    ws = _addr(mW2s)
                blk0 = Int64(e) * _KB * units + tile * _HB
                if nrows_p <= 8:
                    act = _addr(mXg)
                    if g2:
                        act = _addr(mInter)
                    kp0 = select_(ksp, cta_rank * (_KB // 4), Int32(0))
                    for kpi in cutlass.range(select_(ksp, Int32(_KB // 4), Int32(_KB // 2)), unroll=1):
                        kp = kp0 + kpi
                        pipe.sync_object_empty.wait(state.index, state.phase)
                        bar = pipe.producer_get_barrier(state).toint()
                        xs = sB_base + state.index * (_BN * _BK * 2)
                        if lane == 0:
                            _arrive_expect_tx(bar, Int32(4 * (_W_STAGE + _S_STAGE)) + nrows_p * (2 * _BK * 2))
                            blk = blk0 + Int64(tile * _HB) + Int64(2 * kp) * units  # tile 2 tile, k-block 2 kp
                            for hb in range_constexpr(4):  # tile 2 tile + hb // 2, k-block 2 kp + hb % 2
                                dst = sW_base + state.index * (_W_STAGE + _S_STAGE)
                                if const_expr(hb > 0):
                                    dst = xs + _XT + (hb - 1) * (_W_STAGE + _S_STAGE)
                                _load_wblock(dst, wq, ws, blk + Int64((hb // 2) * _HB) + Int64(hb % 2) * units, bar)
                        if lane < nrows_p:
                            _bulk_g2s(xs + lane * _XS, act + (Int64(r0 + lane) * _D + 2 * kp * _BK) * 2,
                                      Int32(2 * _BK * 2), bar)
                        state.advance()
                elif nrows_p <= _T2:
                    # Two-tile unit: route rows, tile 2 tile's k-block in the weight stage, 2 tile + 1's at _XW2.
                    sB2 = cute.group_modes(cute.local_tile(sB, (_T2, _BK, _PX), (0, 0, 0)), 0, 2)
                    tBsB1, tBgB1 = cpasync.tma_partition(
                        atom_xg2, cta_rank, cute.make_layout(_CLUSTER), sB2,
                        cute.group_modes(cute.local_tile(tXg2, (_T2, _BK), (r0 // _T2, None)), 0, 2))
                    tBsB2, tBgB2 = cpasync.tma_partition(
                        atom_in2, cta_rank, cute.make_layout(_CLUSTER), sB2,
                        cute.group_modes(cute.local_tile(tIn2, (_T2, _BK), (r0 // _T2, None)), 0, 2))
                    for kb in cutlass.range(_KB, unroll=1):
                        pipe.sync_object_empty.wait(state.index, state.phase)  # producer_acquire with this stage's bytes
                        pipe.sync_object_full.arrive_and_expect_tx(state.index, _XW2 + 2 * (_W_STAGE + _S_STAGE))
                        bar = pipe.producer_get_barrier(state)
                        if lane == 0:
                            blk = blk0 + Int64(tile * _HB) + Int64(kb) * units  # tile 2 tile; 2 tile + 1 at + _HB
                            dst = sW_base + state.index * (_W_STAGE + _S_STAGE)
                            xt = sB_base + state.index * (_BN * _BK * 2) + _XW2
                            _load_wblock(dst, wq, ws, blk, bar.toint())
                            _load_wblock(xt, wq, ws, blk + _HB, bar.toint())
                        if g2:
                            cute.copy(atom_in2, tBgB2[(None, kb)], tBsB2[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _CLUSTER) - 1))
                        else:
                            cute.copy(atom_xg2, tBgB1[(None, kb)], tBsB1[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _CLUSTER) - 1))
                        state.advance()
                else:
                    wide = Int32(0)  # 128 or 256 routes: a wide unit's k-blocks take two stages
                    if const_expr(widths[-1] > _BN):
                        wide = (nrows_p + _BN - 1) // _BN - 1
                    tBsB1, tBgB1 = cpasync.tma_partition(
                        atom_xg, cta_rank, cute.make_layout(_CLUSTER), cute.group_modes(sB, 0, 2),
                        cute.group_modes(cute.local_tile(tXg, (_BN, _BK), (None, None)), 0, 2))
                    tBsB2, tBgB2 = cpasync.tma_partition(
                        atom_in, cta_rank, cute.make_layout(_CLUSTER), cute.group_modes(sB, 0, 2),
                        cute.group_modes(cute.local_tile(tIn, (_BN, _BK), (None, None)), 0, 2))
                    # A wide unit's k-block takes two stages: weights on the even one (the odd one's weight bytes
                    # completed without a copy), route rows r0.. and r0 + 128..
                    for i in cutlass.range(_KB * (wide + 1), unroll=1):
                        kb = i >> wide
                        rt = r0 // _BN + (i & wide)
                        pipe.producer_acquire(state)
                        bar = pipe.producer_get_barrier(state)
                        if lane == 0:
                            if (i & wide) == 0:  # the k-block's weights, on its even stage only
                                blk = blk0 + Int64(kb) * units
                                dst = sW_base + state.index * (_W_STAGE + _S_STAGE)
                                _load_wblock(dst, wq, ws, blk, bar.toint())
                            else:
                                _complete_tx(bar.toint(), Int32(_W_STAGE + _S_STAGE))
                        if g2:
                            cute.copy(atom_in, tBgB2[(None, rt, kb)], tBsB2[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _CLUSTER) - 1))
                        else:
                            cute.copy(atom_xg, tBgB1[(None, rt, kb)], tBsB1[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _CLUSTER) - 1))
                        pipe.producer_commit(state)
                        state.advance()
                seq = seq + 1
                # the counter's handoff ring counts from the second unit on
                cu = n_cl + _unit_next(cta_rank, lane, meta + _M_NEXT * 4, ubar + ((seq - 1) % _UQ) * 8,
                                       ucu + ((seq - 1) % _UQ) * 4, ((seq - 1) // _UQ) % 2)
            _unit_post(ibar + (seq % _UQ) * 8, uinf + (seq % _UQ) * 16, lane, Int32(-1), Int32(0), Int32(0), Int32(0))
            pipe.producer_tail(state)
    else:
        arch.warpgroup_reg_alloc(232)
        cpipe = dataclasses.replace(
            pipe, is_signaling_thread=_opaque_i32(lane & 0x1E) == 0, consumer_mask=_opaque_i32(lane & 1))
        rb = warp - 4  # the warp's 16-row block of the CTA unit
        kcount = Int32(0)  # stages this CTA's consumers have taken so far (a multiple of 64)
        nks = Int32(0)  # K-split halves taken so far (rank 0's barrier phase)
        seq = Int32(0)
        ent = _unit_take(ibar + (seq % _UQ) * 8, uinf + (seq % _UQ) * 16, (seq // _UQ) % 2)
        while ent >= 0:
            g2 = (ent & 0x80) != 0
            q = ent >> 8
            ksp = select_((ent & 0xA0) == 0xA0, Int32(1), Int32(0))
            tile = select_(ksp != 0, ent & 0x1F, (ent & 0x3F) * _CLUSTER + cta_rank)
            tgo = tile + select_((ent & 0x40) != 0, tile + 0x20000, Int32(0))  # a two-tile unit's 2 tiles
            info = _lds128(uinf + (seq % _UQ) * 16)
            e, r0, nrows = info[1], info[2], info[3]
            if nrows <= 8:
                _consume_tiny(cpipe, kcount, sB_base, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2, mInter, mY,
                              mDst, push, ksp, cta_rank, kbar, nks, lean)
            else:
                _consume_routes(cpipe, sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2, mInter,
                                mY, mDst, push, widths, widths[-1] <= _BN)
            if const_expr(widths[-1] > _BN):
                kcount = kcount + select_(nrows <= 8, Int32(_KB // 2) >> ksp, _KB * ((nrows + _BN - 1) // _BN))
            else:
                kcount = kcount + select_(nrows <= 8, Int32(_KB // 2) >> ksp, Int32(_KB))
            if nrows <= 8:
                # GEMM1's inter rows are GEMM2's TMA source, GEMM2's Y rows the combine's bulk copies'
                arch.fence_proxy("async.global")
                if const_expr(not lean):
                    arch.barrier(barrier_id=1, number_of_threads=256)
                    if (tidx == 128) & ((ksp == 0) | (cta_rank == 0)):  # K-split: rank 0 stores the rows
                        if not g2:  # a 256-row unit counts for two CTA units
                            _red_release_add(meta + Int64(_M_CNT + q) * 4, Int32(2))
                        else:  # Y done: the same count on the chunk's 128-row block
                            _red_release_add(meta + Int64(_M_CNT + max_chunks + r0 // 128) * 4, Int32(2))
                else:  # the copy warp counts it (0 rows to store; two CTA units)
                    arch.barrier(barrier_id=_EB_FREE, number_of_threads=_EB_THREADS)
                    if tidx == 128:
                        _sts_v4(storage.edsc.data_ptr().toint(), r0, Int32(0), tile + select_(g2, Int32(0x30000), Int32(
                            0x20000)), select_((ksp == 0) | (cta_rank == 0), select_(g2, max_chunks + r0 // 128, q), Int32(-1)))
                    arch.barrier_arrive(barrier_id=_EB_FULL, number_of_threads=_EB_THREADS)
            else:
                if tidx == 128:
                    _sts_v4(storage.edsc.data_ptr().toint(), r0, nrows,
                            tgo + select_(g2, Int32(0x10000), Int32(0)), select_(g2, max_chunks + r0 // 128, q))
                arch.barrier_arrive(barrier_id=_EB_FULL, number_of_threads=_EB_THREADS)
            nks = nks + ksp
            seq = seq + 1
            ent = _unit_take(ibar + (seq % _UQ) * 8, uinf + (seq % _UQ) * 16, (seq // _UQ) % 2)
        if const_expr(push):  # Y rows stored directly, fenced before the copy warp counts the CTA
            _fence_sys()
        arch.barrier(barrier_id=_EB_FREE, number_of_threads=_EB_THREADS)
        if tidx == 128:  # no more tiles: the copy warp waits for its stores and exits
            _sts_v4(storage.edsc.data_ptr().toint(), Int32(0), Int32(-1), Int32(0), Int32(-1))
        arch.barrier_arrive(barrier_id=_EB_FULL, number_of_threads=_EB_THREADS)


def _y2(acc, i, gs):
    """GEMM2's bf16x2 of accumulator registers i, i + 1: Y in Marlin's rounding (_marlin_scale of each)."""
    y0, y1 = _rn_pair(acc[i], acc[i + 1])
    return _pack_bf16x2(_fmul(y0, gs), _fmul(y1, gs))


def _marlin_out2(a, b, gs):
    """_marlin_scale of a and of b rounded to BF16, as FP32: two elements of Marlin's BF16 output."""
    x, y = _rn_pair(a, b)
    return _rn_pair(_fmul(x, gs), _fmul(y, gs))


def _h2(acc, i, gs):
    """GEMM1's bf16x2 of silu(gate) * up from accumulator registers i .. i + 3."""
    g0, g1 = _marlin_out2(acc[i], acc[i + 1], gs)
    u0, u1 = _marlin_out2(acc[i + 2], acc[i + 3], gs)
    return _pack_bf16x2(_silu_mul(g0, u0), _silu_mul(g1, u1))


def _wait_words(pipe, read, sW_base, rb, lane, g):
    """Wait for stage read, then the lane's code and scale words there: (stage, w0, w1, w2, w3, s0, s1)."""
    pipe.consumer_wait(read)
    sb = read.index
    w, sv = _lds_block(sW_base + sb * (_W_STAGE + _S_STAGE), rb, lane, g)
    return (sb, *w, *sv)


@cute.jit
def _consume_routes(
        pipe, sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2, mInter, mY, mDst, push, widths,
        PF):
    """_consume_unit at the narrowest wgmma N in widths that holds the entry's routes (PF: the narrow build)."""
    if const_expr(len(widths) == 1):
        _consume_unit(pipe, _tiled_mma(widths[0]), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13,
                      mGs2, mInter, mY, mDst, push, widths[0], PF)
    else:
        if nrows <= widths[0]:
            _consume_unit(pipe, _tiled_mma(widths[0]), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile,
                          mGs13, mGs2, mInter, mY, mDst, push, widths[0], PF)
        else:
            _consume_routes(pipe, sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2, mInter, mY,
                            mDst, push, widths[1:], PF)


@cute.jit
def _consume_unit(
        pipe, tiled_mma, sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2, mInter, mY, mDst,
        push, NV, PF):
    """One CTA unit (wgmma N = NV); pipeline states from kcount (units start on stage 0), so none crosses a branch."""
    wide = const_expr(NV > _BN)
    T2 = const_expr(NV <= _T2)  # a two-tile unit (NV 16, 32 and 64)
    wg = rb // 4
    g = lane // 4
    t4 = lane % 4
    thr_mma = tiled_mma.get_slice(wg * 128)
    if const_expr(wide):
        sB_n = cute.local_tile(sBw, (NV, _BK, _PX // 2), (0, 0, 0))  # the pair's first NV activation rows
    else:
        sB_n = cute.local_tile(sB, (NV, _BK, _PX), (0, 0, 0))  # the tile's first NV activation rows
    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_n))
    a_shape = thr_mma.partition_shape_A((_BM, _BK))
    tCrA = [tiled_mma.make_fragment_A(a_shape), tiled_mma.make_fragment_A(a_shape)]
    a32 = [cute.recast_tensor(tCrA[0], Uint32), cute.recast_tensor(tCrA[1], Uint32)]
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((_BM, NV)), Float32)
    acc.fill(0.0)
    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
    read = pipeline.PipelineState(_PX, kcount, kcount % _PX, (kcount // _PX) % 2)
    rel = pipeline.PipelineState(_PX, kcount, kcount % _PX, (kcount // _PX) % 2)
    mul = Int32(16)
    if const_expr(T2):
        # Two-tile unit (NV <= 64): one commit group per tile and k-block, so each dequant hides under the other's.
        acc1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((_BM, NV)), Float32)
        acc1.fill(0.0)
        sB_base = sW_base - _PX * (_BN * _BK * 2)  # Storage.sB: the activation stages, right before sW
        # k-block 2 kg + j reads stage gb + j (gb = 2 kg % 8, phase ph). The last pair (stages 6, 7) is peeled.
        ph = (kcount // _PX) % 2
        gb = Int32(0)
        pipe.consumer_wait(pipeline.PipelineState(_PX, kcount, 0, ph))
        w, sv = _lds_block(sW_base, rb, lane, g)
        x, xv = _lds_block(sB_base + _XW2, rb, lane, g)
        for kg in cutlass.range(_KB // 2 - 1, unroll=1):
            gbn = (gb + 2) & 7
            phn = ph ^ ((gb + 2) >> 3)
            for j in range_constexpr(2):
                _dequant_kblock(a32[0], w, sv, mul)
                # Its wait retires tile 2 tile + 1's previous group: A1 and the previous stage are free.
                _wgmma_kblock(tiled_mma, acc, tCrA[0], tCrB, gb + j)
                if const_expr(j == 1):
                    pipe.consumer_release(pipeline.PipelineState(_PX, kcount, gb, ph))
                if const_expr(j == 0):
                    if kg > 0:  # the previous pair's last stage
                        pipe.consumer_release(pipeline.PipelineState(_PX, kcount, (gb + 7) & 7, ph))
                _dequant_kblock(a32[1], x, xv, mul)
                nxt = pipeline.PipelineState(_PX, kcount, gb + 1, ph)
                if const_expr(j == 1):
                    nxt = pipeline.PipelineState(_PX, kcount, gbn, phn)
                pipe.consumer_wait(nxt)
                st = sW_base + nxt.index * (_W_STAGE + _S_STAGE)
                xt = sB_base + nxt.index * (_BN * _BK * 2) + _XW2
                w, sv = _lds_block(st, rb, lane, g)
                x, xv = _lds_block(xt, rb, lane, g)
                _wgmma_kblock(tiled_mma, acc1, tCrA[1], tCrB, gb + j)
            gb = gbn
            ph = phn
        for j in range_constexpr(2):  # the last pair: stages 6, 7, phase ph
            _dequant_kblock(a32[0], w, sv, mul)
            _wgmma_kblock(tiled_mma, acc, tCrA[0], tCrB, 6 + j)
            pipe.consumer_release(pipeline.PipelineState(_PX, kcount, 5 + j, ph))
            _dequant_kblock(a32[1], x, xv, mul)
            if const_expr(j < 1):
                pipe.consumer_wait(pipeline.PipelineState(_PX, kcount, 7, ph))
                st = sW_base + 7 * (_W_STAGE + _S_STAGE)
                xt = sB_base + 7 * (_BN * _BK * 2) + _XW2
                w, sv = _lds_block(st, rb, lane, g)
                x, xv = _lds_block(xt, rb, lane, g)
            _wgmma_kblock(tiled_mma, acc1, tCrA[1], tCrB, 6 + j)
        warpgroup.wait_group(0)
        pipe.consumer_release(pipeline.PipelineState(_PX, kcount, 7, ph))
    elif const_expr(PF and not wide):
        # Narrow build: the next k-block's wait and loads precede this wgmma; the last two k-blocks are peeled.
        sb, w0, w1, w2, w3, s0, s1 = _wait_words(pipe, read, sW_base, rb, lane, g)
        for kb2 in cutlass.range(_KB // 2 - 1, unroll=1):
            for h in range_constexpr(2):
                _dequant_kblock(a32[h], (w0, w1, w2, w3), (s0, s1), mul)
                sbc = sb
                read.advance()
                sb, w0, w1, w2, w3, s0, s1 = _wait_words(pipe, read, sW_base, rb, lane, g)
                _wgmma_kblock(tiled_mma, acc, tCrA[h], tCrB, sbc)
                if kb2 > 0 or h == 1:
                    pipe.consumer_release(rel)
                    rel.advance()
        for h in range_constexpr(2):
            _dequant_kblock(a32[h], (w0, w1, w2, w3), (s0, s1), mul)
            sbc = sb
            if const_expr(h == 0):
                read.advance()
                sb, w0, w1, w2, w3, s0, s1 = _wait_words(pipe, read, sW_base, rb, lane, g)
            _wgmma_kblock(tiled_mma, acc, tCrA[h], tCrB, sbc)
            pipe.consumer_release(rel)
            rel.advance()
        warpgroup.wait_group(0)
        pipe.consumer_release(rel)
    else:
        for kb2 in cutlass.range(_KB // 2, unroll=1):
            for h in range_constexpr(2):
                pipe.consumer_wait(read)
                s = read.index
                sb = s
                if const_expr(wide):
                    sb = s // 2
                    read.advance()
                    pipe.consumer_wait(read)
                w, sv = _lds_block(sW_base + s * (_W_STAGE + _S_STAGE), rb, lane, g)
                _dequant_kblock(a32[h], w, sv, mul)
                _wgmma_kblock(tiled_mma, acc, tCrA[h], tCrB, sb)
                if kb2 > 0 or h == 1:
                    pipe.consumer_release(rel)
                    rel.advance()
                    if const_expr(wide):
                        pipe.consumer_release(rel)
                        rel.advance()
                read.advance()
        warpgroup.wait_group(0)
        pipe.consumer_release(rel)
        if const_expr(wide):
            rel.advance()
            pipe.consumer_release(rel)
    # acc[4j + 2hh + c]: row g + 8hh, route r0 + 8j + 2 t4 + c. q is lane ^ 4's p; a prmt picks even g's route 2 t4 at
    # rows (g, g + 1), odd g's 2 t4 + 1 at (g - 1, g). In a box, route 8j + w is row w, chunk c at c ^ w (swizzle).
    stg = sW_base + (_PX * (_W_STAGE + _S_STAGE) + 1023) // 1024 * 1024  # Storage.sE
    odd = g % 2
    sel = select_(odd == 1, Int32(0x3276), Int32(0x5410))  # odd: (q.hi, p.hi); even: (p.lo, q.lo)
    w = 2 * t4 + odd
    if g2:
        gs = mGs2[e]
        JS = const_expr(min(NV // 8, _EBOX // 2))  # 8-route blocks staged; at N = 256 the last one is stored here
        ps = [_y2(acc, 4 * j + 2 * hh, gs) for j in range(JS) for hh in range(2)]  # (j, hh): row g + 8hh, routes 8j..
        ws = []  # the directly stored blocks: one row pair per lane
        for j in range_constexpr(JS, NV // 8):
            for hh in range_constexpr(2):
                p = _y2(acc, 4 * j + 2 * hh, gs)
                q = arch.shuffle_sync_bfly(p, 4)
                ws.append(_prmt(p, q, sel))
        # box 2j + rb // 4: routes 8j.., features 64 (rb // 4)..; STSM.x4 lane 8m + i: route i of block m's box row.
        mi = lane // 8
        ri = lane % 8
        so = stg + (rb // 4) * 1024 + (mi // 2) * 2048 + ri * 128 + (((rb % 4) * 2 + mi % 2) ^ ri) * 16
        ps1 = []  # a two-tile unit's second tile, as ps
        if const_expr(T2):
            ps1 = [_y2(acc1, 4 * j + 2 * hh, gs) for j in range(JS) for hh in range(2)]
        arch.barrier(barrier_id=_EB_FREE, number_of_threads=_EB_THREADS)
        for j in range_constexpr(0, JS - 1, 2):
            _stsm4t(so + j * 2048, ps[2 * j], ps[2 * j + 1], ps[2 * j + 2], ps[2 * j + 3])
        if const_expr(JS % 2 == 1):
            _stsm2t(so + (JS - 1) * 2048, ps[2 * JS - 2], ps[2 * JS - 1])
        if const_expr(T2):
            for j in range_constexpr(0, JS - 1, 2):
                _stsm4t(so + _EB2 * 1024 + j * 2048, ps1[2 * j], ps1[2 * j + 1], ps1[2 * j + 2], ps1[2 * j + 3])
        _fence_proxy_async()
        if const_expr(NV // 8 > JS):
            ya = _addr(mY) + (Int64(r0 + 2 * t4 + odd) * _D + (tile * _HB + rb) * 16 + g - odd) * 2
            if const_expr(push):  # the one block (NV 256) goes to its rows' owners: base its 8 j _D offset away
                ya = _ldcg_i64(_addr(mDst) + Int64(r0 + 8 * JS + 2 * t4 + odd) * 8) + Int64(
                    (tile * _HB + rb) * 16 + g - odd - 8 * JS * _D) * 2
            for j in range_constexpr(JS, NV // 8):
                for hh in range_constexpr(2):
                    if 8 * j + 2 * t4 + odd < nrows:
                        _st_b32(ya + Int64(8 * j * _D + 8 * hh) * 2, ws[2 * (j - JS) + hh])
            arch.fence_proxy("async.global")  # before the copy warp counts them for the combine's bulk copies
    else:
        gs = mGs13[e]
        ws = [_h2(acc, 4 * j, gs) for j in range(NV // 8)]
        # box j: routes 8j.., the CTA's 64 features; STSM.x4 lane 8m + i: route i of block j + m's box row.
        mi = lane // 8
        ri = lane % 8
        so = stg + mi * 1024 + ri * 128 + (rb ^ ri) * 16
        ws1 = []  # a two-tile unit's second tile, as ws
        if const_expr(T2):
            ws1 = [_h2(acc1, 4 * j, gs) for j in range(NV // 8)]
        arch.barrier(barrier_id=_EB_FREE, number_of_threads=_EB_THREADS)
        for j in range_constexpr(0, NV // 8 - 3, 4):
            _stsm4t(so + j * 1024, ws[j], ws[j + 1], ws[j + 2], ws[j + 3])
        if const_expr(NV // 8 % 4 == 2):
            _stsm2t(so + (NV // 8 - 2) * 1024, ws[NV // 8 - 2], ws[NV // 8 - 1])
        if const_expr(T2):
            for j in range_constexpr(0, NV // 8 - 3, 4):
                _stsm4t(so + (_EB2 + j) * 1024, ws1[j], ws1[j + 1], ws1[j + 2], ws1[j + 3])
            if const_expr(NV // 8 % 4 == 2):
                _stsm2t(so + (_EB2 + NV // 8 - 2) * 1024, ws1[NV // 8 - 2], ws1[NV // 8 - 1])
        _fence_proxy_async()


@cute.jit
def _consume_tiny(
        pipe, kcount, sB_base, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2, mInter, mY, mDst, push, ksp,
        rank, kbar, nks, sq: Constexpr):
    """A unit of <= 8 routes over tiles 2 tile, 2 tile + 1 by mma.sync. Stage: (2 tile, 0) in the weight stage; route
    rows (_XS apart), then (2 tile, 1), (2 tile + 1, 0), (2 tile + 1, 1) from _XT in the activation stage."""
    lane = _laneid()
    g = lane // 4
    t4 = lane % 4
    xo = (lane % 8) * _XS + (lane // 8) * 16
    accs = cute.make_rmem_tensor((16,), Float32)  # [tile 2 tile + h][even k-steps | odd k-steps], 4 each
    accs.fill(0.0)
    # Static stage indexing (a unit starts on stage 0): stage 2 kg + j of the unit is slot gb + j.
    ph = (kcount // _PX) % 2
    gb = Int32(0)
    mul = _opaque_i32(Int32(16))
    m26 = mul * 264 + 4  # 4228, the fourth register's multiplier (see _dequant_ptx), opaque to ptxas
    for kg in cutlass.range(Int32(_KB // 4) >> ksp, unroll=1):  # a K-split half runs half the stages
        for j in range_constexpr(2):
            st_ = pipeline.PipelineState(_PX, kcount, gb + j, ph)
            pipe.consumer_wait(st_)
            si = gb + j
            xs = sB_base + si * (_BN * _BK * 2)
            wl = []
            svl = []
            for hb in range_constexpr(4):  # tile 2 tile + hb // 2, the stage's k-block hb % 2
                st = sW_base + si * (_W_STAGE + _S_STAGE)
                if const_expr(hb > 0):
                    st = xs + _XT + (hb - 1) * (_W_STAGE + _S_STAGE)
                wl.append(_lds128(st + rb * _UNIT_BYTES + lane * 16))
                if const_expr(not sq):
                    svl.append(_lds64(st + _W_STAGE + rb * _UNIT_SBYTES + g * 8))
            if const_expr(sq):  # lane 8 hb + g makes block hb's pairs of rows g once, in the warp's slot j (boxes 54..)
                sto = select_(lane < 8, sW_base + si * (_W_STAGE + _S_STAGE), xs + _XT + (lane // 8 - 1) * (
                    _W_STAGE + _S_STAGE))
                sraw = _lds64(sto + _W_STAGE + rb * _UNIT_SBYTES + (lane % 8) * 8)
                sqa = sW_base + (_PX * (_W_STAGE + _S_STAGE) + 1023) // 1024 * 1024 + (_EBOX - 8 + rb) * 1024 + j * 512
                _sts_v4(sqa + lane * 16, _spair(sraw[0], mul, False), _spair(sraw[0], mul, True),
                        _spair(sraw[1], mul, False), _spair(sraw[1], mul, True))
                arch.sync_warp()
                svl = [_lds128(sqa + (hb * 8 + g) * 16) for hb in range(4)]
            bfl = []
            for bb in range_constexpr(2):
                xb = xs + xo + bb * (_BK * 2)
                bfl.append([_ldsm4(xb), _ldsm4(xb + 64)])
            pipe.consumer_release(st_)
            for bb in range_constexpr(2):
                for ks in range_constexpr(4):
                    for h in range_constexpr(2):
                        w = wl[2 * h + bb]
                        sv = svl[2 * h + bb]
                        b = bfl[bb][ks // 2]
                        a = _dequant_t(w[ks], sv[ks] if sq else sv[ks // 2], mul, m26, None if sq else ks % 2 == 1)
                        ao = const_expr(8 * h + 4 * (ks % 2))
                        d = _mma16816(*a, b[2 * (ks % 2)], b[2 * (ks % 2) + 1], *[accs[ao + i] for i in range(4)])
                        for i in range_constexpr(4):
                            accs[ao + i] = d[i]
        ph = ph ^ ((gb + 2) >> 3)
        gb = (gb + 2) & 7
    if ksp != 0:  # K-split: rank 1 sends its K half's sums to rank 0's spare staging boxes; rank 0 adds them
        ka = sW_base + (_PX * (_W_STAGE + _S_STAGE) + 1023) // 1024 * 1024 + _KS_OFF + (rb * 32 + lane) * 32
        if rank != 0:
            _ks_push(ka, kbar, *[accs[8 * h + i] + accs[8 * h + 4 + i] for h in range(2) for i in range(4)])
        else:
            if (rb == 0) & (lane == 0):
                _arrive_expect_tx(kbar, Int32(256 * 32))
            _ks_wait(kbar, nks % 2)
            for h in range_constexpr(2):
                v = _lds128(ka + 16 * h)
                for i in range_constexpr(4):
                    accs[8 * h + i] = accs[8 * h + i] + _as_f32(v[i])
    # acc[2hh + c] of tile 2 tile + h: row g + 8hh, route r0 + 2 t4 + c; p, q, prmt as _consume_unit's direct stores.
    odd = g % 2
    sel = select_(odd == 1, Int32(0x3276), Int32(0x5410))  # odd: (q.hi, p.hi); even: (p.lo, q.lo)
    if g2:
        gs = mGs2[e]
        pq = []  # every shuffle before the first store: the stores' branch then needs no reconvergence
        for h in range_constexpr(2):
            for hh in range_constexpr(2):  # Y in bf16, the pair of rows (h, h + 1) per store
                p = _pack_bf16x2(_marlin_scale(accs[8 * h + 2 * hh] + accs[8 * h + 4 + 2 * hh], gs),
                                 _marlin_scale(accs[8 * h + 2 * hh + 1] + accs[8 * h + 4 + 2 * hh + 1], gs))
                pq.append((p, arch.shuffle_sync_bfly(p, 4)))
        if (2 * t4 + odd < nrows) & ((ksp == 0) | (rank == 0)):
            for h in range_constexpr(2):
                h0 = ((2 * tile + h) * _HB + rb) * 16 + g
                ya = _addr(mY) + (Int64(r0 + 2 * t4 + odd) * _D + h0 - odd) * 2
                if const_expr(push):
                    ya = _ldcg_i64(_addr(mDst) + Int64(r0 + 2 * t4 + odd) * 8) + Int64(h0 - odd) * 2
                for hh in range_constexpr(2):
                    _st_b32(ya + Int64(8 * hh) * 2, _prmt(pq[2 * h + hh][0], pq[2 * h + hh][1], sel))
    else:
        gs = mGs13[e]
        pq = []
        for h in range_constexpr(2):
            acc = [accs[8 * h + i] + accs[8 * h + 4 + i] for i in range(4)]
            p = _h2(acc, 0, gs)
            pq.append((p, arch.shuffle_sync_bfly(p, 4)))
        if (2 * t4 + odd < nrows) & ((ksp == 0) | (rank == 0)):
            for h in range_constexpr(2):
                f = ((2 * tile + h) * _HB + rb) * 8 + g  # the pair of features (f, f + 1) per store
                ia = _addr(mInter) + (Int64(r0 + 2 * t4 + odd) * _D + f - odd) * 2
                _st_b32(ia, _prmt(pq[h][0], pq[h][1], sel))


@cute.jit
def _gemm_launch(
        mXg: cute.Tensor, mInter: cute.Tensor, mW13q: cute.Tensor, mW13s: cute.Tensor, mW2q: cute.Tensor,
        mW2s: cute.Tensor, mGs13: cute.Tensor, mGs2: cute.Tensor, mY: cute.Tensor, mMeta: cute.Tensor,
        mChunks: cute.Tensor, mDst: cute.Tensor, mFlags: cute.Tensor, max_chunks: Int32, n_clusters: Int32, stream,
        widths: Constexpr, push: Constexpr, lean: Constexpr):
    b_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(mXg)
    sB_layout_staged = sm90_utils.make_smem_layout_b(b_layout, (_BM, _BN, _BK), BFloat16, _PX)
    # The same smem as 256-row stages: rows of 128 bytes (one swizzle row), so stage j is stages 2j, 2j + 1.
    sBw_layout_staged = sm90_utils.make_smem_layout_b(b_layout, (_BM, _BW, _BK), BFloat16, _PX // 2)
    sB_one = cute.slice_(sB_layout_staged, (None, None, 0))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp()
    atom_xg, tXg = cpasync.make_tiled_tma_atom(op, mXg, sB_one, (_BN, _BK), num_multicast=_CLUSTER)
    atom_in, tIn = cpasync.make_tiled_tma_atom(op, mInter, sB_one, (_BN, _BK), num_multicast=_CLUSTER)
    # Two-tile units: boxes of a chunk's first _T2 rows, laid out as the first rows of a 128-row stage
    sB_t2 = cute.slice_(sm90_utils.make_smem_layout_b(b_layout, (_BM, _T2, _BK), BFloat16, 1), (None, None, 0))
    atom_xg2, tXg2 = cpasync.make_tiled_tma_atom(op, mXg, sB_t2, (_T2, _BK), num_multicast=_CLUSTER)
    atom_in2, tIn2 = cpasync.make_tiled_tma_atom(op, mInter, sB_t2, (_T2, _BK), num_multicast=_CLUSTER)
    # Epilogue staging: boxes of 8 route rows x 64 columns (128-byte swizzle), TMA-stored to Y / inter by the copy warp.
    sE_layout = sm90_utils.make_smem_layout_epi(
        BFloat16, cutlass.tensor_utils.LayoutEnum.from_tensor(mY), (8, 64), _EBOX)
    sE_one = cute.slice_(sE_layout, (None, None, 0))
    atom_ys, tYs = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mY, sE_one, (8, 64))
    atom_is, tIs = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mInter, sE_one, (8, 64))

    @cute.struct
    class Storage:
        mbar: cute.struct.MemRange[Int64, _PX * 2]
        edsc: cute.struct.MemRange[Int32, 4]
        ubar: cute.struct.MemRange[Int64, _UQ]
        ucu: cute.struct.MemRange[Int32, _UQ]
        ibar: cute.struct.MemRange[Int64, _UQ]  # unit info slots (_unit_post)
        uinf: cute.struct.MemRange[Int32, 4 * _UQ]
        kbar: cute.struct.MemRange[Int64, 1]  # K-split: rank 1's partial sums landed in rank 0
        sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout_staged)], 1024]
        sW: cute.struct.Align[cute.struct.MemRange[Uint8, _PX * (_W_STAGE + _S_STAGE)], 128]
        sE: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sE_layout)], 1024]  # right after sW: _consume_unit

    _gemm_kernel(atom_xg, tXg, atom_in, tIn, atom_xg2, tXg2, atom_in2, tIn2, mXg, mW13q, mW13s, mW2q, mW2s, mGs13, mGs2, mInter, mY, mMeta,
                 mChunks, mDst, mFlags, max_chunks, sB_layout_staged, sBw_layout_staged, atom_ys, tYs, atom_is, tIs, sE_layout, Storage,
                 widths, push, lean).launch(
        grid=(n_clusters * _CLUSTER, 1, 1), block=(_GEMM_THREADS, 1, 1), cluster=(_CLUSTER, 1, 1), stream=stream,
        use_pdl=True)


# combine: the post-expert norm and the weighted sum, its sums of squares taken from Y in shared memory.


def _ring_row(ring: Int32, pos: Int32, gt: Int32) -> Int32:
    return ring + select_(pos >= _FC_R, pos - _FC_R, pos) * (_D * 2) + gt * 16


def _chunk_sumsq(q, w8):
    """A 16-byte chunk's sum of (Y x norm weight)^2 in the stock Triton finalize's order."""
    ys = []
    for k in range(4):
        lo, hi = _unpack_bf16x2(q[k])
        ys += [_fmul(lo, w8[2 * k]), _fmul(hi, w8[2 * k + 1])]
    f = [_ffma(ys[2 * p], ys[2 * p], _fmul(ys[2 * p + 1], ys[2 * p + 1])) for p in range(4)]
    return _fadd(_fadd(f[0], f[1]), _fadd(f[2], f[3]))


def _combine_sumsq(ring, base, i, nr, gt, w):
    """Rows i .. i + nr - 1: (Y x norm weight)^2 partial sums as the stock Triton finalize's threads T = gt, 128 + gt
    form them (8 x 32 threads, T on columns 8 T.., 2048 + 8 T..), each warp-reduced by butterflies."""
    rws = [_ring_row(ring, base + i + j, gt) for j in range(nr)]
    ps = []
    for j in range(nr):
        b = [_chunk_sumsq(_lds128(rws[j] + c * _FC_GW * 512), w[8 * c:8 * c + 8]) for c in range(_FC_C)]
        ps.append([_fadd(b[0], b[2]), _fadd(b[1], b[3])])
    for o in (16, 8, 4, 2, 1):
        for j in range(nr):
            for h in range(2):
                ps[j][h] = _fadd(ps[j][h], arch.shuffle_sync_bfly(ps[j][h], offset=o))
    return ps


def _combine_accumulate(acc, ring, base, i, nr, gt, w, pb, wts, eps):
    """acc = fma(Y x norm weight x rsqrt(ss / H + eps), topk weight, acc), ss combined as the stock finalize does."""
    rs, ss = [], []
    for j in range(nr):
        p = [_as_f32(_lds32(pb + ((i + j) * 8 + k) * 4)) for k in range(8)]
        tot = _fadd(_fadd(_fadd(p[0], p[4]), _fadd(p[2], p[6])), _fadd(_fadd(p[1], p[5]), _fadd(p[3], p[7])))
        rs.append(_rms_rsqrt(tot, eps))
        ss.append(_as_f32(_lds32(wts + (i + j) * 4)))
    for j in range(nr):
        rw = _ring_row(ring, base + i + j, gt)
        for c in range(_FC_C):
            q = _lds128(rw + c * _FC_GW * 512)
            for k in range(4):
                lo, hi = _unpack_bf16x2(q[k])
                for e, v in ((2 * k, lo), (2 * k + 1, hi)):
                    acc[8 * c + e] = _ffma(_fmul(_fmul(v, w[8 * c + e]), rs[j]), ss[j], acc[8 * c + e])


@cute.kernel
def _combine_kernel(
        mY: cute.Tensor, mPair: cute.Tensor, mW: cute.Tensor, mNw: cute.Tensor, mOut: cute.Tensor, eps: Float32,
        mMeta: cute.Tensor, max_chunks: Int32, shift: Int32, need: Int32):
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    gdim, _, _ = arch.grid_dim()
    warp = arch.make_warp_uniform(arch.warp_idx())
    lane = arch.lane_idx()
    smem = cutlass.utils.SmemAllocator()
    buf = smem.allocate_tensor(Int64, cute.make_layout(_FC_SMEM // 8), byte_alignment=128)
    ring = buf.iterator.toint()  # [_FC_R] Y rows
    full = ring + _FC_FULL  # [stage] mbarriers: the token's rows have landed
    empty = ring + _FC_EMPTY  # [stage]: the token's consumer warps are done with it
    info = ring + _FC_INFO  # [stage]: local rows n | first ring slot << 8
    wts = ring + _FC_WTS  # [stage, i]: the i-th local route's topk weight
    part = ring + _FC_PART  # [group, token parity, i, 8]: the stock finalize's warp sums
    if tidx == 0:
        for k in range_constexpr(_FC_S):
            _mbar_init(full + k * 8, Int32(1))
            _mbar_init(empty + k * 8, Int32(_FC_GW))
        arch.mbarrier_init_fence()
    arch.barrier()
    n_my = (mOut.shape[0] - bidx + gdim - 1) // gdim
    if warp == _FC_NW:
        # Producer; lane 8 g + s: slot s of token g. No PDL wait: the GEMM triggers this launch after its own wait.
        # A Y row is copied once its 128-row block's Y-done counter shows 32 tiles (pushed Y: all ranks' GEMM CTAs).
        sub = lane // _TOPK
        sl = lane % _TOPK
        pair = _addr(mPair)
        wgt = _addr(mW)
        y = _addr(mY)
        ydone = _addr(mMeta) + Int64(_M_CNT + max_chunks) * 4
        r_n = Int32(-1)
        w_n = Float32(0.0)
        if sub < n_my:
            i0 = Int64(bidx + sub * gdim) * _TOPK + sl
            r_n = _ldg_cg_i32(pair + i0 * 4)
            w_n = _ldg_cg_f32(wgt + i0 * 4)
        alloc = Int32(0)  # ring slots handed out
        freed = Int32(0)  # ring slots given back, as far as the producer has seen
        tail = Int32(0)  # the oldest token not yet seen given back
        for grp in cutlass.range((n_my + 3) // 4, unroll=1):
            r_c = r_n
            w_c = w_n
            r_n = Int32(-1)
            w_n = Float32(0.0)
            jn = 4 * grp + 4 + sub
            if jn < n_my:
                i1 = Int64(bidx + jn * gdim) * _TOPK + sl
                r_n = _ldg_cg_i32(pair + i1 * 4)
                w_n = _ldg_cg_f32(wgt + i1 * 4)
            bal = arch.vote_ballot_sync(r_c >= 0)
            for g in range_constexpr(4):
                jj = 4 * grp + g
                if jj < n_my:
                    mask = (bal >> (8 * g)) & 0xFF
                    n = arch.popc(mask)
                    st = jj % _FC_S
                    while (jj - tail >= _FC_S) | (alloc + n - freed > _FC_R):
                        _mbar_wait(empty + (tail % _FC_S) * 8, (tail // _FC_S) % 2)
                        freed = freed + (_lds32(info + (tail % _FC_S) * 4) & 0xFF)
                        tail = tail + 1
                    idx = arch.popc(mask & ((Int32(1) << sl) - 1))  # the slot's place among the token's rows
                    if sub == g:
                        if r_c >= 0:
                            _sts_f32(wts + (st * _TOPK + idx) * 4, w_c)
                    arch.sync_warp()
                    if lane == 0:
                        _sts32(info + st * 4, n | ((alloc % _FC_R) << 8))
                        _arrive_expect_tx(full + st * 8, n * (_D * 2))
                    arch.sync_warp()
                    if sub == g:
                        if r_c >= 0:
                            while _ld_acquire(ydone + Int64(r_c >> shift) * 4, "sys") < need:
                                _nanosleep(Int32(256))
                            arch.fence_proxy("async.global")  # the acquire before the async proxy's read
                            _bulk_g2s(ring + ((alloc + idx) % _FC_R) * (_D * 2), y + Int64(r_c) * (_D * 2),
                                      Int32(_D * 2), full + st * 8)
                    alloc = alloc + n
    else:
        gi = warp // _FC_GW
        wi = warp % _FC_GW
        gt = tidx % (_FC_GW * 32)
        cols = [(c * _FC_GW * 32 + gt) * 8 for c in range(_FC_C)]
        w = [mNw[cols[c] + k].to(Float32) for c in range(_FC_C) for k in range(8)]
        out = _addr(mOut)
        acc = cute.make_rmem_tensor((8 * _FC_C,), Float32)
        for jj in cutlass.range(gi, n_my, _FC_G, unroll=1):
            t = bidx + jj * gdim
            st = jj % _FC_S
            _mbar_wait(full + st * 8, (jj // _FC_S) % 2)
            inf = _lds32(info + st * 4)
            n = inf & 0xFF
            base = inf >> 8
            pb = part + (gi * 2 + (jj // _FC_G) % 2) * (_TOPK * 8 * 4)
            # Rows in pairs, then the odd one: per row the same operations in the same order (same bits), overlapped.
            for i2 in cutlass.range(n // 2, unroll=1):
                ps = _combine_sumsq(ring, base, 2 * i2, 2, gt, w)
                if lane == 0:
                    for j in range_constexpr(2):
                        for h in range_constexpr(2):
                            _sts_f32(pb + ((2 * i2 + j) * 8 + 4 * h + wi) * 4, ps[j][h])
            if n % 2 == 1:
                ps = _combine_sumsq(ring, base, n - 1, 1, gt, w)
                if lane == 0:
                    for h in range_constexpr(2):
                        _sts_f32(pb + ((n - 1) * 8 + 4 * h + wi) * 4, ps[0][h])
            arch.barrier(barrier_id=1 + gi, number_of_threads=_FC_GW * 32)
            acc.fill(0.0)
            for i2 in cutlass.range(n // 2, unroll=1):
                _combine_accumulate(acc, ring, base, 2 * i2, 2, gt, w, pb, wts + st * _TOPK * 4, eps)
            if n % 2 == 1:
                _combine_accumulate(acc, ring, base, n - 1, 1, gt, w, pb, wts + st * _TOPK * 4, eps)
            arch.sync_warp()
            if lane == 0:
                _mbar_arrive(empty + st * 8)
            for c in range_constexpr(_FC_C):
                _st_v4(out + (Int64(t) * _D + cols[c]) * 2, _pack_bf16x2(acc[8 * c], acc[8 * c + 1]),
                       _pack_bf16x2(acc[8 * c + 2], acc[8 * c + 3]), _pack_bf16x2(acc[8 * c + 4], acc[8 * c + 5]),
                       _pack_bf16x2(acc[8 * c + 6], acc[8 * c + 7]))
    if bidx == gdim - 1:
        # One CTA waits for the GEMM grid, so the next kernel's PDL wait still covers the GEMM (y, inter reuse).
        arch.griddepcontrol_wait()


@cute.jit
def _combine_launch(
        mY: cute.Tensor, mPair: cute.Tensor, mW: cute.Tensor, mNw: cute.Tensor, mOut: cute.Tensor, eps: Float32,
        mMeta: cute.Tensor, max_chunks: Int32, shift: Int32, need: Int32, n_ctas: Int32, stream):
    _combine_kernel(mY, mPair, mW, mNw, mOut, eps, mMeta, max_chunks, shift, need).launch(grid=(n_ctas, 1, 1), block=((_FC_NW + 1) * 32, 1, 1), stream=stream, use_pdl=True)


# Host side.

# ptxas flags per GEMM build (widest N, pushed Y), from a SASS sweep: no spills, wgmma stays pipelined (no C7512/3).
_PTXAS = {
    (128, False): "-O2 -regUsageLevel=6", (256, False): "-regUsageLevel=2", (128, True): "-O2 -regUsageLevel=6",
    (256, True): "-O2 -regUsageLevel=2"}


def _options(ptxas: str = "") -> str:
    return f"--enable-tvm-ffi --ptxas-options '{ptxas}'" if ptxas else "--enable-tvm-ffi"


def _gather_variants():
    """(bw, counted) of each gather the token counts need: see _plan."""
    return sorted({_plan(t)[:2] for t in (1, _COUNT_MIN_TOKENS + 1, _WIDE_MIN_TOKENS)})


def _plan(m: int, nl: int = _LOCAL):
    """(routes per chunk table entry, count kernel?, tokens per count block) for a batch of m tokens."""
    blk_tokens = _NG_TOKENS * max(1, -(-m * nl // (_NG_TOKENS * _CT_BLOCKS * _LOCAL)))
    return (_BW if m >= _WIDE_MIN_TOKENS else _BN), m > _COUNT_MIN_TOKENS, blk_tokens


@cache
def compile_muse_spark_w4a16_moe() -> dict:
    """Every kernel the MoE launches, compiled once per process (call it before CUDA graph capture)."""
    stream = _stream()
    n = cute.sym_int

    def vec(dtype, align):
        return lambda: _fake(dtype, (n(),), (1,), align)

    v_i32, v_u8, v_f32, v_i64 = vec(Int32, 4), vec(Uint8, 16), vec(Float32, 4), vec(Int64, 8)

    def rows():
        return _fake(BFloat16, (n(), _D), (_D, 1))

    combine = (
        _combine_launch, rows(), v_i32(), v_f32(), _fake(BFloat16, (_D,), (1,)), rows(),
        Float32(1e-8), v_i32(), Int32(1), Int32(1), Int32(1), Int32(1), stream)
    fns = {}  # nl = 64: with expert copies (_split_copies)
    for nl in (_LOCAL, 2 * _LOCAL):
        fns["count", nl] = cute.compile(
            _count_launch, v_i32(), v_i32(), v_i32(), Int32(1), v_i64(), v_i32(), v_i32(), Int32(0), stream, nl,
            options=_options())
    for (bw, counted), pull, nl in [
            *itertools.product(_gather_variants(), (False, True), (_LOCAL,)),
            (_plan(_COUNT_MIN_TOKENS * 4)[:2], False, 2 * _LOCAL), (_plan(1)[:2], False, 2 * _LOCAL)]:
        fns["gather", bw, counted, pull, nl] = cute.compile(
            _gather_launch, _fake_rows(_D), v_i32(), v_i32(), v_i32(), v_i32(), v_i32(), v_i32(), rows(), v_i64(),
            v_i64(), v_i64(), v_i32(), Int32(1), Int32(1), Int32(1), Int32(1), v_i32(), Int32(0), stream, bw, counted,
            pull, nl, options=_options())
    for widths, push, lean in [*itertools.product((_NARROW, _WIDE), (False, True), (False,)), (_NARROW, False, True)]:
        fns["gemm", widths[-1], push, lean] = cute.compile(
            _gemm_launch, rows(), rows(), v_u8(), v_u8(), v_u8(), v_u8(), v_f32(), v_f32(), rows(), v_i32(), v_i32(),
            v_i64(), v_i64(), Int32(1), Int32(1), stream, widths, push, lean, options=_options(_PTXAS[widths[-1], push]))
    fns["combine"] = cute.compile(*combine, options=_options())
    # A CuTe module left in a reference cycle can be collected during CUDA graph capture, which then fails.
    gc.collect()
    return fns


def muse_spark_w4a16_moe_supported(
        *, num_local_experts: int, num_experts: int, hidden_size: int, intermediate_size: int, top_k: int) -> bool:
    return (num_local_experts == _LOCAL and num_experts <= 256 and hidden_size == _D and intermediate_size == _D
            and top_k == _TOPK and torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0))


class MoePushWorkspace:
    """Symmetric memory for push=: receive rows [capacity, 4096] (8 t + k), x rows [capacity / 8, 4096], CTA count."""

    def __init__(self, group, capacity: int, device: torch.device):
        import torch.distributed._symmetric_memory as symm_mem

        nbytes, xbytes = capacity * _D * 2, capacity // _TOPK * _D * 2
        self.capacity = capacity
        self.buf = symm_mem.empty((nbytes + xbytes + 16,), dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(self.buf, group)
        self.world = handle.world_size
        self.peers = torch.tensor(handle.buffer_ptrs, dtype=torch.int64, device=device)
        self.x_ptrs, self.flag_ptrs = self.peers + nbytes, self.peers + nbytes + xbytes
        self.rows = self.buf[:nbytes].view(torch.bfloat16).view(capacity, _D)
        self.x = self.buf[nbytes:nbytes + xbytes].view(torch.bfloat16).view(capacity // _TOPK, _D)
        self.flag = self.buf[nbytes + xbytes:nbytes + xbytes + 4].view(torch.int32)
        self.iota = torch.arange(capacity, dtype=torch.int32, device=device)
        self.flag.zero_()
        handle.barrier(channel=0)


def muse_spark_w4a16_moe(
        *, x: "torch.Tensor | None", topk_ids: torch.Tensor, topk_weights: torch.Tensor, expert_map: torch.Tensor,
        w13: tuple, w2: tuple, norm_weight: torch.Tensor, eps: float, push: "MoePushWorkspace | None" = None,
        copies=None, lean=False, x_ready=None) -> torch.Tensor:
    """Routed experts and their post-expert norm and weighted sum: bf16 [T, 4096].

    x: bf16 [T, 4096] (None with push: read from every rank's push.x); topk_ids int32 [T, 8] global ids; topk_weights
    fp32 [T, 8]; expert_map int32 [num_experts] (local slot or -1); w13, w2 from repack_nvfp4_experts_; norm_weight
    bf16 [4096]. push: every rank calls it; rank r owns tokens [r T / W, (r + 1) T / W) and gets their routes' outputs
    (topk_weights and the result: [T / W, ...]); the caller zeroes push.flag and fills push.x before gathering
    topk_ids. copies: _split_copies' tuple (push from _WIDE_MIN_TOKENS tokens; without counts, _pick_copies per
    batch). x_ready: called before any kernel reads x.
    """
    m = topk_ids.shape[0]
    n_pairs = m * _TOPK
    bw, counted, _ = _plan(m)
    pick = copies is not None and copies[0] is None
    if (bw, counted, push is None, x is None) != ((_BN, False, True, False) if pick else (_BW, True, False, False)):
        copies = None
    nl = _LOCAL if copies is None else 2 * _LOCAL
    blk_tokens = _plan(m, nl)[2]
    slots = _LOCAL if copies is None else w13[0].shape[0]
    max_chunks = n_pairs // _BN + slots
    rows = n_pairs + slots * _BN  # each slot's range padded to a multiple of 128
    dev = topk_ids.device
    fns = compile_muse_spark_w4a16_moe()
    n_clusters = _num_sms(dev.index) // _CLUSTER
    ids = topk_ids.reshape(-1)
    pair = torch.empty((n_pairs,), dtype=torch.int32, device=dev)
    meta = torch.empty((_M_CNT + 2 * max_chunks,), dtype=torch.int32, device=dev)  # + Y done per block
    chunks = torch.empty(((_UT + 4 * (_CU1 + _CU2)) * max_chunks,), dtype=torch.int32, device=dev)
    counts = torch.empty((nl * (1 + _CT_BLOCKS * _LOCAL // nl) if counted else 1,), dtype=torch.int32, device=dev)
    xg = torch.empty((rows, _D), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((rows, _D), dtype=torch.bfloat16, device=dev)
    shard = 0 if push is None else m // push.world
    if push is None:
        y = torch.empty((rows, _D), dtype=torch.bfloat16, device=dev)
        ydst = peers = flags = xpeers = torch.empty((1,), dtype=torch.int64, device=dev)
    else:
        y, ydst, peers, flags = xg[:8], torch.empty((rows,), dtype=torch.int64, device=dev), push.peers, push.flag_ptrs
        xpeers = push.x_ptrs
    win, bal, table, rank = pair, ydst, pair, 0
    if copies is not None:
        bal, table, expert_map, rank = copies
        win = pair if pick else torch.empty((2 * nl,), dtype=torch.int32, device=dev)
    if counted:
        fns["count", nl](ids, expert_map, counts, blk_tokens, bal, table, win, rank)
    if x_ready is not None:
        x_ready()
    fns["gather", bw, counted, x is None, nl](
        xg[:m] if x is None else x, ids, expert_map, counts, pair, meta, chunks, xg, ydst, peers, xpeers, win,
        max_chunks, blk_tokens, shard, -(-m // _NG_TOKENS), table, rank)
    fns["gemm", bw, push is not None, lean and bw == _BN and push is None](
        xg, inter, w13[0].view(-1), w13[1].view(-1), w2[0].view(-1), w2[1].view(-1), w13[2], w2[2], y, meta, chunks,
        ydst, flags, max_chunks, n_clusters)
    n_ctas = n_clusters * _CLUSTER * _FC_CPS
    if push is None:
        out = torch.empty((m, _D), dtype=torch.bfloat16, device=dev)
        fns["combine"](y, pair, topk_weights.reshape(-1), norm_weight, out, eps, meta, max_chunks, 7, _D // 128,
                       min(n_ctas, m))
        return out
    out = torch.empty((shard, _D), dtype=torch.bfloat16, device=dev)
    fns["combine"](
        push.rows[:shard * _TOPK], push.iota[:shard * _TOPK], topk_weights.reshape(-1), norm_weight, out, eps,
        push.flag, -_M_CNT, 31, push.world * n_clusters * _CLUSTER, min(n_ctas, shard))
    return out


# NVFP4 repack (lossless): a lane's 16 bytes of a 16-row x 64-k block are _dequant's four m16n8k16 A fragments.

_LANE = torch.arange(32)
_LANE_G, _LANE_T = _LANE // 4, _LANE % 4
_ROW_IDX = torch.stack([_LANE_G, _LANE_G, _LANE_G + 8, _LANE_G + 8, _LANE_G, _LANE_G, _LANE_G + 8, _LANE_G + 8], 1)  # [lane, code]
_K_IDX = torch.stack(
    [2 * _LANE_T, 2 * _LANE_T + 1, 2 * _LANE_T, 2 * _LANE_T + 1, 2 * _LANE_T + 8, 2 * _LANE_T + 9, 2 * _LANE_T + 8,
     2 * _LANE_T + 9], 1)
# Bit positions (sign, e1, e0, m) of a0..a3's even-k code (low half of the register), then odd-k code.
_BITS = (((15, 8, 7, 6), (31, 24, 23, 22)), ((5, 30, 29, 28), (21, 14, 13, 12)),
         ((2, 27, 26, 25), (18, 11, 10, 9)), ((3, 1, 0, 4), (19, 17, 16, 20)))
_SCALE_BIAS = 0x7680  # bf16 bits of 2^110: a scale code c decodes as bf16 bits c * 16 + SCALE_BIAS = s * 2^119


def _bit_tables() -> torch.Tensor:
    """int32 [8, 16]: the word bits of each of a lane's 8 codes per 16-byte group, for each code value."""
    rows = []
    for halves in _BITS:
        for bits in halves:
            vals = [sum(((c >> b) & 1) << p for b, p in zip((3, 2, 1, 0), bits)) for c in range(16)]
            rows.append([v - (1 << 32) if v >= 1 << 31 else v for v in vals])
    return torch.tensor(rows, dtype=torch.int32)


def _encode_scales(sf: torch.Tensor):
    """E4M3 scales -> (codes, zero, negative), decoded in-kernel to bf16 s * 2^119 (exact for every E4M3)."""
    s = sf.float()
    neg = s < 0
    s = s.abs()
    bits = (s * 2.0**119).to(torch.bfloat16).view(torch.int16).to(torch.int32)
    zero = s == 0
    code = torch.where(zero, torch.zeros_like(bits), bits - _SCALE_BIAS)
    if bool(((code & 0xF) != 0).any()) or bool((code < 0).any()) or bool((code >> 4 > 255).any()):
        raise ValueError("a block scale is outside what the scale code can hold")
    code = (code >> 4).to(torch.uint8)
    decoded = (code.to(torch.int32) * 16 + _SCALE_BIAS).to(torch.int16).view(torch.bfloat16).float() / 2.0**119
    if not torch.equal(torch.where(zero, s, decoded), s):
        raise ValueError("scale encoding is not lossless")
    return code, zero, neg


def _repack_expert(w: torch.Tensor, sf: torch.Tensor, perm, tables: torch.Tensor):
    """One expert -> codes [K/64, N/16, 512], scale codes [K/64, N/16, 64] (byte g*8 + ks*2 + h: row g + 8h)."""
    n, k = w.shape[0], w.shape[1] * 2
    if perm is not None:
        w, sf = w[perm], sf[perm]
    code, zero, neg = _encode_scales(sf)
    nib = torch.stack((w & 0xF, w >> 4), -1).reshape(n, k // 16, 16)
    nib = torch.where(zero[..., None], torch.zeros_like(nib), nib)
    nib = torch.where(neg[..., None], nib ^ 8, nib)
    nib = nib.reshape(n // 16, 16, k // _BK, 4, 16)  # block, row, slice, k-step, k
    lanes = nib[:, _ROW_IDX.to(w.device), :, :, _K_IDX.to(w.device)]  # lane, code, block, slice, k-step
    lanes = lanes.permute(3, 2, 0, 4, 1)  # slice, block, lane, k-step, code
    word = tables[0][lanes[..., 0].long()]
    for i in range(1, 8):
        word |= tables[i][lanes[..., i].long()]
    q = word.contiguous().view(torch.uint8).reshape(k // _BK, n // 16, _UNIT_BYTES)  # little-endian words
    s = code.reshape(n // 16, 2, 8, k // _BK, 4).permute(3, 0, 2, 4, 1)  # slice, block, g, ks, h
    return q, s.reshape(k // _BK, n // 16, _UNIT_SBYTES)


@torch.no_grad()
def repack_nvfp4_experts_(weight: torch.Tensor, scale: torch.Tensor, gated: bool):
    """Repack experts in place: codes [E, N, K/2], scales [E, N, K/16] become views [E, K/64, N/16, 512 | 64];
    gated (N = [gate; up]): block u holds the gate rows of features 8u..8u+7, then their up rows."""
    n_exp, n, kh = weight.shape
    k = kh * 2
    perm = None
    if gated:
        rows = torch.arange(n // 16, device=weight.device)[:, None] * 8 + torch.arange(8, device=weight.device)
        perm = torch.stack((rows, rows + n // 2), 1).reshape(-1)
    tables = _bit_tables().to(weight.device)
    scale_u8 = scale.view(torch.uint8)
    for e in range(n_exp):
        q, s = _repack_expert(weight[e], scale[e], perm, tables)
        weight[e].view(-1).copy_(q.view(-1))
        scale_u8[e].view(-1).copy_(s.reshape(-1))
    return (weight.view(n_exp, k // _BK, n // 16, _UNIT_BYTES), scale_u8.view(n_exp, k // _BK, n // 16, _UNIT_SBYTES))
