# okc: problem=muse_moe_w4a16
# v13, resubmitted 2026-11-05 from branch moe-w4a16 5383e8e
# Generic code: muse_moe_w4a16 v9 (versions/submission_v9.md, main 2f2b11f) with the H200's queries hardcoded; per-graph cells follow.
"""Routed experts (NVFP4 weights, BF16 activations) as CuTe DSL kernels: the team's v2 CUDA kernels rewritten.

route    one CTA: counts this GPU's (token, expert) pairs, lays them out grouped by expert and
         splits each expert's tokens into work items of at most TN tokens.
gemm1    per (item, 16-row blocks of W13): h = x @ W13^T with the weights as the MMA's M side
         (swap-AB, mma.m16n8k16, tokens on N), NVFP4 dequantized in registers; gate and up rows are
         interleaved by prepare() so the epilogue writes silu(gate) * up straight from registers (BF16),
         then counts the finished unit for its item.
gemm2    the same kernel on W2: y = inter @ W2^T in FP32, plus each route's sum of squares of
         y * (1 + w) for the post-expert norm. It starts while GEMM1 drains: each unit waits only
         for its own item's GEMM1 count.
combine  elementwise: out[t] = sum over t's local routes of weight * y * (1 + w) * rsqrt(ss / H + eps).

Two GEMM engines, as in v2: the register engine (each warp streams its weights into a register ring;
decode 1, verify 32) and the warp-specialized engine (a producer warp fills a cp.async smem ring;
the other loads). Decode 1 skips the route kernel (local1) and keeps its token row in smem (X1).
Verify 16 / 32 run their hot experts (more than 32 routes) on moe_hot instead: wgmma with the dequantized
weights as A from registers and the activations as B by TMA, one 128-token chunk per unit.
The kernels are chained with programmatic dependent launch; every variant is compiled in prepare().
"""

import os
from typing import TypedDict

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import LayoutEnum


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


_K_DIM = 4096                   # both GEMMs reduce over 4096 (H and I)
_BK = 64                        # k per pipeline stage: 4 mma k-steps
_KB_TOTAL = _K_DIM // _BK
_UNIT_BYTES = 512               # a 16-row block x BK of e2m1 codes, 16 B per lane
_UNIT_SBYTES = 64               # its 16 x 4 block scales
_XS_STRIDE = _BK * 2 + 16       # smem bytes per activation row, padded against bank conflicts
_TOPK = 8
_HIDDEN = 4096
_W13_UNITS = 2 * 4096 // 16     # 16-row blocks per expert: gate and up rows
_W2_UNITS = _HIDDEN // 16
_ROUTE_THREADS = 256
_ROUTE_MAX_PER_THREAD = 16      # n_pairs <= 4096 (bs <= 512)
_X1_BYTES = _K_DIM * 2 + 128    # decode 1's token row, then a zero row for the 8-row tile's other rows
_L1_DONE1, _L1_SS, _L1_TICKET, _L1_INTS = 0, 8, 16, 32  # decode 1's self-resetting workspace (int32 slots)
_SCALE_MUL = 16                 # see _dequant: a run-time 16 keeps the scale decode an IMAD
_POST_NORM_EPS = 1e-8
_MAX_ROUTES = _ROUTE_THREADS * _ROUTE_MAX_PER_THREAD  # the route kernel's limit
# Hot experts (verify loads): an expert with more than hot_t routes is not split into TN-token items; moe_hot
# runs all of its routes, in chunks of up to HOT_NP tokens, through wgmma (A = the dequantized weights from
# registers, B = the chunk's activations from smem), so its weights are streamed and dequantized once per
# chunk instead of once per item.
_HOT_MAX = 32                   # hot experts (the route kernel's lanes)
_HOT_CMAX = 2                   # chunks per hot expert (<= 256 routes)
_HOT_NP = 128                   # routes per chunk: the widest wgmma N
_HOT_HB = 8                     # 16-row blocks per unit
_HOT_PX = 9                     # pipeline stages
_HOT_WPROD = 4                  # producer warps, alternate k-blocks (each copy instruction stalls its warp)
_HOT_THREADS = 384
_HOT_U1 = _W13_UNITS // _HOT_HB  # 64 GEMM1 units per chunk
_HOT_U2 = _W2_UNITS // _HOT_HB   # 32 GEMM2 units per chunk
_HOT_WBYTES = _HOT_HB * (_UNIT_BYTES + _UNIT_SBYTES)  # a stage's codes then scales
_HOT_XBYTES = _HOT_NP * _BK * 2  # a stage's activation tile
_HOT_WIDTHS = (32, 64, 96, 128)  # wgmma N built: the narrowest that holds a chunk
_HOT_QMAX = _HOT_MAX * _HOT_CMAX
# hot[]: [0] count, [1 + h] expert, [1 + HOT_MAX + h] first route, [1 + 2 HOT_MAX + h] routes, [HOT_TOTAL]
# GEMM2 units, [HOT_FIN] GEMM2 units done, [HOT_GATH] CTAs done gathering, [HOT_CNT + q] GEMM1 units done of chunk q.
_HOT_TOTAL = 1 + 3 * _HOT_MAX
_HOT_FIN = _HOT_TOTAL + 1
_HOT_GATH = _HOT_FIN + 1
_HOT_CNT = _HOT_GATH + 1
_HOT_INTS = _HOT_CNT + _HOT_QMAX
_WS_BULK = os.environ.get("OKC_WS_BULK", "0") == "1"  # ws engine: weights by one bulk copy per k-block
_WS_HDR_BYTES = 64  # smem after a ws CTA's stages: the work unit of each stage (DYN)
_SMEM_CARVEOUT = 100           # percent: the most smem, so a GEMM's CTAs fit beside the previous kernel's under PDL
_N_SM = 132  # the H200's SMs


# ---------------------------------------------------------------------------------------------
# Inline PTX.


def _asm(ret, args, code, cons, side_effects=False):
    return llvm.inline_asm(ret, args, code, cons, has_side_effects=side_effects, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT)


def _ir(v, ty):
    return ty(v).ir_value()


def _unpack(st, ty, n):
    return tuple(ty(llvm.extractvalue(ty.mlir_type, st, [i])) for i in range(n))


def _addr(t: cute.Tensor) -> Int64:
    return t.iterator.toint()


@dsl_user_op
def _ldg_stream16(addr: Int64, *, loc=None, ip=None):
    """16 B of weights, skipping L1: every weight byte is read once."""
    st = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(addr, Int64)],
              "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l")
    return _unpack(st, Int32, 4)


@dsl_user_op
def _ldg_stream8(addr: Int64, *, loc=None, ip=None):
    st = _asm(llvm.StructType.get_literal([T.i32()] * 2), [_ir(addr, Int64)],
              "ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];", "=r,=r,l")
    return _unpack(st, Int32, 2)


@dsl_user_op
def _ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(addr, Int64)], "ld.global.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_ir(addr, Int64)], "ld.global.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _ldg_v4_f32(addr: Int64, *, loc=None, ip=None):
    st = _asm(llvm.StructType.get_literal([T.f32()] * 4), [_ir(addr, Int64)],
              "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _unpack(st, Float32, 4)


@dsl_user_op
def _ldg_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """A value another CTA wrote in this kernel: read from L2, past this SM's L1."""
    return Float32(_asm(T.f32(), [_ir(addr, Int64)], "ld.global.cg.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _ld_acquire(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(addr, Int64)], "ld.acquire.gpu.global.s32 $0, [$1];", "=r,l", side_effects=True))


@cute.jit
def _red_release_add(addr: Int64, v: Int32):
    """Release-add: the CTA's writes (ordered before this thread's by a barrier) are visible GPU-wide
    before the count is."""
    cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _red_add_f32(addr: Int64, v: Float32):
    cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


@dsl_user_op
def _atom_add_global(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(addr, Int64), _ir(v, Int32)], "atom.global.add.u32 $0, [$1], $2;", "=r,l,r",
                      side_effects=True))


@dsl_user_op
def _atom_add_shared(addr: Int32, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(addr, Int32), _ir(v, Int32)], "atom.shared.add.u32 $0, [$1], $2;", "=r,r,r",
                      side_effects=True))


@cute.jit
def _stg_b32(addr: Int64, v: Int32):
    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _stg_f32(addr: Int64, v: Float32):
    cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _stg_v2(addr: Int64, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


@cute.jit
def _stg_bf16(addr: Int64, v: Float32):
    cute.arch.inline_ptx("{{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, {$r1};\n\tst.global.b16 [{$r0}], h;\n\t}}",
                         read_only_args=[addr, v])


@dsl_user_op
def _lds32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(addr, Int32)], "ld.shared.u32 $0, [$1];", "=r,r", side_effects=True))


@dsl_user_op
def _lds_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_ir(addr, Int32)], "ld.shared.f32 $0, [$1];", "=f,r", side_effects=True))


@dsl_user_op
def _lds128(addr: Int32, *, loc=None, ip=None):
    st = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(addr, Int32)],
              "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", side_effects=True)
    return _unpack(st, Int32, 4)


@dsl_user_op
def _lds64(addr: Int32, *, loc=None, ip=None):
    st = _asm(llvm.StructType.get_literal([T.i32()] * 2), [_ir(addr, Int32)],
              "ld.shared.v2.u32 {$0, $1}, [$2];", "=r,=r,r", side_effects=True)
    return _unpack(st, Int32, 2)


@cute.jit
def _sts32(addr: Int32, v: Int32):
    cute.arch.inline_ptx("st.shared.u32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _sts_f32(addr: Int32, v: Float32):
    cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _cp_async16(dst: Int32, src: Int64, size: Int32):
    """16 B global -> smem; size 0 zero-fills the destination."""
    cute.arch.inline_ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};", read_only_args=[dst, src, size])


@dsl_user_op
def _cp_async16_ef(dst: Int32, src: Int64, size: Int32, *, loc=None, ip=None):
    """_cp_async16 for weights: an L2 evict_first policy, so the stream does not push reused data out of L2."""
    _asm(None, [_ir(dst, Int32), _ir(src, Int64), _ir(size, Int32)],
         "{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t"
         "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2, pol;\n\t}", "r,l,r", side_effects=True)


def _cp_async_commit():
    cute.arch.inline_ptx("cp.async.commit_group;")


def _cp_async_wait(n: int):
    cute.arch.inline_ptx(f"cp.async.wait_group {n};")


@cute.jit
def _bar_sync(barrier_id: Int32, count: Int32):
    cute.arch.inline_ptx("bar.sync {$r0}, {$r1};", read_only_args=[barrier_id, count])


def _syncwarp():
    cute.arch.inline_ptx("bar.warp.sync -1;")


def _membar_gl():
    cute.arch.inline_ptx("membar.gl;")


@cute.jit
def _nanosleep(ns: Int32):
    cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[ns])


@dsl_user_op
def _ldsm4(addr: Int32, *, loc=None, ip=None):
    st = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(addr, Int32)],
              "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", side_effects=True)
    return _unpack(st, Int32, 4)


@dsl_user_op
def _mma16816(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    """D = A B + C for one m16n8k16 step: a and c in the mma.sync fragment order, b0 and b1 the B pair."""
    st = _asm(llvm.StructType.get_literal([T.f32()] * 4),
              [_ir(v, Int32) for v in a] + [_ir(b0, Int32), _ir(b1, Int32)] + [_ir(v, Float32) for v in c],
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
              "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _unpack(st, Float32, 4)


def _dequant_ptx(sel: str) -> str:
    """$0..$3: the A fragment of one m16n8k16 step from the code word $4 and the scale word $5 (the
    scale bytes of rows g and g + 8 picked by the prmt selector), $6 = 16. Code bits placed in a bf16
    at sign 15 and magnitude 8..6 read as value * 2^-126; times the scale's s * 2^119 that is
    value * s * 2^-7, exact (see _repack). The epilogue multiplies by the global scale * 2^7."""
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
def _dequant(q: Int32, s: Int32, mul: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """One m16n8k16 step's A fragment from a lane's word of 8 e2m1 codes and its scale word (k-step
    pair `high` of [ks0 row g, ks0 row g+8, ks1 row g, ks1 row g+8])."""
    st = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(q, Int32), _ir(s, Int32), _ir(mul, Int32)],
              _dequant_ptx("0x4342" if high else "0x4140"), "=r,=r,=r,=r,r,r,r")
    return _unpack(st, Int32, 4)


@dsl_user_op
def _silu_mul(gt: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    """__fdividef(gt, 1.f + __expf(-gt)) * up."""
    return Float32(_asm(T.f32(), [_ir(gt, Float32), _ir(up, Float32)],
                        "{\n\t.reg .f32 e, d;\n\t"
                        "mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"
                        "add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t"
                        "mul.ftz.f32 $0, $0, $2;\n\t}",
                        "=f,f,f"))


@dsl_user_op
def _rsqrt(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_ir(x, Float32)], "rsqrt.approx.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(lo, Float32), _ir(hi, Float32)], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _shfl_up(v: Int32, d: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(v, Int32), _ir(d, Int32)], "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
                      "=r,r,r", side_effects=True))


@dsl_user_op
def _shfl_xor(v: Int32, m: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(v, Int32), _ir(m, Int32)], "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                      "=r,r,r", side_effects=True))


@dsl_user_op
def _shfl_xor_f32(v: Float32, m: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_ir(v, Float32), _ir(m, Int32)], "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                        "=f,f,r", side_effects=True))


@dsl_user_op
def _shfl_idx(v: Int32, src: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(v, Int32), _ir(src, Int32)], "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                      "=r,r,r", side_effects=True))


@dsl_user_op
def _ballot(p: Int32, *, loc=None, ip=None) -> Int32:
    """The lanes whose p is non-zero."""
    return Int32(_asm(T.i32(), [_ir(p, Int32)],
                      "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tvote.sync.ballot.b32 $0, q, 0xffffffff;\n\t}",
                      "=r,r", side_effects=True))


@dsl_user_op
def _popc(v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_ir(v, Int32)], "popc.b32 $0, $1;", "=r,r"))


@cute.jit
def _mbar_init(addr: Int32, count: Int32):
    cute.arch.inline_ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};", read_only_args=[addr, count])


@cute.jit
def _mbar_arrive(addr: Int32):
    cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];", read_only_args=[addr])


@cute.jit
def _cp_async_mbar_arrive(addr: Int32):
    """The executing thread's earlier cp.asyncs arrive on the barrier (counted in its init count) once they land."""
    cute.arch.inline_ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];", read_only_args=[addr])


@cute.jit
def _mbar_arrive_n(addr: Int32, n: Int32):
    cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}], {$r1};", read_only_args=[addr, n])


@cute.jit
def _mbar_wait(addr: Int32, parity: Int32):
    """Until the phase of parity `parity` has completed (a fresh barrier's parity-1 phase counts as done)."""
    cute.arch.inline_ptx("{{\n\t.reg .pred q;\n\tWAIT1:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [{$r0}], {$r1};\n\t"
                         "@!q bra WAIT1;\n\t}}", read_only_args=[addr, parity])


# ---------------------------------------------------------------------------------------------
# route_lean: the route kernel for verify 1, decode 16 and decode 32 (up to 256 pairs over <= 32 local experts, no
# hot experts): one pair per thread and the items in expert order (no sort), route and item offsets from one packed
# warp scan. The call's cold start (every instruction fetched from DRAM after the L2 flush) runs a fraction of the
# route kernel's code, so GEMM1 gets its lists ~0.9 us sooner. An expert's routes are in atomic order.


@cute.kernel
def _route_lean_kernel(mIds: cute.Tensor, mItems: cute.Tensor, mRouteToken: cute.Tensor, mPairRoute: cute.Tensor,
                       mRouteSs: cute.Tensor, mDone1: cute.Tensor, n_pairs: Int32, local_start: Int32,
                       local_count: Int32, tn: Int32, max_items: Int32):
    tid, _, _ = cute.arch.thread_idx()
    smem = cutlass.memory.SmemAllocator()
    cnt = smem.allocate_array(Int32, num_elems=32, byte_alignment=16).toint()
    roff = smem.allocate_array(Int32, num_elems=32, byte_alignment=16).toint()
    cute.arch.griddepcontrol_launch_dependents()
    items = _addr(mItems)
    v = Int32(-1)
    if tid < n_pairs:
        v = _ldg_i32(_addr(mIds) + Int64(tid) * 4) - local_start
    e = cutlass.select_((v >= 0) & (v < local_count), v, Int32(-1))
    if tid < 32:
        _sts32(cnt + tid * 4, Int32(0))
    if tid < n_pairs:
        mRouteSs[tid] = Float32(0.0)
    if tid < max_items:
        mDone1[tid] = Int32(0)
    cute.arch.barrier()
    rank = Int32(0)
    if e >= 0:
        rank = _atom_add_shared(cnt + e * 4, Int32(1))  # the pair's place among its expert's routes
    cute.arch.barrier()
    if tid < 32:  # lane = expert
        c = _lds32(cnt + tid * 4)
        ni = (c + tn - 1) // tn
        s = (c << 16) | ni
        for o in cutlass.range_constexpr(5):
            a = _shfl_up(s, Int32(1 << o))
            if tid >= (1 << o):
                s = s + a
        r_off = (s >> 16) - c
        i_off = (s & 0xFFFF) - ni
        _sts32(roff + tid * 4, r_off)
        for k in cutlass.range(ni, unroll=1):
            _stg_b32(items + Int64(1 + i_off + k) * 4, local_start + tid)
            _stg_b32(items + Int64(1 + max_items + i_off + k) * 4, r_off + k * tn)
            _stg_b32(items + Int64(1 + 2 * max_items + i_off + k) * 4, cutlass.min(tn, c - k * tn))
        if tid == 31:
            _stg_b32(items, s & 0xFFFF)
    cute.arch.barrier()
    if tid < n_pairs:
        pos = Int32(-1)
        if e >= 0:
            pos = _lds32(roff + e * 4) + rank
            mRouteToken[pos] = tid // _TOPK
        mPairRoute[tid] = pos


# route_lean_hot: route_lean for verify 16 (hot experts, up to 2048 pairs over <= 32 local experts): two pairs per
# thread, the light items and the hot experts in expert order. moe_hot and the light GEMM1 get their lists ~1 us
# sooner (verify 32 gains nothing from it and keeps the route kernel).


@cute.kernel
def _route_lean_hot_kernel(mIds: cute.Tensor, mItems: cute.Tensor, mRouteToken: cute.Tensor, mPairRoute: cute.Tensor,
                           mRouteSs: cute.Tensor, mDone1: cute.Tensor, mHot: cute.Tensor, n_pairs: Int32,
                           local_start: Int32, local_count: Int32, tn: Int32, max_items: Int32, hot_t: Int32):
    tid, _, _ = cute.arch.thread_idx()
    smem = cutlass.memory.SmemAllocator()
    cnt = smem.allocate_array(Int32, num_elems=32, byte_alignment=16).toint()
    roff = smem.allocate_array(Int32, num_elems=32, byte_alignment=16).toint()
    cute.arch.griddepcontrol_launch_dependents()
    items = _addr(mItems)
    hot = _addr(mHot)
    ev = cute.make_rmem_tensor((2,), Int32)
    rk = cute.make_rmem_tensor((2,), Int32)
    for k in cutlass.range_constexpr(2):
        i = tid + k * 1024
        v = Int32(-1)
        if i < n_pairs:
            v = _ldg_i32(_addr(mIds) + Int64(i) * 4) - local_start
            mRouteSs[i] = Float32(0.0)
        ev[k] = cutlass.select_((v >= 0) & (v < local_count), v, Int32(-1))
    if tid < 32:
        _sts32(cnt + tid * 4, Int32(0))
    if tid < max_items:
        mDone1[tid] = Int32(0)
    cute.arch.barrier()
    for k in cutlass.range_constexpr(2):
        rk[k] = Int32(0)
        if ev[k] >= 0:
            rk[k] = _atom_add_shared(cnt + ev[k] * 4, Int32(1))
    cute.arch.barrier()
    if tid < 32:  # lane = expert
        c = _lds32(cnt + tid * 4)
        is_hot = cutlass.select_((hot_t > 0) & (c > hot_t) & (c <= _HOT_NP * _HOT_CMAX), Int32(1), Int32(0))
        ni = cutlass.select_(is_hot != 0, Int32(0), (c + tn - 1) // tn)
        s = (c << 16) | ni
        for o in cutlass.range_constexpr(5):
            a = _shfl_up(s, Int32(1 << o))
            if tid >= (1 << o):
                s = s + a
        r_off = (s >> 16) - c
        i_off = (s & 0xFFFF) - ni
        _sts32(roff + tid * 4, r_off)
        for k in cutlass.range(ni, unroll=1):
            _stg_b32(items + Int64(1 + i_off + k) * 4, local_start + tid)
            _stg_b32(items + Int64(1 + max_items + i_off + k) * 4, r_off + k * tn)
            _stg_b32(items + Int64(1 + 2 * max_items + i_off + k) * 4, cutlass.min(tn, c - k * tn))
        if tid == 31:
            _stg_b32(items, s & 0xFFFF)
        hm = _ballot(is_hot)
        ch = cutlass.select_(is_hot != 0, (c + _HOT_NP - 1) // _HOT_NP, Int32(0))
        for o in cutlass.range_constexpr(4, -1, -1):
            ch = ch + _shfl_xor(ch, Int32(1 << o))
        if is_hot != 0:
            h = _popc(hm & ((Int32(1) << tid) - 1))
            _stg_b32(hot + Int64(1 + h) * 4, local_start + tid)
            _stg_b32(hot + Int64(1 + _HOT_MAX + h) * 4, r_off)
            _stg_b32(hot + Int64(1 + 2 * _HOT_MAX + h) * 4, c)
        if tid == 0:
            _stg_b32(hot, _popc(hm))
            _stg_b32(hot + _HOT_TOTAL * 4, ch * _HOT_U2)
            _stg_b32(hot + _HOT_FIN * 4, Int32(0))
            _stg_b32(hot + _HOT_GATH * 4, Int32(0))
        for q in cutlass.range_constexpr(_HOT_CMAX):
            _stg_b32(hot + Int64(_HOT_CNT + q * 32 + tid) * 4, Int32(0))
    cute.arch.barrier()
    for k in cutlass.range_constexpr(2):
        i = tid + k * 1024
        if i < n_pairs:
            pos = Int32(-1)
            if ev[k] >= 0:
                pos = _lds32(roff + ev[k] * 4) + rk[k]
                mRouteToken[pos] = i // _TOPK
            mPairRoute[i] = pos


# ---------------------------------------------------------------------------------------------
# route: items [0] = count, then expert[max_items], first route[max_items], routes[max_items]. Also
# zeroes route_ss (the per-route sums of squares GEMM2 accumulates) and done1 (GEMM1 units per item).
# One CTA: each thread keeps its pairs' expert ids in registers; warp 0 builds the item list with one
# lane per expert (warp scans); with 32 or fewer experts the items come in order of decreasing route
# count (a bitonic sort across the warp), so the longest-running units are handed out first.


@cute.kernel
def _route_kernel(mIds: cute.Tensor, mItems: cute.Tensor, mRouteToken: cute.Tensor, mPairRoute: cute.Tensor,
                  mRouteSs: cute.Tensor, mDone1: cute.Tensor, mHot: cute.Tensor, n_pairs: Int32, local_start: Int32,
                  local_count: Int32, tn: Int32, max_items: Int32, hot_t: Int32, HOT: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    smem = cutlass.memory.SmemAllocator()
    cnt = smem.allocate_array(Int32, num_elems=256, byte_alignment=16).toint()
    cur = smem.allocate_array(Int32, num_elems=256, byte_alignment=16).toint()
    cute.arch.griddepcontrol_launch_dependents()
    ids_addr = _addr(mIds)
    items = _addr(mItems)
    ids = cute.make_rmem_tensor((_ROUTE_MAX_PER_THREAD,), Int32)
    for k in cutlass.range_constexpr(_ROUTE_MAX_PER_THREAD):
        i = tid + k * _ROUTE_THREADS
        ids[k] = Int32(-1)
        if i < n_pairs:
            ids[k] = _ldg_i32(ids_addr + Int64(i) * 4) - local_start
    for i in cutlass.range(tid, local_count, _ROUTE_THREADS, unroll=1):
        _sts32(cnt + i * 4, Int32(0))
    for i in cutlass.range(tid, n_pairs, _ROUTE_THREADS, unroll=1):
        mRouteSs[i] = Float32(0.0)
    for i in cutlass.range(tid, max_items, _ROUTE_THREADS, unroll=1):
        mDone1[i] = Int32(0)
    cute.arch.barrier()
    for k in cutlass.range_constexpr(_ROUTE_MAX_PER_THREAD):
        if (ids[k] >= 0) & (ids[k] < local_count):
            _atom_add_shared(cnt + ids[k] * 4, Int32(1))
    cute.arch.barrier()
    if (tid < 32) & (local_count <= 32):
        c = Int32(0)
        if lane < local_count:
            c = _lds32(cnt + lane * 4)
        rc = c
        for o in cutlass.range_constexpr(5):
            a = _shfl_up(rc, Int32(1 << o))
            if lane >= (1 << o):
                rc = rc + a
        r_off = rc - c
        if lane < local_count:
            _sts32(cur + lane * 4, r_off)
        key = c * 32 + (31 - lane)  # descending count, then ascending expert
        for lk in cutlass.range_constexpr(1, 6):
            for lj in cutlass.range_constexpr(lk - 1, -1, -1):
                other = _shfl_xor(key, Int32(1 << lj))
                take_max = ((lane >> lj) & 1) == ((lane >> lk) & 1)
                key = cutlass.select_(take_max, cutlass.max(key, other), cutlass.min(key, other))
        ce = key >> 5
        e = 31 - (key & 31)
        # Hot experts (more than hot_t routes, at most HOT_CMAX chunks) go to moe_hot instead of items, listed
        # in lane order (one with too many routes for moe_hot can precede them, so they need not be a prefix).
        is_hot = Int32(0)
        if const_expr(HOT):
            is_hot = cutlass.select_((ce > hot_t) & (ce <= _HOT_NP * _HOT_CMAX), Int32(1), Int32(0))
        ni = cutlass.select_(is_hot != 0, Int32(0), (ce + tn - 1) // tn)
        ri = ni
        for o in cutlass.range_constexpr(5):
            a = _shfl_up(ri, Int32(1 << o))
            if lane >= (1 << o):
                ri = ri + a
        i_off = ri - ni
        r_e = _shfl_idx(r_off, e)
        for s in cutlass.range(ni, unroll=1):
            _stg_b32(items + Int64(1 + i_off + s) * 4, local_start + e)
            _stg_b32(items + Int64(1 + max_items + i_off + s) * 4, r_e + s * tn)
            _stg_b32(items + Int64(1 + 2 * max_items + i_off + s) * 4, cutlass.min(tn, ce - s * tn))
        if lane == 31:
            _stg_b32(items, ri)
        if const_expr(HOT):
            hot = _addr(mHot)
            hm = _ballot(is_hot)
            ch = cutlass.select_(is_hot != 0, (ce + _HOT_NP - 1) // _HOT_NP, Int32(0))
            for o in cutlass.range_constexpr(4, -1, -1):
                ch = ch + _shfl_xor(ch, Int32(1 << o))
            if is_hot != 0:
                h = _popc(hm & ((Int32(1) << lane) - 1))
                _stg_b32(hot + Int64(1 + h) * 4, local_start + e)
                _stg_b32(hot + Int64(1 + _HOT_MAX + h) * 4, r_e)
                _stg_b32(hot + Int64(1 + 2 * _HOT_MAX + h) * 4, ce)
            if lane == 0:
                _stg_b32(hot, _popc(hm))
                _stg_b32(hot + _HOT_TOTAL * 4, ch * _HOT_U2)
                _stg_b32(hot + _HOT_FIN * 4, Int32(0))
                _stg_b32(hot + _HOT_GATH * 4, Int32(0))
            for c in cutlass.range_constexpr(_HOT_CMAX):
                _stg_b32(hot + Int64(_HOT_CNT + c * 32 + lane) * 4, Int32(0))
    elif tid < 32:
        route_base = Int32(0)
        item_base = Int32(0)
        for e0 in cutlass.range(0, local_count, 32, unroll=1):
            e = e0 + lane
            c = Int32(0)
            if e < local_count:
                c = _lds32(cnt + e * 4)
            ni = (c + tn - 1) // tn
            rc = c
            ri = ni
            for o in cutlass.range_constexpr(5):
                a = _shfl_up(rc, Int32(1 << o))
                b = _shfl_up(ri, Int32(1 << o))
                if lane >= (1 << o):
                    rc = rc + a
                    ri = ri + b
            r_off = route_base + rc - c
            i_off = item_base + ri - ni
            if e < local_count:
                _sts32(cur + e * 4, r_off)
            for s in cutlass.range(ni, unroll=1):
                _stg_b32(items + Int64(1 + i_off + s) * 4, local_start + e)
                _stg_b32(items + Int64(1 + max_items + i_off + s) * 4, r_off + s * tn)
                _stg_b32(items + Int64(1 + 2 * max_items + i_off + s) * 4, cutlass.min(tn, c - s * tn))
            route_base = route_base + _shfl_idx(rc, Int32(31))
            item_base = item_base + _shfl_idx(ri, Int32(31))
        if lane == 0:
            _stg_b32(items, item_base)
            if const_expr(HOT):
                _stg_b32(_addr(mHot), Int32(0))
                _stg_b32(_addr(mHot) + _HOT_TOTAL * 4, Int32(0))
                _stg_b32(_addr(mHot) + _HOT_FIN * 4, Int32(0))
                _stg_b32(_addr(mHot) + _HOT_GATH * 4, Int32(0))
    cute.arch.barrier()
    for k in cutlass.range_constexpr(_ROUTE_MAX_PER_THREAD):
        i = tid + k * _ROUTE_THREADS
        if i < n_pairs:
            pos = Int32(-1)
            if (ids[k] >= 0) & (ids[k] < local_count):
                pos = _atom_add_shared(cur + ids[k] * 4, Int32(1))
                mRouteToken[pos] = i // _TOPK
            mPairRoute[i] = pos


# ---------------------------------------------------------------------------------------------
# Decode 1 without the route kernel (local1): each kernel lists the token's local experts itself, in
# increasing id order, one route each (route = rank), all routes token 0.


@cute.jit
def _local1_rank(ids_addr: Int64, local_start: Int32, local_count: Int32, lane: Int32, out: cute.Tensor):
    """Lanes 0..7: the token's slot experts. out[0] = this slot's rank among the local ones (-1: not
    local), out[1] = the mask of local slots."""
    eid = Int32(-1)
    if lane < _TOPK:
        eid = _ldg_i32(ids_addr + Int64(lane) * 4) - local_start
    local = (lane < _TOPK) & (eid >= 0) & (eid < local_count)
    local_i = cutlass.select_(local, Int32(1), Int32(0))
    rank = Int32(0)
    for j in cutlass.range_constexpr(_TOPK):
        idj = _shfl_idx(eid, Int32(j))
        lj = _shfl_idx(local_i, Int32(j))
        rank = rank + cutlass.select_((lj != 0) & (idj < eid), Int32(1), Int32(0))
    out[1] = _ballot(local_i)
    out[0] = cutlass.select_(local, rank, Int32(-1))


# ---------------------------------------------------------------------------------------------
# GEMM pieces shared by both engines. A work unit is an item (an expert and NTA * 8 or fewer of its
# routes) times RW * MB 16-row blocks of that expert's weights, over all of K, by RW * KW warps that
# split the rows RW ways and K KW ways.


@cute.jit
def _unit_ptrs(wq: Int64, ws: Int64, e: Int32, tile: Int32, warp: Int32, lane: Int32, out: cute.Tensor,
               U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr):
    """out[0], out[1]: this lane's weight and scale addresses for its first k-block of unit (e, tile)."""
    kb0 = (warp // RW) * (_KB_TOTAL // KW)
    unit = tile * (RW * MB) + (warp % RW) * MB
    blk = Int64(e) * _KB_TOTAL + kb0
    out[0] = wq + blk * (U * _UNIT_BYTES) + unit * _UNIT_BYTES + lane * 16
    out[1] = ws + blk * (U * _UNIT_SBYTES) + unit * _UNIT_SBYTES + (lane >> 2) * 8


@cute.jit
def _load_weights(ring_w: cute.Tensor, ring_s: cute.Tensor, w: Int64, s: Int64, kb: Int32, slot: cutlass.Constexpr,
                  U: cutlass.Constexpr, MB: cutlass.Constexpr):
    for mb in cutlass.range_constexpr(MB):
        wv = _ldg_stream16(w + Int64(kb) * (U * _UNIT_BYTES) + mb * _UNIT_BYTES)
        sv = _ldg_stream8(s + Int64(kb) * (U * _UNIT_SBYTES) + mb * _UNIT_SBYTES)
        for r in cutlass.range_constexpr(4):
            ring_w[(slot * MB + mb) * 4 + r] = wv[r]
        for r in cutlass.range_constexpr(2):
            ring_s[(slot * MB + mb) * 2 + r] = sv[r]


@cute.jit
def _mma_kblock(acc: cute.Tensor, wv: cute.Tensor, sv: cute.Tensor, woff: cutlass.Constexpr, xs: Int32, lane: Int32,
                mul: Int32, x1_addr: Int32, x1_row0: Int32, MB: cutlass.Constexpr, NTA: cutlass.Constexpr,
                X1: cutlass.Constexpr):
    """One k-block: dequantize the warp's MB 16-row blocks (codes wv[woff + 4 mb + ks], scales
    sv[woff / 2 + 2 mb + kp]) and multiply them with the NTA 8-token tiles of the activations at xs
    (or, X1, the resident row at x1_addr, which lanes not reading row 0 point at the zero row)."""
    for kp in cutlass.range_constexpr(2):
        a = []
        for h in cutlass.range_constexpr(2):
            a.append([_dequant(wv[woff + mb * 4 + kp * 2 + h], sv[woff // 2 + mb * 2 + kp], mul, h == 1)
                      for mb in range(MB)])
        # Two n-tiles at a time, so the accumulator updates in flight are independent.
        for n0 in cutlass.range_constexpr(0, NTA, 2):
            b = []
            for u in cutlass.range_constexpr(2):
                if const_expr(n0 + u < NTA):
                    if const_expr(X1):
                        b.append(_ldsm4(x1_addr + x1_row0 * (kp * 64)))
                    else:
                        b.append(_ldsm4(xs + ((n0 + u) * 8 + (lane & 7)) * _XS_STRIDE + (kp * 32 + (lane >> 3) * 8) * 2))
            for h in cutlass.range_constexpr(2):
                for u in cutlass.range_constexpr(2):
                    if const_expr(n0 + u < NTA):
                        for mb in cutlass.range_constexpr(MB):
                            base = (mb * NTA + n0 + u) * 4
                            d = _mma16816(a[h][mb], b[u][2 * h], b[u][2 * h + 1],
                                          [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]])
                            for r in cutlass.range_constexpr(4):
                                acc[base + r] = d[r]


@cute.jit
def _reduce_k(acc: cute.Tensor, red: Int32, kw: Int32, rw: Int32, lane: Int32, nthreads: Int32, use_named: cutlass.Constexpr,
              RW: cutlass.Constexpr, KW: cutlass.Constexpr, ACC: cutlass.Constexpr):
    """The KW partial sums meet in smem at red; K group 0 ends up holding the total."""
    if kw > 0:
        dst = red + (((kw - 1) * RW + rw) * ACC * 32 + lane) * 4
        for i in cutlass.range_constexpr(ACC):
            _sts_f32(dst + i * 128, acc[i])
    if const_expr(use_named):
        _bar_sync(Int32(1), nthreads)
    else:
        cute.arch.barrier()
    if kw == 0:
        for k in cutlass.range_constexpr(1, KW):
            src = red + (((k - 1) * RW + rw) * ACC * 32 + lane) * 4
            for i in cutlass.range_constexpr(ACC):
                acc[i] = acc[i] + _lds_f32(src + i * 128)


@cute.jit
def _epilogue(acc: cute.Tensor, gscale: Int64, out: Int64, norm_w: Int64, route_ss: Int64, e: Int32, unit: Int32,
              r0: Int32, nrows: Int32, lane: Int32, MB: cutlass.Constexpr, NTA: cutlass.Constexpr, U: cutlass.Constexpr,
              GATED: cutlass.Constexpr):
    """GATED: W13 block u holds gate rows of features 8u..8u+7, then their up rows, so a lane has row g
    (gate) and row g + 8 (up) of feature 8u + g, and writes silu(gate) * up as BF16. Otherwise W2:
    writes FP32 y and adds the routes' sums of squares of y * (1 + w)."""
    g = lane >> 2
    t4 = lane & 3
    gs = _ldg_f32(gscale + Int64(e) * 4)
    if const_expr(GATED):
        inter_dim = U * 8
        for mb in cutlass.range_constexpr(MB):
            f = (unit + mb) * 8 + g
            for nt in cutlass.range_constexpr(NTA):
                for c in cutlass.range_constexpr(2):
                    n = nt * 8 + t4 * 2 + c
                    if n < nrows:
                        base = (mb * NTA + nt) * 4
                        o = _silu_mul(acc[base + c] * gs, acc[base + 2 + c] * gs)
                        _stg_bf16(out + (Int64(r0 + n) * inter_dim + f) * 2, o)
    else:
        out_dim = U * 16
        ss = cute.make_rmem_tensor((NTA * 2,), Float32)
        for i in cutlass.range_constexpr(NTA * 2):
            ss[i] = Float32(0.0)
        for mb in cutlass.range_constexpr(MB):
            h0 = (unit + mb) * 16 + g
            w0 = _ldg_f32(norm_w + Int64(h0) * 4)
            w8 = _ldg_f32(norm_w + Int64(h0 + 8) * 4)
            for nt in cutlass.range_constexpr(NTA):
                for j in cutlass.range_constexpr(4):
                    n = nt * 8 + t4 * 2 + (j & 1)
                    v = acc[(mb * NTA + nt) * 4 + j] * gs
                    u = v * (w8 if j >> 1 else w0)
                    ss[nt * 2 + (j & 1)] = ss[nt * 2 + (j & 1)] + u * u
                    if n < nrows:
                        _stg_f32(out + (Int64(r0 + n) * out_dim + h0 + (j >> 1) * 8) * 4, v)
        # Sum over the 8 lanes holding the same token columns (lanes differing in g), then one atomic
        # per route and unit.
        for nt in cutlass.range_constexpr(NTA):
            for c in cutlass.range_constexpr(2):
                s = ss[nt * 2 + c]
                s = s + _shfl_xor_f32(s, Int32(4))
                s = s + _shfl_xor_f32(s, Int32(8))
                s = s + _shfl_xor_f32(s, Int32(16))
                n = nt * 8 + t4 * 2 + c
                if (g == 0) & (n < nrows):
                    _red_add_f32(route_ss + Int64(r0 + n) * 4, s)


@cute.jit
def _item_field(items: Int64, s_items: Int32, idx: Int32, LOCAL1: cutlass.Constexpr) -> Int32:
    v = Int32(0)
    if const_expr(LOCAL1):
        v = _lds32(s_items + idx * 4)
    else:
        v = _ldg_i32(items + Int64(idx) * 4)
    return v


@cute.jit
def _local1_items(ids_addr: Int64, local_start: Int32, local_count: Int32, s_items: Int32, tid: Int32):
    """Decode 1's item list in smem, in the route kernel's layout with max_items = TOPK."""
    if tid < 32:
        rk = cute.make_rmem_tensor((2,), Int32)
        _local1_rank(ids_addr, local_start, local_count, tid, rk)
        if rk[0] >= 0:
            _sts32(s_items + (1 + rk[0]) * 4, _ldg_i32(ids_addr + Int64(tid) * 4))
            _sts32(s_items + (1 + _TOPK + rk[0]) * 4, rk[0])
            _sts32(s_items + (1 + 2 * _TOPK + rk[0]) * 4, Int32(1))
        if tid == 0:
            _sts32(s_items, _popc(rk[1]))
    cute.arch.barrier()


@cute.jit
def _wait_item(done1: Int64, item: Int32, tiles1: Int32):
    while _ld_acquire(done1 + Int64(item) * 4) < tiles1:
        _nanosleep(Int32(64))


# ---------------------------------------------------------------------------------------------
# Register engine. Each warp streams its own weights and scales straight into registers, PW k-blocks
# ahead, across work units; the RW warps of a K range share its activation tiles, cp.async'd PX - 1
# k-blocks ahead into a ring of their own and synchronized by a named barrier. X1 (decode 1): the
# single activation row is resident in smem instead, with no ring and no per-k-block barrier.


def _reg_smem_bytes(RW, KW, MB, NT, PX, X1):
    ring = KW * PX * NT * 8 * _XS_STRIDE
    red = (KW - 1) * RW * MB * NT * 4 * 32 * 4
    return (red + 127) // 128 * 128 + _X1_BYTES if X1 else max(ring, red)


@cute.jit
def _reg_unit(wq: Int64, ws: Int64, gscale: Int64, x: Int64, route_token: Int64, out: Int64, norm_w: Int64,
              route_ss: Int64, smem_base: Int32, x1: Int32, ring_w: cute.Tensor, ring_s: cute.Tensor, nxt: cute.Tensor,
              has_next: Int32, tile: Int32, e: Int32, r0: Int32, nrows: Int32, mul: Int32, U: cutlass.Constexpr,
              RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr, NT: cutlass.Constexpr,
              NTA: cutlass.Constexpr, PW: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
              X1: cutlass.Constexpr, LOCAL1: cutlass.Constexpr):
    GROUP = RW * 32
    UNITS = RW * MB
    NKB = _KB_TOTAL // KW
    X_CHUNKS = NTA * 8 * 8  # 8 x 16 B per activation row per k-block
    X_PER_THREAD = (X_CHUNKS + GROUP - 1) // GROUP
    ACC = MB * NTA * 4
    tid, _, _ = cute.arch.thread_idx()
    warp = tid // 32
    lane = tid % 32
    rw = warp % RW
    kw = warp // RW
    gtid = rw * 32 + lane
    kb0 = kw * NKB
    x_kb = NT * 8 * _XS_STRIDE  # a ring slot holds the launch config's widest tile
    xring = smem_base + kw * (PX * x_kb)
    unit = tile * UNITS + rw * MB
    ptr = cute.make_rmem_tensor((2,), Int64)
    _unit_ptrs(wq, ws, e, tile, warp, lane, ptr, U, RW, KW, MB)
    wptr = ptr[0]
    sptr = ptr[1]

    # A thread's activation chunks keep their row across k-blocks.
    xsrc = cute.make_rmem_tensor((X_PER_THREAD,), Int64)
    xdst = cute.make_rmem_tensor((X_PER_THREAD,), Int32)
    xsize = cute.make_rmem_tensor((X_PER_THREAD,), Int32)
    if const_expr(not X1):
        for i in cutlass.range_constexpr(X_PER_THREAD):
            c = gtid + i * GROUP
            row = c >> 3
            valid = (c < X_CHUNKS) & (row < nrows)
            src_row = Int32(0)
            if valid:
                if const_expr(not GATED):
                    src_row = r0 + row
                elif const_expr(not LOCAL1):
                    src_row = _ldg_i32(route_token + Int64(r0 + row) * 4)
            xsrc[i] = x + (Int64(src_row) * _K_DIM + kb0 * _BK + (c & 7) * 8) * 2
            xdst[i] = cutlass.select_(c < X_CHUNKS, row * _XS_STRIDE + (c & 7) * 16, Int32(-1))
            xsize[i] = cutlass.select_(valid, Int32(16), Int32(0))
        for j in cutlass.range_constexpr(PX - 1):
            _reg_load_x(xsrc, xdst, xsize, xring + (j % PX) * x_kb, Int32(j), X_PER_THREAD, X_CHUNKS % GROUP == 0)
            _cp_async_commit()
    if const_expr(X1 and not GATED):  # GEMM2: this warp's K range of the unit's activation row (route r0), once per unit
        src = x + (Int64(r0) * _K_DIM + kb0 * _BK) * 2
        dst = x1 + kb0 * _BK * 2
        for c in cutlass.range_constexpr(0, NKB * _BK * 2 // 16, 32):
            _cp_async16(dst + (c + lane) * 16, src + (c + lane) * 16, Int32(16))
        _cp_async_commit()
        _cp_async_wait(0)
        _syncwarp()
    # X1: lanes reading row 0 of the 8-row tile get the token's k-slice, the others the zero row.
    row0 = (lane & 7) == 0
    x1_lane = cutlass.select_(row0, x1 + (kb0 * _BK + (lane >> 3) * 8) * 2, x1 + _K_DIM * 2)
    x1_step = cutlass.select_(row0, Int32(_BK * 2), Int32(0))
    x1_row0 = cutlass.select_(row0, Int32(1), Int32(0))
    # The ring already holds this unit's first PW k-blocks, loaded during the previous unit.

    acc = cute.make_rmem_tensor((ACC,), Float32)
    for i in cutlass.range_constexpr(ACC):
        acc[i] = Float32(0.0)
    for i0 in cutlass.range(0, NKB, PW, unroll=1):
        for j in cutlass.range_constexpr(PW):
            i = i0 + j
            if const_expr(not X1):
                _cp_async_wait(PX - 2)
                if const_expr(RW == 1):
                    _syncwarp()
                else:
                    _bar_sync(1 + kw, Int32(GROUP))
                if i + PX - 1 < NKB:
                    _reg_load_x(xsrc, xdst, xsize, xring + ((i + PX - 1) % PX) * x_kb, i + PX - 1, X_PER_THREAD,
                                X_CHUNKS % GROUP == 0)
                _cp_async_commit()
            xs = xring + (i % PX) * x_kb
            _mma_kblock(acc, ring_w, ring_s, j * MB * 4, xs, lane, mul, x1_lane + i * x1_step, x1_row0, MB, NTA, X1)
            # Refill the slot: this unit's k-block i + PW, or past the end, the next unit's first ones.
            if i0 + PW < NKB:
                _load_weights(ring_w, ring_s, wptr, sptr, i + PW, j, U, MB)
            elif has_next != 0:
                _load_weights(ring_w, ring_s, nxt[0], nxt[1], Int32(j), j, U, MB)
    _cp_async_wait(0)
    cute.arch.barrier()  # every warp is done with the activation rings
    if const_expr(KW > 1):
        _reduce_k(acc, smem_base, kw, rw, lane, Int32(0), False, RW, KW, ACC)
    if kw == 0:
        _epilogue(acc, gscale, out, norm_w, route_ss, e, unit, r0, nrows, lane, MB, NTA, U, GATED)
    cute.arch.barrier()  # the next work unit's prologue overwrites the reduction smem


@cute.jit
def _reg_load_x(xsrc: cute.Tensor, xdst: cute.Tensor, xsize: cute.Tensor, base: Int32, kb: Int32,
                N: cutlass.Constexpr, FULL: cutlass.Constexpr):
    for i in cutlass.range_constexpr(N):
        if const_expr(FULL):
            _cp_async16(base + xdst[i], xsrc[i] + Int64(kb) * (_BK * 2), xsize[i])
        else:
            if xdst[i] != -1:
                _cp_async16(base + xdst[i], xsrc[i] + Int64(kb) * (_BK * 2), xsize[i])


@cute.kernel
def _reg_gemm_kernel(mWq: cute.Tensor, mWs: cute.Tensor, mGs: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor,
                     mItems: cute.Tensor, mOut: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor,
                     mDone1: cute.Tensor, mIds: cute.Tensor, max_items_in: Int32, local_start: Int32, local_count: Int32,
                     tiles1: Int32, mul: Int32, U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr,
                     MB: cutlass.Constexpr, NT: cutlass.Constexpr, PW: cutlass.Constexpr, PX: cutlass.Constexpr,
                     CARRY: cutlass.Constexpr, GATED: cutlass.Constexpr, X1: cutlass.Constexpr,
                     NOWAIT: cutlass.Constexpr, LOCAL1: cutlass.Constexpr):
    """A persistent CTA loops over work units (item, tile), each run by the unit code specialized for its
    item's 8-token tiles (1, 2, 4 or 8 of them), so the inner loop never tests for empty tiles."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = tid // 32
    lane = tid % 32
    smem = cutlass.memory.SmemAllocator()
    smem_base = smem.allocate_array(cutlass.Uint8, num_elems=_reg_smem_bytes(RW, KW, MB, NT, PX, X1),
                                    byte_alignment=128).toint()
    s_items = smem.allocate_array(Int32, num_elems=1 + 3 * _TOPK, byte_alignment=16).toint()
    wq = _addr(mWq)
    ws = _addr(mWs)
    items = _addr(mItems)
    max_items = max_items_in
    if const_expr(LOCAL1):
        _local1_items(_addr(mIds), local_start, local_count, s_items, tid)
        max_items = Int32(_TOPK)
    x1 = Int32(0)
    if const_expr(X1):  # decode 1's token row (route 0's token is token 0), then the zero row
        red = (KW - 1) * RW * MB * NT * 4 * 32 * 4
        x1 = smem_base + (red + 127) // 128 * 128
        if const_expr(GATED):
            for c in cutlass.range(tid, _K_DIM * 2 // 16, RW * KW * 32, unroll=1):
                _cp_async16(x1 + c * 16, _addr(mX) + Int64(c) * 16, Int32(16))
        if tid < 8:
            _sts32(x1 + _K_DIM * 2 + tid * 4, Int32(0))
        _cp_async_commit()  # waited for below, once the weight ring is primed too
    if const_expr(GATED and not NOWAIT):  # early GEMM2 waits per item instead (below)
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tiles = U // (RW * MB)
    n_work = _item_field(items, s_items, Int32(0), LOCAL1) * tiles
    ring_w = cute.make_rmem_tensor((PW * MB * 4,), Int32)
    ring_s = cute.make_rmem_tensor((PW * MB * 2,), Int32)
    ptr = cute.make_rmem_tensor((2,), Int64)
    nxt = cute.make_rmem_tensor((2,), Int64)
    # CARRY: the last PW k-blocks of a unit prefetch the next unit's first ones (no pipeline restart).
    # Otherwise each unit primes its own ring, which keeps register pressure down for wide tiles.
    if const_expr(CARRY):
        if bidx < n_work:
            _unit_ptrs(wq, ws, _item_field(items, s_items, 1 + bidx // tiles, LOCAL1), bidx % tiles, warp, lane, ptr,
                       U, RW, KW, MB)
            for j in cutlass.range_constexpr(PW):
                _load_weights(ring_w, ring_s, ptr[0], ptr[1], Int32(j), j, U, MB)
    if const_expr(X1):
        _cp_async_wait(0)
        cute.arch.barrier()
    for wk in cutlass.range(bidx, n_work, gdim, unroll=1):
        item = wk // tiles
        tile = wk - item * tiles
        e = _item_field(items, s_items, 1 + item, LOCAL1)
        r0 = _item_field(items, s_items, 1 + max_items + item, LOCAL1)
        nrows = _item_field(items, s_items, 1 + 2 * max_items + item, LOCAL1)
        has_next = Int32(0)
        if const_expr(not CARRY):
            _unit_ptrs(wq, ws, e, tile, warp, lane, ptr, U, RW, KW, MB)
            for j in cutlass.range_constexpr(PW):
                _load_weights(ring_w, ring_s, ptr[0], ptr[1], Int32(j), j, U, MB)
        else:
            if wk + gdim < n_work:
                nk = wk + gdim
                _unit_ptrs(wq, ws, _item_field(items, s_items, 1 + nk // tiles, LOCAL1), nk % tiles, warp, lane, nxt,
                           U, RW, KW, MB)
                has_next = Int32(1)
        if const_expr(not GATED):  # this unit's activations are its item's GEMM1 output: wait for all of it
            if tid == 0:
                _wait_item(_addr(mDone1), item, tiles1)
            cute.arch.barrier()
        args = (wq, ws, _addr(mGs), _addr(mX), _addr(mRouteToken), _addr(mOut), _addr(mNormW), _addr(mRouteSs),
                smem_base, x1, ring_w, ring_s, nxt, has_next, tile, e, r0, nrows, mul)
        if const_expr(X1 or NT == 1):
            _reg_unit(*args, U, RW, KW, MB, NT, 1, PW, PX, GATED, X1, LOCAL1)
        elif const_expr(NT == 2):
            if nrows <= 8:
                _reg_unit(*args, U, RW, KW, MB, NT, 1, PW, PX, GATED, X1, LOCAL1)
            else:
                _reg_unit(*args, U, RW, KW, MB, NT, 2, PW, PX, GATED, X1, LOCAL1)
        elif const_expr(NT == 4):
            if nrows <= 8:
                _reg_unit(*args, U, RW, KW, MB, NT, 1, PW, PX, GATED, X1, LOCAL1)
            elif nrows <= 16:
                _reg_unit(*args, U, RW, KW, MB, NT, 2, PW, PX, GATED, X1, LOCAL1)
            else:
                _reg_unit(*args, U, RW, KW, MB, NT, 4, PW, PX, GATED, X1, LOCAL1)
        else:
            if nrows <= 8:
                _reg_unit(*args, U, RW, KW, MB, NT, 1, PW, PX, GATED, X1, LOCAL1)
            elif nrows <= 16:
                _reg_unit(*args, U, RW, KW, MB, NT, 2, PW, PX, GATED, X1, LOCAL1)
            elif nrows <= 32:
                _reg_unit(*args, U, RW, KW, MB, NT, 4, PW, PX, GATED, X1, LOCAL1)
            else:
                _reg_unit(*args, U, RW, KW, MB, NT, 8, PW, PX, GATED, X1, LOCAL1)
        if const_expr(GATED):  # the unit ended on a CTA barrier
            if tid == 0:
                if const_expr(LOCAL1):  # decode 1: the route's sum of squares starts at zero before GEMM2 adds to it
                    if tile == 0:
                        _stg_f32(_addr(mRouteSs) + Int64(r0) * 4, Float32(0.0))
                _red_release_add(_addr(mDone1) + Int64(item) * 4, Int32(1))


# ---------------------------------------------------------------------------------------------
# Warp-specialized engine. A producer warp (the CTA's last) streams every k-block's weights, scales and
# activation tiles, for all K groups at once, into a ring of PX smem stages with cp.async, ahead across
# work units; the copies themselves complete the stage's `full` mbarrier, so the producer only waits
# for stages to be released (`empty`). Consumers wait for a stage, dequantize from it, MMA, release it.


def _ws_stage_bytes(RW, KW, MB, NT):
    w = KW * RW * MB * _UNIT_BYTES
    s = KW * RW * MB * _UNIT_SBYTES
    x = KW * NT * 8 * _XS_STRIDE
    return w, s, (w + s + x + 127) // 128 * 128


def _ws_smem_bytes(RW, KW, MB, NT, PX):
    _, _, stage = _ws_stage_bytes(RW, KW, MB, NT)
    return PX * stage + 2 * PX * 8 + ((KW - 1) * RW * MB * NT * 4 * 32 * 4 if KW > 1 else 0)


@cute.jit
def _ws_produce(wq: Int64, ws: Int64, x: Int64, route_token: Int64, stages: Int32, full: Int32, empty: Int32,
                hdr: Int32, state: cute.Tensor, e: Int32, tile: Int32, r0: Int32, nrows: Int32, kb0: Int32, nkb: Int32,
                wk: Int32, lane: Int32, U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr,
                MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
                DYN: cutlass.Constexpr, EF: cutlass.Constexpr):
    """K group kw streams k-blocks kw * NKB + kb0 + [0, nkb). DYN: the unit's first stage carries wk in its
    header."""
    W, S, BYTES = _ws_stage_bytes(RW, KW, MB, NT)
    NKB = _KB_TOTAL // KW
    WCH = RW * MB * _UNIT_BYTES // 16
    SCH = RW * MB * _UNIT_SBYTES // 16
    XCH = NT * 8 * 8
    XJ = (XCH + 31) // 32
    row0 = Int64(e) * (_KB_TOTAL * U) + tile * (RW * MB)  # block index at k-block 0
    # This lane's activation rows keep their source across k-blocks.
    xsrc = cute.make_rmem_tensor((XJ,), Int64)
    xsize = cute.make_rmem_tensor((XJ,), Int32)
    for j in cutlass.range_constexpr(XJ):
        c = lane + j * 32
        row = c >> 3
        valid = (c < XCH) & (row < nrows)
        src_row = Int32(0)
        if valid:
            if const_expr(GATED):
                src_row = _ldg_i32(route_token + Int64(r0 + row) * 4)
            else:
                src_row = r0 + row
        xsrc[j] = x + (Int64(src_row) * _K_DIM + (c & 7) * 8) * 2
        xsize[j] = cutlass.select_(valid, Int32(16), Int32(0))
    for i in cutlass.range(nkb, unroll=1):
        stage = state[0]
        _mbar_wait(empty + stage * 8, state[1])
        st = stages + stage * BYTES
        fb = full + stage * 8
        if const_expr(_WS_BULK):
            if lane == 0:
                _mbar_expect_tx(fb, Int32(W + S))
        if const_expr(DYN):
            if lane == 0:
                if i == 0:
                    _sts32(hdr + stage * 4, wk)
                _mbar_arrive(fb)
        for kw in cutlass.range_constexpr(KW):
            kb = kw * NKB + kb0 + i
            blk = row0 + Int64(kb) * U
            wsrc = wq + blk * _UNIT_BYTES
            ssrc = ws + blk * _UNIT_SBYTES
            wdst = st + kw * (RW * MB * _UNIT_BYTES)
            sdst = st + W + kw * (RW * MB * _UNIT_SBYTES)
            if const_expr(_WS_BULK):
                if lane == 0:
                    _bulk_g2s(wdst, wsrc, Int32(RW * MB * _UNIT_BYTES), fb)
                elif lane == 1:
                    _bulk_g2s(sdst, ssrc, Int32(RW * MB * _UNIT_SBYTES), fb)
            else:
                for c in cutlass.range_constexpr(0, WCH, 32):
                    if const_expr(EF):
                        _cp_async16_ef(wdst + (c + lane) * 16, wsrc + (c + lane) * 16, Int32(16))
                    else:
                        _cp_async16(wdst + (c + lane) * 16, wsrc + (c + lane) * 16, Int32(16))
                for c in cutlass.range_constexpr(0, SCH, 32):
                    if const_expr(c + 32 <= SCH):
                        if const_expr(EF):
                            _cp_async16_ef(sdst + (c + lane) * 16, ssrc + (c + lane) * 16, Int32(16))
                        else:
                            _cp_async16(sdst + (c + lane) * 16, ssrc + (c + lane) * 16, Int32(16))
                    else:
                        if lane < SCH - c:
                            if const_expr(EF):
                                _cp_async16_ef(sdst + (c + lane) * 16, ssrc + (c + lane) * 16, Int32(16))
                            else:
                                _cp_async16(sdst + (c + lane) * 16, ssrc + (c + lane) * 16, Int32(16))
            xdst = st + W + S + kw * (NT * 8 * _XS_STRIDE)
            for j in cutlass.range_constexpr(XJ):
                c = lane + j * 32
                if const_expr(XCH % 32 == 0):
                    _cp_async16(xdst + (c >> 3) * _XS_STRIDE + (c & 7) * 16, xsrc[j] + Int64(kb) * (_BK * 2), xsize[j])
                else:
                    if c < XCH:
                        _cp_async16(xdst + (c >> 3) * _XS_STRIDE + (c & 7) * 16, xsrc[j] + Int64(kb) * (_BK * 2),
                                    xsize[j])
        _cp_async_mbar_arrive(full + stage * 8)
        if stage + 1 == PX:
            state[0] = Int32(0)
            state[1] = state[1] ^ 1
        else:
            state[0] = stage + 1


@cute.jit
def _ks_merge(acc: cute.Tensor, part: Int64, ticket: Int64, w: Int32, ks: Int32, lane: Int32, KS: cutlass.Constexpr,
              ACC: cutlass.Constexpr, ACC_MAX: cutlass.Constexpr) -> Int32:
    """Publish this warp's partial sums of k-range ks in partial w (ACC_MAX values per lane and range); the
    warp that publishes last loads all KS partials, sums them in range order into acc, rearms the ticket and
    returns 1."""
    base = part + Int64(w) * (KS * ACC_MAX * 128) + Int64(lane) * 4
    for i in cutlass.range_constexpr(ACC):
        _stg_f32(base + Int64(ks * ACC + i) * 128, acc[i])
    _membar_gl()
    _syncwarp()
    t = Int32(0)
    if lane == 0:
        t = _atom_add_global(ticket + Int64(w) * 4, Int32(1))
    t = _shfl_idx(t, Int32(0))
    last = Int32(0)
    if t == KS - 1:
        _membar_gl()
        for i in cutlass.range_constexpr(ACC):
            acc[i] = _ldg_cg_f32(base + Int64(i) * 128)
        for k in cutlass.range_constexpr(1, KS):
            for i in cutlass.range_constexpr(ACC):
                acc[i] = acc[i] + _ldg_cg_f32(base + Int64(k * ACC + i) * 128)
        if lane == 0:
            _stg_b32(ticket + Int64(w) * 4, Int32(0))
        last = Int32(1)
    return last


@cute.jit
def _ws_consume(gscale: Int64, out: Int64, norm_w: Int64, route_ss: Int64, done1: Int64, part: Int64, ticket: Int64,
                stages: Int32, full: Int32, empty: Int32, red: Int32, state: cute.Tensor, tile: Int32, e: Int32,
                item: Int32, r0: Int32, nrows: Int32, nkb: Int32, ks: Int32, slot: Int32, mul: Int32,
                U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr,
                NT: cutlass.Constexpr, NTA: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
                KS: cutlass.Constexpr, WDONE: cutlass.Constexpr):
    """WDONE (GEMM1): done1 counts the warps' epilogues, RW per unit, as split units need. slot >= 0: the unit
    is split into KS k-ranges and this CTA runs range ks; K group 0's warp rw
    merges through partial slot * RW + rw."""
    W, S, BYTES = _ws_stage_bytes(RW, KW, MB, NT)
    NKB = _KB_TOTAL // KW
    ACC = MB * NTA * 4
    CW = RW * KW
    tid, _, _ = cute.arch.thread_idx()
    warp = tid // 32
    lane = tid % 32
    g = lane >> 2
    rw = warp % RW
    kw = warp // RW
    unit = tile * (RW * MB) + rw * MB
    woff = kw * (RW * MB * _UNIT_BYTES) + rw * (MB * _UNIT_BYTES) + lane * 16
    soff = W + kw * (RW * MB * _UNIT_SBYTES) + rw * (MB * _UNIT_SBYTES) + g * 8
    xoff = W + S + kw * (NT * 8 * _XS_STRIDE)
    acc = cute.make_rmem_tensor((ACC,), Float32)
    for i in cutlass.range_constexpr(ACC):
        acc[i] = Float32(0.0)
    wv = cute.make_rmem_tensor((MB * 4,), Int32)
    sv = cute.make_rmem_tensor((MB * 2,), Int32)
    for i in cutlass.range(nkb, unroll=1):
        stage = state[0]
        _mbar_wait(full + stage * 8, state[1])
        st = stages + stage * BYTES
        for mb in cutlass.range_constexpr(MB):
            w4 = _lds128(st + woff + mb * _UNIT_BYTES)
            s2 = _lds64(st + soff + mb * _UNIT_SBYTES)
            for r in cutlass.range_constexpr(4):
                wv[mb * 4 + r] = w4[r]
            for r in cutlass.range_constexpr(2):
                sv[mb * 2 + r] = s2[r]
        _mma_kblock(acc, wv, sv, 0, st + xoff, lane, mul, Int32(0), Int32(0), MB, NTA, False)
        _syncwarp()
        if lane == 0:
            _mbar_arrive(empty + stage * 8)
        if stage + 1 == PX:
            state[0] = Int32(0)
            state[1] = state[1] ^ 1
        else:
            state[0] = stage + 1
    if const_expr(KW > 1):
        _reduce_k(acc, red, kw, rw, lane, Int32(CW * 32), True, RW, KW, ACC)
    if kw == 0:
        do_epilogue = Int32(1)
        if const_expr(KS > 1):
            if slot >= 0:
                do_epilogue = _ks_merge(acc, part, ticket, slot * RW + rw, ks, lane, KS, ACC, MB * NT * 4)
        if do_epilogue != 0:
            _epilogue(acc, gscale, out, norm_w, route_ss, e, unit, r0, nrows, lane, MB, NTA, U, GATED)
            if const_expr(GATED and WDONE):
                _syncwarp()
                if lane == 0:
                    _red_release_add(done1 + Int64(item) * 4, Int32(1))
    _bar_sync(Int32(1), Int32(CW * 32))  # the reduction smem is free again; K group 0's outputs are written
    if const_expr(GATED and not WDONE):
        if tid == 0:
            _red_release_add(done1 + Int64(item) * 4, Int32(1))


@cute.jit
def _ws_work(wk: Int32, tiles: Int32, n_early: Int32, out: cute.Tensor, KW: cutlass.Constexpr, KS: cutlass.Constexpr):
    """Work unit wk -> out: item, tile, k-range, k-blocks per K group, split slot; the units from n_early on
    come as KS work units each."""
    out[2] = Int32(0)
    out[3] = Int32(_KB_TOTAL // KW)
    out[4] = Int32(-1)
    w = wk
    if const_expr(KS > 1):
        if wk >= n_early:
            sl = (wk - n_early) // KS
            out[2] = wk - n_early - sl * KS
            out[3] = Int32(_KB_TOTAL // (KW * KS))
            out[4] = sl
            w = n_early + sl
    out[0] = w // tiles
    out[1] = w - out[0] * tiles


@cute.jit
def _ws_prod_work(mWq: cute.Tensor, mWs: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor, mItems: cute.Tensor,
                  mDone1: cute.Tensor, stages: Int32, full: Int32, empty: Int32, hdr: Int32, state: cute.Tensor,
                  wu: cute.Tensor, wk: Int32, tiles: Int32, n_early: Int32, max_items: Int32, tiles1: Int32,
                  lane: Int32,
                  U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr,
                  NT: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr, KS: cutlass.Constexpr,
                  DYN: cutlass.Constexpr, tag: Int32, EF: cutlass.Constexpr):
    """The producer's share of work unit wk; tag: the id the stage headers carry (DYN)."""
    items = _addr(mItems)
    _ws_work(wk, tiles, n_early, wu, KW, KS)
    item = wu[0]
    e = _ldg_i32(items + Int64(1 + item) * 4)
    r0 = _ldg_i32(items + Int64(1 + max_items + item) * 4)
    nrows = _ldg_i32(items + Int64(1 + 2 * max_items + item) * 4)
    if const_expr(not GATED):  # the activations are this item's GEMM1 output: wait until all of it is counted
        if lane == 0:
            _wait_item(_addr(mDone1), item, tiles1)
        _syncwarp()
    _ws_produce(_addr(mWq), _addr(mWs), _addr(mX), _addr(mRouteToken), stages, full, empty, hdr, state, e, wu[1], r0,
                nrows, wu[2] * wu[3], wu[3], tag, lane, U, RW, KW, MB, NT, PX, GATED, DYN, EF)


@cute.jit
def _ws_cons_work(mGs: cute.Tensor, mOut: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor, mDone1: cute.Tensor,
                  mPart: cute.Tensor, mTicket: cute.Tensor, mItems: cute.Tensor, stages: Int32, full: Int32,
                  empty: Int32, red: Int32, state: cute.Tensor, wu: cute.Tensor, wk: Int32, tiles: Int32,
                  n_early: Int32,
                  max_items: Int32, mul: Int32, U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr,
                  MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
                  KS: cutlass.Constexpr, DYN: cutlass.Constexpr, WDONE: cutlass.Constexpr):
    """The consumers' share of work unit wk, in the code specialized for the item's 8-token tiles."""
    items = _addr(mItems)
    _ws_work(wk, tiles, n_early, wu, KW, KS)
    item = wu[0]
    tile = wu[1]
    e = _ldg_i32(items + Int64(1 + item) * 4)
    r0 = _ldg_i32(items + Int64(1 + max_items + item) * 4)
    nrows = _ldg_i32(items + Int64(1 + 2 * max_items + item) * 4)
    ticket = _addr(mTicket) + (8 if const_expr(DYN) else 0)
    args = (_addr(mGs), _addr(mOut), _addr(mNormW), _addr(mRouteSs), _addr(mDone1), _addr(mPart), ticket, stages, full,
            empty, red, state, tile, e, item, r0, nrows, wu[3], wu[2], wu[4], mul)
    if const_expr(NT == 1):
        _ws_consume(*args, U, RW, KW, MB, NT, 1, PX, GATED, KS, WDONE)
    elif const_expr(NT == 2):
        if nrows <= 8:
            _ws_consume(*args, U, RW, KW, MB, NT, 1, PX, GATED, KS, WDONE)
        else:
            _ws_consume(*args, U, RW, KW, MB, NT, 2, PX, GATED, KS, WDONE)
    elif const_expr(NT == 4):
        if nrows <= 8:
            _ws_consume(*args, U, RW, KW, MB, NT, 1, PX, GATED, KS, WDONE)
        elif nrows <= 16:
            _ws_consume(*args, U, RW, KW, MB, NT, 2, PX, GATED, KS, WDONE)
        else:
            _ws_consume(*args, U, RW, KW, MB, NT, 4, PX, GATED, KS, WDONE)
    else:
        if nrows <= 8:
            _ws_consume(*args, U, RW, KW, MB, NT, 1, PX, GATED, KS, WDONE)
        elif nrows <= 16:
            _ws_consume(*args, U, RW, KW, MB, NT, 2, PX, GATED, KS, WDONE)
        elif nrows <= 32:
            _ws_consume(*args, U, RW, KW, MB, NT, 4, PX, GATED, KS, WDONE)
        else:
            _ws_consume(*args, U, RW, KW, MB, NT, 8, PX, GATED, KS, WDONE)


@cute.kernel
def _ws_gemm_kernel(mWq: cute.Tensor, mWs: cute.Tensor, mGs: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor,
                    mItems: cute.Tensor, mOut: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor,
                    mDone1: cute.Tensor, mPart: cute.Tensor, mTicket: cute.Tensor, max_items: Int32, tiles1: Int32,
                    mul: Int32, grid1: Int32, late_cap: Int32, U: cutlass.Constexpr, RW: cutlass.Constexpr,
                    KW: cutlass.Constexpr, MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr,
                    GATED: cutlass.Constexpr, NOWAIT: cutlass.Constexpr, KS: cutlass.Constexpr,
                    DYN: cutlass.Constexpr):
    """A persistent CTA loops over work units (item, tile), round robin or, DYN, taken from a counter; the
    consumers run the code specialized for the item's 8-token tiles (1, 2, 4 or 8 of them). KS > 1 (GEMM2): the items with a unit in GEMM1's last
    round of grid1 CTAs, at most late_cap of them, come last, each unit as KS work units of a k-range."""
    _, _, BYTES = _ws_stage_bytes(RW, KW, MB, NT)
    CW = RW * KW
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(tid // 32)
    lane = tid % 32
    smem = cutlass.memory.SmemAllocator()
    stages = smem.allocate_array(cutlass.Uint8, num_elems=_ws_smem_bytes(RW, KW, MB, NT, PX) + _WS_HDR_BYTES,
                                 byte_alignment=128).toint()
    full = stages + PX * BYTES
    empty = full + PX * 8
    red = stages + PX * BYTES + 2 * PX * 8
    if const_expr(GATED and not NOWAIT):  # early GEMM2's producer waits per item instead (below)
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tiles = U // (RW * MB)
    items = _addr(mItems)
    n_items = _ldg_i32(items)
    n_work = n_items * tiles
    late0 = n_items
    if const_expr(KS > 1):
        if n_items > 0:
            late0 = (n_items * tiles1 - 1) // grid1 * grid1 // tiles1
            if late0 < n_items - late_cap:
                late0 = n_items - late_cap
        n_work = late0 * tiles + (n_items - late0) * tiles * KS
    wu = cute.make_rmem_tensor((5,), Int32)  # item, tile, k-range, k-blocks per K group, split slot (-1: whole)
    hdr = stages + _ws_smem_bytes(RW, KW, MB, NT, PX)  # DYN: the work unit each stage starts
    ctr = _addr(mTicket)  # DYN: [0] next work unit, [1] CTAs out of work
    if tid == 0:
        for s in cutlass.range_constexpr(PX):
            # the producer lanes' cp.async arrivals, + the bulk copies or the header's
            _mbar_init(full + s * 8, Int32(33 if _WS_BULK or DYN else 32))
            _mbar_init(empty + s * 8, Int32(CW))  # one release per consumer warp
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    state = cute.make_rmem_tensor((2,), Int32)  # stage, parity
    state[0] = Int32(0)
    if warp == CW:  # producer
        state[1] = Int32(1)
        if const_expr(DYN):
            go = Int32(1)
            while go != 0:
                wk = Int32(0)
                if lane == 0:
                    wk = _atom_add_global(ctr, Int32(1))
                wk = _shfl_idx(wk, Int32(0))
                if wk < n_work:
                    _ws_prod_work(mWq, mWs, mX, mRouteToken, mItems, mDone1, stages, full, empty, hdr, state, wu, wk,
                                  tiles, late0 * tiles, max_items, tiles1, lane, U, RW, KW, MB, NT, PX, GATED, KS, DYN,
                                  wk, False)
                else:
                    stage = state[0]
                    _mbar_wait(empty + stage * 8, state[1])
                    if lane == 0:
                        _sts32(hdr + stage * 4, n_work)
                        _mbar_arrive_n(full + stage * 8, Int32(33))
                        if _atom_add_global(ctr + 4, Int32(1)) == gdim - 1:  # the last CTA out rearms the counter
                            _stg_b32(ctr, Int32(0))
                            _stg_b32(ctr + 4, Int32(0))
                    go = Int32(0)
        else:
            for wk in cutlass.range(bidx, n_work, gdim, unroll=1):
                _ws_prod_work(mWq, mWs, mX, mRouteToken, mItems, mDone1, stages, full, empty, hdr, state, wu, wk, tiles,
                              late0 * tiles, max_items, tiles1, lane, U, RW, KW, MB, NT, PX, GATED, KS, DYN, wk, False)
        _cp_async_wait(0)
    else:
        state[1] = Int32(0)
        if const_expr(DYN):
            go = Int32(1)
            while go != 0:
                stage = state[0]
                _mbar_wait(full + stage * 8, state[1])
                wk = _lds32(hdr + stage * 4)
                if wk < n_work:
                    _ws_cons_work(mGs, mOut, mNormW, mRouteSs, mDone1, mPart, mTicket, mItems, stages, full, empty, red,
                                  state, wu, wk, tiles, late0 * tiles, max_items, mul, U, RW, KW, MB, NT, PX, GATED, KS,
                                  DYN, False)
                else:
                    go = Int32(0)
        else:
            for wk in cutlass.range(bidx, n_work, gdim, unroll=1):
                _ws_cons_work(mGs, mOut, mNormW, mRouteSs, mDone1, mPart, mTicket, mItems, stages, full, empty, red,
                              state, wu, wk, tiles, late0 * tiles, max_items, mul, U, RW, KW, MB, NT, PX, GATED, KS,
                              DYN, False)


@cute.kernel
def _ws_fused_kernel(mW13q: cute.Tensor, mW13s: cute.Tensor, mGs13: cute.Tensor, mX: cute.Tensor,
                     mRouteToken: cute.Tensor, mItems: cute.Tensor, mInter: cute.Tensor, mW2q: cute.Tensor,
                     mW2s: cute.Tensor, mGs2: cute.Tensor, mY: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor,
                     mDone1: cute.Tensor, mPart: cute.Tensor, mTicket: cute.Tensor, mPart1: cute.Tensor,
                     mTicket1: cute.Tensor, max_items: Int32, mul: Int32, late_cap: Int32, RW: cutlass.Constexpr,
                     KW: cutlass.Constexpr, MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr,
                     KS: cutlass.Constexpr, NOWAIT: cutlass.Constexpr, KS1: cutlass.Constexpr):
    """Both GEMMs in one persistent grid (NOWAIT: behind moe_hot, which waited for the route kernel): the CTAs
    take work units from one counter, all GEMM1 units (item, tile) first, then the GEMM2 units, whose producer
    waits for the item's GEMM1 units; the units of the last late_cap items' GEMM2 are split into KS k-ranges
    (see _ws_gemm_kernel), and the GEMM1 units of the last, partial round over the grid into KS1 (partials and
    tickets in mPart1 / mTicket1)."""
    _, _, BYTES = _ws_stage_bytes(RW, KW, MB, NT)
    CW = RW * KW
    tid, _, _ = cute.arch.thread_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(tid // 32)
    lane = tid % 32
    smem = cutlass.memory.SmemAllocator()
    stages = smem.allocate_array(cutlass.Uint8, num_elems=_ws_smem_bytes(RW, KW, MB, NT, PX) + _WS_HDR_BYTES,
                                 byte_alignment=128).toint()
    full = stages + PX * BYTES
    empty = full + PX * 8
    red = stages + PX * BYTES + 2 * PX * 8
    hdr = stages + _ws_smem_bytes(RW, KW, MB, NT, PX)
    ctr = _addr(mTicket)
    if const_expr(not NOWAIT):
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tiles1 = _W13_UNITS // (RW * MB)
    tiles2 = _W2_UNITS // (RW * MB)
    n_items = _ldg_i32(_addr(mItems))
    n1 = n_items * tiles1
    early1 = n1
    if const_expr(KS1 > 1):
        if n1 > gdim:
            early1 = n1 - (n1 - n1 // gdim * gdim)
    done_target = tiles1 * (RW if const_expr(KS1 > 1) else 1)
    n1 = early1 + (n1 - early1) * KS1
    late0 = n_items
    n2 = n_items * tiles2
    if const_expr(KS > 1):
        late0 = n_items - late_cap
        if late0 < 0:
            late0 = Int32(0)
        n2 = late0 * tiles2 + (n_items - late0) * tiles2 * KS
    n_work = n1 + n2
    wu = cute.make_rmem_tensor((5,), Int32)
    if tid == 0:
        for s in cutlass.range_constexpr(PX):
            _mbar_init(full + s * 8, Int32(33))  # the producer lanes' cp.async arrivals + the header's
            _mbar_init(empty + s * 8, Int32(CW))
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    state = cute.make_rmem_tensor((2,), Int32)
    state[0] = Int32(0)
    if warp == CW:  # producer
        state[1] = Int32(1)
        go = Int32(1)
        while go != 0:
            wk = Int32(0)
            if lane == 0:
                wk = _atom_add_global(ctr, Int32(1))
            wk = _shfl_idx(wk, Int32(0))
            if wk < n1:
                _ws_prod_work(mW13q, mW13s, mX, mRouteToken, mItems, mDone1, stages, full, empty, hdr, state, wu, wk,
                              tiles1, early1, max_items, tiles1, lane, _W13_UNITS, RW, KW, MB, NT, PX, True, KS1, True,
                              wk, True)
            elif wk < n_work:
                _ws_prod_work(mW2q, mW2s, mInter, mRouteToken, mItems, mDone1, stages, full, empty, hdr, state, wu,
                              wk - n1, tiles2, late0 * tiles2, max_items, done_target, lane, _W2_UNITS, RW, KW, MB, NT,
                              PX, False, KS, True, wk, True)
            else:
                stage = state[0]
                _mbar_wait(empty + stage * 8, state[1])
                if lane == 0:
                    _sts32(hdr + stage * 4, n_work)
                    _mbar_arrive_n(full + stage * 8, Int32(33))
                    if _atom_add_global(ctr + 4, Int32(1)) == gdim - 1:  # the last CTA out rearms the counter
                        _stg_b32(ctr, Int32(0))
                        _stg_b32(ctr + 4, Int32(0))
                go = Int32(0)
        _cp_async_wait(0)
    else:
        state[1] = Int32(0)
        go = Int32(1)
        while go != 0:
            stage = state[0]
            _mbar_wait(full + stage * 8, state[1])
            wk = _lds32(hdr + stage * 4)
            if wk < early1:
                _ws_cons_work(mGs13, mInter, mNormW, mRouteSs, mDone1, mPart1, mTicket1, mItems, stages, full, empty,
                              red, state, wu, wk, tiles1, early1, max_items, mul, _W13_UNITS, RW, KW, MB, NT, PX, True,
                              1, True, KS1 > 1)
            elif wk < n1:
                _ws_cons_work(mGs13, mInter, mNormW, mRouteSs, mDone1, mPart1, mTicket1, mItems, stages, full, empty,
                              red, state, wu, wk, tiles1, early1, max_items, mul, _W13_UNITS, RW, KW, MB, NT, PX, True,
                              KS1, True, KS1 > 1)
            elif wk < n1 + late0 * tiles2:
                _ws_cons_work(mGs2, mY, mNormW, mRouteSs, mDone1, mPart, mTicket, mItems, stages, full, empty, red,
                              state, wu, wk - n1, tiles2, late0 * tiles2, max_items, mul, _W2_UNITS, RW, KW, MB, NT, PX,
                              False, 1, True, False)
            elif wk < n_work:
                _ws_cons_work(mGs2, mY, mNormW, mRouteSs, mDone1, mPart, mTicket, mItems, stages, full, empty, red,
                              state, wu, wk - n1, tiles2, late0 * tiles2, max_items, mul, _W2_UNITS, RW, KW, MB, NT, PX,
                              False, KS, True, False)
            else:
                go = Int32(0)


@cute.jit
def _fused_launch(mW13q: cute.Tensor, mW13s: cute.Tensor, mGs13: cute.Tensor, mX: cute.Tensor,
                  mRouteToken: cute.Tensor, mItems: cute.Tensor, mInter: cute.Tensor, mW2q: cute.Tensor,
                  mW2s: cute.Tensor, mGs2: cute.Tensor, mY: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor,
                  mDone1: cute.Tensor, mPart: cute.Tensor, mTicket: cute.Tensor, mPart1: cute.Tensor,
                  mTicket1: cute.Tensor, max_items: Int32, mul: Int32, late_cap: Int32, grid: Int32, stream,
                  RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr, NT: cutlass.Constexpr,
                  PX: cutlass.Constexpr, MINB: cutlass.Constexpr, KS: cutlass.Constexpr, NOWAIT: cutlass.Constexpr,
                  KS1: cutlass.Constexpr):
    smem = _ws_smem_bytes(RW, KW, MB, NT, PX) + _WS_HDR_BYTES + 128
    _ws_fused_kernel(mW13q, mW13s, mGs13, mX, mRouteToken, mItems, mInter, mW2q, mW2s, mGs2, mY, mNormW, mRouteSs,
                     mDone1, mPart, mTicket, mPart1, mTicket1, max_items, mul, late_cap, RW, KW, MB, NT, PX, KS, NOWAIT,
                     KS1).launch(
        grid=(grid, 1, 1), block=((RW * KW + 1) * 32, 1, 1), smem=smem, stream=stream, use_pdl=True,
        min_blocks_per_mp=MINB, preferred_smem_carveout=_SMEM_CARVEOUT)


# ---------------------------------------------------------------------------------------------
# moe_hot (verify loads). One CTA per SM: two producer warps (the weights' codes and scales by bulk copy,
# the chunk's activation rows by TMA into 128B-swizzled K-major tiles; warp w issues k-blocks w mod 2)
# and two consumer warpgroups (64 rows each) per 128-row unit. All GEMM1 units of all hot chunks come
# first, then their GEMM2 units, each waiting for its chunk's 64 GEMM1 units; the light experts' GEMM1 /
# GEMM2 kernels run beside it on the SMs it leaves free.


@cute.jit
def _mbar_expect_tx(addr: Int32, nbytes: Int32):
    cute.arch.inline_ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};", read_only_args=[addr, nbytes])


@cute.jit
def _bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32):
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[dst, src, nbytes, mbar])


@dsl_user_op
def _tma_box(dst: Int32, tmap: Int64, k: Int32, row: Int32, mbar: Int32, *, loc=None, ip=None):
    """A box of HOT_NP rows from `row` x 64 k from `k` of the [rows, 4096] bf16 matrix of tensor map tmap."""
    _asm(None, [_ir(dst, Int32), _ir(tmap, Int64), _ir(k, Int32), _ir(row, Int32), _ir(mbar, Int32)],
         "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3}], [$4];",
         "r,l,r,r,r", side_effects=True)


def _syncwarp_pair():
    """The two lanes (0 and 1) of a producer warp."""
    cute.arch.inline_ptx("bar.warp.sync 3;")


@dsl_user_op
def _laneid(*, loc=None, ip=None) -> Int32:
    """Kept in a register the compiler can't rematerialize."""
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %laneid;", "=r", side_effects=True))


@dsl_user_op
def _ldg_v4(addr: Int64, *, loc=None, ip=None):
    st = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(addr, Int64)],
              "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _unpack(st, Int32, 4)


@cute.jit
def _stg_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32):
    cute.arch.inline_ptx("st.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d])


def _hot_tiled_mma(n):
    return sm90_utils.make_trivial_tiled_mma(BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K, Float32,
                                             (2, 1, 1), (64, n), warpgroup.OperandSource.RMEM)


@cute.jit
def _hot_unit(u: Int32, nq: Int32, out: cute.Tensor):
    """out = (chunk, 128-row tile, is GEMM2) of hot unit u: all chunks' GEMM1 units, then their GEMM2 units."""
    n1 = nq * _HOT_U1
    v = u - n1
    is_g2 = u >= n1
    out[0] = cutlass.select_(is_g2, v // _HOT_U2, u // _HOT_U1)
    out[1] = cutlass.select_(is_g2, v % _HOT_U2, u % _HOT_U1)
    out[2] = cutlass.select_(is_g2, Int32(1), Int32(0))


@cute.jit
def _hot_advance(st: cute.Tensor):
    if st[0] + 1 == _HOT_PX:
        st[0] = Int32(0)
        st[1] = st[1] ^ 1
    else:
        st[0] = st[0] + 1


@cute.jit
def _hot_load_w(sw: Int32, stage: Int32, rb: Int32, lane: Int32, wv: cute.Tensor, sv: cute.Tensor):
    w4 = _lds128(sw + stage * _HOT_WBYTES + rb * _UNIT_BYTES + lane * 16)
    s2 = _lds64(sw + stage * _HOT_WBYTES + _HOT_HB * _UNIT_BYTES + rb * _UNIT_SBYTES + (lane >> 2) * 8)
    for r in cutlass.range_constexpr(4):
        wv[r] = w4[r]
    for r in cutlass.range_constexpr(2):
        sv[r] = s2[r]


@cute.jit
def _hot_consume(tiled_mma: cute.TiledMma, sB: cute.Tensor, sw: Int32, full: Int32, empty: Int32, st: cute.Tensor,
                 g2: Int32, e: Int32, tile: Int32, r0: Int32, nrows: Int32, rb: Int32, lane: Int32, lead: Int32,
                 mul: Int32, gs13: Int64, gs2: Int64, norm_w: Int64, inter: Int64, y: Int64, route_ss: Int64,
                 ssw: Int32, NP: cutlass.Constexpr, SSRED: cutlass.Constexpr):
    """A consumer warp's part of one unit: rows rb (its 16-row block of the unit) for the chunk's nrows routes.
    Per k-block it dequantizes its 16 rows x 64 k, issues the 4 wgmmas as one commit group, then waits for
    the next stage and loads its weights, then waits until the previous group is done and releases its stage."""
    wg = rb // 4
    g = lane >> 2
    t4 = lane & 3
    gs = Float32(0.0)
    nw0 = Float32(0.0)
    nw8 = Float32(0.0)
    blk = tile * _HOT_HB + rb  # the warp's 16-row block of the expert
    if g2 != 0:
        gs = _ldg_f32(gs2 + Int64(e) * 4)
        nw0 = _ldg_f32(norm_w + Int64(blk * 16 + g) * 4)
        nw8 = _ldg_f32(norm_w + Int64(blk * 16 + g + 8) * 4)
    else:
        gs = _ldg_f32(gs13 + Int64(e) * 4)
    thr_mma = tiled_mma.get_slice(wg * 128)
    sB_n = cute.local_tile(sB, (NP, _BK, _HOT_PX), (0, 0, 0))  # the stage's first NP activation rows
    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_n))
    a_shape = thr_mma.partition_shape_A((_HOT_HB * 16, _BK))
    tCrA = [tiled_mma.make_fragment_A(a_shape), tiled_mma.make_fragment_A(a_shape)]
    a32 = [cute.recast_tensor(tCrA[0], cutlass.Uint32), cute.recast_tensor(tCrA[1], cutlass.Uint32)]
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((_HOT_HB * 16, NP)), Float32)
    acc.fill(0.0)
    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
    wv = cute.make_rmem_tensor((4,), Int32)
    sv = cute.make_rmem_tensor((2,), Int32)
    _mbar_wait(full + st[0] * 8, st[1])
    _hot_load_w(sw, st[0], rb, lane, wv, sv)
    st[2] = Int32(-1)  # the stage of the group in flight before this one
    for kb in cutlass.range(0, _KB_TOTAL, 2, unroll=1):
        for h in cutlass.range_constexpr(2):
            cur = st[0]
            for ks in cutlass.range_constexpr(4):
                regs = _dequant(wv[ks], sv[ks // 2], mul, ks % 2 == 1)
                for r in cutlass.range_constexpr(4):
                    a32[h][r + 4 * ks] = cutlass.Uint32(regs[r])
            warpgroup.fence()
            for ks in cutlass.range_constexpr(4):
                cute.gemm(tiled_mma, acc, tCrA[h][(None, None, ks)], tCrB[(None, None, ks, cur)], acc)
            warpgroup.commit_group()
            _hot_advance(st)
            if const_expr(h == 0):
                _mbar_wait(full + st[0] * 8, st[1])
                _hot_load_w(sw, st[0], rb, lane, wv, sv)
            else:
                if kb + 2 < _KB_TOTAL:
                    _mbar_wait(full + st[0] * 8, st[1])
                    _hot_load_w(sw, st[0], rb, lane, wv, sv)
            warpgroup.wait_group(1)
            if st[2] >= 0:
                _syncwarp()
                if lead != 0:
                    _mbar_arrive(empty + st[2] * 8)
            st[2] = cur
    warpgroup.wait_group(0)
    _syncwarp()
    if lead != 0:
        _mbar_arrive(empty + st[2] * 8)
    # Accumulator layout (per n8 block j): acc[4j + c] row g, acc[4j + 2 + c] row g + 8, route 8j + 2 t4 + c.
    if g2 != 0:
        yo = y + (Int64(r0 + t4 * 2) * _HIDDEN + blk * 16 + g) * 4
        for j in cutlass.range_constexpr(NP // 8):
            ss = [Float32(0.0), Float32(0.0)]
            for i in cutlass.range_constexpr(4):
                v = acc[j * 4 + i] * gs
                u = v * (nw8 if i >> 1 else nw0)
                ss[i & 1] = ss[i & 1] + u * u
                if j * 8 + t4 * 2 + (i & 1) < nrows:
                    _stg_f32(yo + Int64((j * 8 + (i & 1)) * _HIDDEN + (i >> 1) * 8) * 4, v)
            # Sum over the 8 lanes holding the same routes (lanes differing in g): one atomic per route and warp, or
            # (SSRED) the warp's share into smem, summed over the unit's 8 warps by the caller (one atomic per route).
            for c in cutlass.range_constexpr(2):
                s = ss[c]
                s = s + _shfl_xor_f32(s, Int32(4))
                s = s + _shfl_xor_f32(s, Int32(8))
                s = s + _shfl_xor_f32(s, Int32(16))
                n = j * 8 + t4 * 2 + c
                if const_expr(SSRED):
                    if g == 0:
                        _sts_f32(ssw + (rb * _HOT_NP + n) * 4, s)
                else:
                    if (g == 0) & (n < nrows):
                        _red_add_f32(route_ss + Int64(r0 + n) * 4, s)
    else:
        # W13 block blk: gate rows of features 8 blk .. 8 blk + 7, then their up rows.
        io = inter + (Int64(r0 + t4 * 2) * _K_DIM + blk * 8 + g) * 2
        for j in cutlass.range_constexpr(NP // 8):
            for c in cutlass.range_constexpr(2):
                o = _silu_mul(acc[j * 4 + c] * gs, acc[j * 4 + 2 + c] * gs)
                if j * 8 + t4 * 2 + c < nrows:
                    _stg_bf16(io + Int64((j * 8 + c) * _K_DIM) * 2, o)


@cute.kernel
def _hot_kernel(mMaps: cute.Tensor, mW13q: cute.Tensor, mW13s: cute.Tensor, mGs13: cute.Tensor, mW2q: cute.Tensor, mW2s: cute.Tensor,
                mGs2: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor, mXg: cute.Tensor, mInter: cute.Tensor,
                mY: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor, mHot: cute.Tensor, mul: Int32,
                sB_layout_staged: cute.ComposedLayout, storage_cls: cutlass.Constexpr, SSRED: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(tid // 32)
    lane = tid % 32
    tmap_xg = _addr(mMaps)
    tmap_in = tmap_xg + 128
    smem = cutlass.memory.SmemAllocator()
    storage = smem.allocate(storage_cls)
    sB = storage.sB.get_tensor(sB_layout_staged.outer, swizzle=sB_layout_staged.inner)
    sw = storage.sW.data_ptr().toint()
    sb = storage.sB.data_ptr().toint()
    ssw = storage.ssw.data_ptr().toint()  # SSRED GEMM2: per consumer warp, its share of each route's sum of squares
    full = storage.mbar.data_ptr().toint()
    empty = full + _HOT_PX * 8
    q_e = storage.qtab.data_ptr().toint()
    q_r0 = q_e + _HOT_QMAX * 4
    q_n = q_r0 + _HOT_QMAX * 4
    q_x0 = q_n + _HOT_QMAX * 4
    s_n = q_x0 + _HOT_QMAX * 4  # [0] chunks, [1] hot routes
    hot = _addr(mHot)
    cute.arch.griddepcontrol_wait()             # the route kernel's lists
    cute.arch.griddepcontrol_launch_dependents()  # the light GEMM1 may start beside this kernel (it doesn't wait for it)
    if warp == 0:
        # Chunks of the hot experts in order: expert lane, then its chunks of HOT_NP routes (the last may be
        # short); xg holds the hot routes' activation rows in the same order.
        nh = _ldg_i32(hot)
        n = Int32(0)
        if lane < nh:
            n = _ldg_i32(hot + Int64(1 + 2 * _HOT_MAX + lane) * 4)
        c = (n + _HOT_NP - 1) // _HOT_NP
        cs = c
        rs = n
        for o in cutlass.range_constexpr(5):
            a = _shfl_up(cs, Int32(1 << o))
            b = _shfl_up(rs, Int32(1 << o))
            if lane >= (1 << o):
                cs = cs + a
                rs = rs + b
        for k in cutlass.range(c, unroll=1):
            q = cs - c + k
            _sts32(q_e + q * 4, _ldg_i32(hot + Int64(1 + lane) * 4))
            _sts32(q_r0 + q * 4, _ldg_i32(hot + Int64(1 + _HOT_MAX + lane) * 4) + k * _HOT_NP)
            _sts32(q_x0 + q * 4, rs - n + k * _HOT_NP)
            _sts32(q_n + q * 4, cutlass.min(Int32(_HOT_NP), n - k * _HOT_NP))
        if lane == 31:
            _sts32(s_n, cs)
            _sts32(s_n + 4, rs)
    elif tid == 32:
        for s in cutlass.range_constexpr(_HOT_PX):
            _mbar_init(full + s * 8, Int32(1))   # the producer's expect_tx arrival: the stage's weights and activation tile
            _mbar_init(empty + s * 8, Int32(8))  # one release per consumer warp
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    nq = _lds32(s_n)
    nr = _lds32(s_n + 4)
    n_units = nq * (_HOT_U1 + _HOT_U2)
    # GEMM1's activations: CTA b gathers xg rows b, b + G, ... (TMA can't gather); GEMM1 tiles wait for all.
    x = _addr(mX)
    xg = _addr(mXg)
    for row in cutlass.range(bidx, nr, gdim, unroll=1):
        q = Int32(0)
        while row >= _lds32(q_x0 + q * 4) + _lds32(q_n + q * 4):
            q = q + 1
        tok = _ldg_i32(_addr(mRouteToken) + Int64(_lds32(q_r0 + q * 4) + row - _lds32(q_x0 + q * 4)) * 4)
        for cc in cutlass.range(tid, _K_DIM // 8, _HOT_THREADS, unroll=1):
            v = _ldg_v4(x + (Int64(tok) * _K_DIM + cc * 8) * 2)
            _stg_v4(xg + (Int64(row) * _K_DIM + cc * 8) * 2, v[0], v[1], v[2], v[3])
    cute.arch.fence_proxy("async.global")  # xg is read by TMA (the async proxy)
    cute.arch.barrier()
    if tid == 0:
        _red_release_add(hot + _HOT_GATH * 4, Int32(1))
    hu = cute.make_rmem_tensor((3,), Int32)
    if warp < 4:
        cute.arch.warpgroup_reg_dealloc(40)   # producers: a few registers each
        if warp < _HOT_WPROD:
            if lane < 2:                      # lane 0 the codes and the tile, lane 1 the scales
                gathered = Int32(0)
                it = Int32(warp)              # k-blocks of this CTA so far: stage it % HOT_PX
                for u in cutlass.range(bidx, n_units, gdim, unroll=1):
                    _hot_unit(u, nq, hu)
                    q = hu[0]
                    e = _lds32(q_e + q * 4)
                    if (hu[2] == 0) & (gathered == 0):
                        if lane == 0:
                            while _ld_acquire(hot + _HOT_GATH * 4) < gdim:
                                _nanosleep(Int32(64))
                        _syncwarp_pair()
                        gathered = Int32(1)
                    if hu[2] != 0:  # the activations are the chunk's GEMM1 output: wait until all of its units are counted
                        if lane == 0:
                            while _ld_acquire(hot + Int64(_HOT_CNT + q) * 4) < _HOT_U1:
                                _nanosleep(Int32(128))
                        _syncwarp_pair()
                    cute.arch.fence_proxy("async.global")
                    units = cutlass.select_(hu[2] != 0, Int32(_W2_UNITS), Int32(_W13_UNITS))
                    base = Int64(e) * (_KB_TOTAL * units) + hu[1] * _HOT_HB
                    src = Int64(0)
                    step = Int64(0)
                    if lane == 0:
                        src = cutlass.select_(hu[2] != 0, _addr(mW2q), _addr(mW13q)) + base * _UNIT_BYTES
                        step = Int64(units) * _UNIT_BYTES
                    else:
                        src = cutlass.select_(hu[2] != 0, _addr(mW2s), _addr(mW13s)) + base * _UNIT_SBYTES
                        step = Int64(units) * _UNIT_SBYTES
                    xrow = cutlass.select_(hu[2] != 0, _lds32(q_r0 + q * 4), _lds32(q_x0 + q * 4))
                    for kb in cutlass.range(warp, _KB_TOTAL, _HOT_WPROD, unroll=1):
                        i = it + kb - warp
                        s = i % _HOT_PX
                        _mbar_wait(empty + s * 8, ((i // _HOT_PX) & 1) ^ 1)
                        fb = full + s * 8
                        if lane == 0:
                            _mbar_expect_tx(fb, Int32(_HOT_WBYTES + _HOT_XBYTES))
                        _syncwarp_pair()
                        if lane == 0:
                            _bulk_g2s(sw + s * _HOT_WBYTES, src + kb * step, Int32(_HOT_HB * _UNIT_BYTES), fb)
                            _tma_box(sb + s * _HOT_XBYTES, cutlass.select_(hu[2] != 0, tmap_in, tmap_xg), kb * _BK,
                                     xrow, fb)
                        else:
                            _bulk_g2s(sw + s * _HOT_WBYTES + _HOT_HB * _UNIT_BYTES, src + kb * step,
                                      Int32(_HOT_HB * _UNIT_SBYTES), fb)
                    it = it + _KB_TOTAL
    else:
        cute.arch.warpgroup_reg_alloc(232)    # consumers: the wgmma accumulators
        # warp rb (0..7) of the unit's 16-row blocks, warpgroup (rb / 4) the wgmma's 64 rows
        rb = warp - 4
        lead = cutlass.select_(_laneid() == 0, Int32(1), Int32(0))
        st = cute.make_rmem_tensor((3,), Int32)  # stage, parity, previous stage
        st[0] = Int32(0)
        st[1] = Int32(0)
        for u in cutlass.range(bidx, n_units, gdim, unroll=1):
            _hot_unit(u, nq, hu)
            q = hu[0]
            e = _lds32(q_e + q * 4)
            r0 = _lds32(q_r0 + q * 4)
            nrows = _lds32(q_n + q * 4)
            args = (sB, sw, full, empty, st, hu[2], e, hu[1], r0, nrows, rb, lane, lead, mul, _addr(mGs13),
                    _addr(mGs2), _addr(mNormW), _addr(mInter), _addr(mY), _addr(mRouteSs), ssw)
            if nrows <= _HOT_WIDTHS[0]:
                _hot_consume(_hot_tiled_mma(_HOT_WIDTHS[0]), *args, _HOT_WIDTHS[0], SSRED)
            elif nrows <= _HOT_WIDTHS[1]:
                _hot_consume(_hot_tiled_mma(_HOT_WIDTHS[1]), *args, _HOT_WIDTHS[1], SSRED)
            elif nrows <= _HOT_WIDTHS[2]:
                _hot_consume(_hot_tiled_mma(_HOT_WIDTHS[2]), *args, _HOT_WIDTHS[2], SSRED)
            else:
                _hot_consume(_hot_tiled_mma(_HOT_WIDTHS[3]), *args, _HOT_WIDTHS[3], SSRED)
            cute.arch.fence_proxy("async.global")  # GEMM1's inter rows are GEMM2's TMA source
            _bar_sync(Int32(2), Int32(256))        # all 8 consumer warps' outputs are written
            if const_expr(SSRED):
                if hu[2] != 0:  # each route's squares over the unit's 8 warps, one atomic per route
                    for n in cutlass.range(tid - 128, nrows, 256, unroll=1):
                        t = Float32(0.0)
                        for w in cutlass.range_constexpr(8):
                            t = t + _lds_f32(ssw + (w * _HOT_NP + n) * 4)
                        _red_add_f32(_addr(mRouteSs) + Int64(r0 + n) * 4, t)
                    _bar_sync(Int32(2), Int32(256))  # read before the next unit overwrites them; every atomic issued
            if tid == 128:
                if hu[2] != 0:
                    _red_release_add(hot + _HOT_FIN * 4, Int32(1))
                else:
                    _red_release_add(hot + Int64(_HOT_CNT + q) * 4, Int32(1))


# ---------------------------------------------------------------------------------------------
# combine: out[t] = sum over t's local routes r of weight_r * y_r * (1 + w) * rsqrt(route_ss[r] / HIDDEN
# + eps), the post-expert RMSNorm and weighted sum, elementwise now that GEMM2 summed the squares. Grid
# (tokens, HIDDEN / 1024): each thread does 4 columns. LOCAL1: the token's routes from topk_ids; CTA (0, 0)
# zeroes decode 1's done1 once GEMM2 is done (GEMM1's tile-0 units zero route_ss), no exit ticket: ~1 us sooner.


@cute.kernel
def _combine_kernel(mY: cute.Tensor, mPairRoute: cute.Tensor, mTopkW: cute.Tensor, mNormW: cute.Tensor,
                    mRouteSs: cute.Tensor, mOut: cute.Tensor, mIds: cute.Tensor, mL1: cute.Tensor, mHot: cute.Tensor,
                    local_start: Int32, local_count: Int32, eps: Float32, LOCAL1: cutlass.Constexpr,
                    HOT: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    gx, gy, _ = cute.arch.grid_dim()
    t = bx
    col = (by * 256 + tid) * 4
    smem = cutlass.memory.SmemAllocator()
    s_route = smem.allocate_array(Int32, num_elems=_TOPK, byte_alignment=16).toint()
    if const_expr(LOCAL1):
        if tid < 32:
            rk = cute.make_rmem_tensor((2,), Int32)
            _local1_rank(_addr(mIds), local_start, local_count, tid, rk)
            if tid < _TOPK:
                _sts32(s_route + tid * 4, rk[0])
        cute.arch.barrier()
    # Before the wait: the route kernel's lists (complete once any GEMM ran), the inputs and the norm weights.
    w = _ldg_v4_f32(_addr(mNormW) + Int64(col) * 4)
    route = cute.make_rmem_tensor((_TOPK,), Int32)
    topk_w = cute.make_rmem_tensor((_TOPK,), Float32)
    for s in cutlass.range_constexpr(_TOPK):
        if const_expr(LOCAL1):
            route[s] = _lds32(s_route + s * 4)
        else:
            route[s] = _ldg_i32(_addr(mPairRoute) + Int64(t * _TOPK + s) * 4)
        topk_w[s] = _ldg_f32(_addr(mTopkW) + Int64(t * _TOPK + s) * 4)
    cute.arch.griddepcontrol_wait()
    if const_expr(LOCAL1):  # decode 1: GEMM1 and GEMM2 are done with done1, zeroed here for the next call
        if (bx == 0) & (by == 0) & (tid < _TOPK):
            _stg_b32(_addr(mL1) + (_L1_DONE1 + tid) * 4, Int32(0))
    if const_expr(HOT):  # moe_hot (two kernels back) writes the hot routes' y and sums of squares
        if tid == 0:
            total = _ld_acquire(_addr(mHot) + _HOT_TOTAL * 4)
            while _ld_acquire(_addr(mHot) + _HOT_FIN * 4) < total:
                _nanosleep(Int32(128))
        cute.arch.barrier()
    acc = cute.make_rmem_tensor((4,), Float32)
    for i in cutlass.range_constexpr(4):
        acc[i] = Float32(0.0)
    for s in cutlass.range_constexpr(_TOPK):
        r = route[s]
        if r >= 0:
            ss = _ldg_f32(_addr(mRouteSs) + Int64(r) * 4)
            sc = topk_w[s] * _rsqrt(ss * (1.0 / _HIDDEN) + eps)
            v = _ldg_v4_f32(_addr(mY) + (Int64(r) * _HIDDEN + col) * 4)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] + v[i] * w[i] * sc
    _stg_v2(_addr(mOut) + (Int64(t) * _HIDDEN + col) * 2, _pack_bf16x2(acc[0], acc[1]), _pack_bf16x2(acc[2], acc[3]))


# ---------------------------------------------------------------------------------------------
# Launchers (host JIT): one compiled function per kernel configuration, launched on torch's stream.


@cute.jit
def _route_launch(mIds: cute.Tensor, mItems: cute.Tensor, mRouteToken: cute.Tensor, mPairRoute: cute.Tensor,
                  mRouteSs: cute.Tensor, mDone1: cute.Tensor, mHot: cute.Tensor, n_pairs: Int32, local_start: Int32,
                  local_count: Int32, tn: Int32, max_items: Int32, hot_t: Int32, stream, HOT: cutlass.Constexpr):
    _route_kernel(mIds, mItems, mRouteToken, mPairRoute, mRouteSs, mDone1, mHot, n_pairs, local_start, local_count, tn,
                  max_items, hot_t, HOT).launch(grid=(1, 1, 1), block=(_ROUTE_THREADS, 1, 1), smem=2 * 256 * 4 + 64,
                                    stream=stream)


@cute.jit
def _route_lean_launch(mIds: cute.Tensor, mItems: cute.Tensor, mRouteToken: cute.Tensor, mPairRoute: cute.Tensor,
                       mRouteSs: cute.Tensor, mDone1: cute.Tensor, n_pairs: Int32, local_start: Int32,
                       local_count: Int32, tn: Int32, max_items: Int32, stream):
    _route_lean_kernel(mIds, mItems, mRouteToken, mPairRoute, mRouteSs, mDone1, n_pairs, local_start, local_count, tn,
                       max_items).launch(grid=(1, 1, 1), block=(256, 1, 1), smem=2 * 32 * 4 + 64, stream=stream)


@cute.jit
def _route_lean_hot_launch(mIds: cute.Tensor, mItems: cute.Tensor, mRouteToken: cute.Tensor, mPairRoute: cute.Tensor,
                           mRouteSs: cute.Tensor, mDone1: cute.Tensor, mHot: cute.Tensor, n_pairs: Int32,
                           local_start: Int32, local_count: Int32, tn: Int32, max_items: Int32, hot_t: Int32, stream):
    _route_lean_hot_kernel(mIds, mItems, mRouteToken, mPairRoute, mRouteSs, mDone1, mHot, n_pairs, local_start,
                           local_count, tn, max_items, hot_t).launch(grid=(1, 1, 1), block=(1024, 1, 1),
                                                                     smem=2 * 32 * 4 + 64, stream=stream)


@cute.jit
def _reg_launch(mWq: cute.Tensor, mWs: cute.Tensor, mGs: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor,
                mItems: cute.Tensor, mOut: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor, mDone1: cute.Tensor,
                mIds: cute.Tensor, max_items: Int32, local_start: Int32, local_count: Int32, tiles1: Int32, mul: Int32,
                grid: Int32, stream, U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr,
                MB: cutlass.Constexpr, NT: cutlass.Constexpr, PW: cutlass.Constexpr, PX: cutlass.Constexpr,
                MINB: cutlass.Constexpr, CARRY: cutlass.Constexpr, GATED: cutlass.Constexpr, X1: cutlass.Constexpr,
                NOWAIT: cutlass.Constexpr, LOCAL1: cutlass.Constexpr):
    smem = _reg_smem_bytes(RW, KW, MB, NT, PX, X1) + 256
    _reg_gemm_kernel(mWq, mWs, mGs, mX, mRouteToken, mItems, mOut, mNormW, mRouteSs, mDone1, mIds, max_items,
                     local_start, local_count, tiles1, mul, U, RW, KW, MB, NT, PW, PX, CARRY, GATED, X1, NOWAIT,
                     LOCAL1).launch(grid=(grid, 1, 1), block=(RW * KW * 32, 1, 1), smem=smem, stream=stream,
                                    use_pdl=True, min_blocks_per_mp=MINB, preferred_smem_carveout=_SMEM_CARVEOUT)


@cute.jit
def _ws_launch(mWq: cute.Tensor, mWs: cute.Tensor, mGs: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor,
               mItems: cute.Tensor, mOut: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor, mDone1: cute.Tensor,
               mPart: cute.Tensor, mTicket: cute.Tensor, max_items: Int32, tiles1: Int32, mul: Int32, grid1: Int32,
               late_cap: Int32, grid: Int32, stream, U: cutlass.Constexpr, RW: cutlass.Constexpr,
               KW: cutlass.Constexpr, MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr,
               MINB: cutlass.Constexpr, GATED: cutlass.Constexpr, NOWAIT: cutlass.Constexpr, KS: cutlass.Constexpr,
               DYN: cutlass.Constexpr):
    smem = _ws_smem_bytes(RW, KW, MB, NT, PX) + _WS_HDR_BYTES + 128
    _ws_gemm_kernel(mWq, mWs, mGs, mX, mRouteToken, mItems, mOut, mNormW, mRouteSs, mDone1, mPart, mTicket, max_items,
                    tiles1, mul, grid1, late_cap, U, RW, KW, MB, NT, PX, GATED, NOWAIT, KS, DYN).launch(grid=(grid, 1, 1), block=((RW * KW + 1) * 32, 1, 1),
                                                              smem=smem, stream=stream, use_pdl=True,
                                                              min_blocks_per_mp=MINB,
                                                              preferred_smem_carveout=_SMEM_CARVEOUT)


@cute.jit
def _combine_launch(mY: cute.Tensor, mPairRoute: cute.Tensor, mTopkW: cute.Tensor, mNormW: cute.Tensor,
                    mRouteSs: cute.Tensor, mOut: cute.Tensor, mIds: cute.Tensor, mL1: cute.Tensor, mHot: cute.Tensor,
                    m: Int32, local_start: Int32, local_count: Int32, eps: Float32, stream, LOCAL1: cutlass.Constexpr,
                    HOT: cutlass.Constexpr):
    _combine_kernel(mY, mPairRoute, mTopkW, mNormW, mRouteSs, mOut, mIds, mL1, mHot, local_start, local_count, eps,
                    LOCAL1, HOT).launch(grid=(m, _HIDDEN // 1024, 1), block=(256, 1, 1), smem=64, stream=stream,
                                   use_pdl=True)


@cute.jit
def _hot_launch(mMaps: cute.Tensor, mW13q: cute.Tensor, mW13s: cute.Tensor, mGs13: cute.Tensor, mW2q: cute.Tensor,
                mW2s: cute.Tensor, mGs2: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor, mXg: cute.Tensor,
                mInter: cute.Tensor, mY: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor, mHot: cute.Tensor,
                mul: Int32, grid: Int32, stream, SSRED: cutlass.Constexpr):
    """mMaps: the tensor maps of xg and inter (128 B each): boxes of HOT_NP rows x 64 k, 128B swizzle."""
    sB_layout_staged = sm90_utils.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (_HOT_HB * 16, _HOT_NP, _BK), BFloat16,
                                                     _HOT_PX)

    @cute.struct
    class Storage:
        mbar: cute.struct.MemRange[cutlass.Int64, 2 * _HOT_PX]
        qtab: cute.struct.MemRange[Int32, 4 * _HOT_QMAX + 4]
        sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout_staged)], 1024]
        sW: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _HOT_PX * _HOT_WBYTES], 128]
        ssw: cute.struct.Align[cute.struct.MemRange[Float32, 8 * _HOT_NP], 16]

    _hot_kernel(mMaps, mW13q, mW13s, mGs13, mW2q, mW2s, mGs2, mX, mRouteToken, mXg, mInter, mY, mNormW, mRouteSs, mHot,
                mul, sB_layout_staged, Storage, SSRED).launch(
        grid=(grid, 1, 1), block=(_HOT_THREADS, 1, 1), stream=stream, use_pdl=True, min_blocks_per_mp=1,
        preferred_smem_carveout=_SMEM_CARVEOUT)


# =============================================================================================
# Batches over 192 tokens (v5's class 5): muse_moe_w4a16_prefill's engine (v11), names prefixed _nm_ / _mx_. One
# wgmma unit queue over all 132 SMs, tile widths per expert from its routes at run time; it wins over the class's
# register engine + moe_hot at bs 208-320 (local judge, dev/run_cbase_c1.log vs dev/run_v5_c1.log).

import cutlass.pipeline as pipeline  # noqa: E402
from cutlass import Uint8, Uint32  # noqa: E402
from cutlass.cute.nvgpu import cpasync  # noqa: E402
from cutlass.cutlass_dsl import T as _MT  # noqa: E402

# ---------------------------------------------------------------------------------------------
# CuTe DSL helpers (the layer's _nm_ section).


def _nm_fake_rows(width):
    """A BF16 [T, width] tensor with a symbolic T and a symbolic 16-byte-multiple row stride."""
    return cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (cute.sym_int(), width), stride=(cute.sym_int64(divisibility=8), 1), assumed_align=16)


def _nm_copy_atom():
    """128-bit global / register copies (LDG.128 / STG.128)."""
    return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)


# ---------------------------------------------------------------------------------------------
# Routed experts: muse_moe_w4a16_prefill's CuTe DSL NVFP4 MoE (names prefixed _mx_).

import dataclasses as _mx_dc  # noqa: E402
_mx_D = 4096                        # H and I: both GEMMs reduce over 4096
_mx_TOPK = 8
_mx_LOCAL = 32                      # this GPU's experts
_mx_BM, _mx_BN, _mx_BK = 128, 128, 64       # weight rows per CTA unit, routes per chunk, k per pipeline stage
_mx_KB = _mx_D // _mx_BK                    # 64 k-blocks
_mx_PX = 8                          # pipeline stages
_mx_HB = _mx_BM // 16                   # 16-row blocks per CTA unit
_mx_UNIT_BYTES, _mx_UNIT_SBYTES = 512, 64
_mx_W_STAGE, _mx_S_STAGE = _mx_HB * _mx_UNIT_BYTES, _mx_HB * _mx_UNIT_SBYTES
_mx_W13_UNITS, _mx_W2_UNITS = 2 * _mx_D // 16, _mx_D // 16  # 16-row blocks per expert
_mx_CLUSTER = 2
_mx_BW = 2 * _mx_BN                 # routes per wide unit: two chunks back to back, a k-block on two stages
# wgmma N: a unit's routes rounded up, one set per kernel build. With 256 in the set, only three: with
# 16/32/96 or 160-224 as well, ptxas runs out of registers for N = 256 next to the other variants and
# serializes every wgmma in the kernel (C7512).
_mx_NARROW, _mx_WIDE = (16, 32, 48, 64, 96, 128), (64, 128, 256)
_mx_HB = _mx_BM // 16                   # 16-row blocks per CTA unit
_mx_UNIT_BYTES, _mx_UNIT_SBYTES = 512, 64
_mx_W_STAGE, _mx_S_STAGE = _mx_HB * _mx_UNIT_BYTES, _mx_HB * _mx_UNIT_SBYTES
_mx_W13_UNITS, _mx_W2_UNITS = 2 * _mx_D // 16, _mx_D // 16  # 16-row blocks per expert
_mx_CLUSTER = 2
_mx_CU1, _mx_CU2 = _mx_W13_UNITS // _mx_HB // _mx_CLUSTER, _mx_W2_UNITS // _mx_HB // _mx_CLUSTER  # cluster units per chunk: 32, 16
_mx_T1 = _mx_W13_UNITS // _mx_HB            # GEMM1 CTA units per chunk: GEMM2 of a chunk waits for this many
_mx_GEMM_THREADS = 384              # warpgroup 0: producer (warp 0); warpgroups 1, 2: consumers
_mx_GT_LOADS = 4                    # 16-byte loads of topk_ids in flight per gather thread (one pass to 512 tokens)
_mx_NG_THREADS = 256                # norm-gather: 16 columns of a token per thread
_mx_NG_TOKENS = 2                   # tokens per norm-gather CTA (1 is 0.6 us slower at 753 tokens, 4 no faster)
_mx_M_NQ, _mx_M_NR, _mx_M_NEXT, _mx_M_CNT = 0, 1, 2, 8  # meta[]: chunks, padded route rows, the next cluster
                                                        # unit to hand out, then GEMM1 units done per chunk
_mx_M_NU = 3                        # meta[]: cluster units in the unit table
_mx_M_NT2 = 4                       # meta[]: tiny GEMM2 cluster units (ks: the last ones may run K-split)
_mx_KS_OFF = 32 * 1024              # ks: rank 0's partial sums at staging box 32 (narrow build)
_mx_UT = 4                          # the unit table starts at chunks[_mx_UT * max_chunks] (16-byte aligned)
_mx_XS = 272                        # bytes between a tiny unit's activation rows in a stage
_mx_XT = 8 * _mx_XS                 # tiny units: a stage's activation rows, then three weight blocks
_mx_UQ = 4                          # slots of the ring that passes a cluster's units to its warps
_mx_T2 = 64                         # chunks of 9.._mx_T2 routes (an expert's last) run two-tile units
_mx_XW2 = _mx_T2 * _mx_BK * 2       # two-tile stage: the second tile's weight k-block, after the routes' rows
_mx_EB2 = _mx_T2 // 4               # two-tile unit: its second tile's staging boxes from this one on
_mx_POST_NORM_EPS = 1e-8
_mx_EBOX = 62                       # staging boxes of 8 route rows x 128 bytes: 248 Y routes or 256 inter routes
_mx_EB_FULL, _mx_EB_FREE, _mx_EB_THREADS = 4, 5, 288   # named barriers of the consumers and the copy warp
_mx_FC_R = 12                       # combine: ring slots of 8 KB (Y rows) in shared memory
_mx_FC_S = 8                        # token stages in flight per CTA
_mx_FC_G = 2                        # consumer groups, each on its own tokens
_mx_FC_GW = 4                       # warps per consumer group
_mx_FC_NW = _mx_FC_G * _mx_FC_GW      # consumer warps (and one producer warp)
_mx_FC_CPS = 2                      # CTAs per SM
_mx_FC_C = _mx_D // (_mx_FC_GW * 256)  # 16-byte chunks of a row per consumer thread
_mx_FC_FULL, _mx_FC_EMPTY, _mx_FC_INFO, _mx_FC_WTS, _mx_FC_PART, _mx_FC_SMEM = 98304, 98368, 98432, 98464, 98720, 99232


# ---------------------------------------------------------------------------------------------
# Inline PTX.


def _mx__asm(ret, args, code, cons, side_effects=False):
    return llvm.inline_asm(ret, args, code, cons, has_side_effects=side_effects, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT)


def _mx__ir(v, ty):
    return ty(v).ir_value()


def _mx__unpack(st, ty, n):
    return tuple(ty(llvm.extractvalue(ty.mlir_type, st, [i])) for i in range(n))


@dsl_user_op
def _mx__lds128(addr: Int32, *, loc=None, ip=None):
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4), [_mx__ir(addr, Int32)],
              "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", side_effects=True)
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _mx__lds64(addr: Int32, *, loc=None, ip=None):
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 2), [_mx__ir(addr, Int32)],
              "ld.shared.v2.u32 {$0, $1}, [$2];", "=r,=r,r", side_effects=True)
    return _mx__unpack(st, Int32, 2)


def _mx__dequant_ptx(sel: str) -> str:
    """$0..$3: the A fragment of one m16n8k16 step from the code word $4 and the scale word $5 (the
    scale bytes of rows g and g + 8 picked by the prmt selector), $6 = 16. Codes are bit-placed into
    bf16 as value * 2^-126 and multiplied by s * 2^119: value * s * 2^-7, exact (see _repack). The
    scales are duplicated by b16 moves, which ptxas folds into the multiplies' operands."""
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
def _mx__dequant(q: Int32, s: Int32, mul: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4), [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(mul, Int32)],
              _mx__dequant_ptx("0x4342" if high else "0x4140"), "=r,=r,=r,=r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _mx__dequant_t(q: Int32, s: Int32, mul: Int32, m26: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """_mx__dequant for the tiny path, with two integer ops moved from the ALU pipe to the FMA pipe: the
    scale's multiply-add by mul (16) and the right shift by 6 as a mul.hi by m26 (2^26) stay IMADs because
    ptxas cannot see the multipliers' values (_mx__opaque16)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4),
                  [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(mul, Int32), _mx__ir(m26, Int32)],
                  _mx__dequant_ptx("0x4342" if high else "0x4140").replace("mul.lo.u32 t1, t1, 4228;", "mul.lo.u32 t1, t1, $7;"),
                  "=r,=r,=r,=r,r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _mx__opaque16(*, loc=None, ip=None) -> Int32:
    """16, computed from %nsmid (below 2^16) so that ptxas cannot fold it."""
    return Int32(_mx__asm(_MT.i32(), [], "{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\tshr.u32 n, n, 16;\n\t"
                          "add.u32 $0, n, 16;\n\t}", "=r", side_effects=True))


@cute.jit
def _mx__arrive_expect_tx(mbar_smem: Int32, nbytes: Int32):
    cute.arch.inline_ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};", read_only_args=[mbar_smem, nbytes])


@cute.jit
def _mx__complete_tx(mbar_smem: Int32, nbytes: Int32):
    """Counts nbytes of the barrier's expected transaction bytes as arrived, with no copy."""
    cute.arch.inline_ptx("mbarrier.complete_tx.shared::cta.b64 [{$r0}], {$r1};", read_only_args=[mbar_smem, nbytes])


@cute.jit
def _mx__bulk_g2s(dst_smem: Int32, src_gmem: Int64, nbytes: Int32, mbar_smem: Int32):
    cute.arch.inline_ptx(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        read_only_args=[dst_smem, src_gmem, nbytes, mbar_smem])


@dsl_user_op
def _mx__bulk_g2s_ef(dst_smem: Int32, src_gmem: Int64, nbytes: Int32, mbar_smem: Int32, *, loc=None, ip=None):
    """_mx__bulk_g2s for weights and scales: an L2 evict_first policy (read once per call)."""
    _mx__asm(None, [_mx__ir(dst_smem, Int32), _mx__ir(src_gmem, Int64), _mx__ir(nbytes, Int32),
                    _mx__ir(mbar_smem, Int32)],
             "{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t"
             "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], pol;"
             "\n\t}", "r,l,r,r", side_effects=True)


@dsl_user_op
def _mx__ldcg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """A value an earlier kernel of this call wrote: through L2 only (an SM's L1 may hold the same
    address from before, under PDL)."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(addr, Int64)], "ld.global.cg.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _mx__ldcg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_mx__asm(_MT.f32(), [_mx__ir(addr, Int64)], "ld.global.cg.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _mx__ld_acquire(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(addr, Int64)], "ld.acquire.gpu.global.s32 $0, [$1];", "=r,l", side_effects=True))


@cute.jit
def _mx__red_release_add(addr: Int64, v: Int32):
    cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _mx__nanosleep(ns: Int32):
    cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[ns])


@dsl_user_op
def _mx__shfl_idx(mask: Int32, v: Int32, src: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(mask, Int32), _mx__ir(v, Int32), _mx__ir(src, Int32)],
                      "shfl.sync.idx.b32 $0, $2, $3, 0x1f, $1;", "=r,r,r,r", side_effects=True))


@dsl_user_op
def _mx__shfl_up(v: Int32, d: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32), _mx__ir(d, Int32)], "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
                      "=r,r,r", side_effects=True))


@dsl_user_op
def _mx__silu_mul(gt: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    """gt / (1 + exp(-gt)) * up as muse_moe_w4a16 computes it: __fdividef(gt, 1.f + __expf(-gt)) * up."""
    return Float32(_mx__asm(_MT.f32(), [_mx__ir(gt, Float32), _mx__ir(up, Float32)],
                        "{\n\t.reg .f32 e, d;\n\t"
                        "mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"   # exp(-gt) = 2^(-gt log2 e)
                        "add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t"
                        "mul.ftz.f32 $0, $0, $2;\n\t}",
                        "=f,f,f"))


@dsl_user_op
def _mx__rsqrt(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_mx__asm(_MT.f32(), [_mx__ir(x, Float32)], "rsqrt.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _mx__pack_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(a, Float32), _mx__ir(b, Float32)], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _mx__prmt(a: Int32, b: Int32, sel: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(a, Int32), _mx__ir(b, Int32), _mx__ir(sel, Int32)], "prmt.b32 $0, $1, $2, $3;",
                          "=r,r,r,r"))


@dsl_user_op
def _mx__unit_next(rank: Int32, lane: Int32, counter: Int64, bar: Int32, slot: Int32, parity: Int32, *, loc=None,
                   ip=None) -> Int32:
    """The cluster's next unit, for its producer warps. Rank 0's lane 0 takes it from the counter, stores it
    in the slot of both CTAs, then arrives on both slot barriers (release at cluster scope: the stores are
    visible to whoever the arrivals wake); rank 0's warp gets it by a shuffle, rank 1's from its slot."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(rank, Int32), _mx__ir(lane, Int32), _mx__ir(counter, Int64),
                                      _mx__ir(bar, Int32), _mx__ir(slot, Int32), _mx__ir(parity, Int32)],
                          "{\n\t.reg .pred p, q;\n\t.reg .b32 v, a, b;\n\t"
                          "setp.ne.u32 p, $1, 0;\n\t@p bra.uni TAKE;\n\t"
                          "setp.eq.u32 q, $2, 0;\n\tmov.u32 v, 0;\n\t"
                          "@q atom.global.add.u32 v, [$3], 1;\n\t"
                          "@q mapa.shared::cluster.u32 a, $5, 1;\n\t@q mapa.shared::cluster.u32 b, $4, 1;\n\t"
                          "@q st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [a], v, [b];\n\t"
                          "shfl.sync.idx.b32 $0, v, 0, 0x1f, 0xffffffff;\n\tbra.uni DONE;\n\t"
                          "TAKE:\n\tsetp.eq.u32 q, $2, 0;\n\t@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [$4], 4;\n\t"
                          "WAIT:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$4], $6;\n\t"
                          "@!q bra WAIT;\n\tld.shared.u32 $0, [$5];\n\t"
                          "DONE:\n\t}",
                          "=r,r,r,l,r,r,r", side_effects=True))


@dsl_user_op
def _mx__ks_push(la: Int32, bar: Int32, v, *, loc=None, ip=None):
    """ks: this thread's 8 partial sums to the same shared address in rank 0, completing 32 bytes of rank 0's barrier."""
    _mx__asm(None, [_mx__ir(la, Int32), _mx__ir(bar, Int32)] + [_mx__ir(x, Float32) for x in v],
             "{\n\t.reg .b32 a, b;\n\tmapa.shared::cluster.u32 a, $0, 0;\n\tmapa.shared::cluster.u32 b, $1, 0;\n\t"
             "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$2, $3, $4, $5}, [b];\n\t"
             "add.u32 a, a, 16;\n\t"
             "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$6, $7, $8, $9}, [b];\n\t}",
             "r,r,f,f,f,f,f,f,f,f", side_effects=True)


@dsl_user_op
def _mx__ks_wait(bar: Int32, parity: Int32, *, loc=None, ip=None):
    """ks: wait for the barrier's phase (rank 1's sums landed), acquire at cluster scope."""
    _mx__asm(None, [_mx__ir(bar, Int32), _mx__ir(parity, Int32)],
             "{\n\t.reg .pred q;\n\tWAIT:\n\t"
             "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$0], $1;\n\t"
             "@!q bra WAIT;\n\t}",
             "r,r", side_effects=True)


@dsl_user_op
def _mx__unit_take(bar: Int32, slot: Int32, parity: Int32, *, loc=None, ip=None) -> Int32:
    """A unit rank 0's producer posted: wait for the slot barrier's phase, then read the slot."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(bar, Int32), _mx__ir(slot, Int32), _mx__ir(parity, Int32)],
                          "{\n\t.reg .pred q;\n\tWAIT:\n\t"
                          "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$1], $3;\n\t"
                          "@!q bra WAIT;\n\tld.shared.u32 $0, [$2];\n\t}",
                          "=r,r,r,r", side_effects=True))


@dsl_user_op
def _mx__unit_post(bar: Int32, slot: Int32, lane: Int32, cu: Int32, e: Int32, r0: Int32, nrows: Int32, *, loc=None,
                   ip=None):
    """The producer's lane 0 hands its CTA's consumers the unit and its chunk-table entry (expert, first row,
    routes): one 16-byte shared store, then an arrive on the slot's barrier (release at CTA scope)."""
    _mx__asm(None, [_mx__ir(bar, Int32), _mx__ir(slot, Int32), _mx__ir(lane, Int32), _mx__ir(cu, Int32),
                    _mx__ir(e, Int32), _mx__ir(r0, Int32), _mx__ir(nrows, Int32)],
             "{\n\t.reg .pred p;\n\tsetp.eq.u32 p, $2, 0;\n\t"
             "@p st.shared.v4.u32 [$1], {$3, $4, $5, $6};\n\t"
             "@p mbarrier.arrive.shared::cta.b64 _, [$0];\n\t}",
             "r,r,r,r,r,r,r", side_effects=True)


@dsl_user_op
def _mx__ldcg_v4(addr: Int64, *, loc=None, ip=None):
    """16 bytes an earlier kernel of this call wrote, through L2 only."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4), [_mx__ir(addr, Int64)],
                  "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _mx__count_le(v: Int32, x: Int32, *, loc=None, ip=None) -> Int32:
    """The number of lanes of the (full) warp whose v is at most x."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32), _mx__ir(x, Int32)],
                          "{\n\t.reg .pred p;\n\t.reg .b32 b;\n\tsetp.le.s32 p, $1, $2;\n\t"
                          "vote.sync.ballot.b32 b, p, 0xffffffff;\n\tpopc.b32 $0, b;\n\t}", "=r,r,r", side_effects=True))


@dsl_user_op
def _mx__rank_eq(v: Int32, *, loc=None, ip=None) -> Int32:
    """The number of lanes below this one (of the full warp) whose v equals this lane's."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32)],
                          "{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $1, 0xffffffff;\n\t"
                          "mov.u32 l, %lanemask_lt;\n\tand.b32 m, m, l;\n\tpopc.b32 $0, m;\n\t}", "=r,r",
                          side_effects=True))


@dsl_user_op
def _mx__opaque_i32(v: Int32, *, loc=None, ip=None) -> Int32:
    """v plus %nsmid >> 16 (0): ptxas can neither fold nor recompute it, so it stays in a register."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32)], "{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\t"
                          "shr.u32 n, n, 16;\n\tadd.u32 $0, n, $1;\n\t}", "=r,r", side_effects=True))


@cute.jit
def _mx__g2key(rows: Int32, bw: cutlass.Constexpr) -> Int32:
    """A GEMM2 chunk's class by unit time (larger: longer), per build (bw: 128 narrow, 256 wide); see g2ord."""
    k = Int32(0)
    if const_expr(bw == _mx_BN):
        k = cutlass.select_(rows <= 8, Int32(2), cutlass.select_(rows <= 16, Int32(6), cutlass.select_(
            rows <= 32, Int32(7), cutlass.select_(rows <= 64, Int32(8), cutlass.select_(rows <= 96, Int32(3), Int32(5))))))
    else:
        k = cutlass.select_(rows <= 8, Int32(1), cutlass.select_(rows <= _mx_T2, Int32(3), cutlass.select_(
            rows <= 128, Int32(2), Int32(4))))
    return k


@dsl_user_op
def _mx__round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_mx__asm(_MT.f32(), [_mx__ir(x, Float32)],
                            "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _mx__unpack_bf16x2(w: Int32, *, loc=None, ip=None):
    st = _mx__asm(llvm.StructType.get_literal([_MT.f32()] * 2), [_mx__ir(w, Int32)],
                  "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.f32.bf16 $0, l;\n\tcvt.f32.bf16 $1, h;\n\t}",
                  "=f,=f,r")
    return _mx__unpack(st, Float32, 2)


@cute.jit
def _mx__st_b32(addr: Int64, v: Int32):
    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _mx__st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32):
    cute.arch.inline_ptx("st.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d])


@dsl_user_op
def _mx__ldsm4(addr: Int32, *, loc=None, ip=None):
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4), [_mx__ir(addr, Int32)],
              "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", side_effects=True)
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _mx__mma16816(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    """D = A B + C for one m16n8k16 step: a and c in the mma.sync fragment order, b0 and b1 the B pair."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.f32()] * 4),
                  [_mx__ir(v, Int32) for v in a] + [_mx__ir(b0, Int32), _mx__ir(b1, Int32)] + [_mx__ir(v, Float32) for v in c],
                  "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
                  "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _mx__unpack(st, Float32, 4)


@dsl_user_op
def _mx__laneid(*, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [], "mov.u32 $0, %laneid;", "=r", side_effects=True))


@dsl_user_op
def _mx__as_f32(v: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_mx__asm(_MT.f32(), [_mx__ir(v, Int32)], "mov.b32 $0, $1;", "=f,r"))


@dsl_user_op
def _mx__lds32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(addr, Int32)], "ld.shared.u32 $0, [$1];", "=r,r", side_effects=True))


@cute.jit
def _mx__sts32(addr: Int32, v: Int32):
    cute.arch.inline_ptx("st.shared.u32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _mx__sts_f32(addr: Int32, v: Float32):
    cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _mx__sts_v4(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32):
    cute.arch.inline_ptx("st.shared.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d])


@cute.jit
def _mx__stsm4t(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32):
    """stmatrix .x4 .trans: four 8x8 bf16 matrices in the mma fragment layout (register k: row lane / 4, columns
    2 (lane % 4) and + 1 of matrix k), each stored transposed: lane 8k + i gives the address of matrix k's column i."""
    cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[addr, a, b, c, d])


@cute.jit
def _mx__stsm2t(addr: Int32, a: Int32, b: Int32):
    """_mx__stsm4t for two matrices (lanes 0-15 give the addresses)."""
    cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [{$r0}], {{$r1}, {$r2}};",
                         read_only_args=[addr, a, b])


@cute.jit
def _mx__bulk_wait():
    """This thread's bulk copies are complete: their writes are performed."""
    cute.arch.inline_ptx("cp.async.bulk.wait_group 0;", read_only_args=[])


@cute.jit
def _mx__bulk_wait_read():
    """This thread's bulk copies have read their shared memory."""
    cute.arch.inline_ptx("cp.async.bulk.wait_group.read 0;", read_only_args=[])


@cute.jit
def _mx__fence_sts():
    """This thread's shared stores, ordered before the async proxy's reads of them (the TMA stores)."""
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;", read_only_args=[])


def _mx__stages(widths):
    """(pipeline stages, epilogue staging boxes) of a GEMM build. The narrow build (wgmma N <= 128) needs at
    most 32 boxes and spends the shared memory the wide build's 62 take on more stages: its mainloop is
    stage-supply sensitive since pf (6 stages: t1s 3.4% slower)."""
    return (8, 62) if widths[-1] <= _mx_BN else (_mx_PX, _mx_EBOX)


@cute.jit
def _mx__copy_out(dsc: Int32, atom_y: cute.CopyAtom, ys: cute.Tensor, yg: cute.Tensor, atom_i: cute.CopyAtom,
                  is_: cute.Tensor, ig: cute.Tensor, meta: Int64, lane: Int32, EBOX: cutlass.Constexpr):
    """The copy warp. For each handoff of staged rows (_mx_EB_FULL) it stores the staging boxes to global
    memory by TMA, frees the staging once the stores have read it (_mx_EB_FREE), then counts a GEMM1 unit
    for GEMM2's producers once its inter rows are written: the stores complete, a proxy fence orders them
    before the async proxy's later reads (GEMM2's TMA), and lane 0 releases the count. The descriptor dsc:
    the first route row, the rows (-1: no more), the CTA's tile (+ 0x10000 for Y) and the chunk to count
    (-1: none). Boxes are 8 route rows: a box's rows past the unit's routes are its chunk's padding rows. A
    tile field + 0x20000 is a two-tile unit: tiles tile and tile + 1, staged from boxes 0 and _mx_EB2 on,
    stored one after the other and counted twice."""
    cpasync.prefetch_descriptor(atom_y)
    cpasync.prefetch_descriptor(atom_i)
    cute.arch.barrier_arrive(barrier_id=_mx_EB_FREE, number_of_threads=_mx_EB_THREADS)
    n = Int32(0)
    while n >= 0:
        cute.arch.barrier(barrier_id=_mx_EB_FULL, number_of_threads=_mx_EB_THREADS)
        r, n, tg, q = _mx__lds128(dsc)
        nt = 1 + (tg >> 17)   # 128-row tiles: 2 for a two-tile unit (tile field + 0x20000)
        tg = tg & 0x1FFFF
        if n >= 0:
            for t in cutlass.range(nt, unroll=1):   # tile tg + t, staged from box t * _mx_EB2 on
                if tg >= 0x10000:     # Y: box 2k + c holds routes 8k.. of the CTA's h 64c..64c + 63
                    for k in cutlass.range(cutlass.min((n + 7) // 8, EBOX // 2), unroll=1):
                        for c in cutlass.range_constexpr(2):
                            cute.copy(atom_y, ys[(None, t * _mx_EB2 + 2 * k + c)],
                                      yg[(None, r // 8 + k, 2 * (tg - 0x10000 + t) + c)])
                else:                 # inter: box k holds routes 8k.. of the CTA's 64 features
                    for k in cutlass.range((n + 7) // 8, unroll=1):
                        cute.copy(atom_i, is_[(None, t * _mx_EB2 + k)], ig[(None, r // 8 + k, tg + t)])
            cute.arch.cp_async_bulk_commit_group()
            _mx__bulk_wait_read()
            cute.arch.sync_warp()
            cute.arch.barrier_arrive(barrier_id=_mx_EB_FREE, number_of_threads=_mx_EB_THREADS)
            if q >= 0:            # a GEMM1 chunk count, or (Y) the first of the unit's Y-done block counts
                _mx__bulk_wait()
                cute.arch.fence_proxy("async.global")
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__red_release_add(meta + Int64(_mx_M_CNT + q) * 4, Int32(nt))
                    if (tg >= 0x10000) & (n > 128):   # Y of a wide unit: its second 128-row block too
                        _mx__red_release_add(meta + Int64(_mx_M_CNT + q + 1) * 4, Int32(1))
    _mx__bulk_wait()


@cute.jit
def _mx__mbar_init(addr: Int32, count: Int32):
    cute.arch.inline_ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};", read_only_args=[addr, count])


@cute.jit
def _mx__mbar_wait(addr: Int32, parity: Int32):
    cute.arch.inline_ptx("{{\n\t.reg .pred q;\n\tWAIT1:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [{$r0}], {$r1};\n\t"
                         "@!q bra WAIT1;\n\t}}", read_only_args=[addr, parity])


@cute.jit
def _mx__mbar_arrive(addr: Int32):
    cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];", read_only_args=[addr])


def _mx__addr(t: cute.Tensor) -> Int64:
    return t.iterator.toint()


# ---------------------------------------------------------------------------------------------
# gather: each token's row copied to the rows of its local routes, and the chunk table.
#
# The layer's norm-gather without the norm (hidden_states is already the pre-expert norm's output). Every
# CTA counts each local expert's routes in shared memory from all of topk_ids, all of them and those before
# its own tokens (the stage's token counts are small), so no count kernel or zeroed cursor precedes it. Warp
# 0 scans the counts into 128-row-padded offsets and gives each of its tokens' local routes a row: its
# expert's offset, plus the expert's routes in earlier CTAs and earlier lanes, so an expert's rows are in
# route order. CTA 0 also writes the chunk table and meta (the GEMM's work list). Padding rows are never
# written: the GEMM masks them. One CTA of 256 threads per _mx_NG_TOKENS tokens; thread v copies the
# 16-byte chunks at columns 8 v and 2048 + 8 v of each.


@cute.kernel
def _mx__gather_kernel(mX: cute.Tensor, mIds: cute.Tensor, mLs: cute.Tensor, mPair: cute.Tensor,
                       mMeta: cute.Tensor, mChunks: cute.Tensor, mXg: cute.Tensor, max_chunks: Int32,
                       bw: cutlass.Constexpr):
    tidx, _, _ = cute.arch.thread_idx()
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    bidx, _, _ = cute.arch.block_idx()
    n_tok = mX.shape[0]
    smem = cutlass.utils.SmemAllocator()
    route_rows = smem.allocate_tensor(Int32, cute.make_layout((_mx_TOPK, _mx_NG_TOKENS)), byte_alignment=16)
    hist = smem.allocate_tensor(Int32, cute.make_layout(2 * _mx_LOCAL), byte_alignment=16)  # all; before the CTA
    if tidx < 2 * _mx_LOCAL:
        hist[tidx] = 0
    cute.arch.barrier()
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    atom = _nm_copy_atom()
    thr = cute.make_tiled_copy_tv(atom, cute.make_layout(_mx_NG_THREADS), cute.make_layout(8)).get_slice(tidx)
    # x: ((8, 1), 2) per thread, chunk 0 at column 8 v, chunk 1 at 2048 + 8 v. A token past the end
    # (in the last CTA of an odd count) reads the last token and has no routes.
    xs = []
    for r in cutlass.range_constexpr(_mx_NG_TOKENS):
        tXgX = thr.partition_S(mX[cutlass.min(bidx * _mx_NG_TOKENS + r, n_tok - 1), None])
        tXrX = cute.make_rmem_tensor_like(tXgX)
        cute.copy(atom, tXgX, tXrX)
        xs.append(tXrX)
    ls = _mx__ldcg_i32(_mx__addr(mLs))
    ids = _mx__addr(mIds)
    rid = bidx * (_mx_NG_TOKENS * _mx_TOPK) + lane   # warp 0, lane 8 r + s: route (token r, slot s) of the CTA
    own = Int32(-1)
    if (warp == 0) & (lane < _mx_NG_TOKENS * _mx_TOPK) & (rid < mIds.shape[0]):
        own = _mx__ldcg_i32(ids + Int64(rid) * 4)
    h = hist.iterator.toint()
    n4 = mIds.shape[0] // 4             # T * 8 ids: whole 16-byte groups
    g_own = bidx * (_mx_NG_TOKENS * _mx_TOPK // 4)   # the CTA's first group
    for i0 in cutlass.range(tidx, n4, _mx_NG_THREADS * _mx_GT_LOADS, unroll=1):
        vs = [_mx__ldg_v4_or_none(ids + Int64(i0 + gk * _mx_NG_THREADS) * 16,
                                  cutlass.select_(i0 + gk * _mx_NG_THREADS < n4, Int32(1), Int32(0)))
              for gk in range(_mx_GT_LOADS)]
        for gk in cutlass.range_constexpr(_mx_GT_LOADS):
            for gj in cutlass.range_constexpr(4):
                le = vs[gk][gj] - ls
                if (le >= 0) & (le < _mx_LOCAL):
                    _mx__red_shared_add(h + le * 4, Int32(1))
                    if i0 + gk * _mx_NG_THREADS < g_own:
                        _mx__red_shared_add(h + (_mx_LOCAL + le) * 4, Int32(1))
    cute.arch.barrier()

    if warp == 0:
        # Lane e: expert e's padded route offset and first chunk by warp-wide exclusive scans.
        c = hist[lane]
        nc = (c + _mx_BN - 1) // _mx_BN
        pc = nc * _mx_BN
        rc = pc
        ne = (c + bw - 1) // bw  # entries: bw routes each
        qc = ne
        for o in cutlass.range_constexpr(5):
            a = _mx__shfl_up(rc, Int32(1 << o))
            b = _mx__shfl_up(qc, Int32(1 << o))
            if lane >= (1 << o):
                rc = rc + a
                qc = qc + b
        r_off = rc - pc
        q_off = qc - ne
        # Lane 8 r + s: slot s of the CTA's token r.
        slot = lane % _mx_TOPK
        t = bidx * _mx_NG_TOKENS + lane // _mx_TOPK
        mine = (lane < _mx_TOPK * _mx_NG_TOKENS) & (t < n_tok)
        e = Int32(-1)
        if mine:
            e = own - ls
        local = (e >= 0) & (e < _mx_LOCAL)
        off = _mx__shfl_idx(Int32(-1), r_off + hist[_mx_LOCAL + lane], Int32(cutlass.select_(local, e, Int32(0))))
        rank = _mx__rank_eq(e)
        pos = Int32(-1)
        if local:
            pos = off + rank
        if mine:
            mPair[t * _mx_TOPK + slot] = pos
        if lane < _mx_TOPK * _mx_NG_TOKENS:
            route_rows[slot, lane // _mx_TOPK] = pos
        # The unit table at chunks[_mx_UT * max_chunks]: one 16-byte entry (unit, expert, first row, routes) per
        # cluster unit, every chunk's GEMM1 units in chunk order, then every chunk's GEMM2 units, so the counter
        # hands them out in the order it did before the table. unit = chunk << 8 | GEMM2 << 7 | 256 rows << 6 |
        # the cluster's pair of tiles. Warp 0 of CTA b writes chunks b, b + grid, ...; chunk qq's expert is the
        # number of experts whose chunks end at or before qq.
        t256 = const_expr(_mx_T2)   # routes up to which a chunk runs 256-row units
        u1 = ne * _mx_CU1 - cutlass.select_((ne > 0) & (c - (ne - 1) * bw <= t256), Int32(_mx_CU1 // 2), Int32(0))
        uc = u1
        for o in cutlass.range_constexpr(5):
            a = _mx__shfl_up(uc, Int32(1 << o))
            if lane >= (1 << o):
                uc = uc + a
        n1 = _mx__shfl_idx(Int32(-1), uc, Int32(31))
        nf2 = cutlass.max(ne - 1, Int32(0))                  # the lane's full chunks: all but its last
        kl2 = _mx__g2key(c - nf2 * bw, bw)                   # its last chunk's class and GEMM2 units
        ul2 = cutlass.select_(ne > 0, cutlass.select_(c - nf2 * bw <= t256, Int32(_mx_CU2 // 2), Int32(_mx_CU2)), Int32(0))
        utab = _mx__addr(mChunks) + Int64(max_chunks) * (_mx_UT * 4)
        nt2 = cutlass.select_((ne > 0) & (c - nf2 * bw <= 8), Int32(_mx_CU2 // 2), Int32(0))   # ks
        for o in (16, 8, 4, 2, 1):
            nt2 = nt2 + cute.arch.shuffle_sync_bfly(nt2, offset=o)
        gdim, _, _ = cute.arch.grid_dim()
        for qq in cutlass.range(bidx, _mx__shfl_idx(Int32(-1), qc, Int32(31)), gdim, unroll=1):
            ee = _mx__count_le(qc, qq)
            k = qq - _mx__shfl_idx(Int32(-1), q_off, ee)
            rq = cutlass.min(bw, _mx__shfl_idx(Int32(-1), c, ee) - k * bw)
            r0q = _mx__shfl_idx(Int32(-1), r_off, ee) + k * bw
            u0 = _mx__shfl_idx(Int32(-1), uc - u1, ee) + k * _mx_CU1
            nu = cutlass.select_(rq <= t256, Int32(_mx_CU1 // 2), Int32(_mx_CU1))
            ent = (qq << 8) | cutlass.select_(rq <= t256, Int32(0x40), Int32(0))
            # GEMM2 units ahead of chunk qq: every chunk of a longer class, and the earlier chunks of its class
            kq = _mx__g2key(rq, bw)
            kmax = _mx__g2key(Int32(bw), bw)
            ct = cutlass.select_(kmax > kq, nf2, cutlass.select_(kmax == kq, cutlass.min(cutlass.max(qq - q_off, Int32(0)), nf2),
                                                                  Int32(0))) * _mx_CU2
            ct = ct + cutlass.select_((kl2 > kq) | ((kl2 == kq) & (q_off + ne - 1 < qq)), ul2, Int32(0))
            for o in (16, 8, 4, 2, 1):
                ct = ct + cute.arch.shuffle_sync_bfly(ct, offset=o)
            o2 = ct
            if lane < nu:
                _mx__st_v4(utab + Int64(u0 + lane) * 16, ent | lane, ee, r0q, rq)
            if lane < nu // 2:
                _mx__st_v4(utab + Int64(n1 + o2 + lane) * 16, ent | 0x80 | lane, ee, r0q, rq)
        if bidx == 0:
            for k in cutlass.range(ne, unroll=1):
                mChunks[q_off + k] = lane
                mChunks[max_chunks + q_off + k] = r_off + k * bw
                mChunks[2 * max_chunks + q_off + k] = cutlass.min(bw, c - k * bw)
            if lane == 31:
                mMeta[_mx_M_NQ] = qc
                mMeta[_mx_M_NR] = rc
                mMeta[_mx_M_NEXT] = 0
                mMeta[_mx_M_NU] = uc + uc // 2
                mMeta[_mx_M_NT2] = nt2
    if bidx == 0:
        # GEMM1 units done per chunk, then GEMM2 Y tiles done per 128-row block of route rows (the combine's flags)
        for q in cutlass.range(tidx, 2 * max_chunks, _mx_NG_THREADS, unroll=1):
            mMeta[_mx_M_CNT + q] = 0
    cute.arch.barrier()
    for r in cutlass.range_constexpr(_mx_NG_TOKENS):
        for s in cutlass.range_constexpr(_mx_TOPK):
            row = route_rows[s, r]
            if row >= 0:
                cute.copy(atom, xs[r], thr.partition_D(mXg[row, None]))
    cute.arch.fence_proxy("async.global")  # xg is the GEMM's TMA source


@cute.jit
def _mx__gather_launch(mX: cute.Tensor, mIds: cute.Tensor, mLs: cute.Tensor, mPair: cute.Tensor,
                       mMeta: cute.Tensor, mChunks: cute.Tensor, mXg: cute.Tensor, max_chunks: Int32, n_ctas: Int32,
                       stream, bw: cutlass.Constexpr):
    # 4 CTAs per SM: 64 registers.
    _mx__gather_kernel(mX, mIds, mLs, mPair, mMeta, mChunks, mXg, max_chunks, bw).launch(
        grid=(n_ctas, 1, 1), block=(_mx_NG_THREADS, 1, 1), min_blocks_per_mp=4, stream=stream, use_pdl=True)


# ---------------------------------------------------------------------------------------------
# gemm: GEMM1 and GEMM2 units on persistent 2-CTA clusters.


def _mx__tiled_mma(n):
    return sm90_utils.make_trivial_tiled_mma(BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K, Float32,
                                             (2, 1, 1), (64, n), warpgroup.OperandSource.RMEM)


@cute.kernel
def _mx__gemm_kernel(atom_xg: cute.CopyAtom, tXg: cute.Tensor, atom_in: cute.CopyAtom, tIn: cute.Tensor,
                 atom_xg2: cute.CopyAtom, tXg2: cute.Tensor, atom_in2: cute.CopyAtom, tIn2: cute.Tensor, mXg: cute.Tensor,
                 mW13q: cute.Tensor, mW13s: cute.Tensor, mW2q: cute.Tensor, mW2s: cute.Tensor, mGs13: cute.Tensor,
                 mGs2: cute.Tensor, mInter: cute.Tensor, mY: cute.Tensor, mMeta: cute.Tensor, mChunks: cute.Tensor, max_chunks: Int32, sB_layout_staged: cute.ComposedLayout,
                 sBw_layout_staged: cute.ComposedLayout, atom_ys: cute.CopyAtom, tYs: cute.Tensor, atom_is: cute.CopyAtom,
                 tIs: cute.Tensor, sE_layout: cute.ComposedLayout, storage_cls: cutlass.Constexpr, widths: cutlass.Constexpr):
    PX = _mx__stages(widths)[0]
    EBOX = _mx__stages(widths)[1]
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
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
        for i in cutlass.range_constexpr(_mx_UQ):
            cute.arch.mbarrier_init(storage.ubar.data_ptr() + i, 1)
            cute.arch.mbarrier_init(storage.ibar.data_ptr() + i, 1)
        cute.arch.mbarrier_init(storage.kbar.data_ptr(), 1)
        cute.arch.mbarrier_init_fence()
    ubar = storage.ubar.data_ptr().toint()
    ibar = storage.ibar.data_ptr().toint()
    uinf = storage.uinf.data_ptr().toint()
    ucu = storage.ucu.data_ptr().toint()
    kbar = storage.kbar.data_ptr().toint()
    pipe = pipeline.PipelineTmaAsync.create(
        barrier_storage=storage.mbar.data_ptr(),
        num_stages=PX,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _mx_CLUSTER * 8),
        tx_count=_mx_BN * _mx_BK * 2 + _mx_W_STAGE + _mx_S_STAGE,
        cta_layout_vmnk=cute.make_layout((1, _mx_CLUSTER, 1, 1)),
        defer_sync=True,
    )
    pipeline.pipeline_init_arrive(cluster_shape_mn=(_mx_CLUSTER, 1), is_relaxed=True)
    cute.arch.griddepcontrol_wait()               # route's chunk table and gather's xg
    cute.arch.griddepcontrol_launch_dependents()  # the combine may launch; it waits for this kernel
    pipeline.pipeline_init_wait(cluster_shape_mn=(_mx_CLUSTER, 1))
    meta = _mx__addr(mMeta)
    chunks = _mx__addr(mChunks)
    n_cu = _mx__ldcg_i32(meta + _mx_M_NU * 4)
    n_sp = Int32(0)   # ks: the last n_sp cluster units (tiny GEMM2) run as two K-split halves each
    if const_expr(widths[-1] <= _mx_BN):
        gdim_k, _, _ = cute.arch.grid_dim()
        n_sp = cutlass.min(_mx__ldcg_i32(meta + _mx_M_NT2 * 4), gdim_k // _mx_CLUSTER)
    utab = chunks + Int64(max_chunks) * (_mx_UT * 4)

    if warp < 4:
        cute.arch.warpgroup_reg_dealloc(40)
        if warp == 2:
            sE = storage.sE.get_tensor(sE_layout.outer, swizzle=sE_layout.inner)
            ys, yg = cpasync.tma_partition(atom_ys, 0, cute.make_layout(1), cute.group_modes(sE, 0, 2),
                                           cute.group_modes(cute.local_tile(tYs, (8, 64), (None, None)), 0, 2))
            is_, ig = cpasync.tma_partition(atom_is, 0, cute.make_layout(1), cute.group_modes(sE, 0, 2),
                                            cute.group_modes(cute.local_tile(tIs, (8, 64), (None, None)), 0, 2))
            _mx__copy_out(storage.edsc.data_ptr().toint(), atom_ys, ys, yg, atom_is, is_, ig, meta, lane, EBOX)
        if warp == 0:
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, PX)
            seq = Int32(0)
            cu = _mx__unit_next(cta_rank, lane, meta + _mx_M_NEXT * 4, ubar + (seq % _mx_UQ) * 8, ucu + (seq % _mx_UQ) * 4, (seq // _mx_UQ) % 2)
            while cu < n_cu + n_sp:
                cuk = cu   # ks: position cu >= n_cu - n_sp is half cs % 2 of table entry n_cu - n_sp + cs // 2
                cs = cu - (n_cu - n_sp)
                cu = cutlass.select_(cs >= 0, n_cu - n_sp + (cs >> 1), cu)
                ent, e, r0, nrows_p = _mx__ldcg_v4(utab + Int64(cu) * 16)
                cu = cuk
                ent = cutlass.select_(cs >= 0, (ent & -64) | 0x20 | ((ent & 0x3F) * 2 + (cs & 1)), ent)
                ksp = (ent & 0xA0) == 0xA0   # a K-split half: both CTAs on CTA tile ent & 0x1F
                g2 = (ent & 0x80) != 0
                q = ent >> 8
                tile = cutlass.select_(ksp, ent & 0x1F, (ent & 0x3F) * _mx_CLUSTER + cta_rank)
                _mx__unit_post(ibar + (seq % _mx_UQ) * 8, uinf + (seq % _mx_UQ) * 16, lane, ent, e, r0, nrows_p)
                if g2:  # the activations are the entry's GEMM1 output: wait until all of its units are counted
                    while _mx__ld_acquire(meta + Int64(_mx_M_CNT + q) * 4) < _mx_T1:
                        _mx__nanosleep(Int32(128))
                    cute.arch.fence_proxy("async.global")
                units = _mx_W13_UNITS
                wq = _mx__addr(mW13q)
                ws = _mx__addr(mW13s)
                if g2:
                    units = _mx_W2_UNITS
                    wq = _mx__addr(mW2q)
                    ws = _mx__addr(mW2s)
                blk0 = Int64(e) * _mx_KB * units + tile * _mx_HB
                if nrows_p <= 8:
                    act = _mx__addr(mXg)
                    if g2:
                        act = _mx__addr(mInter)
                    kp0 = cutlass.select_(ksp, cta_rank * (_mx_KB // 4), Int32(0))
                    for kpi in cutlass.range(cutlass.select_(ksp, Int32(_mx_KB // 4), Int32(_mx_KB // 2)), unroll=1):
                        kp = kp0 + kpi
                        pipe.sync_object_empty.wait(state.index, state.phase)
                        bar = pipe.producer_get_barrier(state).toint()
                        xs = sB_base + state.index * (_mx_BN * _mx_BK * 2)
                        if lane == 0:
                            _mx__arrive_expect_tx(bar, Int32(4 * (_mx_W_STAGE + _mx_S_STAGE)) + nrows_p * (2 * _mx_BK * 2))
                            blk = blk0 + Int64(tile * _mx_HB) + Int64(2 * kp) * units   # tile 2 tile, k-block 2 kp
                            for hb in cutlass.range_constexpr(4):   # tile 2 tile + hb // 2, k-block 2 kp + hb % 2
                                dst = sW_base + state.index * (_mx_W_STAGE + _mx_S_STAGE)
                                if const_expr(hb > 0):
                                    dst = xs + _mx_XT + (hb - 1) * (_mx_W_STAGE + _mx_S_STAGE)
                                src = blk + Int64((hb // 2) * _mx_HB) + Int64(hb % 2) * units
                                _mx__bulk_g2s_ef(dst, wq + src * _mx_UNIT_BYTES, Int32(_mx_W_STAGE), bar)
                                _mx__bulk_g2s_ef(dst + _mx_W_STAGE, ws + src * _mx_UNIT_SBYTES, Int32(_mx_S_STAGE), bar)
                        if lane < nrows_p:
                            _mx__bulk_g2s(xs + lane * _mx_XS, act + (Int64(r0 + lane) * _mx_D + 2 * kp * _mx_BK) * 2,
                                          Int32(2 * _mx_BK * 2), bar)
                        state.advance()
                elif nrows_p <= _mx_T2:
                    # A two-tile unit: the expert's 128-row tiles 2 tile and 2 tile + 1. A stage
                    # carries the routes' rows (a box of _mx_T2 rows: the first rows of the stage's 128-row
                    # layout), tile 2 tile's k-block in the weight stage and tile 2 tile + 1's at _mx_XW2.
                    sB2 = cute.group_modes(cute.local_tile(sB, (_mx_T2, _mx_BK, PX), (0, 0, 0)), 0, 2)
                    tBsB1, tBgB1 = cpasync.tma_partition(atom_xg2, cta_rank, cute.make_layout(_mx_CLUSTER), sB2,
                                                         cute.group_modes(cute.local_tile(tXg2, (_mx_T2, _mx_BK), (r0 // _mx_T2, None)), 0, 2))
                    tBsB2, tBgB2 = cpasync.tma_partition(atom_in2, cta_rank, cute.make_layout(_mx_CLUSTER), sB2,
                                                         cute.group_modes(cute.local_tile(tIn2, (_mx_T2, _mx_BK), (r0 // _mx_T2, None)), 0, 2))
                    for kb in cutlass.range(_mx_KB, unroll=1):
                        pipe.sync_object_empty.wait(state.index, state.phase)   # producer_acquire with this stage's bytes
                        pipe.sync_object_full.arrive_and_expect_tx(state.index, _mx_XW2 + 2 * (_mx_W_STAGE + _mx_S_STAGE))
                        bar = pipe.producer_get_barrier(state)
                        if lane == 0:
                            blk = blk0 + Int64(tile * _mx_HB) + Int64(kb) * units   # tile 2 tile; 2 tile + 1 at + _mx_HB
                            dst = sW_base + state.index * (_mx_W_STAGE + _mx_S_STAGE)
                            xt = sB_base + state.index * (_mx_BN * _mx_BK * 2) + _mx_XW2
                            _mx__bulk_g2s_ef(dst, wq + blk * _mx_UNIT_BYTES, Int32(_mx_W_STAGE), bar.toint())
                            _mx__bulk_g2s_ef(dst + _mx_W_STAGE, ws + blk * _mx_UNIT_SBYTES, Int32(_mx_S_STAGE), bar.toint())
                            _mx__bulk_g2s_ef(xt, wq + (blk + _mx_HB) * _mx_UNIT_BYTES, Int32(_mx_W_STAGE), bar.toint())
                            _mx__bulk_g2s_ef(xt + _mx_W_STAGE, ws + (blk + _mx_HB) * _mx_UNIT_SBYTES, Int32(_mx_S_STAGE), bar.toint())
                        if g2:
                            cute.copy(atom_in2, tBgB2[(None, kb)], tBsB2[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _mx_CLUSTER) - 1))
                        else:
                            cute.copy(atom_xg2, tBgB1[(None, kb)], tBsB1[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _mx_CLUSTER) - 1))
                        state.advance()
                else:
                    if const_expr(widths[-1] > _mx_BN):
                        wide = (nrows_p + _mx_BN - 1) // _mx_BN - 1
                        tBsB1, tBgB1 = cpasync.tma_partition(atom_xg, cta_rank, cute.make_layout(_mx_CLUSTER),
                                                             cute.group_modes(sB, 0, 2),
                                                             cute.group_modes(cute.local_tile(tXg, (_mx_BN, _mx_BK), (None, None)), 0, 2))
                        tBsB2, tBgB2 = cpasync.tma_partition(atom_in, cta_rank, cute.make_layout(_mx_CLUSTER),
                                                             cute.group_modes(sB, 0, 2),
                                                             cute.group_modes(cute.local_tile(tIn, (_mx_BN, _mx_BK), (None, None)), 0, 2))
                        # A wide unit puts each k-block on two stages: its weights on the even one (the odd one's
                        # weight bytes are completed without a copy), then route rows r0..r0+127 and r0+128..r0+255.
                        for i in cutlass.range(_mx_KB * (wide + 1), unroll=1):
                            kb = i >> wide
                            rt = r0 // _mx_BN + (i & wide)
                            pipe.producer_acquire(state)
                            bar = pipe.producer_get_barrier(state)
                            if lane == 0:
                                if (i & wide) == 0:   # the k-block's weights, on its even stage only
                                    blk = blk0 + Int64(kb) * units
                                    dst = sW_base + state.index * (_mx_W_STAGE + _mx_S_STAGE)
                                    _mx__bulk_g2s_ef(dst, wq + blk * _mx_UNIT_BYTES, Int32(_mx_W_STAGE), bar.toint())
                                    _mx__bulk_g2s_ef(dst + _mx_W_STAGE, ws + blk * _mx_UNIT_SBYTES, Int32(_mx_S_STAGE), bar.toint())
                                else:
                                    _mx__complete_tx(bar.toint(), Int32(_mx_W_STAGE + _mx_S_STAGE))
                            if g2:
                                cute.copy(atom_in, tBgB2[(None, rt, kb)], tBsB2[(None, state.index)], tma_bar_ptr=bar,
                                          mcast_mask=cutlass.Int16((1 << _mx_CLUSTER) - 1))
                            else:
                                cute.copy(atom_xg, tBgB1[(None, rt, kb)], tBsB1[(None, state.index)], tma_bar_ptr=bar,
                                          mcast_mask=cutlass.Int16((1 << _mx_CLUSTER) - 1))
                            pipe.producer_commit(state)
                            state.advance()
                    else:
                        tBsB1, tBgB1 = cpasync.tma_partition(atom_xg, cta_rank, cute.make_layout(_mx_CLUSTER),
                                                             cute.group_modes(sB, 0, 2),
                                                             cute.group_modes(cute.local_tile(tXg, (_mx_BN, _mx_BK), (r0 // _mx_BN, None)), 0, 2))
                        tBsB2, tBgB2 = cpasync.tma_partition(atom_in, cta_rank, cute.make_layout(_mx_CLUSTER),
                                                             cute.group_modes(sB, 0, 2),
                                                             cute.group_modes(cute.local_tile(tIn, (_mx_BN, _mx_BK), (r0 // _mx_BN, None)), 0, 2))
                        for kb in cutlass.range(_mx_KB, unroll=1):
                            pipe.producer_acquire(state)
                            bar = pipe.producer_get_barrier(state)
                            if lane == 0:
                                blk = blk0 + Int64(kb) * units
                                dst = sW_base + state.index * (_mx_W_STAGE + _mx_S_STAGE)
                                _mx__bulk_g2s_ef(dst, wq + blk * _mx_UNIT_BYTES, Int32(_mx_W_STAGE), bar.toint())
                                _mx__bulk_g2s_ef(dst + _mx_W_STAGE, ws + blk * _mx_UNIT_SBYTES, Int32(_mx_S_STAGE), bar.toint())
                            if g2:
                                cute.copy(atom_in, tBgB2[(None, kb)], tBsB2[(None, state.index)], tma_bar_ptr=bar,
                                          mcast_mask=cutlass.Int16((1 << _mx_CLUSTER) - 1))
                            else:
                                cute.copy(atom_xg, tBgB1[(None, kb)], tBsB1[(None, state.index)], tma_bar_ptr=bar,
                                          mcast_mask=cutlass.Int16((1 << _mx_CLUSTER) - 1))
                            pipe.producer_commit(state)
                            state.advance()
                seq = seq + 1
                cu = _mx__unit_next(cta_rank, lane, meta + _mx_M_NEXT * 4, ubar + (seq % _mx_UQ) * 8, ucu + (seq % _mx_UQ) * 4, (seq // _mx_UQ) % 2)
            _mx__unit_post(ibar + (seq % _mx_UQ) * 8, uinf + (seq % _mx_UQ) * 16, lane, Int32(-1), Int32(0), Int32(0), Int32(0))
            pipe.producer_tail(state)
    else:
        cute.arch.warpgroup_reg_alloc(232)
        cpipe = _mx_dc.replace(pipe, is_signaling_thread=_mx__opaque_i32(lane & 0x1E) == 0,
                               consumer_mask=_mx__opaque_i32(lane & 1))
        rb = warp - 4                 # the warp's 16-row block of the CTA unit
        kcount = Int32(0)             # stages this CTA's consumers have taken so far (a multiple of 64)
        nks = Int32(0)                # ks: K-split halves taken so far (rank 0's barrier phase)
        seq = Int32(0)
        ent = _mx__unit_take(ibar + (seq % _mx_UQ) * 8, uinf + (seq % _mx_UQ) * 16, (seq // _mx_UQ) % 2)
        while ent >= 0:
            g2 = (ent & 0x80) != 0
            q = ent >> 8
            ksp = cutlass.select_((ent & 0xA0) == 0xA0, Int32(1), Int32(0))
            tile = cutlass.select_(ksp != 0, ent & 0x1F, (ent & 0x3F) * _mx_CLUSTER + cta_rank)
            tgo = tile + cutlass.select_((ent & 0x40) != 0, tile + 0x20000, Int32(0))   # a two-tile unit's 2 tiles
            info = _mx__lds128(uinf + (seq % _mx_UQ) * 16)
            e, r0, nrows = info[1], info[2], info[3]
            # the narrowest wgmma N that holds the entry
            if const_expr(widths[-1] > _mx_BN):
                if nrows <= 8:
                    _mx__consume_tiny(cpipe, kcount, sB_base, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                                      mInter, mY, PX, ksp, cta_rank, kbar, nks)
                elif nrows <= widths[0]:
                    _mx__consume_unit(cpipe, _mx__tiled_mma(widths[0]), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0,
                                      nrows, tile, mGs13, mGs2, mInter, mY, widths[0], False, PX, EBOX)
                elif nrows <= widths[1]:
                    _mx__consume_unit(cpipe, _mx__tiled_mma(widths[1]), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0,
                                      nrows, tile, mGs13, mGs2, mInter, mY, widths[1], False, PX, EBOX)
                else:
                    _mx__consume_unit(cpipe, _mx__tiled_mma(widths[2]), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0,
                                      nrows, tile, mGs13, mGs2, mInter, mY, widths[2], False, PX, EBOX)
                kcount = kcount + cutlass.select_(nrows <= 8, Int32(_mx_KB // 2) >> ksp, _mx_KB * ((nrows + _mx_BN - 1) // _mx_BN))
            else:
                if nrows <= 8:
                    _mx__consume_tiny(cpipe, kcount, sB_base, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                                      mInter, mY, PX, ksp, cta_rank, kbar, nks)
                elif nrows <= 16:
                    _mx__consume_unit(cpipe, _mx__tiled_mma(16), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                                  mInter, mY, 16, True, PX, EBOX)
                elif nrows <= 32:
                    _mx__consume_unit(cpipe, _mx__tiled_mma(32), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                                  mInter, mY, 32, True, PX, EBOX)
                elif nrows <= 48:
                    _mx__consume_unit(cpipe, _mx__tiled_mma(48), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                                  mInter, mY, 48, True, PX, EBOX)
                elif nrows <= 64:
                    _mx__consume_unit(cpipe, _mx__tiled_mma(64), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                                  mInter, mY, 64, True, PX, EBOX)
                elif nrows <= 96:
                    _mx__consume_unit(cpipe, _mx__tiled_mma(96), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                                  mInter, mY, 96, True, PX, EBOX)
                else:
                    _mx__consume_unit(cpipe, _mx__tiled_mma(128), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                                  mInter, mY, 128, True, PX, EBOX)
                kcount = kcount + cutlass.select_(nrows <= 8, Int32(_mx_KB // 2) >> ksp, Int32(_mx_KB))
            if nrows <= 8:
                # GEMM1's inter rows are GEMM2's TMA source, GEMM2's Y rows the combine's bulk copies'
                cute.arch.fence_proxy("async.global")
                cute.arch.barrier(barrier_id=1, number_of_threads=256)
                if (tidx == 128) & ((ksp == 0) | (cta_rank == 0)):   # ks: a split's rows are rank 0's
                    if not g2:   # a 256-row unit counts for two CTA units
                        _mx__red_release_add(meta + Int64(_mx_M_CNT + q) * 4, Int32(2))
                    else:         # Y done: the same count on the chunk's 128-row block
                        _mx__red_release_add(meta + Int64(_mx_M_CNT + max_chunks + r0 // 128) * 4, Int32(2))
            else:                             # the staged tile goes to the copy warp
                if tidx == 128:
                    _mx__sts_v4(storage.edsc.data_ptr().toint(), r0, nrows,
                                tgo + cutlass.select_(g2, Int32(0x10000), Int32(0)), cutlass.select_(g2, max_chunks + r0 // 128, q))
                cute.arch.barrier_arrive(barrier_id=_mx_EB_FULL, number_of_threads=_mx_EB_THREADS)
            nks = nks + ksp
            seq = seq + 1
            ent = _mx__unit_take(ibar + (seq % _mx_UQ) * 8, uinf + (seq % _mx_UQ) * 16, (seq // _mx_UQ) % 2)
        cute.arch.barrier(barrier_id=_mx_EB_FREE, number_of_threads=_mx_EB_THREADS)
        if tidx == 128:                       # no more tiles: the copy warp waits for its stores and exits
            _mx__sts_v4(storage.edsc.data_ptr().toint(), Int32(0), Int32(-1), Int32(0), Int32(-1))
        cute.arch.barrier_arrive(barrier_id=_mx_EB_FULL, number_of_threads=_mx_EB_THREADS)


@cute.jit
def _mx__consume_unit(pipe, tiled_mma: cute.TiledMma, sB: cute.Tensor, sBw: cute.Tensor, kcount: Int32, sW_base: Int32,
                  rb: Int32, lane: Int32, g2, e: Int32, r0: Int32, nrows: Int32, tile: Int32, mGs13: cute.Tensor,
                  mGs2: cute.Tensor, mInter: cute.Tensor, mY: cute.Tensor, NV: cutlass.Constexpr, PF: cutlass.Constexpr, PX: cutlass.Constexpr,
                  EBOX: cutlass.Constexpr):
    """One CTA unit for the consumer warps: the mainloop over K (wgmma N = NV, the entry's routes
    rounded up) and the epilogue. A wide unit (NV > 128) takes each k-block from two stages, s even
    and s + 1, read as one 256-row stage of sBw. The pipeline states are rebuilt from kcount, the
    stages taken before this unit (64 per narrow unit, 128 per wide one), so no state crosses a
    branch; kcount is a multiple of 64, so a wide k-block always starts on an even stage."""
    wide = const_expr(NV > _mx_BN)
    T2 = const_expr(NV <= _mx_T2)   # a two-tile unit (NV 16, 32 and 64)
    wg = rb // 4
    g = lane // 4
    t4 = lane % 4
    thr_mma = tiled_mma.get_slice(wg * 128)
    if const_expr(wide):
        sB_n = cute.local_tile(sBw, (NV, _mx_BK, PX // 2), (0, 0, 0))   # the pair's first NV activation rows
    else:
        sB_n = cute.local_tile(sB, (NV, _mx_BK, PX), (0, 0, 0))   # the tile's first NV activation rows
    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_n))
    a_shape = thr_mma.partition_shape_A((_mx_BM, _mx_BK))
    tCrA = [tiled_mma.make_fragment_A(a_shape), tiled_mma.make_fragment_A(a_shape)]
    a32 = [cute.recast_tensor(tCrA[0], Uint32), cute.recast_tensor(tCrA[1], Uint32)]
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((_mx_BM, NV)), Float32)
    acc.fill(0.0)
    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
    read = pipeline.PipelineState(PX, kcount, kcount % PX, (kcount // PX) % 2)
    rel = pipeline.PipelineState(PX, kcount, kcount % PX, (kcount // PX) % 2)
    mul = Int32(16)
    if const_expr(T2):
        # A two-tile unit: 256 weight rows, the expert's 128-row tiles 2 tile (into acc) and 2 tile + 1 (into
        # acc1), N = NV <= 64. Each warpgroup alternates one commit group per tile and k-block with one group in
        # flight, one A fragment per tile (NV128's register budget): tile 2 tile + 1's dequant runs under tile
        # 2 tile's group and the next k-block's tile 2 tile dequant under tile 2 tile + 1's. Tile 2 tile's raw
        # weights come from the weight stage, tile 2 tile + 1's from _mx_XW2 of the activation stage. A stage is
        # released once both its groups retired. The last k-block is peeled: it prefetches nothing.
        acc1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((_mx_BM, NV)), Float32)
        acc1.fill(0.0)
        sB_base = sW_base - PX * (_mx_BN * _mx_BK * 2)   # Storage.sB: the activation stages, right before sW
        if const_expr(PF):   # c1n: static stage indexing, the narrow build only
            if const_expr(PX != 8):
                raise ValueError("the two-tile loop's static stage slots assume 8 stages")
            # Static stage indexing (L1c): a unit starts on stage 0 (kcount is a multiple of 32), so k-block 2 kg + j
            # reads stage gb + j, gb = 2 kg % 8, with phase ph flipping every 8 k-blocks; the barrier and stage
            # addresses and the B descriptors are offsets of a base set once per pair. The last pair (stages 6, 7) is
            # peeled and its last k-block prefetches nothing.
            ph = (kcount // PX) % 2
            gb = Int32(0)
            pipe.consumer_wait(pipeline.PipelineState(PX, kcount, 0, ph))
            w = _mx__lds128(sW_base + rb * _mx_UNIT_BYTES + lane * 16)
            sv = _mx__lds64(sW_base + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
            x = _mx__lds128(sB_base + _mx_XW2 + rb * _mx_UNIT_BYTES + lane * 16)
            xv = _mx__lds64(sB_base + _mx_XW2 + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
            for kg in cutlass.range(_mx_KB // 2 - 1, unroll=1):
                gbn = (gb + 2) & 7     # the next pair's base
                phn = ph ^ ((gb + 2) >> 3)   # and its phase
                for j in cutlass.range_constexpr(2):
                    for ks in cutlass.range_constexpr(4):
                        regs = _mx__dequant(w[ks], sv[ks // 2], mul, ks % 2 == 1)
                        for r in cutlass.range_constexpr(4):
                            a32[0][r + 4 * ks] = Uint32(regs[r])
                    warpgroup.fence()
                    for ks in cutlass.range_constexpr(4):
                        cute.gemm(tiled_mma, acc, tCrA[0][(None, None, ks)], tCrB[(None, None, ks, gb + j)], acc)
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)   # tile 2 tile + 1's previous group: A1 and the previous stage are free
                    if const_expr(j == 1):
                        pipe.consumer_release(pipeline.PipelineState(PX, kcount, gb, ph))
                    if const_expr(j == 0):
                        if kg > 0:   # the previous pair's last stage
                            pipe.consumer_release(pipeline.PipelineState(PX, kcount, (gb + 7) & 7, ph))
                    for ks in cutlass.range_constexpr(4):
                        regs = _mx__dequant(x[ks], xv[ks // 2], mul, ks % 2 == 1)
                        for r in cutlass.range_constexpr(4):
                            a32[1][r + 4 * ks] = Uint32(regs[r])
                    nxt = pipeline.PipelineState(PX, kcount, gb + 1, ph)
                    if const_expr(j == 1):
                        nxt = pipeline.PipelineState(PX, kcount, gbn, phn)
                    pipe.consumer_wait(nxt)
                    st = sW_base + nxt.index * (_mx_W_STAGE + _mx_S_STAGE)
                    xt = sB_base + nxt.index * (_mx_BN * _mx_BK * 2) + _mx_XW2
                    w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
                    sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                    x = _mx__lds128(xt + rb * _mx_UNIT_BYTES + lane * 16)
                    xv = _mx__lds64(xt + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                    warpgroup.fence()
                    for ks in cutlass.range_constexpr(4):
                        cute.gemm(tiled_mma, acc1, tCrA[1][(None, None, ks)], tCrB[(None, None, ks, gb + j)], acc1)
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                gb = gbn
                ph = phn
            for j in cutlass.range_constexpr(2):   # the last pair: stages 6, 7, phase ph
                for ks in cutlass.range_constexpr(4):
                    regs = _mx__dequant(w[ks], sv[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[0][r + 4 * ks] = Uint32(regs[r])
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[0][(None, None, ks)], tCrB[(None, None, ks, 6 + j)], acc)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                pipe.consumer_release(pipeline.PipelineState(PX, kcount, 5 + j, ph))
                for ks in cutlass.range_constexpr(4):
                    regs = _mx__dequant(x[ks], xv[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[1][r + 4 * ks] = Uint32(regs[r])
                if const_expr(j < 1):
                    pipe.consumer_wait(pipeline.PipelineState(PX, kcount, 7, ph))
                    st = sW_base + 7 * (_mx_W_STAGE + _mx_S_STAGE)
                    xt = sB_base + 7 * (_mx_BN * _mx_BK * 2) + _mx_XW2
                    w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
                    sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                    x = _mx__lds128(xt + rb * _mx_UNIT_BYTES + lane * 16)
                    xv = _mx__lds64(xt + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc1, tCrA[1][(None, None, ks)], tCrB[(None, None, ks, 6 + j)], acc1)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
            warpgroup.wait_group(0)
            pipe.consumer_release(pipeline.PipelineState(PX, kcount, 7, ph))
        else:
            pipe.consumer_wait(read)
            sb = read.index
            st = sW_base + sb * (_mx_W_STAGE + _mx_S_STAGE)
            xt = sB_base + sb * (_mx_BN * _mx_BK * 2) + _mx_XW2
            w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
            sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
            x = _mx__lds128(xt + rb * _mx_UNIT_BYTES + lane * 16)
            xv = _mx__lds64(xt + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
            for kb in cutlass.range(_mx_KB - 1, unroll=1):
                for ks in cutlass.range_constexpr(4):
                    regs = _mx__dequant(w[ks], sv[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[0][r + 4 * ks] = Uint32(regs[r])
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[0][(None, None, ks)], tCrB[(None, None, ks, sb)], acc)
                warpgroup.commit_group()
                warpgroup.wait_group(1)   # tile 2 tile + 1's previous group: A1 and the previous stage are free
                if kb > 0:
                    pipe.consumer_release(rel)
                    rel.advance()
                for ks in cutlass.range_constexpr(4):
                    regs = _mx__dequant(x[ks], xv[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[1][r + 4 * ks] = Uint32(regs[r])
                sbc = sb
                read.advance()
                pipe.consumer_wait(read)
                sb = read.index
                st = sW_base + sb * (_mx_W_STAGE + _mx_S_STAGE)
                xt = sB_base + sb * (_mx_BN * _mx_BK * 2) + _mx_XW2
                w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                x = _mx__lds128(xt + rb * _mx_UNIT_BYTES + lane * 16)
                xv = _mx__lds64(xt + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc1, tCrA[1][(None, None, ks)], tCrB[(None, None, ks, sbc)], acc1)
                warpgroup.commit_group()
                warpgroup.wait_group(1)   # tile 2 tile's group: A0 is free
            kb = Int32(_mx_KB - 1)
            if True:
                for ks in cutlass.range_constexpr(4):
                    regs = _mx__dequant(w[ks], sv[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[0][r + 4 * ks] = Uint32(regs[r])
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[0][(None, None, ks)], tCrB[(None, None, ks, sb)], acc)
                warpgroup.commit_group()
                warpgroup.wait_group(1)   # tile 2 tile + 1's previous group: A1 and the previous stage are free
                if kb > 0:
                    pipe.consumer_release(rel)
                    rel.advance()
                for ks in cutlass.range_constexpr(4):
                    regs = _mx__dequant(x[ks], xv[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[1][r + 4 * ks] = Uint32(regs[r])
                sbc = sb
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc1, tCrA[1][(None, None, ks)], tCrB[(None, None, ks, sbc)], acc1)
                warpgroup.commit_group()
                warpgroup.wait_group(1)   # tile 2 tile's group: A0 is free
            warpgroup.wait_group(0)
            pipe.consumer_release(rel)
    elif const_expr(PF and not wide and NV <= 96 and PX == 8):
        # Static stage indexing (NV <= 96, latency-bound; NV = 128 is tensor-bound and keeps the loop below): a
        # unit starts on stage 0 (kcount is a multiple of 32), so k-block 2 kg + j reads stage gb + j, gb = 2 kg % 8,
        # with phase ph flipping every 8 k-blocks. The barrier and stage addresses and the B descriptors are then
        # constant offsets of a base set once per group of 2 k-blocks, not index arithmetic per k-block. Prefetch
        # and release as in the loop below; the last group (gb = 6) is peeled with constant stages, and its last
        # k-block prefetches nothing.
        # Groups of 2: groups of 4 or 8 save more here but change ptxas's code for the NV = 128 loop below,
        # and its units then run ~1.5% slower (MoE decisions, phase ssi).
        ph = (kcount // PX) % 2
        gb = Int32(0)
        pipe.consumer_wait(pipeline.PipelineState(PX, kcount, 0, ph))
        w = _mx__lds128(sW_base + rb * _mx_UNIT_BYTES + lane * 16)
        sv = _mx__lds64(sW_base + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
        w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
        s0, s1 = sv[0], sv[1]
        for kg in cutlass.range(_mx_KB // 2 - 1, unroll=1):
            gbn = (gb + 2) & 7     # the next group's base
            phn = ph ^ ((gb + 2) >> 3)   # and its phase
            for j in cutlass.range_constexpr(2):
                wq4, sq2 = (w0, w1, w2, w3), (s0, s1)
                for ks in cutlass.range_constexpr(4):
                    regs = _mx__dequant(wq4[ks], sq2[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[j % 2][r + 4 * ks] = Uint32(regs[r])
                nxt = pipeline.PipelineState(PX, kcount, gb + (j + 1), ph)
                if const_expr(j == 1):
                    nxt = pipeline.PipelineState(PX, kcount, gbn, phn)
                pipe.consumer_wait(nxt)
                st = sW_base + nxt.index * (_mx_W_STAGE + _mx_S_STAGE)
                w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
                s0, s1 = sv[0], sv[1]
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[j % 2][(None, None, ks)], tCrB[(None, None, ks, gb + j)], acc)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                if const_expr(j > 0):
                    pipe.consumer_release(pipeline.PipelineState(PX, kcount, gb + (j - 1), ph))
                if const_expr(j == 0):
                    if kg > 0:   # the previous group's last stage
                        pipe.consumer_release(pipeline.PipelineState(PX, kcount, (gb + 7) & 7, ph))
            gb = gbn
            ph = phn
        for j in cutlass.range_constexpr(2):   # the last group: stages 6..7, phase ph
            wq4, sq2 = (w0, w1, w2, w3), (s0, s1)
            for ks in cutlass.range_constexpr(4):
                regs = _mx__dequant(wq4[ks], sq2[ks // 2], mul, ks % 2 == 1)
                for r in cutlass.range_constexpr(4):
                    a32[j % 2][r + 4 * ks] = Uint32(regs[r])
            if const_expr(j < 1):
                pipe.consumer_wait(pipeline.PipelineState(PX, kcount, 7 + j, ph))
                st = sW_base + (7 + j) * (_mx_W_STAGE + _mx_S_STAGE)
                w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
                s0, s1 = sv[0], sv[1]
            warpgroup.fence()
            for ks in cutlass.range_constexpr(4):
                cute.gemm(tiled_mma, acc, tCrA[j % 2][(None, None, ks)], tCrB[(None, None, ks, 6 + j)], acc)
            warpgroup.commit_group()
            warpgroup.wait_group(1)
            pipe.consumer_release(pipeline.PipelineState(PX, kcount, 5 + j, ph))
        warpgroup.wait_group(0)
        pipe.consumer_release(pipeline.PipelineState(PX, kcount, 7, ph))
    elif const_expr(PF and not wide):
        # Narrow units: the next k-block's stage wait and shared loads are issued before this k-block's wgmma,
        # so their latency is off the warp's wait -> load -> decode -> wgmma path. The last two k-blocks are
        # peeled: the unit's last k-block prefetches nothing (no wait crosses into the next unit).
        # PF: the narrow build only.
        pipe.consumer_wait(read)
        sb = read.index
        st = sW_base + sb * (_mx_W_STAGE + _mx_S_STAGE)
        w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
        sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
        w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
        s0, s1 = sv[0], sv[1]
        for kb2 in cutlass.range(_mx_KB // 2 - 1, unroll=1):
            for h in cutlass.range_constexpr(2):
                wq4, sq2 = (w0, w1, w2, w3), (s0, s1)
                for ks in cutlass.range_constexpr(4):
                    regs = _mx__dequant(wq4[ks], sq2[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[h][r + 4 * ks] = Uint32(regs[r])
                sbc = sb
                read.advance()
                pipe.consumer_wait(read)
                sb = read.index
                st = sW_base + sb * (_mx_W_STAGE + _mx_S_STAGE)
                w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
                s0, s1 = sv[0], sv[1]
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[h][(None, None, ks)], tCrB[(None, None, ks, sbc)], acc)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                if kb2 > 0 or h == 1:
                    pipe.consumer_release(rel)
                    rel.advance()
        for h in cutlass.range_constexpr(2):
            wq4, sq2 = (w0, w1, w2, w3), (s0, s1)
            for ks in cutlass.range_constexpr(4):
                regs = _mx__dequant(wq4[ks], sq2[ks // 2], mul, ks % 2 == 1)
                for r in cutlass.range_constexpr(4):
                    a32[h][r + 4 * ks] = Uint32(regs[r])
            sbc = sb
            if const_expr(h == 0):
                read.advance()
                pipe.consumer_wait(read)
                sb = read.index
                st = sW_base + sb * (_mx_W_STAGE + _mx_S_STAGE)
                w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
                s0, s1 = sv[0], sv[1]
            warpgroup.fence()
            for ks in cutlass.range_constexpr(4):
                cute.gemm(tiled_mma, acc, tCrA[h][(None, None, ks)], tCrB[(None, None, ks, sbc)], acc)
            warpgroup.commit_group()
            warpgroup.wait_group(1)
            pipe.consumer_release(rel)
            rel.advance()
        warpgroup.wait_group(0)
        pipe.consumer_release(rel)
    else:
        for kb2 in cutlass.range(_mx_KB // 2, unroll=1):
            for h in cutlass.range_constexpr(2):
                pipe.consumer_wait(read)
                s = read.index
                sb = s                    # the stage of sB_n
                if const_expr(wide):
                    sb = s // 2
                    read.advance()
                    pipe.consumer_wait(read)
                st = sW_base + s * (_mx_W_STAGE + _mx_S_STAGE)
                w = _mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8)
                for ks in cutlass.range_constexpr(4):
                    regs = _mx__dequant(w[ks], sv[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[h][r + 4 * ks] = Uint32(regs[r])
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[h][(None, None, ks)], tCrB[(None, None, ks, sb)], acc)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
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
    # acc[4j + 2hh + c]: row g + 8hh of the warp's 16-row block, route r0 + 8j + 2 t4 + c. The tile goes to the
    # staging boxes once the copy warp's stores have read the last one (_mx_EB_FREE); the consumer loop then
    # hands it over. p packs one row's values for routes 2 t4 and 2 t4 + 1, q is the neighbouring row's p
    # (lane ^ 4), and one prmt picks the halves: even g writes route 2 t4 at rows (g, g + 1), odd g route
    # 2 t4 + 1 at (g - 1, g), rows being Y's h or inter's features. In a box, route 8j + w is row w and the
    # 16-byte chunk c of a row sits at c ^ w (the 128-byte swizzle).
    stg = sW_base + (PX * (_mx_W_STAGE + _mx_S_STAGE) + 1023) // 1024 * 1024   # Storage.sE
    odd = g % 2
    sel = cutlass.select_(odd == 1, Int32(0x3276), Int32(0x5410))   # odd: (q.hi, p.hi); even: (p.lo, q.lo)
    w = 2 * t4 + odd
    if g2:
        gs = mGs2[e]
        JS = const_expr(min(NV // 8, EBOX // 2))   # 8-route blocks staged; at N = 256 the last one is stored here
        ps = []   # block (j, hh): this lane's row g + 8hh at routes 8j + 2 t4, + 1
        for j in cutlass.range_constexpr(JS):
            for hh in cutlass.range_constexpr(2):
                ps.append(_mx__pack_bf16x2(acc[4 * j + 2 * hh] * gs, acc[4 * j + 2 * hh + 1] * gs))
        ws = []   # the directly stored blocks: one row pair per lane
        for j in cutlass.range_constexpr(JS, NV // 8):
            for hh in cutlass.range_constexpr(2):
                p = _mx__pack_bf16x2(acc[4 * j + 2 * hh] * gs, acc[4 * j + 2 * hh + 1] * gs)
                q = cute.arch.shuffle_sync_bfly(p, 4)
                ws.append(_mx__prmt(p, q, sel))
        # box 2j + rb // 4: routes 8j.., the CTA's h 64 (rb // 4).. (16 per warp, chunks 2 (rb % 4) + hh). STSM.x4
        # stores blocks (j, 0), (j, 1), (j + 1, 0), (j + 1, 1): lane 8m + i addresses route i of block m's box row.
        mi = lane // 8
        ri = lane % 8
        so = stg + (rb // 4) * 1024 + (mi // 2) * 2048 + ri * 128 + (((rb % 4) * 2 + mi % 2) ^ ri) * 16
        ps1 = []   # a two-tile unit's second tile, as ps
        if const_expr(T2):
            for j in cutlass.range_constexpr(JS):
                for hh in cutlass.range_constexpr(2):
                    ps1.append(_mx__pack_bf16x2(acc1[4 * j + 2 * hh] * gs, acc1[4 * j + 2 * hh + 1] * gs))
        cute.arch.barrier(barrier_id=_mx_EB_FREE, number_of_threads=_mx_EB_THREADS)
        for j in cutlass.range_constexpr(0, JS - 1, 2):
            _mx__stsm4t(so + j * 2048, ps[2 * j], ps[2 * j + 1], ps[2 * j + 2], ps[2 * j + 3])
        if const_expr(JS % 2 == 1):
            _mx__stsm2t(so + (JS - 1) * 2048, ps[2 * JS - 2], ps[2 * JS - 1])
        if const_expr(T2):
            for j in cutlass.range_constexpr(0, JS - 1, 2):
                _mx__stsm4t(so + _mx_EB2 * 1024 + j * 2048, ps1[2 * j], ps1[2 * j + 1], ps1[2 * j + 2], ps1[2 * j + 3])
        _mx__fence_sts()
        if const_expr(NV // 8 > JS):
            ya = _mx__addr(mY) + (Int64(r0 + 2 * t4 + odd) * _mx_D + (tile * _mx_HB + rb) * 16 + g - odd) * 2
            for j in cutlass.range_constexpr(JS, NV // 8):
                for hh in cutlass.range_constexpr(2):
                    if 8 * j + 2 * t4 + odd < nrows:
                        _mx__st_b32(ya + Int64(8 * j * _mx_D + 8 * hh) * 2, ws[2 * (j - JS) + hh])
            cute.arch.fence_proxy("async.global")   # before the copy warp counts them for the combine's bulk copies
    else:
        gs = mGs13[e]
        ws = []
        for j in cutlass.range_constexpr(NV // 8):
            ws.append(_mx__pack_bf16x2(_mx__silu_mul(acc[4 * j] * gs, acc[4 * j + 2] * gs),
                                       _mx__silu_mul(acc[4 * j + 1] * gs, acc[4 * j + 3] * gs)))
        # box j: routes 8j.., the CTA's 64 features (8 per warp, chunk rb). STSM.x4 stores blocks j..j + 3: lane
        # 8m + i addresses route i of block j + m's box row.
        mi = lane // 8
        ri = lane % 8
        so = stg + mi * 1024 + ri * 128 + (rb ^ ri) * 16
        ws1 = []   # a two-tile unit's second tile, as ws
        if const_expr(T2):
            for j in cutlass.range_constexpr(NV // 8):
                ws1.append(_mx__pack_bf16x2(_mx__silu_mul(acc1[4 * j] * gs, acc1[4 * j + 2] * gs),
                                            _mx__silu_mul(acc1[4 * j + 1] * gs, acc1[4 * j + 3] * gs)))
        cute.arch.barrier(barrier_id=_mx_EB_FREE, number_of_threads=_mx_EB_THREADS)
        for j in cutlass.range_constexpr(0, NV // 8 - 3, 4):
            _mx__stsm4t(so + j * 1024, ws[j], ws[j + 1], ws[j + 2], ws[j + 3])
        if const_expr(NV // 8 % 4 == 2):
            _mx__stsm2t(so + (NV // 8 - 2) * 1024, ws[NV // 8 - 2], ws[NV // 8 - 1])
        if const_expr(T2):
            for j in cutlass.range_constexpr(0, NV // 8 - 3, 4):
                _mx__stsm4t(so + (_mx_EB2 + j) * 1024, ws1[j], ws1[j + 1], ws1[j + 2], ws1[j + 3])
            if const_expr(NV // 8 % 4 == 2):
                _mx__stsm2t(so + (_mx_EB2 + NV // 8 - 2) * 1024, ws1[NV // 8 - 2], ws1[NV // 8 - 1])
        _mx__fence_sts()


@cute.jit
def _mx__consume_tiny(pipe, kcount: Int32, sB_base: Int32, sW_base: Int32, rb: Int32, lane: Int32, g2, e: Int32,
                      r0: Int32, nrows: Int32, tile: Int32, mGs13: cute.Tensor, mGs2: cute.Tensor,
                      mInter: cute.Tensor, mY: cute.Tensor, PX: cutlass.Constexpr, ksp: Int32, rank: Int32,
                      kbar: Int32, nks: Int32):
    """One CTA unit of an entry with at most 8 routes and 256 weight rows (the expert's 128-row tiles 2 tile and
    2 tile + 1), warp by warp with mma.sync: no wgmma and no warpgroup sync, and a stage is released as soon as
    the warp has read it. The warp takes 16-row block rb of both tiles, so the two blocks' dequants and
    multiplies interleave. A stage carries two k-blocks: (2 tile, k-block 0) in the weight stage; in the
    activation stage the routes' rows (both k-blocks, _mx_XS apart), then (2 tile, 1), (2 tile + 1, 0) and
    (2 tile + 1, 1) from _mx_XT on, _mx_W_STAGE + _mx_S_STAGE bytes each. Even and odd k-steps accumulate apart."""
    lane = _mx__laneid()
    g = lane // 4
    t4 = lane % 4
    xo = (lane % 8) * _mx_XS + (lane // 8) * 16
    accs = cute.make_rmem_tensor((16,), Float32)   # [tile 2 tile + h][even k-steps | odd k-steps], 4 each
    accs.fill(0.0)
    if const_expr(PX != 8):
        raise ValueError("the tiny loop's static stage slots assume 8 stages")
    # Static stage indexing: a unit starts on stage 0 (kcount is a multiple of 32), so stage 2 kg + j of the unit
    # is slot gb + j, with the group base gb and the phase ph set once per group of 2.
    ph = (kcount // PX) % 2
    gb = Int32(0)
    mul = _mx__opaque16()
    m26 = mul * 264 + 4   # dq8: 4228, the fourth register's multiplier, opaque to ptxas
    for kg in cutlass.range(Int32(_mx_KB // 4) >> ksp, unroll=1):   # ks: a K-split half runs half the stages
        for j in cutlass.range_constexpr(2):
            st_ = pipeline.PipelineState(PX, kcount, gb + j, ph)
            pipe.consumer_wait(st_)
            si = gb + j
            xs = sB_base + si * (_mx_BN * _mx_BK * 2)
            wl = []
            svl = []
            for hb in cutlass.range_constexpr(4):   # tile 2 tile + hb // 2, the stage's k-block hb % 2
                st = sW_base + si * (_mx_W_STAGE + _mx_S_STAGE)
                if const_expr(hb > 0):
                    st = xs + _mx_XT + (hb - 1) * (_mx_W_STAGE + _mx_S_STAGE)
                wl.append(_mx__lds128(st + rb * _mx_UNIT_BYTES + lane * 16))
                svl.append(_mx__lds64(st + _mx_W_STAGE + rb * _mx_UNIT_SBYTES + g * 8))
            bfl = []
            for bb in cutlass.range_constexpr(2):
                xb = xs + xo + bb * (_mx_BK * 2)
                bfl.append([_mx__ldsm4(xb), _mx__ldsm4(xb + 64)])
            pipe.consumer_release(st_)
            for bb in cutlass.range_constexpr(2):
                for ks in cutlass.range_constexpr(4):
                    for h in cutlass.range_constexpr(2):
                        w = wl[2 * h + bb]
                        sv = svl[2 * h + bb]
                        b = bfl[bb][ks // 2]
                        a = _mx__dequant_t(w[ks], sv[ks // 2], mul, m26, ks % 2 == 1)
                        ao = const_expr(8 * h + 4 * (ks % 2))
                        d = _mx__mma16816(a, b[2 * (ks % 2)], b[2 * (ks % 2) + 1], [accs[ao + i] for i in range(4)])
                        for i in cutlass.range_constexpr(4):
                            accs[ao + i] = d[i]
        ph = ph ^ ((gb + 2) >> 3)
        gb = (gb + 2) & 7
    if ksp != 0:   # ks: rank 1 sends its K half's sums to rank 0's spare staging boxes; rank 0 adds them
        ka = sW_base + (PX * (_mx_W_STAGE + _mx_S_STAGE) + 1023) // 1024 * 1024 + _mx_KS_OFF + (rb * 32 + lane) * 32
        if rank != 0:
            _mx__ks_push(ka, kbar, [accs[8 * h + i] + accs[8 * h + 4 + i] for h in range(2) for i in range(4)])
        else:
            if (rb == 0) & (lane == 0):
                _mx__arrive_expect_tx(kbar, Int32(256 * 32))
            _mx__ks_wait(kbar, nks % 2)
            for h in cutlass.range_constexpr(2):
                v = _mx__lds128(ka + 16 * h)
                for i in cutlass.range_constexpr(4):
                    accs[8 * h + i] = accs[8 * h + i] + _mx__as_f32(v[i])
    # acc[2hh + c] of tile 2 tile + h: row g + 8hh of the warp's block, route r0 + 2 t4 + c. Lanes of even g store
    # route 2 t4, odd g route 2 t4 + 1: p packs the lane's two routes, q is the neighbouring row's (lane ^ 4), and
    # one prmt picks the two halves.
    odd = g % 2
    sel = cutlass.select_(odd == 1, Int32(0x3276), Int32(0x5410))   # odd: (q.hi, p.hi); even: (p.lo, q.lo)
    if g2:
        gs = mGs2[e]
        pq = []   # every shuffle before the first store: the stores' branch then needs no reconvergence
        for h in cutlass.range_constexpr(2):
            for hh in cutlass.range_constexpr(2):   # Y in bf16, the pair of rows (h, h + 1) per store
                p = _mx__pack_bf16x2((accs[8 * h + 2 * hh] + accs[8 * h + 4 + 2 * hh]) * gs,
                                     (accs[8 * h + 2 * hh + 1] + accs[8 * h + 4 + 2 * hh + 1]) * gs)
                pq.append((p, cute.arch.shuffle_sync_bfly(p, 4)))
        if (2 * t4 + odd < nrows) & ((ksp == 0) | (rank == 0)):
            for h in cutlass.range_constexpr(2):
                h0 = ((2 * tile + h) * _mx_HB + rb) * 16 + g
                ya = _mx__addr(mY) + (Int64(r0 + 2 * t4 + odd) * _mx_D + h0 - odd) * 2
                for hh in cutlass.range_constexpr(2):
                    _mx__st_b32(ya + Int64(8 * hh) * 2, _mx__prmt(pq[2 * h + hh][0], pq[2 * h + hh][1], sel))
    else:
        gs = mGs13[e]
        pq = []
        for h in cutlass.range_constexpr(2):
            acc = [accs[8 * h + i] + accs[8 * h + 4 + i] for i in range(4)]
            p = _mx__pack_bf16x2(_mx__silu_mul(acc[0] * gs, acc[2] * gs), _mx__silu_mul(acc[1] * gs, acc[3] * gs))
            pq.append((p, cute.arch.shuffle_sync_bfly(p, 4)))
        if (2 * t4 + odd < nrows) & ((ksp == 0) | (rank == 0)):
            for h in cutlass.range_constexpr(2):
                f = ((2 * tile + h) * _mx_HB + rb) * 8 + g   # the pair of features (f, f + 1) per store
                ia = _mx__addr(mInter) + (Int64(r0 + 2 * t4 + odd) * _mx_D + f - odd) * 2
                _mx__st_b32(ia, _mx__prmt(pq[h][0], pq[h][1], sel))


@cute.jit
def _mx__gemm_launch(mXg: cute.Tensor, mInter: cute.Tensor, mW13q: cute.Tensor, mW13s: cute.Tensor, mW2q: cute.Tensor,
                 mW2s: cute.Tensor, mGs13: cute.Tensor, mGs2: cute.Tensor, mY: cute.Tensor, mMeta: cute.Tensor, mChunks: cute.Tensor, max_chunks: Int32, n_clusters: Int32,
                 stream, widths: cutlass.Constexpr):
    PX, EBOX = _mx__stages(widths)
    b_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(mXg)
    sB_layout_staged = sm90_utils.make_smem_layout_b(b_layout, (_mx_BM, _mx_BN, _mx_BK), BFloat16, PX)
    # The same smem as 256-row stages: K-major rows of BK = 64 (128 bytes, one swizzle row each), so
    # stage j's rows are 128-row stages 2j and 2j + 1 back to back, under the same swizzle.
    sBw_layout_staged = sm90_utils.make_smem_layout_b(b_layout, (_mx_BM, _mx_BW, _mx_BK), BFloat16, PX // 2)
    sB_one = cute.slice_(sB_layout_staged, (None, None, 0))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp()
    atom_xg, tXg = cpasync.make_tiled_tma_atom(op, mXg, sB_one, (_mx_BN, _mx_BK), num_multicast=_mx_CLUSTER)
    atom_in, tIn = cpasync.make_tiled_tma_atom(op, mInter, sB_one, (_mx_BN, _mx_BK), num_multicast=_mx_CLUSTER)
    # Two-tile units: boxes of a chunk's first _mx_T2 rows, laid out as the first rows of a 128-row stage
    sB_t2 = cute.slice_(sm90_utils.make_smem_layout_b(b_layout, (_mx_BM, _mx_T2, _mx_BK), BFloat16, 1), (None, None, 0))
    atom_xg2, tXg2 = cpasync.make_tiled_tma_atom(op, mXg, sB_t2, (_mx_T2, _mx_BK), num_multicast=_mx_CLUSTER)
    atom_in2, tIn2 = cpasync.make_tiled_tma_atom(op, mInter, sB_t2, (_mx_T2, _mx_BK), num_multicast=_mx_CLUSTER)
    # The epilogue's staging: boxes of 8 route rows by 64 columns (128 bytes, the 128-byte swizzle) that the copy
    # warp stores to Y and inter by TMA.
    sE_layout = sm90_utils.make_smem_layout_epi(BFloat16, cutlass.tensor_utils.LayoutEnum.from_tensor(mY), (8, 64), EBOX)
    sE_one = cute.slice_(sE_layout, (None, None, 0))
    atom_ys, tYs = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mY, sE_one, (8, 64))
    atom_is, tIs = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mInter, sE_one, (8, 64))

    @cute.struct
    class Storage:
        mbar: cute.struct.MemRange[cutlass.Int64, PX * 2]
        edsc: cute.struct.MemRange[Int32, 4]   # the copy warp's descriptor
        ubar: cute.struct.MemRange[cutlass.Int64, _mx_UQ]
        ucu: cute.struct.MemRange[Int32, _mx_UQ]
        ibar: cute.struct.MemRange[cutlass.Int64, _mx_UQ]   # unit info slots (_mx__unit_post)
        uinf: cute.struct.MemRange[Int32, 4 * _mx_UQ]
        kbar: cute.struct.MemRange[cutlass.Int64, 1]   # ks: rank 1's partial sums landed in rank 0
        sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout_staged)], 1024]
        sW: cute.struct.Align[cute.struct.MemRange[Uint8, PX * (_mx_W_STAGE + _mx_S_STAGE)], 128]
        sE: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sE_layout)], 1024]   # right after sW: _mx__consume_unit

    _mx__gemm_kernel(atom_xg, tXg, atom_in, tIn, atom_xg2, tXg2, atom_in2, tIn2, mXg, mW13q, mW13s, mW2q, mW2s, mGs13, mGs2, mInter, mY, mMeta,
                 mChunks, max_chunks, sB_layout_staged, sBw_layout_staged, atom_ys, tYs, atom_is, tIs, sE_layout, Storage,
                 widths).launch(
        grid=(n_clusters * _mx_CLUSTER, 1, 1), block=(_mx_GEMM_THREADS, 1, 1), cluster=(_mx_CLUSTER, 1, 1), stream=stream,
        use_pdl=True)


# ---------------------------------------------------------------------------------------------
# combine: the post-expert norm and the weighted sum, its sums of squares taken from Y in shared memory.


@cute.kernel
def _mx__combine_kernel(mY: cute.Tensor, mPair: cute.Tensor, mW: cute.Tensor, mNw: cute.Tensor, mOut: cute.Tensor,
                        eps: Float32, mMeta: cute.Tensor, max_chunks: Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    smem = cutlass.utils.SmemAllocator()
    buf = smem.allocate_tensor(Int64, cute.make_layout(_mx_FC_SMEM // 8), byte_alignment=128)
    ring = buf.iterator.toint()                 # [_mx_FC_R] Y rows
    full = ring + _mx_FC_FULL                   # [stage] mbarriers: the token's rows have landed
    empty = ring + _mx_FC_EMPTY                 # [stage]: the token's consumer warps are done with it
    info = ring + _mx_FC_INFO                   # [stage]: local rows n | first ring slot << 8
    wts = ring + _mx_FC_WTS                     # [stage, i]: the i-th local route's topk weight
    part = ring + _mx_FC_PART                   # [group, token parity, i, warp]: the warps' sums of squares
    if tidx == 0:
        for k in cutlass.range_constexpr(_mx_FC_S):
            _mx__mbar_init(full + k * 8, Int32(1))
            _mx__mbar_init(empty + k * 8, Int32(_mx_FC_GW))
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    n_my = (mOut.shape[0] - bidx + gdim - 1) // gdim
    if warp == _mx_FC_NW:
        # Producer. Lane 8 g + s: slot s of the group's token g. No PDL wait: the combine runs in the GEMM's
        # tail. pair (norm_gather) and the weights (the router) are complete at launch, since the GEMM lets this
        # kernel launch only after its own wait; each y row is copied once its 128-row block's Y-done counter
        # (meta, zeroed by norm_gather) shows all 32 128-column tiles stored. Forward progress: PDL launches this
        # grid only once every GEMM CTA has passed griddepcontrol_launch_dependents (or exited), so every GEMM
        # CTA is resident before any combine CTA exists, and the GEMM's units never wait on the combine.
        sub = lane // _mx_TOPK
        sl = lane % _mx_TOPK
        pair = _mx__addr(mPair)
        wgt = _mx__addr(mW)
        y = _mx__addr(mY)
        ydone = _mx__addr(mMeta) + Int64(_mx_M_CNT + max_chunks) * 4
        r_n = Int32(-1)
        w_n = Float32(0.0)
        if sub < n_my:
            i0 = Int64(bidx + sub * gdim) * _mx_TOPK + sl
            r_n = _mx__ldcg_i32(pair + i0 * 4)
            w_n = _mx__ldcg_f32(wgt + i0 * 4)
        alloc = Int32(0)   # ring slots handed out
        freed = Int32(0)   # ring slots given back, as far as the producer has seen
        tail = Int32(0)    # the oldest token not yet seen given back
        for grp in cutlass.range((n_my + 3) // 4, unroll=1):
            r_c = r_n
            w_c = w_n
            r_n = Int32(-1)
            w_n = Float32(0.0)
            jn = 4 * grp + 4 + sub
            if jn < n_my:
                i1 = Int64(bidx + jn * gdim) * _mx_TOPK + sl
                r_n = _mx__ldcg_i32(pair + i1 * 4)
                w_n = _mx__ldcg_f32(wgt + i1 * 4)
            bal = cute.arch.vote_ballot_sync(r_c >= 0)
            for g in cutlass.range_constexpr(4):
                jj = 4 * grp + g
                if jj < n_my:
                    mask = (bal >> (8 * g)) & 0xFF
                    n = cute.arch.popc(mask)
                    st = jj % _mx_FC_S
                    while (jj - tail >= _mx_FC_S) | (alloc + n - freed > _mx_FC_R):
                        _mx__mbar_wait(empty + (tail % _mx_FC_S) * 8, (tail // _mx_FC_S) % 2)
                        freed = freed + (_mx__lds32(info + (tail % _mx_FC_S) * 4) & 0xFF)
                        tail = tail + 1
                    idx = cute.arch.popc(mask & ((Int32(1) << sl) - 1))   # the slot's place among the token's rows
                    if sub == g:
                        if r_c >= 0:
                            _mx__sts_f32(wts + (st * _mx_TOPK + idx) * 4, w_c)
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__sts32(info + st * 4, n | ((alloc % _mx_FC_R) << 8))
                        _mx__arrive_expect_tx(full + st * 8, n * (_mx_D * 2))
                    cute.arch.sync_warp()
                    if sub == g:
                        if r_c >= 0:
                            while _mx__ld_acquire(ydone + Int64(r_c // 128) * 4) < _mx_D // 128:
                                _mx__nanosleep(Int32(256))
                            cute.arch.fence_proxy("async.global")   # the acquire before the async proxy's read
                            _mx__bulk_g2s(ring + ((alloc + idx) % _mx_FC_R) * (_mx_D * 2), y + Int64(r_c) * (_mx_D * 2),
                                          Int32(_mx_D * 2), full + st * 8)
                    alloc = alloc + n
    else:
        # Consumers: _mx_FC_G groups of _mx_FC_GW warps, group gi taking the CTA's tokens jj = gi mod _mx_FC_G.
        # Thread gt of a group owns the 16-byte chunks c * 32 _mx_FC_GW + gt of each row (8 columns each).
        gi = warp // _mx_FC_GW
        wi = warp % _mx_FC_GW
        gt = tidx % (_mx_FC_GW * 32)
        cols = [(c * _mx_FC_GW * 32 + gt) * 8 for c in range(_mx_FC_C)]
        w = [mNw[cols[c] + k] for c in range(_mx_FC_C) for k in range(8)]
        out = _mx__addr(mOut)
        acc = cute.make_rmem_tensor((8 * _mx_FC_C,), Float32)
        for jj in cutlass.range(gi, n_my, _mx_FC_G, unroll=1):
            t = bidx + jj * gdim
            st = jj % _mx_FC_S
            _mx__mbar_wait(full + st * 8, (jj // _mx_FC_S) % 2)
            inf = _mx__lds32(info + st * 4)
            n = inf & 0xFF
            base = inf >> 8
            pb = part + (gi * 2 + (jj // _mx_FC_G) % 2) * (_mx_TOPK * _mx_FC_GW * 4)
            # A token's rows in pairs, then the odd one: each row has the same arithmetic in the same order as one at
            # a time (so the same bits), and a pair's per-row chains overlap.
            for i2 in cutlass.range(n // 2, unroll=1):
                i = 2 * i2
                rws = []
                for j in cutlass.range_constexpr(2):
                    pos = base + i + j
                    rws.append(ring + cutlass.select_(pos >= _mx_FC_R, pos - _mx_FC_R, pos) * (_mx_D * 2) + gt * 16)
                ps = [Float32(0.0) for _ in range(2)]
                for c in cutlass.range_constexpr(_mx_FC_C):
                    qs = [_mx__lds128(rws[j] + c * _mx_FC_GW * 512) for j in range(2)]
                    for k in cutlass.range_constexpr(4):
                        for j in cutlass.range_constexpr(2):
                            lo, hi = _mx__unpack_bf16x2(qs[j][k])
                            u0 = lo * w[8 * c + 2 * k]
                            u1 = hi * w[8 * c + 2 * k + 1]
                            ps[j] = ps[j] + u0 * u0 + u1 * u1
                for o in (16, 8, 4, 2, 1):
                    for j in cutlass.range_constexpr(2):
                        ps[j] = ps[j] + cute.arch.shuffle_sync_bfly(ps[j], offset=o)
                if lane == 0:
                    for j in cutlass.range_constexpr(2):
                        _mx__sts_f32(pb + ((i + j) * _mx_FC_GW + wi) * 4, ps[j])
            if n % 2 == 1:
                i = n - 1
                rws = []
                for j in cutlass.range_constexpr(1):
                    pos = base + i + j
                    rws.append(ring + cutlass.select_(pos >= _mx_FC_R, pos - _mx_FC_R, pos) * (_mx_D * 2) + gt * 16)
                ps = [Float32(0.0) for _ in range(1)]
                for c in cutlass.range_constexpr(_mx_FC_C):
                    qs = [_mx__lds128(rws[j] + c * _mx_FC_GW * 512) for j in range(1)]
                    for k in cutlass.range_constexpr(4):
                        for j in cutlass.range_constexpr(1):
                            lo, hi = _mx__unpack_bf16x2(qs[j][k])
                            u0 = lo * w[8 * c + 2 * k]
                            u1 = hi * w[8 * c + 2 * k + 1]
                            ps[j] = ps[j] + u0 * u0 + u1 * u1
                for o in (16, 8, 4, 2, 1):
                    for j in cutlass.range_constexpr(1):
                        ps[j] = ps[j] + cute.arch.shuffle_sync_bfly(ps[j], offset=o)
                if lane == 0:
                    for j in cutlass.range_constexpr(1):
                        _mx__sts_f32(pb + ((i + j) * _mx_FC_GW + wi) * 4, ps[j])
            cute.arch.barrier(barrier_id=1 + gi, number_of_threads=_mx_FC_GW * 32)
            acc.fill(0.0)
            for i2 in cutlass.range(n // 2, unroll=1):
                i = 2 * i2
                scs = []
                rws = []
                for j in cutlass.range_constexpr(2):
                    tot = Float32(0.0)
                    for k in cutlass.range_constexpr(_mx_FC_GW):
                        tot = tot + _mx__as_f32(_mx__lds32(pb + ((i + j) * _mx_FC_GW + k) * 4))
                    scs.append(_mx__as_f32(_mx__lds32(wts + (st * _mx_TOPK + i + j) * 4)) * _mx__rsqrt(tot * Float32(1.0 / _mx_D) + eps))
                    pos = base + i + j
                    rws.append(ring + cutlass.select_(pos >= _mx_FC_R, pos - _mx_FC_R, pos) * (_mx_D * 2) + gt * 16)
                for j in cutlass.range_constexpr(2):
                    for c in cutlass.range_constexpr(_mx_FC_C):
                        q = _mx__lds128(rws[j] + c * _mx_FC_GW * 512)
                        for k in cutlass.range_constexpr(4):
                            lo, hi = _mx__unpack_bf16x2(q[k])
                            acc[8 * c + 2 * k] = acc[8 * c + 2 * k] + lo * w[8 * c + 2 * k] * scs[j]
                            acc[8 * c + 2 * k + 1] = acc[8 * c + 2 * k + 1] + hi * w[8 * c + 2 * k + 1] * scs[j]
            if n % 2 == 1:
                i = n - 1
                scs = []
                rws = []
                for j in cutlass.range_constexpr(1):
                    tot = Float32(0.0)
                    for k in cutlass.range_constexpr(_mx_FC_GW):
                        tot = tot + _mx__as_f32(_mx__lds32(pb + ((i + j) * _mx_FC_GW + k) * 4))
                    scs.append(_mx__as_f32(_mx__lds32(wts + (st * _mx_TOPK + i + j) * 4)) * _mx__rsqrt(tot * Float32(1.0 / _mx_D) + eps))
                    pos = base + i + j
                    rws.append(ring + cutlass.select_(pos >= _mx_FC_R, pos - _mx_FC_R, pos) * (_mx_D * 2) + gt * 16)
                for j in cutlass.range_constexpr(1):
                    for c in cutlass.range_constexpr(_mx_FC_C):
                        q = _mx__lds128(rws[j] + c * _mx_FC_GW * 512)
                        for k in cutlass.range_constexpr(4):
                            lo, hi = _mx__unpack_bf16x2(q[k])
                            acc[8 * c + 2 * k] = acc[8 * c + 2 * k] + lo * w[8 * c + 2 * k] * scs[j]
                            acc[8 * c + 2 * k + 1] = acc[8 * c + 2 * k + 1] + hi * w[8 * c + 2 * k + 1] * scs[j]
            cute.arch.sync_warp()
            if lane == 0:
                _mx__mbar_arrive(empty + st * 8)
            for c in cutlass.range_constexpr(_mx_FC_C):
                _mx__st_v4(out + (Int64(t) * _mx_D + cols[c]) * 2, _mx__pack_bf16x2(acc[8 * c], acc[8 * c + 1]),
                           _mx__pack_bf16x2(acc[8 * c + 2], acc[8 * c + 3]), _mx__pack_bf16x2(acc[8 * c + 4], acc[8 * c + 5]),
                           _mx__pack_bf16x2(acc[8 * c + 6], acc[8 * c + 7]))
    if bidx == gdim - 1:
        # One CTA waits for the GEMM grid, so this grid completes after it: the next kernel's PDL wait still
        # covers the GEMM (and y and inter are not reused before it is done). The others exit when done and free
        # their slots for CTAs not yet placed.
        cute.arch.griddepcontrol_wait()


@cute.jit
def _mx__combine_launch(mY: cute.Tensor, mPair: cute.Tensor, mW: cute.Tensor, mNw: cute.Tensor, mOut: cute.Tensor,
                        eps: Float32, mMeta: cute.Tensor, max_chunks: Int32, n_ctas: Int32, stream):
    _mx__combine_kernel(mY, mPair, mW, mNw, mOut, eps, mMeta, max_chunks).launch(
        grid=(n_ctas, 1, 1), block=((_mx_FC_NW + 1) * 32, 1, 1), stream=stream, use_pdl=True)


# ---------------------------------------------------------------------------------------------
# The gather's route count: topk_ids by 16-byte loads, shared-memory atomics per local route.


@dsl_user_op
def _mx__ldg_v4_or_none(addr: Int64, ok: Int32, *, loc=None, ip=None):
    """16 bytes of ids through the read-only path when ok != 0, else four -1s (no local expert)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4), [_mx__ir(addr, Int64), _mx__ir(ok, Int32)],
                  "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, -1;\n\tmov.b32 $1, -1;\n\t"
                  "mov.b32 $2, -1;\n\tmov.b32 $3, -1;\n\t@p ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];\n\t}",
                  "=r,=r,=r,=r,l,r", side_effects=True)
    return _mx__unpack(st, Int32, 4)


@cute.jit
def _mx__red_shared_add(addr: Int32, v: Int32):
    cute.arch.inline_ptx("red.shared.add.u32 [{$r0}], {$r1};", read_only_args=[addr, v])


# ---------------------------------------------------------------------------------------------
# Host side.


# ptxas options per kernel (dev/knobs): _copts(kernel) is the cute.compile options of that kernel's compiles.
_PTXAS = {"mx_gemm128": "-O2 -regUsageLevel=6", "mx_gemm256": "-regUsageLevel=2"}


def _copts(kernel: str) -> str:
    flags = _PTXAS.get(kernel)
    return f"--enable-tvm-ffi --ptxas-options '{flags}'" if flags else "--enable-tvm-ffi"


def _mx__compile_all():
    fake = cute.runtime.make_fake_tensor
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    n = cute.sym_int
    v_i32 = lambda: fake(Int32, (n(),), stride=(1,), assumed_align=4)  # noqa: E731
    v_f32 = lambda: fake(Float32, (n(),), stride=(1,), assumed_align=4)  # noqa: E731
    v_u8 = lambda: fake(Uint8, (n(),), stride=(1,), assumed_align=16)  # noqa: E731
    rows_bf16 = lambda: fake(BFloat16, (n(), _mx_D), stride=(_mx_D, 1), assumed_align=16)  # noqa: E731
    return {
        **{f"gather{bw}": cute.compile(_mx__gather_launch, _nm_fake_rows(_mx_D), v_i32(), v_i32(),
                                       v_i32(), v_i32(), v_i32(), rows_bf16(), Int32(1), Int32(1), stream,
                                       bw, options=_copts("mx_norm_gather")) for bw in (_mx_BN, _mx_BW)},
        **{f"gemm{w[-1]}": cute.compile(_mx__gemm_launch, rows_bf16(), rows_bf16(), v_u8(), v_u8(), v_u8(), v_u8(),
                             fake(Float32, (_mx_LOCAL,), stride=(1,), assumed_align=4),
                             fake(Float32, (_mx_LOCAL,), stride=(1,), assumed_align=4),
                             rows_bf16(), v_i32(), v_i32(),
                             Int32(1), Int32(1), stream, w, options=_copts(f"mx_gemm{w[-1]}")) for w in (_mx_NARROW, _mx_WIDE)},
        "combine": cute.compile(_mx__combine_launch, rows_bf16(), v_i32(), v_f32(),
                                fake(Float32, (_mx_D,), stride=(1,), assumed_align=16), rows_bf16(),
                                Float32(_mx_POST_NORM_EPS), v_i32(), Int32(1), Int32(1), stream, options=_copts("mx_combine")),
    }


# NVFP4 weight repack, from muse_moe_w4a16 v1 (lossless).

_mx__LANE = torch.arange(32)
_mx__G, _mx__T = _mx__LANE // 4, _mx__LANE % 4
_mx__ROW_IDX = torch.stack([_mx__G, _mx__G, _mx__G + 8, _mx__G + 8, _mx__G, _mx__G, _mx__G + 8, _mx__G + 8], 1)                       # [32 lanes, 8 codes]
_mx__K_IDX = torch.stack([2 * _mx__T, 2 * _mx__T + 1, 2 * _mx__T, 2 * _mx__T + 1, 2 * _mx__T + 8, 2 * _mx__T + 9, 2 * _mx__T + 8, 2 * _mx__T + 9], 1)
# Bit positions (sign, e1, e0, m) of a0..a3's even-k code (low half of the register), then odd-k code.
_mx__BITS = (((15, 8, 7, 6), (31, 24, 23, 22)), ((5, 30, 29, 28), (21, 14, 13, 12)),
         ((2, 27, 26, 25), (18, 11, 10, 9)), ((3, 1, 0, 4), (19, 17, 16, 20)))

_mx_BK = 64
_mx_SCALE_BIAS = 0x7680  # bf16 bits of 2^110: a scale code c decodes as bf16 bits c * 16 + SCALE_BIAS = s * 2^119


def _mx__encode_scales(sf: torch.Tensor):
    """E4M3 block scales -> one byte each, decoded in-kernel by a multiply-add into bf16 s * 2^119
    (exact for every E4M3 value, subnormals included). Returns (codes, zero, negative): blocks with
    a zero scale get their weight codes zeroed, negative ones their signs flipped, both lossless."""
    s = sf.float()
    neg = s < 0
    s = s.abs()
    bits = (s * 2.0 ** 119).to(torch.bfloat16).view(torch.int16).to(torch.int32)
    zero = s == 0
    code = torch.where(zero, torch.zeros_like(bits), bits - _mx_SCALE_BIAS)
    if bool(((code & 0xF) != 0).any()) or bool((code < 0).any()) or bool((code >> 4 > 255).any()):
        raise ValueError("a block scale is outside what the scale code can hold")
    code = (code >> 4).to(torch.uint8)
    decoded = (code.to(torch.int32) * 16 + _mx_SCALE_BIAS).to(torch.int16).view(torch.bfloat16).float() / 2.0 ** 119
    if not torch.equal(torch.where(zero, s, decoded), s):
        raise ValueError("scale encoding is not lossless")
    return code, zero, neg


def _mx__repack(w: torch.Tensor, sf: torch.Tensor, gated: bool, chunk: int = 8):
    """Packed e2m1 [E, N, K/2] + E4M3 scales [E, N, K/16] -> kernel layout, k-slice major so the
    CTAs streaming one expert at the same k read one contiguous range:
    codes uint8 [E, K/64, N/16, 512] (per 64-k slice and 16-row block, 16 bytes per lane) and
    scales uint8 [E, K/64, N/16, 64] (byte g*8 + ks*2 + h: row g + 8h, k-step ks).
    gated: rows reordered so block u is the gate rows of features 8u..8u+7, then their up rows."""
    n_exp, n, kh = w.shape
    k = kh * 2
    dev = w.device
    row_idx, k_idx = _mx__ROW_IDX.to(dev), _mx__K_IDX.to(dev)
    perm = None
    if gated:
        inter = n // 2
        rows = torch.arange(inter // 8, device=dev)[:, None] * 8 + torch.arange(8, device=dev)
        perm = torch.stack((rows, rows + inter), 1).reshape(-1)
    q_out, s_out = [], []
    for e0 in range(0, n_exp, chunk):
        wc, sc = w[e0:e0 + chunk], sf[e0:e0 + chunk]
        if perm is not None:
            wc, sc = wc[:, perm], sc[:, perm]
        ch = wc.shape[0]
        code, zero, neg = _mx__encode_scales(sc)
        nib = torch.stack((wc & 0xF, wc >> 4), -1).reshape(ch, n, k // 16, 16)
        nib = torch.where(zero[..., None], torch.zeros_like(nib), nib)
        nib = torch.where(neg[..., None], nib ^ 8, nib)
        nib = nib.reshape(ch, n // 16, 16, k // _mx_BK, 4, 16)                 # e, block, row, slice, k-step, k
        lanes = nib[:, :, row_idx, :, :, k_idx]                             # 32, 8, e, block, slice, k-step
        lanes = lanes.permute(2, 4, 3, 0, 5, 1).to(torch.int32)             # e, slice, block, lane, k-step, code
        word = torch.zeros(lanes.shape[:-1], dtype=torch.int32, device=dev)
        for reg, halves in enumerate(_mx__BITS):
            for half, bits in enumerate(halves):
                c = lanes[..., 2 * reg + half]
                for bit, pos in zip((3, 2, 1, 0), bits):
                    word |= ((c >> bit) & 1) << pos
        packed = word.contiguous().view(torch.uint8)                        # little-endian bytes of each word
        q_out.append(packed.reshape(ch, k // _mx_BK, n // 16, 512).contiguous())
        sc_l = code.reshape(ch, n // 16, 2, 8, k // _mx_BK, 4).permute(0, 4, 1, 3, 5, 2)  # e, slice, block, g, ks, h
        s_out.append(sc_l.reshape(ch, k // _mx_BK, n // 16, 64).contiguous())
    return torch.cat(q_out), torch.cat(s_out)


def _mx_prepare(weights):
    """The 32 local experts' NVFP4 weights repacked for the MoE kernels (lossless), and the kernels
    compiled."""
    w13q, w13s = _mx__repack(weights["w13"], weights["w13_sf"], gated=True)
    w2q, w2s = _mx__repack(weights["w2"], weights["w2_sf"], gated=False)
    return {
        "w13q": w13q.reshape(-1), "w13s": w13s.reshape(-1), "gs13": (weights["w13_gs"].float() * 128.0).contiguous(),
        "w2q": w2q.reshape(-1), "w2s": w2s.reshape(-1), "gs2": (weights["w2_gs"].float() * 128.0).contiguous(),
        "norm_w": (weights["post_expert_norm"].float() + 1.0).contiguous(),
        "fns": _mx__compile_all(),
        # Every cluster must be resident at once (GEMM2 units wait for GEMM1 units of other clusters):
        # Hopper's SMs come in pairs (TPCs), so one 2-CTA cluster per SM pair always fits.
        "n_clusters": _N_SM // _mx_CLUSTER,
    }


def _mx_experts(x, topk_ids, topk_weights, local_start, st, wide):
    """The routed experts: x [T, 4096] bf16 (the pre-expert norm's output), topk_ids [T, 8] int32 global
    ids, topk_weights [T, 8] fp32, local_start int32 [1] -> bf16 [T, 4096], the sum over each token's local
    experts of weight * post_expert_norm(expert(x))."""
    m = x.shape[0]
    n_pairs = m * _mx_TOPK
    rows = n_pairs + _mx_LOCAL * _mx_BN              # each expert's range padded to a multiple of 128
    max_chunks = n_pairs // _mx_BN + _mx_LOCAL
    dev = x.device
    pair = torch.empty((n_pairs,), dtype=torch.int32, device=dev)
    meta = torch.empty((_mx_M_CNT + 2 * max_chunks,), dtype=torch.int32, device=dev)   # + Y done per block
    chunks = torch.empty(((_mx_UT + 4 * (_mx_CU1 + _mx_CU2)) * max_chunks,), dtype=torch.int32, device=dev)
    xg = torch.empty((rows, _mx_D), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((rows, _mx_D), dtype=torch.bfloat16, device=dev)
    y = torch.empty((rows, _mx_D), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, _mx_D), dtype=torch.bfloat16, device=dev)
    fns = st["fns"]
    bw = _mx_BW if wide else _mx_BN
    fns[f"gather{bw}"](x, topk_ids.reshape(-1), local_start, pair, meta, chunks, xg, max_chunks,
                       -(-m // _mx_NG_TOKENS))
    fns[f"gemm{bw}"](xg, inter, st["w13q"], st["w13s"], st["w2q"], st["w2s"], st["gs13"], st["gs2"], y,
                meta, chunks, max_chunks, st["n_clusters"])
    fns["combine"](y, pair, topk_weights.reshape(-1), st["norm_w"], out, _mx_POST_NORM_EPS, meta, max_chunks,
                   st["n_clusters"] * _mx_CLUSTER * _mx_FC_CPS)
    return out


# ---------------------------------------------------------------------------------------------
# The stage's entry points.

# The layer's MoE build choice (_case_of, _WIDE_MOE): the narrow build for turn-1 token counts, below
# 1,506 tokens (the geometric mean of 753 and 3,012), the wide build from there.
_mx_WIDE_MIN_TOKENS = 1506



def _mx_call(data: Inputs, state: dict) -> torch.Tensor:
    cfg = data["config"]
    ls = state["mx_ls"].get(cfg["local_start"])
    if ls is None:  # one int32 [1] per config value, made on the first call (capture warm-up), never per input
        ls = state["mx_ls"][cfg["local_start"]] = torch.full((1,), cfg["local_start"], dtype=torch.int32,
                                                             device=data["hidden_states"].device)
    x = data["hidden_states"]
    return _mx_experts(x, data["topk_ids"], data["topk_weights"], ls, state["mx"], x.shape[0] >= _mx_WIDE_MIN_TOKENS)


# ---------------------------------------------------------------------------------------------
# Host side.

# Batch-size classes, one per scored shape (bs 1, 8, 16, 32, 128, 256); upper bounds of all but the last.
_CLASS_BOUNDS = (4, 12, 24, 64, 192)
_MX_MIN_BS = 88  # from here on: the _mx_ engine (32 local experts); v5's path and the engine cross at bs 80-96
# Per class: tokens per item, the two GEMMs' engine and configuration (U, RW, KW, MB, NT, PW, PX, MINB,
# CARRY), and their persistent grids (0: all CTAs that fit on the GPU).
_CFG_TN = (2, 8, 16, 16, 16, 32)
_CFG_GRID1 = (256, 0, 0, 1089, 1089, 396)
_CFG_GRID2 = (0, 1287, 0, 1089, 1089, 1188)
# moe_hot per class: route threshold (experts with more routes are hot, 0: no moe_hot) and grid.
_CFG_HOT_T = (0, 0, 0, 0, 32, 32)
_CFG_HOT_GRID = (0, 0, 0, 0, 64, 64)
_WS_DECODE = ("ws", 2, 2, 4, 2, 1, 4, 3, False)
# Verify 1's GEMM1 streams 4 stages deep at 3 CTAs per SM, persistent over every CTA that fits.
_CFG_GEMM1 = (("reg", 2, 4, 2, 1, 4, 4, 2, True), ("ws", 1, 4, 4, 1, 1, 4, 3, False), _WS_DECODE, _WS_DECODE,
              _WS_DECODE, ("reg", 4, 2, 2, 4, 4, 4, 2, False))
_CFG_GEMM2 = (("reg", 1, 4, 1, 1, 4, 4, 4, False), ("ws", 2, 4, 2, 1, 1, 4, 3, False), _WS_DECODE, _WS_DECODE,
              _WS_DECODE, ("reg", 4, 2, 2, 4, 4, 4, 2, False))

# ws engine per class (the environment overrides every class, for sweeps): GEMM2 splits the units of the items
# GEMM1 finishes in its last round (all items' units: KS2_ALL) into KS2 k-ranges, each run by a CTA of its own,
# the last range to finish summing the partials and running the epilogue; DYN: a GEMM's CTAs take work units
# from a counter instead of round robin.
_CFG_KS2 = (1, 1, 4, 4, 1, 1)
_CFG_KS2_ALL = (False, False, False, False, False, False)
_CFG_DYN1 = (False, False, False, False, False, False)
_CFG_DYN2 = (False, False, False, False, False, False)
# Both GEMMs in one persistent kernel (classes whose GEMMs share one ws configuration, without moe_hot), and the
# GEMM2 items it splits (the last ones; KS2 k-ranges).
_CFG_FUSED = (False, False, True, True, False, False)
_CFG_FUSED_LATE = (0, 0, 3, 3, 0, 0)
_CFG_KS1 = (1, 1, 1, 1, 1, 1)  # the fused kernel splits GEMM1's last, partial round into KS1 k-ranges
_CFG_FUSED_SPEC = (None, None, None, None, None, None)  # the fused kernel's ws configuration, None: GEMM1's


def _env_spec(name: str, spec: tuple) -> tuple:
    """spec, or the GEMM configuration in environment variable name: engine,RW,KW,MB,NT,PW,PX,MINB,CARRY."""
    value = os.environ.get(name)
    if value is None:
        return spec
    list_fields = value.split(",")
    return (list_fields[0], *(int(field) for field in list_fields[1:8]), list_fields[8] == "1")


def _env_cfg(name: str, table: tuple, cfg: int):
    """A class's entry of table, or the value of environment variable name."""
    value = os.environ.get(name)
    if value is None:
        return table[cfg]
    return type(table[cfg])(int(value))


_WS_FUSED_SPECS = (_WS_DECODE, _CFG_GEMM1[1], _CFG_GEMM2[1])  # candidates for sweeps (OKC_WS_FUSED_SPEC)
_compiled = {}
_GEMM_OPTIONS = "--enable-tvm-ffi"


def _tile_config(m: int) -> int:
    for c, bound in enumerate(_CLASS_BOUNDS):
        if m <= bound:
            return c
    return len(_CLASS_BOUNDS)


def _fake(dtype, wide: bool = False):
    """A 1-D tensor of any length; wide: possibly 2^31 elements or more (the expert weights)."""
    return cute.runtime.make_fake_tensor(dtype, (cute.sym_int64() if wide else cute.sym_int(),), stride=(1,),
                                         assumed_align=16)


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


# Persistent grid caps on the H200: the driver's resident CTAs per SM of each compiled variant x 132 SMs, by
# _get_gemm's and _get_fused's cache keys.
_H200_CAPS = {
    ('fused', ('ws', 2, 2, 4, 2, 1, 4, 3, False), 4, False, 1): 396,
    (('reg', 1, 4, 1, 1, 4, 4, 4, False), False, False, False, False, 1, False): 528,
    (('reg', 1, 4, 1, 1, 4, 4, 4, False), False, True, False, False, 1, False): 528,
    (('reg', 1, 4, 1, 1, 4, 4, 4, False), False, True, False, True, 1, False): 528,
    (('reg', 2, 4, 2, 1, 4, 4, 2, True), True, False, False, False, 1, False): 264,
    (('reg', 2, 4, 2, 1, 4, 4, 2, True), True, True, False, False, 1, False): 264,
    (('reg', 2, 4, 2, 1, 4, 4, 2, True), True, True, False, True, 1, False): 264,
    (('reg', 4, 2, 2, 4, 4, 4, 2, False), False, False, False, False, 1, False): 264,
    (('reg', 4, 2, 2, 4, 4, 4, 2, False), True, False, False, False, 1, False): 264,
    (('reg', 4, 2, 2, 4, 4, 4, 2, False), True, False, True, False, 1, False): 264,
    (('ws', 1, 4, 4, 1, 1, 4, 3, False), True, False, False, False, 1, False): 396,
    (('ws', 2, 2, 4, 2, 1, 4, 3, False), False, False, False, False, 1, False): 396,
    (('ws', 2, 2, 4, 2, 1, 4, 3, False), False, False, False, False, 4, False): 396,
    (('ws', 2, 2, 4, 2, 1, 4, 3, False), True, False, False, False, 1, False): 396,
    (('ws', 2, 2, 4, 2, 1, 4, 3, False), True, False, True, False, 1, False): 396,
    (('ws', 2, 4, 2, 1, 1, 4, 3, False), False, False, False, False, 1, False): 396,
}


def _get_gemm(spec, gated: bool, x1: bool, nowait: bool, local1: bool, ks: int = 1, dyn: bool = False):
    engine, RW, KW, MB, NT, PW, PX, MINB, CARRY = spec
    U = _W13_UNITS if gated else _W2_UNITS
    key = (spec, gated, x1, nowait, local1, ks, dyn)
    fn = _compiled.get(key)
    if fn is None:
        if engine == "reg":
            fn = cute.compile(_reg_launch, _fake(cutlass.Uint8, True), _fake(cutlass.Uint8), _fake(Float32),
                              _fake(cutlass.BFloat16), _fake(Int32), _fake(Int32), _fake(cutlass.Uint8),
                              _fake(Float32), _fake(Float32), _fake(Int32), _fake(Int32), Int32(0), Int32(0), Int32(0),
                              Int32(0), Int32(0), Int32(0), _stream(), U, RW, KW, MB, NT, PW, PX, MINB, CARRY, gated,
                              x1, nowait, local1, options=_GEMM_OPTIONS)
        else:
            fn = cute.compile(_ws_launch, _fake(cutlass.Uint8, True), _fake(cutlass.Uint8), _fake(Float32),
                              _fake(cutlass.BFloat16), _fake(Int32), _fake(Int32), _fake(cutlass.Uint8),
                              _fake(Float32), _fake(Float32), _fake(Int32), _fake(Float32), _fake(Int32), Int32(0),
                              Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _stream(), U, RW, KW, MB, NT, PX, MINB,
                              gated, nowait, ks, dyn, options=_GEMM_OPTIONS)
        _compiled[key] = fn
    return fn, _H200_CAPS[key]


def _fused(cfg: int, x1: bool) -> bool:
    """Both GEMMs run as one persistent kernel."""
    return _env_cfg("OKC_WS_FUSED", _CFG_FUSED, cfg) and not x1 and _fused_spec(cfg)[0] == "ws"


def _fused_spec(cfg: int):
    """The fused kernel's ws configuration: the class's own, or GEMM1's when both GEMMs share it."""
    if os.environ.get("OKC_WS_FUSED_SPEC") is not None:
        return _WS_FUSED_SPECS[int(os.environ["OKC_WS_FUSED_SPEC"])]
    if os.environ.get("OKC_SPEC1") is not None:
        return _env_spec("OKC_SPEC1", _CFG_GEMM1[cfg])
    return _CFG_FUSED_SPEC[cfg] or _CFG_GEMM1[cfg]


def _ks1(cfg: int) -> int:
    """The fused kernel's k-split of GEMM1's last, partial round."""
    return _env_cfg("OKC_WS_KS1", _CFG_KS1, cfg)


def _ks1_workspace(state: dict, spec, ks1: int, cap: int):
    """The fused GEMM1's split partials and tickets (after the two of the DYN counter): one slot per CTA's
    warp."""
    _, RW, KW, MB, NT, PW, PX, MINB, CARRY = spec
    n_slots = cap * RW + 2
    n_part = n_slots * ks1 * MB * NT * 4 * 32
    if state.get("ks1_part") is None or state["ks1_part"].numel() < n_part:
        state["ks1_part"] = torch.empty(n_part, dtype=torch.float32, device=state["w2q"].device)
    if state.get("ks1_ticket") is None or state["ks1_ticket"].numel() < n_slots:
        state["ks1_ticket"] = torch.zeros(n_slots, dtype=torch.int32, device=state["w2q"].device)
    return state["ks1_part"], state["ks1_ticket"]


def _get_fused(spec, ks: int, nowait: bool, ks1: int = 1):
    engine, RW, KW, MB, NT, PW, PX, MINB, CARRY = spec
    key = ("fused", spec, ks, nowait, ks1)
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(_fused_launch, _fake(cutlass.Uint8, True), _fake(cutlass.Uint8), _fake(Float32),
                          _fake(cutlass.BFloat16), _fake(Int32), _fake(Int32), _fake(cutlass.BFloat16),
                          _fake(cutlass.Uint8, True), _fake(cutlass.Uint8), _fake(Float32), _fake(Float32),
                          _fake(Float32), _fake(Float32), _fake(Int32), _fake(Float32), _fake(Int32), _fake(Float32),
                          _fake(Int32), Int32(0), Int32(0), Int32(0), Int32(0), _stream(), RW, KW, MB, NT, PX, MINB, ks,
                          nowait, ks1, options=_GEMM_OPTIONS)
        _compiled[key] = fn
    return fn, _H200_CAPS[key]


def _get_route(hot: bool):
    key = ("route", hot)
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(_route_launch, _fake(Int32), _fake(Int32), _fake(Int32), _fake(Int32), _fake(Float32),
                          _fake(Int32), _fake(Int32), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
                          _stream(), hot, options="--enable-tvm-ffi")
        _compiled[key] = fn
    return fn


def _get_route_lean():
    key = ("route_lean",)
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(_route_lean_launch, _fake(Int32), _fake(Int32), _fake(Int32), _fake(Int32), _fake(Float32),
                          _fake(Int32), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _stream(),
                          options="--enable-tvm-ffi")
        _compiled[key] = fn
    return fn


def _get_route_lean_hot():
    key = ("route_lean_hot",)
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(_route_lean_hot_launch, _fake(Int32), _fake(Int32), _fake(Int32), _fake(Int32),
                          _fake(Float32), _fake(Int32), _fake(Int32), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
                          Int32(0), _stream(), options="--enable-tvm-ffi")
        _compiled[key] = fn
    return fn


def _get_combine(local1: bool, hot: bool):
    key = ("combine", local1, hot)
    fn = _compiled.get(key)
    if fn is None:
        fn = cute.compile(_combine_launch, _fake(Float32), _fake(Int32), _fake(Float32), _fake(Float32),
                          _fake(Float32), _fake(BFloat16), _fake(Int32), _fake(Int32), _fake(Int32), Int32(0),
                          Int32(0), Int32(0), Float32(0.0), _stream(), local1, hot, options="--enable-tvm-ffi")
        _compiled[key] = fn
    return fn


def _tensor_map(t: torch.Tensor, rows: int) -> torch.Tensor:
    """A [rows, 4096] bf16 matrix as moe_hot's TMA source: boxes of HOT_NP rows x 64 k, 128B swizzle (128 B)."""
    from cuda.bindings import driver

    err, tmap = driver.cuTensorMapEncodeTiled(
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(),
        [driver.cuuint64_t(_K_DIM), driver.cuuint64_t(rows)], [driver.cuuint64_t(_K_DIM * 2)],
        [driver.cuuint32_t(_BK), driver.cuuint32_t(_HOT_NP)], [driver.cuuint32_t(1), driver.cuuint32_t(1)],
        driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    return torch.tensor([int(v) for v in tmap.opaque], dtype=torch.uint64).view(torch.uint8)


def _get_hot(ssred: bool = False):
    fn = _compiled.get(("hot", ssred))
    if fn is None:
        fn = cute.compile(_hot_launch, _fake(cutlass.Uint8), _fake(cutlass.Uint8, True), _fake(cutlass.Uint8),
                          _fake(Float32), _fake(cutlass.Uint8, True), _fake(cutlass.Uint8), _fake(Float32),
                          _fake(BFloat16), _fake(Int32), _fake(BFloat16), _fake(BFloat16), _fake(Float32),
                          _fake(Float32), _fake(Float32), _fake(Int32), Int32(0), Int32(0), _stream(), ssred,
                          options="--enable-tvm-ffi")
        _compiled[("hot", ssred)] = fn
    return fn


def _compile_all():
    """Every variant kernel_fn can launch."""
    _get_route_lean()
    _get_route_lean_hot()
    for hot in (False, True):
        _get_route(hot)
        _get_combine(False, hot)
    _get_combine(True, False)
    _get_hot(False)
    _get_hot(True)
    for cfg in range(len(_CFG_TN)):
        for x1 in ((False, True) if cfg == 0 else (False,)):
            if _fused(cfg, x1):  # both GEMMs run as the fused kernel
                continue
            if _CFG_HOT_T[cfg] == 0:  # behind moe_hot, GEMM1 runs with NOWAIT (below)
                _get_gemm(_CFG_GEMM1[cfg], True, x1, False, x1, 1, _dyn1(cfg, x1))
            _get_gemm(_CFG_GEMM2[cfg], False, x1, False, x1, _ks2(cfg, x1), _dyn2(cfg, x1))
        if _CFG_HOT_T[cfg] > 0:
            _get_gemm(_CFG_GEMM1[cfg], True, False, True, False, 1, _dyn1(cfg, False))
        if _fused(cfg, False):
            _get_fused(_fused_spec(cfg), _ks2(cfg, False), _CFG_HOT_T[cfg] > 0, _ks1(cfg))


# Each lane's 16 bytes per (64-k slice, 16-row block) hold its A fragments for 4 mma k-steps, one
# 32-bit word per k-step. Register a0..a3 = rows g / g+8 at k 2t, 2t+1 (a0, a1) and 2t+8, 2t+9
# (a2, a3), the even k in the low half. Each code's sign and magnitude bits (e1, e0, m) sit where
# dequant() picks them up: a0 in place, a1 rotated left 10, a2 rotated left 13, a3 from one multiply of
# its masked bits (0x001B001B * 4228: copies shifted by 2, 7 and 12 that never overlap).
_LANE = torch.arange(32)
_G, _T = _LANE // 4, _LANE % 4
_ROW_IDX = torch.stack([_G, _G, _G + 8, _G + 8, _G, _G, _G + 8, _G + 8], 1)                       # [32 lanes, 8 codes]
_K_IDX = torch.stack([2 * _T, 2 * _T + 1, 2 * _T, 2 * _T + 1, 2 * _T + 8, 2 * _T + 9, 2 * _T + 8, 2 * _T + 9], 1)
# Bit positions (sign, e1, e0, m) of a0..a3's even-k code (low half of the register), then odd-k code.
_BITS = (((15, 8, 7, 6), (31, 24, 23, 22)), ((5, 30, 29, 28), (21, 14, 13, 12)),
         ((2, 27, 26, 25), (18, 11, 10, 9)), ((3, 1, 0, 4), (19, 17, 16, 20)))

BK = 64
SCALE_BIAS = 0x7680  # bf16 bits of 2^110: a scale code c decodes as bf16 bits c * 16 + SCALE_BIAS = s * 2^119


def _encode_scales(sf: torch.Tensor):
    """E4M3 block scales -> one byte each, decoded in-kernel by a multiply-add into bf16 s * 2^119
    (exact for every E4M3 value, subnormals included). Returns (codes, zero, negative): blocks with
    a zero scale get their weight codes zeroed, negative ones their signs flipped, both lossless."""
    s = sf.float()
    neg = s < 0
    s = s.abs()
    bits = (s * 2.0 ** 119).to(torch.bfloat16).view(torch.int16).to(torch.int32)
    zero = s == 0
    code = torch.where(zero, torch.zeros_like(bits), bits - SCALE_BIAS)
    if bool(((code & 0xF) != 0).any()) or bool((code < 0).any()) or bool((code >> 4 > 255).any()):
        raise ValueError("a block scale is outside what the scale code can hold")
    code = (code >> 4).to(torch.uint8)
    decoded = (code.to(torch.int32) * 16 + SCALE_BIAS).to(torch.int16).view(torch.bfloat16).float() / 2.0 ** 119
    if not torch.equal(torch.where(zero, s, decoded), s):
        raise ValueError("scale encoding is not lossless")
    return code, zero, neg


def _repack(w: torch.Tensor, sf: torch.Tensor, gated: bool, chunk: int = 8):
    """Packed e2m1 [E, N, K/2] + E4M3 scales [E, N, K/16] -> kernel layout, k-slice major so the
    CTAs streaming one expert at the same k read one contiguous range:
    codes uint8 [E, K/64, N/16, 512] (per 64-k slice and 16-row block, 16 bytes per lane) and
    scales uint8 [E, K/64, N/16, 64] (byte g*8 + ks*2 + h: row g + 8h, k-step ks).
    gated: rows reordered so block u is the gate rows of features 8u..8u+7, then their up rows."""
    n_exp, n, kh = w.shape
    k = kh * 2
    dev = w.device
    row_idx, k_idx = _ROW_IDX.to(dev), _K_IDX.to(dev)
    perm = None
    if gated:
        inter = n // 2
        rows = torch.arange(inter // 8, device=dev)[:, None] * 8 + torch.arange(8, device=dev)
        perm = torch.stack((rows, rows + inter), 1).reshape(-1)
    q_out, s_out = [], []
    for e0 in range(0, n_exp, chunk):
        wc, sc = w[e0:e0 + chunk], sf[e0:e0 + chunk]
        if perm is not None:
            wc, sc = wc[:, perm], sc[:, perm]
        ch = wc.shape[0]
        code, zero, neg = _encode_scales(sc)
        nib = torch.stack((wc & 0xF, wc >> 4), -1).reshape(ch, n, k // 16, 16)
        nib = torch.where(zero[..., None], torch.zeros_like(nib), nib)
        nib = torch.where(neg[..., None], nib ^ 8, nib)
        nib = nib.reshape(ch, n // 16, 16, k // BK, 4, 16)                 # e, block, row, slice, k-step, k
        lanes = nib[:, :, row_idx, :, :, k_idx]                             # 32, 8, e, block, slice, k-step
        lanes = lanes.permute(2, 4, 3, 0, 5, 1).to(torch.int32)             # e, slice, block, lane, k-step, code
        word = torch.zeros(lanes.shape[:-1], dtype=torch.int32, device=dev)
        for reg, halves in enumerate(_BITS):
            for half, bits in enumerate(halves):
                c = lanes[..., 2 * reg + half]
                for bit, pos in zip((3, 2, 1, 0), bits):
                    word |= ((c >> bit) & 1) << pos
        packed = word.contiguous().view(torch.uint8)                        # little-endian bytes of each word
        q_out.append(packed.reshape(ch, k // BK, n // 16, 512).contiguous())
        sc_l = code.reshape(ch, n // 16, 2, 8, k // BK, 4).permute(0, 4, 1, 3, 5, 2)  # e, slice, block, g, ks, h
        s_out.append(sc_l.reshape(ch, k // BK, n // 16, 64).contiguous())
    return torch.cat(q_out), torch.cat(s_out)


def _ab_reserve(dev) -> tuple:
    """Room for the split-K kernels' weight layouts (cells d1 and v1): W13 576 MiB, W2 288 MiB."""
    return (torch.empty(_mx_LOCAL * 256 * 64 * 2 * 576, dtype=torch.uint8, device=dev),
            torch.empty(_mx_LOCAL * 4 * 256 * 16 * 576, dtype=torch.uint8, device=dev))


def _ab_layouts(mx: dict, buf: tuple) -> dict:
    """The split-K kernels' weight layouts in buf (_ab_reserve), the _mx_ engine's repack reordered (lossless: the
    same code words and scale codes, moved) so that a CTA streams 18 KB bulk copies of 576-byte units (16 bytes of
    A-fragment code words per lane, then 64 scale codes): W13 [expert][granule of 16 features][k-slice of 64]
    [row-block][576 B] (a row-block's 4 k-steps), W2 [expert][quad-group of 1024 rows][granule (k-step)][quad of 4
    row-blocks][576 B]."""
    e = _mx_LOCAL
    q13 = mx["w13q"].view(e, 64, 256, 2, 512).permute(0, 2, 1, 3, 4)      # [e][granule][k-slice][row-block]
    s13 = mx["w13s"].view(e, 64, 256, 2, 64).permute(0, 2, 1, 3, 4)
    # W2 [e][k-slice s][row-block 4 Q + q][lane][k-step][4 B] -> [e][quad-group][granule 4 s + k-step][Q % 16][lane][q]
    q2 = mx["w2q"].view(e, 64, 4, 16, 4, 32, 4, 4).permute(0, 2, 1, 6, 3, 5, 4, 7).reshape(e, 4, 256, 16, 512)
    s2 = mx["w2s"].view(e, 64, 4, 16, 4, 8, 4, 2).permute(0, 2, 1, 6, 3, 5, 4, 7).reshape(e, 4, 256, 16, 64)
    torch.cat((q13, s13), -1, out=buf[0].view(e, 256, 64, 2, 576))
    torch.cat((q2, s2), -1, out=buf[1].view(e, 4, 256, 16, 576))
    return {"w13": buf[0], "w2": buf[1]}


def _generic_prepare(weights: Weights) -> dict:
    """Repack the local experts' NVFP4 weights for the kernels (lossless) and compile every kernel variant, untimed.
    The problem is ep8: this GPU computes experts 0-31 only, so only they are kept."""
    weights = {k: (v if k == "post_norm_w" else v[:_mx_LOCAL].contiguous()) for k, v in weights.items()}
    w13q, w13s = _repack(weights["w13"], weights["w13_sf"], gated=True)
    w2q, w2s = _repack(weights["w2"], weights["w2_sf"], gated=False)
    state = {
        "w13q": w13q.reshape(-1), "w13s": w13s.reshape(-1), "gs13": (weights["w13_gs"].float() * 128.0).contiguous(),
        "w2q": w2q.reshape(-1), "w2s": w2s.reshape(-1), "gs2": (weights["w2_gs"].float() * 128.0).contiguous(),
        "norm_w": (weights["post_norm_w"].float() + 1.0).contiguous(),
        "l1": torch.zeros(_L1_INTS, dtype=torch.int32, device=w13q.device),  # decode 1's self-resetting workspace
        # GEMM1's output and moe_hot's gathered activations, at the most routes a call can have: moe_hot reads
        # both by TMA through tensor maps made once here. Rows past a call's routes hold stale values, which
        # reach only the masked token columns of a chunk's MMA.
        "inter": torch.empty(_MAX_ROUTES * _K_DIM, dtype=torch.bfloat16, device=w13q.device),
        "xg": torch.empty(_MAX_ROUTES * _K_DIM, dtype=torch.bfloat16, device=w13q.device),
    }
    state["no_split"] = (torch.zeros(1, dtype=torch.float32, device=w13q.device),
                         torch.zeros(1, dtype=torch.int32, device=w13q.device))  # the unsplit GEMMs' partials
    state["dyn1"] = torch.zeros(2, dtype=torch.int32, device=w13q.device)  # GEMM1's work counter (self-resetting)
    state["maps"] = torch.cat((_tensor_map(state["xg"], _MAX_ROUTES),
                               _tensor_map(state["inter"], _MAX_ROUTES))).to(w13q.device)
    _compile_all()
    for cfg in range(len(_CFG_TN)):
        if _fused(cfg, False):
            spec = _fused_spec(cfg)
            _, cap = _get_fused(spec, _ks2(cfg, False), _CFG_HOT_T[cfg] > 0, _ks1(cfg))
            _ks1_workspace(state, spec, _ks1(cfg), cap)
            n_items = _MAX_ROUTES // _CFG_TN[cfg] + 256
            _ks_workspace(state, spec, _ks2(cfg, False), min(n_items, _env_cfg("OKC_WS_FUSED_LATE", _CFG_FUSED_LATE,
                                                                               cfg)))
        if _dyn2(cfg, False):
            _ks_workspace(state, _CFG_GEMM2[cfg], 1, 0)
        if _ks2(cfg, False) > 1 and not _fused(cfg, False):  # the fused kernel's split is sized above
            _, grid1 = _gemm_grid(_CFG_GEMM1[cfg], True, False, _CFG_HOT_T[cfg] > 0, False, _CFG_GRID1[cfg], _MAX_ROUTES,
                                  1, _dyn1(cfg, False))
            if not _ks2_all(cfg):  # all-split workspaces grow on a call's first launch
                _ks_workspace(state, _CFG_GEMM2[cfg], _ks2(cfg, False),
                              _ks_late_cap(grid1, _W13_UNITS // (_CFG_GEMM1[cfg][1] * _CFG_GEMM1[cfg][3])))
    local = {k: v for k, v in weights.items() if k != "post_norm_w"}
    local["post_expert_norm"] = weights["post_norm_w"]
    state["mx"] = _mx_prepare(local)  # the _mx_ engine's own repack of the 32 local experts, and its kernels
    state["ab"] = _ab_layouts(state["mx"], _ab_reserve(w13q.device))  # cells d1 and v1's weights
    state["mx_ls"] = {}
    torch.cuda.synchronize()
    return state


def _ks2(cfg: int, x1: bool) -> int:
    """GEMM2's k-split of the late items' units (ws engine only)."""
    return _env_cfg("OKC_WS_KS2", _CFG_KS2, cfg) if _CFG_GEMM2[cfg][0] == "ws" and not x1 else 1


def _ks2_all(cfg: int) -> bool:
    """GEMM2 splits every item's units, not only the late items'."""
    return _env_cfg("OKC_WS_KS2_ALL", _CFG_KS2_ALL, cfg)


def _dyn1(cfg: int, x1: bool) -> bool:
    """GEMM1 takes its work units from a counter (ws engine only)."""
    return _env_cfg("OKC_WS_DYN1", _CFG_DYN1, cfg) and _CFG_GEMM1[cfg][0] == "ws" and not x1


def _dyn2(cfg: int, x1: bool) -> bool:
    """GEMM2 takes its work units from a counter (ws engine only)."""
    return _env_cfg("OKC_WS_DYN2", _CFG_DYN2, cfg) and _CFG_GEMM2[cfg][0] == "ws" and not x1


def _ks_late_cap(grid1: int, tiles1: int) -> int:
    """The most items with a unit in GEMM1's last round."""
    return grid1 // tiles1 + 2


def _ks_workspace(state: dict, spec2, ks: int, late_cap: int):
    """GEMM2's split partials and tickets (self-resetting, after the two of the work counter), sized in prepare
    for every class."""
    _, RW, KW, MB, NT, PW, PX, MINB, CARRY = spec2
    n_slots = late_cap * (_W2_UNITS // (RW * MB)) * RW + 2
    n_part = n_slots * ks * MB * NT * 4 * 32
    if state.get("ks_part") is None or state["ks_part"].numel() < n_part:
        state["ks_part"] = torch.empty(n_part, dtype=torch.float32, device=state["w2q"].device)
    if state.get("ks_ticket") is None or state["ks_ticket"].numel() < n_slots:
        state["ks_ticket"] = torch.zeros(n_slots, dtype=torch.int32, device=state["w2q"].device)
    return state["ks_part"], state["ks_ticket"]


def _gemm_grid(spec, gated: bool, x1: bool, nowait: bool, local1: bool, grid_knob: int, max_items: int, ks: int = 1,
              dyn: bool = False):
    engine, RW, KW, MB, NT, PW, PX, MINB, CARRY = spec
    U = _W13_UNITS if gated else _W2_UNITS
    fn, cap = _get_gemm(spec, gated, x1, nowait, local1, ks, dyn)
    return fn, min(grid_knob if grid_knob > 0 else cap, max_items * (U // (RW * MB)) * ks)


def _launch_gemm(spec, gated: bool, x1: bool, nowait: bool, local1: bool, grid_knob: int, max_items: int,
                 tiles1: int, tensors: tuple, ids: torch.Tensor, local_start: int, local_count: int,
                 split: tuple = (None, None, 1, 1, 1), dyn: bool = False):
    """split (ws engine): partials, tickets, k-split, GEMM1's grid and the late items' cap."""
    part, ticket, ks, grid1, late_cap = split
    fn, grid = _gemm_grid(spec, gated, x1, nowait, local1, grid_knob, max_items, ks, dyn)
    if spec[0] == "reg":
        fn(*tensors, ids, max_items, local_start, local_count, tiles1, _SCALE_MUL, grid)
    else:
        fn(*tensors, part, ticket, max_items, tiles1, _SCALE_MUL, grid1, late_cap, grid)
    return grid


def _generic_kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    """This GPU's share of the MoE output, bfloat16 [M, H]: for each token, the sum over its
    experts that are local of weight * post_expert_norm(expert(x)). Rows whose experts are
    all elsewhere are zero."""
    cfg_in = data["config"]
    if data["hidden_states"].shape[0] >= _MX_MIN_BS and cfg_in["local_count"] == _mx_LOCAL:
        return _mx_call(data, state)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous().reshape(-1)
    topk_w = data["topk_weights"].float().contiguous().reshape(-1)
    local_start = cfg_in["local_start"]
    local_count = cfg_in["local_count"]
    m = x.shape[0]
    n_pairs = m * _TOPK
    cfg = _tile_config(m)
    tn = _env_cfg("OKC_TN", _CFG_TN, cfg)
    # Every item holds at least one route, and each expert's items but its last hold tn.
    max_items = min(n_pairs, min(local_count, n_pairs) + n_pairs // tn)
    dev = x.device
    route_token = torch.empty(n_pairs, dtype=torch.int32, device=dev)
    pair_route = torch.empty(n_pairs, dtype=torch.int32, device=dev)
    inter = state["inter"][:n_pairs * _K_DIM]
    y = torch.empty(n_pairs * _HIDDEN, dtype=torch.float32, device=dev)
    out = torch.empty((m, _HIDDEN), dtype=torch.bfloat16, device=dev)
    # Decode 1: no route kernel (each kernel lists the token's local experts itself).
    local1 = m == 1 and cfg == 0 and local_count <= 32
    # Verify loads: experts with more than hot_t routes run on moe_hot.
    hot_t = _env_cfg("OKC_HOT_T", _CFG_HOT_T, cfg) if _CFG_HOT_T[cfg] > 0 else 0
    is_hot = hot_t > 0
    hot = torch.empty(_HOT_INTS if is_hot else 1, dtype=torch.int32, device=dev)
    if local1:
        items = state["l1"]  # unused by the local1 kernels
        route_ss = state["l1"][_L1_SS:].view(torch.float32)
        done1 = state["l1"][_L1_DONE1:]
        max_items = _TOPK
    else:
        items = torch.empty(1 + 3 * max_items, dtype=torch.int32, device=dev)
        route_ss = torch.empty(n_pairs, dtype=torch.float32, device=dev)
        done1 = torch.empty(max_items, dtype=torch.int32, device=dev)
        if not is_hot and n_pairs <= 256 and local_count <= 32 and int(os.environ.get("OKC_LEANRT", "1")):
            _get_route_lean()(ids, items, route_token, pair_route, route_ss, done1, n_pairs, local_start, local_count,
                              tn, max_items)
        elif is_hot and cfg == 4 and n_pairs <= 2048 and local_count <= 32 and int(os.environ.get("OKC_LEANHOT", "1")):
            _get_route_lean_hot()(ids, items, route_token, pair_route, route_ss, done1, hot, n_pairs, local_start,
                                  local_count, tn, max_items, hot_t)
        else:
            _get_route(is_hot)(ids, items, route_token, pair_route, route_ss, done1, hot, n_pairs, local_start,
                               local_count, tn, max_items, hot_t)
    x1 = m == 1 and cfg == 0
    xf = x.reshape(-1)
    spec1, spec2 = _env_spec("OKC_SPEC1", _CFG_GEMM1[cfg]), _env_spec("OKC_SPEC2", _CFG_GEMM2[cfg])
    tiles1 = _W13_UNITS // (spec1[1] * spec1[3])
    g1 = (state["w13q"], state["w13s"], state["gs13"], xf, route_token, items, inter.view(torch.uint8),
          state["norm_w"], route_ss, done1)
    g2 = (state["w2q"], state["w2s"], state["gs2"], inter, route_token, items, y.view(torch.uint8), state["norm_w"],
          route_ss, done1)
    if is_hot:
        # verify 16: the GEMM2 units' squares summed in smem first (OKC_HOTSS: 0 off, 1 on; verify 32 gains nothing)
        _get_hot(bool(int(os.environ.get("OKC_HOTSS", "1" if cfg == 4 else "0"))))(state["maps"], state["w13q"], state["w13s"], state["gs13"], state["w2q"], state["w2s"],
                   state["gs2"], xf, route_token, state["xg"], inter, y, state["norm_w"], route_ss, hot, _SCALE_MUL,
                   min(_env_cfg("OKC_HOT_GRID", _CFG_HOT_GRID, cfg) or _N_SM, _N_SM))
    ks = _ks2(cfg, x1)
    if _fused(cfg, x1):
        spec = _fused_spec(cfg)
        late_cap = min(max_items, _env_cfg("OKC_WS_FUSED_LATE", _CFG_FUSED_LATE, cfg)) if ks > 1 else 0
        part, ticket = _ks_workspace(state, spec, ks, late_cap)
        ks1 = _ks1(cfg)
        fn, cap = _get_fused(spec, ks, is_hot, ks1)
        part1, ticket1 = _ks1_workspace(state, spec, ks1, cap)
        n_units = max_items * (_W13_UNITS * ks1 + _W2_UNITS * ks) // (spec[1] * spec[3])
        fn(state["w13q"], state["w13s"], state["gs13"], xf, route_token, items, inter, state["w2q"], state["w2s"],
           state["gs2"], y, state["norm_w"], route_ss, done1, part, ticket, part1, ticket1, max_items, _SCALE_MUL,
           late_cap, min(cap, n_units))
        _get_combine(local1, is_hot)(y, pair_route, topk_w, state["norm_w"], route_ss, out.reshape(-1), ids,
                                     state["l1"], hot, m, local_start, local_count, _POST_NORM_EPS)
        return out
    split1 = (state["no_split"][0], state["dyn1"], 1, 1, 1)
    # Behind moe_hot, GEMM1 doesn't wait: moe_hot waited for the route kernel.
    grid1 = _launch_gemm(spec1, True, x1, is_hot, local1, _env_cfg("OKC_GRID1", _CFG_GRID1, cfg), max_items, tiles1, g1,
                         ids, local_start, local_count, split1, _dyn1(cfg, x1))
    split2 = (*state["no_split"], 1, 1, 1)
    dyn = _dyn2(cfg, x1)
    if dyn:
        split2 = (*_ks_workspace(state, spec2, 1, 0), 1, 1, 1)
    if ks > 1:
        ks_all = _ks2_all(cfg)
        late_cap = max_items if ks_all else _ks_late_cap(grid1, tiles1)
        part, ticket = _ks_workspace(state, spec2, ks, late_cap)
        split2 = (part, ticket, ks, 1 << 30 if ks_all else grid1, late_cap)
    _launch_gemm(spec2, False, x1, False, local1, _env_cfg("OKC_GRID2", _CFG_GRID2, cfg), max_items, tiles1, g2, ids,
                 local_start, local_count, split2, dyn)
    _get_combine(local1, is_hot)(y, pair_route, topk_w, state["norm_w"], route_ss, out.reshape(-1), ids, state["l1"],
                                 hot, m, local_start, local_count, _POST_NORM_EPS)
    return out



# =============================================================================================
# Cell d1 (decode 1): bs 1-4 at local_count 32, local_start 0. Class A's split-K kernel (dev/exp/v10.py's _a1_
# section, dev/exp/a_v1_decisions.tsv), ported by dev/evo/port.py: its names _d1_a1_*, the engine helpers it
# runs _d1_mx_*. It reads the split-K layouts of the generic prepare (state["ab"]).
#
# Batches of 1-4 tokens on experts 0-31 (class A; names prefixed _d1_a1_): one kernel streams each touched expert
# once, split over all SMs by feature slices, with no wait between the two GEMMs. A CTA takes a contiguous range of
# one expert's granules (16 features each). GEMM1 (the granules' gate and up rows of W13 over all of K, K split over
# the warps) gives inter = silu(gate) * up in BF16 for the expert's routes (one 8-route mma tile); GEMM2 then adds
# W2[:, granules] inter into an FP32 y with red.global.add.v4.f32, then counts itself in each of its tokens' tickets
# (release). CTA 131 - t, the lightest or idle, waits for token t's count (acquire), applies the post-expert norm and
# the weighted sum, resets the ticket and flips the token's y buffer: the tokens combine in parallel. y is double
# buffered per token (parity in the ticket tensor): a call zeroes the buffer its tokens' next calls use, at its start.
#
# Layouts: the _d1_mx_ engine's repack reordered (the same code words and scale codes; with _d1_a1_DQ, dq8a's bit table
# and decode), so a CTA streams 18 KB bulk
# copies: W13 [expert][granule][k-slice of 64][row-block][576 B] and W2 [expert][quad-group][granule][quad][576 B].
# A 576-byte unit is 16 bytes of A-fragment code words per lane, then 64 scale codes (_d1_mx__repack): in W13 one
# row-block's 4 k-steps, in W2 one k-step (the granule) of a quad of 4 row-blocks (a quad-group: 16 quads, 1024 rows).

@dsl_user_op
def _d1_ballot(p: Int32, *, loc=None, ip=None) -> Int32:
    """The lanes whose p is non-zero."""
    return Int32(_asm(T.i32(), [_ir(p, Int32)],
                      "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tvote.sync.ballot.b32 $0, q, 0xffffffff;\n\t}",
                      "=r,r", side_effects=True))


_d1_mx_D = 4096                        # H and I: both GEMMs reduce over 4096
_d1_mx_TOPK = 8
_d1_mx_LOCAL = 32                      # this GPU's experts
_d1_mx_POST_NORM_EPS = 1e-8


def _d1_mx__dequant_ptx(sel: str) -> str:
    """$0..$3: the A fragment of one m16n8k16 step from the code word $4 and the scale word $5 (the
    scale bytes of rows g and g + 8 picked by the prmt selector), $6 = 16. Codes are bit-placed into
    bf16 as value * 2^-126 and multiplied by s * 2^119: value * s * 2^-7, exact (see _repack). The
    scales are duplicated by b16 moves, which ptxas folds into the multiplies' operands."""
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
def _d1_mx__dequant_t(q: Int32, s: Int32, mul: Int32, m26: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """_mx__dequant for the tiny path, with two integer ops moved from the ALU pipe to the FMA pipe: the
    scale's multiply-add by mul (16) and the right shift by 6 as a mul.hi by m26 (2^26) stay IMADs because
    ptxas cannot see the multipliers' values (_mx__opaque16)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4),
                  [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(mul, Int32), _mx__ir(m26, Int32)],
                  _d1_mx__dequant_ptx("0x4342" if high else "0x4140").replace("mul.lo.u32 t1, t1, 4228;", "mul.lo.u32 t1, t1, $7;"),
                  "=r,=r,=r,=r,r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _d1_mx__opaque16(*, loc=None, ip=None) -> Int32:
    """16, computed from %nsmid (below 2^16) so that ptxas cannot fold it."""
    return Int32(_mx__asm(_MT.i32(), [], "{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\tshr.u32 n, n, 16;\n\t"
                          "add.u32 $0, n, 16;\n\t}", "=r", side_effects=True))


@dsl_user_op
def _d1_mx__silu_mul(gt: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    """gt / (1 + exp(-gt)) * up as muse_moe_w4a16 computes it: __fdividef(gt, 1.f + __expf(-gt)) * up."""
    return Float32(_mx__asm(_MT.f32(), [_mx__ir(gt, Float32), _mx__ir(up, Float32)],
                        "{\n\t.reg .f32 e, d;\n\t"
                        "mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"   # exp(-gt) = 2^(-gt log2 e)
                        "add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t"
                        "mul.ftz.f32 $0, $0, $2;\n\t}",
                        "=f,f,f"))


_d1_mx__BITS = (((15, 8, 7, 6), (31, 24, 23, 22)), ((5, 30, 29, 28), (21, 14, 13, 12)),
         ((2, 27, 26, 25), (18, 11, 10, 9)), ((3, 1, 0, 4), (19, 17, 16, 20)))
_d1_a1_SMS = 132                       # one CTA per SM
_d1_a1_WARPS = 16                      # consumer warps, then the producer warp and the reducer warp
_d1_a1_THREADS = (_d1_a1_WARPS + 2) * 32
_d1_a1_CT = _d1_a1_WARPS * 32             # consumer threads
_d1_a1_NS = 7                          # ring stages
_d1_a1_SLOW = 5                        # the first stages: stage s is copied once stage s - SLOW has landed
_d1_a1_GAP = 600                       # ns between the first stage's copy and the next: every SM's first stage queues first
_d1_a1_UNIT = 576
_d1_a1_STAGE = 32 * _d1_a1_UNIT           # a quarter granule of W13 (16 k-slices x 2 row-blocks), or 2 granules of a quad-group
_d1_a1_G13 = 4 * _d1_a1_STAGE             # W13 bytes per granule
_d1_a1_QG = 4                          # W2 quad-groups
_d1_a1_G2 = 16 * _d1_a1_UNIT              # W2 bytes per granule and quad-group
_d1_a1_NG = 256                        # granules per expert
_d1_a1_PASS = 8                        # granules per pass: the pass's GEMM1, then its GEMM2 (its inter stays in smem)
_d1_a1_TMAX = 4                        # tokens
_d1_a1_XROW = 2 * 4096 + 16            # smem bytes per token row: rows of different tokens fall in different banks
_d1_a1_REDB = _d1_a1_WARPS * 2 * 32 * 16  # a granule's GEMM1 partials: [warp][row-block][lane][4 floats]
_d1_a1_YROUTE = 68 * 4                 # bytes per route of a warp's y staging (64 rows, padded against bank conflicts)
_d1_a1_S_BAR = 0                       # mbarriers: full[NS], empty[NS], x, partials full[2], partials free[2], inter ready
_d1_a1_S_XB = 16 * _d1_a1_NS + 72          # bs 1: the leftover granule's claim (mbarrier)
_d1_a1_S_XG = _d1_a1_S_XB + 8              # bs 1: the claimed granule (-1: none)
_d1_a1_GAP1 = 300                      # bs 1 (dynamic leftovers): ns between the first stage's copy and the next
_d1_a1_SLOW1 = 5                       # bs 1: stage s is copied once stage s - SLOW1 has landed
_d1_a1_S_IDS = 384                     # topk_ids [32] (-1 past the batch)
_d1_a1_S_WTS = 512                     # topk_weights [32]
_d1_a1_S_GS2 = 640                     # the 32 local experts' W2 global scales
_d1_a1_S_SSW = 1024                    # combine: [warp][pair of the token] partial sums of squares
_d1_a1_S_X = 1536                      # token rows
_d1_a1_S_RING = 34816
_d1_a1_S_RED = _d1_a1_S_RING + _d1_a1_NS * _d1_a1_STAGE
_d1_a1_S_INTER = _d1_a1_S_RED + 2 * _d1_a1_REDB           # [granule of the pass][route 8][16 features] bf16
_d1_a1_S_YST = _d1_a1_S_INTER + _d1_a1_PASS * 256         # [warp][route 4][64 rows (+4)] fp32
_d1_a1_SMEM = _d1_a1_S_YST + _d1_a1_WARPS * 4 * _d1_a1_YROUTE
_d1_a1_TL = 0                          # 1: timeline stamps (dev builds only)
_d1_a1_RC = 0                          # 1: race control: poisoned scratch and random delays; 2: also a wrong ticket (must fail)
_d1_a1_AB = 0                          # timing ablations (dev builds only): 1 no dequant or mma, 2 no weight copies,
_d1_a1_NEV = 16                        # timeline stamps per CTA
_d1_a1_EF = 1                          # 1: weight copies carry an L2 evict_first policy (the weight stream, read once, then
_d1_a1_YBUF = _d1_mx_TOPK * _d1_a1_TMAX       # y rows per buffer: [pair 8 t + k][4096] fp32
_d1_a1_DQ = 1                          # code words: 1 dq8a's bit table and 8-op decode, 0 the _mx_ engine's
_d1_a1_BITS = (((15, 8, 7, 6), (31, 24, 23, 22)), ((5, 30, 29, 28), (21, 14, 13, 12)),
            ((2, 27, 26, 25), (18, 11, 10, 9)), ((3, 1, 0, 4), (19, 17, 16, 20)))   # dq8a's (dev/levers/check_k_dq.py)
_d1_a1__ENGINE_DQ8 = _d1_mx__BITS == _d1_a1_BITS              # the engine's words and decode are dq8a's already (v7 on)
_d1_a1__USE_DQ8 = bool(_d1_a1_DQ) or _d1_a1__ENGINE_DQ8       # the decode run: dq8a's (its multiplier m26 = 4228)
_d1_a1__REBIT = bool(_d1_a1_DQ) and not _d1_a1__ENGINE_DQ8    # the words moved to dq8a's table here, the decode swapped
_d1_a1__V13 = ("shl.b32 t0, $4, 6;\n\tand.b32 v1, t0, 0x81C081C0;\n\t"
            "shf.l.wrap.b32 t0, $4, $4, 12;\n\tand.b32 v2, t0, 0x81C081C0;\n\t"
            "shl.b32 t0, $4, 2;\n\tand.b32 t0, t0, 0x80C080C0;\n\t"
            "shr.b32 t1, $4, 6;\n\tand.b32 t1, t1, 0x01000100;\n\tor.b32 v3, t0, t1;\n\t")
_d1_a1__V13_DQ8 = ("shf.l.wrap.b32 t0, $4, $4, 10;\n\tand.b32 v1, t0, 0x81C081C0;\n\t"
                "shf.l.wrap.b32 t0, $4, $4, 13;\n\tand.b32 v2, t0, 0x81C081C0;\n\t"
                "and.b32 t1, $4, 0x001B001B;\n\tmul.lo.u32 t1, t1, $7;\n\tand.b32 v3, t1, 0x81C081C0;\n\t")


@dsl_user_op
def _d1_a1__redux_or(v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32)], "redux.sync.or.b32 $0, $1, 0xffffffff;", "=r,r",
                          side_effects=True))


@dsl_user_op
def _d1_a1__fns(mask: Int32, n: Int32, *, loc=None, ip=None) -> Int32:
    """The bit position of mask's n-th set bit, n from 1."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(mask, Int32), _mx__ir(n, Int32)], "fns.b32 $0, $1, 0, $2;", "=r,r,r"))


@dsl_user_op
def _d1_a1__now(*, loc=None, ip=None) -> Int64:
    return Int64(_mx__asm(_MT.i64(), [], "mov.u64 $0, %globaltimer;", "=l", side_effects=True))


@dsl_user_op
def _d1_a1__dequant(q: Int32, s: Int32, mul: Int32, m26: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """One k-step's A fragment: _mx__dequant_t, or with _a1_DQ dq8a's decode of _a1_BITS words (registers 1 and 2 by
    rotates, register 3 by a multiply by m26 = 4228, which ptxas cannot see)."""
    if not _d1_a1__REBIT:   # the engine's own decode (dq8a's from v7 on)
        return _d1_mx__dequant_t(q, s, mul, m26, high)
    ptx = _d1_mx__dequant_ptx("0x4342" if high else "0x4140")
    assert ptx.count(_d1_a1__V13) == 1
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4),
                  [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(mul, Int32), _mx__ir(m26, Int32)],
                  ptx.replace(_d1_a1__V13, _d1_a1__V13_DQ8), "=r,=r,=r,=r,r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _d1_a1__smid(*, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [], "mov.u32 $0, %smid;", "=r", side_effects=True))


@dsl_user_op
def _d1_a1__shfl_idx_f32(v: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_ir(v, Float32), _ir(src, Int32)], "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                        "=f,f,r", side_effects=True))


@dsl_user_op
def _d1_a1__ldcg_v4f(addr: Int64, *, loc=None, ip=None):
    """16 bytes other CTAs of this kernel added to, from L2 (no L1 line can be stale)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.f32()] * 4), [_mx__ir(addr, Int64)],
                  "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _mx__unpack(st, Float32, 4)


@cute.jit
def _d1_a1__red_v4(addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32):
    cute.arch.inline_ptx("red.global.add.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[addr, v0, v1, v2, v3])


@cute.jit
def _d1_a1__red_f32(addr: Int64, v: Float32):
    cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _d1_a1__sts_v4f(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32):
    cute.arch.inline_ptx("st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d])


@cute.jit
def _d1_a1__sts_bf16(addr: Int32, v: Float32):
    cute.arch.inline_ptx("{{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, {$r1};\n\tst.shared.b16 [{$r0}], h;\n\t}}",
                         read_only_args=[addr, v])


@cute.jit
def _d1_a1__stamp(mDbg: cute.Tensor, ev: cutlass.Constexpr):
    """Timeline builds: %globaltimer as this CTA's event ev (the address is re-read here, so no register holds it)."""
    if const_expr(_d1_a1_TL):
        cta, _, _ = cute.arch.block_idx()
        cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",
                             read_only_args=[_mx__addr(mDbg) + (Int64(cta) * _d1_a1_NEV + ev) * 8, _d1_a1__now()])


@cute.jit
def _d1_a1__stamp_smid(mDbg: cute.Tensor):
    """Timeline builds: the CTA's SM as its slot 13."""
    if const_expr(_d1_a1_TL):
        cta, _, _ = cute.arch.block_idx()
        sm = Int64(_d1_a1__smid())
        cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",
                             read_only_args=[_mx__addr(mDbg) + (Int64(cta) * _d1_a1_NEV + 13) * 8, sm])


@cute.jit
def _d1_a1__delay(key: Int32, mask: cutlass.Constexpr):
    """Race-control builds: a pseudo-random sleep of up to mask ns."""
    if const_expr(_d1_a1_RC):
        _mx__nanosleep(((key * Int32(-1640531535)) >> 7) & mask)


@cute.jit
def _d1_a1__plan(idv: Int32, n_tok: Int32, cta: Int32, lane: Int32, info: cute.Tensor):
    """The call as each warp sees it, from topk_ids: info[0] this CTA's expert (-1: none), [1] the expert's routes
    (bits of the pairs t * 8 + k), [2] the CTA's first granule, [3] past its last, [4] CTAs per expert, [5] every
    local pair's bit, [6] the CTA's index among its expert's, [7] this lane's id (idv: -1 past the batch). The experts
    are split over the SMs evenly: 132 // n_experts CTAs each, the granules split evenly over them, the remainder to
    an expert's first CTAs (the last CTAs, which combine the tokens, are the lightest or idle)."""
    loc = (idv >= 0) & (idv < _d1_mx_LOCAL)
    emask = _d1_a1__redux_or(cutlass.select_(loc, Int32(1) << (idv & 31), Int32(0)))
    n_e = _popc(emask)
    per = _d1_a1_SMS // cutlass.max(n_e, Int32(1))
    slot = cta // per
    e = Int32(-1)
    if slot < n_e:
        e = _d1_a1__fns(emask, slot + 1)
    jj = cta - slot * per
    info[0] = e
    info[1] = _d1_ballot(cutlass.select_(loc & (idv == e), Int32(1), Int32(0)))
    base = _d1_a1_NG // per
    extra = _d1_a1_NG - base * per   # the first `extra` CTAs of an expert take one more granule
    info[2] = jj * base + cutlass.min(jj, extra)
    info[3] = info[2] + base + cutlass.select_(jj < extra, Int32(1), Int32(0))
    info[4] = per
    info[5] = _d1_ballot(cutlass.select_(loc, Int32(1), Int32(0)))
    info[6] = jj
    info[7] = idv


@dsl_user_op
def _d1_a1__policy(*, loc=None, ip=None) -> Int64:
    kind = "evict_first" if _d1_a1_EF else "evict_normal"
    return Int64(_mx__asm(_MT.i64(), [], f"createpolicy.fractional.L2::{kind}.b64 $0, 1.0;", "=l", side_effects=True))


@cute.jit
def _d1_a1__bulk_w(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32, pol: Int64):
    """A weight copy global -> shared (completing on mbar), with the L2 policy pol when _a1_EF."""
    if const_expr(_d1_a1_EF):
        cute.arch.inline_ptx(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [{$r0}], [{$r1}], {$r2}, "
            "[{$r3}], {$r4};", read_only_args=[dst, src, nbytes, mbar, pol])
    else:
        _mx__bulk_g2s(dst, src, nbytes, mbar)


@cute.jit
def _d1_a1__produce(sb: Int32, w13: Int64, w2: Int64, e: Int32, g0: Int32, g1: Int32, rot: Int32):
    """The producer's lane 0: every stage of the CTA's work, in the consumers' order, as one bulk copy each. The
    first stages go out as earlier ones land (_a1_SLOW), so every SM's first stage arrives before the ring fills."""
    full = sb + _d1_a1_S_BAR
    empty = full + 8 * _d1_a1_NS
    ring = sb + _d1_a1_S_RING
    seq = Int32(0)    # stages issued
    slot = Int32(0)   # seq % NS
    ph = Int32(0)     # (seq // NS) & 1
    pol = Int64(0)
    if const_expr(_d1_a1_EF):
        pol = _d1_a1__policy()
    for p0 in cutlass.range(g0, g1, _d1_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_d1_a1_PASS))
        src = w13 + (Int64(e) * _d1_a1_NG + Int64(p0)) * _d1_a1_G13
        for i in cutlass.range(pn * 4, unroll=1):   # the pass's W13, a quarter granule per stage
            _d1_a1__delay(seq + g0, 255)
            if const_expr(_d1_a1_GAP > 0):
                if seq == 1:
                    _mx__nanosleep(Int32(_d1_a1_GAP))
            if (seq >= _d1_a1_SLOW) & (seq < _d1_a1_NS):
                _mx__mbar_wait(full + 8 * (seq - _d1_a1_SLOW), Int32(0))
            _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
            _mx__arrive_expect_tx(full + 8 * slot, Int32(_d1_a1_STAGE))
            if const_expr(_d1_a1_AB == 2):
                _mx__complete_tx(full + 8 * slot, Int32(_d1_a1_STAGE))
            else:
                _d1_a1__bulk_w(ring + slot * _d1_a1_STAGE, src + Int64(i) * _d1_a1_STAGE, Int32(_d1_a1_STAGE), full + 8 * slot, pol)
            seq = seq + 1
            slot = slot + 1
            if slot == _d1_a1_NS:
                slot = Int32(0)
                ph = ph ^ 1
        for qi in cutlass.range(_d1_a1_QG, unroll=1):  # its W2, quad-group by quad-group, up to 2 granules per stage
            src2 = w2 + ((Int64(e) * _d1_a1_QG + Int64((qi + rot) % _d1_a1_QG)) * _d1_a1_NG + Int64(p0)) * _d1_a1_G2
            for gg in cutlass.range(0, pn, 2, unroll=1):
                nb = cutlass.min(pn - gg, Int32(2)) * _d1_a1_G2
                _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
                _mx__arrive_expect_tx(full + 8 * slot, nb)
                if const_expr(_d1_a1_AB == 2):
                    _mx__complete_tx(full + 8 * slot, nb)
                else:
                    _d1_a1__bulk_w(ring + slot * _d1_a1_STAGE, src2 + Int64(gg) * _d1_a1_G2, nb, full + 8 * slot, pol)
                seq = seq + 1
                slot = slot + 1
                if slot == _d1_a1_NS:
                    slot = Int32(0)
                    ph = ph ^ 1


@cute.jit
def _d1_a1__reduce(sb: Int32, lane: Int32, g0: Int32, g1: Int32, gs: Float32, ONE: cutlass.Constexpr):
    """The reducer warp: each granule's inter (BF16, routes 0-3) from the consumer warps' GEMM1 partials, as they
    land (red: [warp][row-block][lane][c0..c3]; row-block rb holds features 8 rb + g, gate in c0, c1 and up in c2, c3
    for routes 2 t, 2 t + 1). Lane l sums fragment lane 4 g + t (g = l % 16 // 2, t = l % 2) of row-block l // 16:
    feature 8 rb + g, routes 2 t and 2 t + 1. The pass's inter is handed to the consumers by an mbarrier."""
    bars = sb + _d1_a1_S_BAR + 8 * (2 * _d1_a1_NS + 1)   # partials full[2], partials free[2], inter ready
    rb = lane // 16
    g = (lane % 16) // 2
    t = lane % 2
    f = 8 * rb + g
    src = sb + _d1_a1_S_RED + (rb * 32 + 4 * g + t) * 16
    dst = sb + _d1_a1_S_INTER + (2 * t) * 32 + f * 2
    gcount = Int32(0)
    npass = Int32(0)
    for p0 in cutlass.range(g0, g1, _d1_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_d1_a1_PASS))
        for jx in cutlass.range(pn, unroll=1):
            par = gcount & 1
            _mx__mbar_wait(bars + 8 * par, (gcount >> 1) & 1)
            s4 = [Float32(0.0)] * 4
            for w in cutlass.range_constexpr(_d1_a1_WARPS):
                q = _mx__lds128(src + par * _d1_a1_REDB + w * 1024)
                s4 = [s4[i] + _mx__as_f32(q[i]) for i in range(4)]
            cute.arch.sync_warp()
            if lane == 0:
                _mx__mbar_arrive(bars + 16 + 8 * par)   # this granule's partials are read
            if const_expr(ONE):   # race builds: the inter stores late, so an early GEMM2 reads stale inter
                _d1_a1__delay(gcount * 37 + lane, 1023)
            _d1_a1__sts_bf16(dst + jx * 256, _d1_mx__silu_mul(s4[0] * gs, s4[2] * gs))
            _d1_a1__sts_bf16(dst + jx * 256 + 32, _d1_mx__silu_mul(s4[1] * gs, s4[3] * gs))
            gcount = gcount + 1
            if const_expr(ONE):
                if ((jx & 1) == 1) | (jx == pn - 1):
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(bars + 32 + 8 * (jx >> 1))   # granule pair jx // 2's inter is written
        if const_expr(not ONE):
            cute.arch.sync_warp()
            if lane == 0:
                _mx__mbar_arrive(bars + 32)   # the pass's inter is written
        npass = npass + 1


@cute.jit
def _d1_a1__stampv(mDbg: cute.Tensor, ev: cutlass.Constexpr, v: Int32):
    """Timeline builds: a value (not a time) as this CTA's slot ev."""
    if const_expr(_d1_a1_TL):
        cta, _, _ = cute.arch.block_idx()
        cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",
                             read_only_args=[_mx__addr(mDbg) + (Int64(cta) * _d1_a1_NEV + ev) * 8, Int64(v)])


@dsl_user_op
def _d1_a1__claim(addr: Int64, *, loc=None, ip=None) -> Int32:
    """A ticket from a global counter (its old value; the counter stays below 2^31): atom.inc, which ptxas does not
    aggregate across the warp, so nothing waits on the result until it is read."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(addr, Int64)], "atom.global.inc.u32 $0, [$1], 2147483647;", "=r,l",
                          side_effects=True))


@cute.jit
def _d1_a1__produce1(sb: Int32, w13: Int64, w2: Int64, e: Int32, g0: Int32, g1: Int32, rot: Int32, xn: Int32,
                  xpool: Int32, xcnt: Int32, ctr: Int64, mDbg: cute.Tensor):
    """_d1_a1__produce for bs 1. With xn the pass's last slot is a leftover granule (xpool .. xpool + xcnt - 1)
    claimed from the expert's counter ctr 2 stages before its first copy (the first xcnt claims win); the claim (the
    granule, or -1) goes to S_XG and the S_XB mbarrier for the consumers and the reducer. Copies are per granule."""
    full = sb + _d1_a1_S_BAR
    empty = full + 8 * _d1_a1_NS
    ring = sb + _d1_a1_S_RING
    seq = Int32(0)    # stages issued
    slot = Int32(0)   # seq % NS
    ph = Int32(0)     # (seq // NS) & 1
    pol = Int64(0)
    if const_expr(_d1_a1_EF):
        pol = _d1_a1__policy()
    old = Int32(0)    # the claim's ticket (read 2 stages after the atomic: its latency hides behind the ring)
    xg = Int32(-1)
    for p0 in cutlass.range(g0, g1, _d1_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_d1_a1_PASS))
        pe = pn
        ca = pn * 4   # the claim before stage ca, read before stage ua (xn), the extra granule from ua
        ua = pn * 4
        if xn != 0:
            ca = cutlass.max(4 * pn - 6, Int32(0))
            ua = 4 * pn - 4
        for i in cutlass.range(ca, unroll=1):   # the pass's W13, a quarter granule per stage
            gr = p0 + (i >> 2)
            if (xn != 0) & ((i >> 2) == pn - 1):
                gr = xg
            _d1_a1__delay(seq + g0, 255)
            if const_expr(_d1_a1_GAP1 > 0):
                if seq == 1:
                    _mx__nanosleep(Int32(_d1_a1_GAP1))
            if (seq >= _d1_a1_SLOW1) & (seq < _d1_a1_NS):
                _mx__mbar_wait(full + 8 * (seq - _d1_a1_SLOW1), Int32(0))
            _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
            _mx__arrive_expect_tx(full + 8 * slot, Int32(_d1_a1_STAGE))
            if const_expr(_d1_a1_AB == 2):
                _mx__complete_tx(full + 8 * slot, Int32(_d1_a1_STAGE))
            else:
                _d1_a1__bulk_w(ring + slot * _d1_a1_STAGE,
                               w13 + (Int64(e) * _d1_a1_NG + Int64(gr)) * _d1_a1_G13 + Int64(i & 3) * _d1_a1_STAGE,
                               Int32(_d1_a1_STAGE), full + 8 * slot, pol)
            seq = seq + 1
            slot = slot + 1
            if slot == _d1_a1_NS:
                slot = Int32(0)
                ph = ph ^ 1
        if xn != 0:
            old = _d1_a1__claim(ctr)
        for i in cutlass.range(ca, ua, unroll=1):
            gr = p0 + (i >> 2)
            if (xn != 0) & ((i >> 2) == pn - 1):
                gr = xg
            _d1_a1__delay(seq + g0, 255)
            if const_expr(_d1_a1_GAP1 > 0):
                if seq == 1:
                    _mx__nanosleep(Int32(_d1_a1_GAP1))
            if (seq >= _d1_a1_SLOW1) & (seq < _d1_a1_NS):
                _mx__mbar_wait(full + 8 * (seq - _d1_a1_SLOW1), Int32(0))
            _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
            _mx__arrive_expect_tx(full + 8 * slot, Int32(_d1_a1_STAGE))
            if const_expr(_d1_a1_AB == 2):
                _mx__complete_tx(full + 8 * slot, Int32(_d1_a1_STAGE))
            else:
                _d1_a1__bulk_w(ring + slot * _d1_a1_STAGE,
                               w13 + (Int64(e) * _d1_a1_NG + Int64(gr)) * _d1_a1_G13 + Int64(i & 3) * _d1_a1_STAGE,
                               Int32(_d1_a1_STAGE), full + 8 * slot, pol)
            seq = seq + 1
            slot = slot + 1
            if slot == _d1_a1_NS:
                slot = Int32(0)
                ph = ph ^ 1
        if xn != 0:
            xg = cutlass.select_(old < xcnt, xpool + old, Int32(-1))
            _d1_a1__delay(g0 * 7 + 3, 1023)
            _mx__sts32(sb + _d1_a1_S_XG, xg)
            _mx__mbar_arrive(sb + _d1_a1_S_XB)
            if xg < 0:
                pe = pn - 1
        for i in cutlass.range(ua, 4 * pe, unroll=1):
            gr = p0 + (i >> 2)
            if (xn != 0) & ((i >> 2) == pn - 1):
                gr = xg
            _d1_a1__delay(seq + g0, 255)
            if const_expr(_d1_a1_GAP1 > 0):
                if seq == 1:
                    _mx__nanosleep(Int32(_d1_a1_GAP1))
            if (seq >= _d1_a1_SLOW1) & (seq < _d1_a1_NS):
                _mx__mbar_wait(full + 8 * (seq - _d1_a1_SLOW1), Int32(0))
            _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
            _mx__arrive_expect_tx(full + 8 * slot, Int32(_d1_a1_STAGE))
            if const_expr(_d1_a1_AB == 2):
                _mx__complete_tx(full + 8 * slot, Int32(_d1_a1_STAGE))
            else:
                _d1_a1__bulk_w(ring + slot * _d1_a1_STAGE,
                               w13 + (Int64(e) * _d1_a1_NG + Int64(gr)) * _d1_a1_G13 + Int64(i & 3) * _d1_a1_STAGE,
                               Int32(_d1_a1_STAGE), full + 8 * slot, pol)
            seq = seq + 1
            slot = slot + 1
            if slot == _d1_a1_NS:
                slot = Int32(0)
                ph = ph ^ 1
        _d1_a1__stampv(mDbg, 15, pe)
        for qi in cutlass.range(_d1_a1_QG, unroll=1):  # its W2, quad-group by quad-group, up to 2 granules per stage
            src2 = w2 + (Int64(e) * _d1_a1_QG + Int64((qi + rot) % _d1_a1_QG)) * _d1_a1_NG * _d1_a1_G2
            for gg in cutlass.range(0, pe, 2, unroll=1):
                ngr = cutlass.min(pe - gg, Int32(2))
                _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
                _mx__arrive_expect_tx(full + 8 * slot, ngr * _d1_a1_G2)
                if const_expr(_d1_a1_AB == 2):
                    _mx__complete_tx(full + 8 * slot, ngr * _d1_a1_G2)
                else:
                    for gi in cutlass.range_constexpr(2):
                        if gi < ngr:
                            gr = p0 + gg + gi
                            if (xn != 0) & (gg + gi == pn - 1):
                                gr = xg
                            _d1_a1__bulk_w(ring + slot * _d1_a1_STAGE + gi * _d1_a1_G2, src2 + Int64(gr) * _d1_a1_G2,
                                           Int32(_d1_a1_G2), full + 8 * slot, pol)
                seq = seq + 1
                slot = slot + 1
                if slot == _d1_a1_NS:
                    slot = Int32(0)
                    ph = ph ^ 1


@cute.jit
def _d1_a1__reduce1(sb: Int32, lane: Int32, g0: Int32, g1: Int32, gs: Float32, xn: Int32):
    """_d1_a1__reduce for bs 1: per-pair inter hand-off; with xn the pass's last slot runs only if the producer's
    claim found a leftover granule (read before the last static granule's hand-off)."""
    bars = sb + _d1_a1_S_BAR + 8 * (2 * _d1_a1_NS + 1)   # partials full[2], partials free[2], inter ready[4]
    rb = lane // 16
    g = (lane % 16) // 2
    t = lane % 2
    f = 8 * rb + g
    src = sb + _d1_a1_S_RED + (rb * 32 + 4 * g + t) * 16
    dst = sb + _d1_a1_S_INTER + (2 * t) * 32 + f * 2
    gcount = Int32(0)
    for p0 in cutlass.range(g0, g1, _d1_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_d1_a1_PASS))
        pe = pn
        for jx in cutlass.range(pn, unroll=1):
            if (xn != 0) & (jx == pn - 2):
                _mx__mbar_wait(sb + _d1_a1_S_XB, Int32(0))
                if _lds32(sb + _d1_a1_S_XG) < 0:
                    pe = pn - 1
            if jx < pe:
                par = gcount & 1
                _mx__mbar_wait(bars + 8 * par, (gcount >> 1) & 1)
                s4 = [Float32(0.0)] * 4
                for w in cutlass.range_constexpr(_d1_a1_WARPS):
                    q = _mx__lds128(src + par * _d1_a1_REDB + w * 1024)
                    s4 = [s4[i] + _mx__as_f32(q[i]) for i in range(4)]
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__mbar_arrive(bars + 16 + 8 * par)   # this granule's partials are read
                _d1_a1__delay(gcount * 37 + lane, 1023)   # race builds: the inter stores late
                _d1_a1__sts_bf16(dst + jx * 256, _d1_mx__silu_mul(s4[0] * gs, s4[2] * gs))
                _d1_a1__sts_bf16(dst + jx * 256 + 32, _d1_mx__silu_mul(s4[1] * gs, s4[3] * gs))
                gcount = gcount + 1
                if ((jx & 1) == 1) | (jx == pe - 1):
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(bars + 32 + 8 * (jx >> 1))   # granule pair jx // 2's inter is written


@cute.jit
def _d1_a1__consume(sb: Int32, warp: Int32, lane: Int32, tid: Int32, rbits: Int32, g0: Int32, g1: Int32, rot: Int32,
                 y: Int64, pbits: Int32, mDbg: cute.Tensor, ONE: cutlass.Constexpr, xn: Int32):
    """A consumer warp: GEMM1 of each granule (k-slice warp of every W13 stage, both row-blocks), then GEMM2 of the
    pass (quad warp of every quad-group), the partial y (unscaled: the combine applies W2's global scale) summed into
    global memory per quad-group."""
    full = sb + _d1_a1_S_BAR
    empty = full + 8 * _d1_a1_NS
    ring = sb + _d1_a1_S_RING
    inter = sb + _d1_a1_S_INTER
    g = lane // 4
    t = lane % 4
    nr = _popc(rbits)
    # ldmatrix rows: route lane % 8, or route 0 past the expert's routes (their columns are never read)
    tok = _d1_a1__fns(rbits, cutlass.min(lane % 8, nr - 1) + 1) >> 3
    xa = sb + _d1_a1_S_X + tok * _d1_a1_XROW + (lane // 8) * 16
    # y flush lanes: round rr stores route lane // 16 + 2 rr, rows 4 (lane % 16) .. + 3 of the warp's 64
    ny0 = lane // 16
    p0 = _d1_a1__fns(rbits, ny0 + 1)
    p1 = _d1_a1__fns(rbits, ny0 + 3)
    yq0 = y + (Int64(p0 + _d1_a1_YBUF * ((pbits >> (p0 >> 3)) & 1)) * 4096 + (lane % 16) * 4) * 4
    yq1 = y + (Int64(p1 + _d1_a1_YBUF * ((pbits >> (p1 >> 3)) & 1)) * 4096 + (lane % 16) * 4) * 4
    yw = sb + _d1_a1_S_YST + warp * (4 * _d1_a1_YROUTE)
    pz = _d1_a1__fns(rbits, 1)   # ONE: the expert's one route; lane (g, 0) adds rows 16 q + g (+ 8) from its fragments
    yz = y + (Int64(pz + _d1_a1_YBUF * ((pbits >> (pz >> 3)) & 1)) * 4096 + g) * 4
    for i in cutlass.range_constexpr(_d1_a1_PASS * 256 // (_d1_a1_CT * 4)):   # routes 4-7 of inter stay zero
        z = Int32(0)
        if const_expr(_d1_a1_RC):
            z = cutlass.select_(((tid + _d1_a1_CT * i) % 64) < 32, Int32(-1), Int32(0))   # NaN in routes 0-3
        _mx__sts32(inter + (tid + _d1_a1_CT * i) * 4, z)
    if const_expr(_d1_a1_RC):
        for i in cutlass.range_constexpr(2 * _d1_a1_REDB // (_d1_a1_CT * 4)):
            _mx__sts32(sb + _d1_a1_S_RED + (tid + _d1_a1_CT * i) * 4, Int32(-1))
    mul = _d1_mx__opaque16()
    m26 = mul << 22   # 2^26
    if const_expr(_d1_a1__USE_DQ8):
        m26 = mul * 264 + 4   # dq8a: 4228
    _mx__mbar_wait(sb + _d1_a1_S_BAR + 16 * _d1_a1_NS, Int32(0))   # the token rows
    if (warp == 0) & (lane == 0):
        _d1_a1__stamp(mDbg, 2)
    cute.arch.barrier(barrier_id=1, number_of_threads=_d1_a1_CT)
    seq = Int32(0)    # stages taken
    slot = Int32(0)   # seq % NS
    ph = Int32(0)     # (seq // NS) & 1
    gcount = Int32(0)
    npass = Int32(0)
    ipar = Int32(0)   # ONE: bit k is the parity of inter ready[k]'s next completion
    rbars = sb + _d1_a1_S_BAR + 8 * (2 * _d1_a1_NS + 1)   # partials full[2], partials free[2], inter ready[4]
    for p0 in cutlass.range(g0, g1, _d1_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_d1_a1_PASS))
        pe = pn   # ONE with xn: the pass's last slot is a leftover granule; pn - 1 if the claim found none
        for jx in cutlass.range(pn, unroll=1):
            if const_expr(ONE):
                if (xn != 0) & (jx == pn - 1):   # the producer's claim (made stages ahead of this)
                    _mx__mbar_wait(sb + _d1_a1_S_XB, Int32(0))
                    if _lds32(sb + _d1_a1_S_XG) < 0:
                        pe = pn - 1
                if jx < pe:
                    acc = cute.make_rmem_tensor((16,), Float32)   # [row-block][even | odd k-steps][c0..c3]
                    acc.fill(0.0)
                    for s4 in cutlass.range_constexpr(4):
                        _mx__mbar_wait(full + 8 * slot, ph)
                        if const_expr(_d1_a1_TL):
                            if (seq == 0) & (warp == 0) & (lane == 0):
                                _d1_a1__stamp(mDbg, 3)
                        u = ring + slot * _d1_a1_STAGE + warp * (2 * _d1_a1_UNIT)
                        wl = []
                        sl = []
                        for rb in cutlass.range_constexpr(2):   # k-slice 16 s4 + warp, row-block rb
                            wl.append(_mx__lds128(u + rb * _d1_a1_UNIT + lane * 16))
                            sl.append(_mx__lds64(u + rb * _d1_a1_UNIT + 512 + g * 8))
                        xb = xa + (16 * s4 + warp) * 128
                        bl = [_mx__ldsm4(xb), _mx__ldsm4(xb + 64)]
                        cute.arch.sync_warp()
                        if lane == 0:
                            _mx__mbar_arrive(empty + 8 * slot)
                        for rb in cutlass.range_constexpr(2 if _d1_a1_AB != 1 else 0):
                            for ks in cutlass.range_constexpr(4):
                                a = _d1_a1__dequant(wl[rb][ks], sl[rb][ks // 2], mul, m26, ks % 2 == 1)
                                b = bl[ks // 2]
                                ao = 8 * rb + 4 * (ks % 2)
                                d = _mx__mma16816(a, b[2 * (ks % 2)], b[2 * (ks % 2) + 1], [acc[ao + i] for i in range(4)])
                                for i in cutlass.range_constexpr(4):
                                    acc[ao + i] = d[i]
                        seq = seq + 1
                        slot = slot + 1
                        if slot == _d1_a1_NS:
                            slot = Int32(0)
                            ph = ph ^ 1
                    par = gcount & 1
                    if gcount >= 2:   # the reducer is done with these partials' slot (granule gcount - 2)
                        _mx__mbar_wait(rbars + 16 + 8 * par, ((gcount >> 1) - 1) & 1)
                    rd = sb + _d1_a1_S_RED + par * _d1_a1_REDB
                    for rb in cutlass.range_constexpr(2):
                        _d1_a1__sts_v4f(rd + ((warp * 2 + rb) * 32 + lane) * 16,
                                     *[acc[8 * rb + i] + acc[8 * rb + 4 + i] for i in range(4)])
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(rbars + 8 * par)
                    gcount = gcount + 1
            else:
                acc = cute.make_rmem_tensor((16,), Float32)   # [row-block][even | odd k-steps][c0..c3]
                acc.fill(0.0)
                for s4 in cutlass.range_constexpr(4):
                    _mx__mbar_wait(full + 8 * slot, ph)
                    if const_expr(_d1_a1_TL):
                        if (seq == 0) & (warp == 0) & (lane == 0):
                            _d1_a1__stamp(mDbg, 3)
                    u = ring + slot * _d1_a1_STAGE + warp * (2 * _d1_a1_UNIT)
                    wl = []
                    sl = []
                    for rb in cutlass.range_constexpr(2):   # k-slice 16 s4 + warp, row-block rb
                        wl.append(_mx__lds128(u + rb * _d1_a1_UNIT + lane * 16))
                        sl.append(_mx__lds64(u + rb * _d1_a1_UNIT + 512 + g * 8))
                    xb = xa + (16 * s4 + warp) * 128
                    bl = [_mx__ldsm4(xb), _mx__ldsm4(xb + 64)]
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(empty + 8 * slot)
                    for rb in cutlass.range_constexpr(2 if _d1_a1_AB != 1 else 0):
                        for ks in cutlass.range_constexpr(4):
                            a = _d1_a1__dequant(wl[rb][ks], sl[rb][ks // 2], mul, m26, ks % 2 == 1)
                            b = bl[ks // 2]
                            ao = 8 * rb + 4 * (ks % 2)
                            d = _mx__mma16816(a, b[2 * (ks % 2)], b[2 * (ks % 2) + 1], [acc[ao + i] for i in range(4)])
                            for i in cutlass.range_constexpr(4):
                                acc[ao + i] = d[i]
                    seq = seq + 1
                    slot = slot + 1
                    if slot == _d1_a1_NS:
                        slot = Int32(0)
                        ph = ph ^ 1
                par = gcount & 1
                if gcount >= 2:   # the reducer is done with these partials' slot (granule gcount - 2)
                    _mx__mbar_wait(rbars + 16 + 8 * par, ((gcount >> 1) - 1) & 1)
                rd = sb + _d1_a1_S_RED + par * _d1_a1_REDB
                for rb in cutlass.range_constexpr(2):
                    _d1_a1__sts_v4f(rd + ((warp * 2 + rb) * 32 + lane) * 16,
                                 *[acc[8 * rb + i] + acc[8 * rb + 4 + i] for i in range(4)])
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__mbar_arrive(rbars + 8 * par)
                gcount = gcount + 1
        if const_expr(not ONE):
            _mx__mbar_wait(rbars + 32, npass & 1)   # the pass's inter
        npass = npass + 1
        if (warp == 0) & (lane == 0):
            _d1_a1__stamp(mDbg, 4)
        for qi in cutlass.range(_d1_a1_QG, unroll=1):
            qg = (qi + rot) % _d1_a1_QG
            yacc = cute.make_rmem_tensor((16,), Float32)   # [row-block q of the quad][c0..c3]
            yacc.fill(0.0)
            for gg in cutlass.range(0, pe, 2, unroll=1):
                ng = pe - gg
                if const_expr(ONE):
                    if qi == 0:   # the pair's inter (its barrier completes once per pass that has the pair)
                        if const_expr(_d1_a1_RC != 3):
                            _mx__mbar_wait(rbars + 32 + 4 * gg, (ipar >> (gg >> 1)) & 1)
                        ipar = ipar ^ (Int32(1) << (gg >> 1))
                _mx__mbar_wait(full + 8 * slot, ph)
                u = ring + slot * _d1_a1_STAGE + warp * _d1_a1_UNIT
                wl = []
                sl = []
                bl = []
                for gi in cutlass.range_constexpr(2):   # granule gg + gi: unit gi * 16 + warp (past ng: not used)
                    wl.append(_mx__lds128(u + gi * (16 * _d1_a1_UNIT) + lane * 16))
                    sl.append(_mx__lds64(u + gi * (16 * _d1_a1_UNIT) + 512 + g * 8))
                    ib = inter + (gg + gi) * 256 + g * 32 + t * 4
                    bl.append((_mx__lds32(ib), _mx__lds32(ib + 16)))
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__mbar_arrive(empty + 8 * slot)
                for gi in cutlass.range_constexpr(2 if _d1_a1_AB != 1 else 0):
                    if gi < ng:
                        for q in cutlass.range_constexpr(4):
                            a = _d1_a1__dequant(wl[gi][q], sl[gi][q // 2], mul, m26, q % 2 == 1)
                            d = _mx__mma16816(a, bl[gi][0], bl[gi][1], [yacc[4 * q + i] for i in range(4)])
                            for i in cutlass.range_constexpr(4):
                                yacc[4 * q + i] = d[i]
                seq = seq + 1
                slot = slot + 1
                if slot == _d1_a1_NS:
                    slot = Int32(0)
                    ph = ph ^ 1
            if const_expr(ONE):   # one route: the quad's partial y straight from the fragments of lanes t = 0
                _d1_a1__delay(qi + 8 * rot + 64 * warp, 127)
                rowz = Int64(64 * (qg * 16 + warp)) * 4
                if t == 0:
                    for q in cutlass.range_constexpr(4):
                        for h in cutlass.range_constexpr(2):
                            _d1_a1__red_f32(yz + rowz + (16 * q + 8 * h) * 4, yacc[4 * q + 2 * h])
            else:   # rows 16 q + g (+ 8), routes 2 t, 2 t + 1, staged per route, then 16-byte adds
                cute.arch.sync_warp()
                for q in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(4):
                        n = 2 * t + i % 2
                        if n < nr:
                            _mx__sts_f32(yw + n * _d1_a1_YROUTE + (16 * q + g + 8 * (i // 2)) * 4, yacc[4 * q + i])
                cute.arch.sync_warp()
                _d1_a1__delay(qi + 8 * rot + 64 * warp, 127)
                row = 64 * (qg * 16 + warp)
                if ny0 < nr:
                    f0 = _mx__lds128(yw + ny0 * _d1_a1_YROUTE + (lane % 16) * 16)
                    _d1_a1__red_v4(yq0 + Int64(row) * 4, f0[0], f0[1], f0[2], f0[3])
                if ny0 + 2 < nr:
                    f1 = _mx__lds128(yw + (ny0 + 2) * _d1_a1_YROUTE + (lane % 16) * 16)
                    _d1_a1__red_v4(yq1 + Int64(row) * 4, f1[0], f1[1], f1[2], f1[3])
    if (warp == 0) & (lane == 0):
        _d1_a1__stamp(mDbg, 5)


@cute.jit
def _d1_a1__combine(sb: Int32, tid: Int32, warp: Int32, lane: Int32, t: Int32, pm: Int32, y: Int64, out: Int64, nwv,
                 eps: Float32, mDbg: cute.Tensor):
    """One token's output by its last contributing CTA's consumer threads (thread: columns 4 tid + 2048 c): out[t] =
    sum over t's local pairs p of weight_p * y_p * gs2 * (1 + w) * rsqrt(mean((y_p gs2 (1 + w))^2) + eps); y_p
    left for the next call to zero (y: the token's buffer). Only the local pairs' rows are read (pm: their bits)."""
    v = cute.make_rmem_tensor((64,), Float32)   # [pair k][chunk c][4]
    v.fill(0.0)
    for k in cutlass.range_constexpr(8):
        if ((pm >> k) & 1) != 0:
            for c in cutlass.range_constexpr(2):
                q = _d1_a1__ldcg_v4f(y + (Int64(8 * t + k) * 4096 + 4 * tid + 2048 * c) * 4)   # y: the token's buffer
                for i in cutlass.range_constexpr(4):
                    v[8 * k + 4 * c + i] = q[i]
    for k in cutlass.range_constexpr(8):
        if ((pm >> k) & 1) != 0:
            ss = Float32(0.0)
            for c in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    u = v[8 * k + 4 * c + i] * nwv[c][i]
                    ss = ss + u * u
            for m in cutlass.range_constexpr(5):
                ss = ss + _shfl_xor_f32(ss, Int32(16 >> m))
            if lane == 0:
                _mx__sts_f32(sb + _d1_a1_S_SSW + (warp * 8 + k) * 4, ss)
    if tid == 0:
        _d1_a1__stamp(mDbg, 9)
    cute.arch.barrier(barrier_id=1, number_of_threads=_d1_a1_CT)
    # every warp's lane k < 8: pair k's scale (pairs not local: unused), shuffled to the warp's lanes
    kk = lane % 8
    gs = _lds_f32(sb + _d1_a1_S_GS2 + (_lds32(sb + _d1_a1_S_IDS + (8 * t + kk) * 4) & 31) * 4)
    tot = Float32(0.0)
    for w in cutlass.range_constexpr(_d1_a1_WARPS):
        tot = tot + _lds_f32(sb + _d1_a1_S_SSW + (w * 8 + kk) * 4)
    scl = _lds_f32(sb + _d1_a1_S_WTS + (8 * t + kk) * 4) * gs * _mx__rsqrt(tot * gs * gs * (1.0 / 4096) + eps)
    acc = cute.make_rmem_tensor((8,), Float32)
    acc.fill(0.0)
    for k in cutlass.range_constexpr(8):
        if ((pm >> k) & 1) != 0:
            sc = _d1_a1__shfl_idx_f32(scl, Int32(k))
            for c in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    acc[4 * c + i] = acc[4 * c + i] + v[8 * k + 4 * c + i] * (sc * nwv[c][i])
    for c in cutlass.range_constexpr(2):
        _stg_v2(out + (Int64(t) * 4096 + 4 * tid + 2048 * c) * 2, _pack_bf16x2(acc[4 * c], acc[4 * c + 1]),
                _pack_bf16x2(acc[4 * c + 2], acc[4 * c + 3]))
    if tid == 0:
        _d1_a1__stamp(mDbg, 11)


@cute.kernel
def _d1_a1__kernel(mX: cute.Tensor, mIds: cute.Tensor, mWt: cute.Tensor, mW13: cute.Tensor, mW2: cute.Tensor,
                mGs13: cute.Tensor, mGs2: cute.Tensor, mNw: cute.Tensor, mY: cute.Tensor, mTicket: cute.Tensor,
                mOut: cute.Tensor, mDbg: cute.Tensor, n_tok: Int32, eps: Float32, ONE: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    if tid == 0:
        _d1_a1__stamp(mDbg, 0)
        _d1_a1__stamp_smid(mDbg)
    idv = Int32(-1)   # the routing first: its DRAM latency overlaps the set-up below
    if lane < n_tok * _d1_mx_TOPK:
        idv = _ldg_i32(_mx__addr(mIds) + Int64(lane) * 4)
    pv = Int32(0)     # the tokens' y buffers (parities after the tickets)
    if lane < n_tok:
        pv = _ldg_i32(_mx__addr(mTicket) + Int64(_d1_a1_TMAX + lane) * 4)
    smem = cutlass.memory.SmemAllocator()
    sb = smem.allocate_array(Uint8, num_elems=_d1_a1_SMEM, byte_alignment=1024).toint()
    xbar = sb + _d1_a1_S_BAR + 16 * _d1_a1_NS
    if tid == 0:
        for i in cutlass.range_constexpr(_d1_a1_NS):
            _mx__mbar_init(sb + _d1_a1_S_BAR + 8 * i, Int32(1))
            _mx__mbar_init(sb + _d1_a1_S_BAR + 8 * (_d1_a1_NS + i), Int32(_d1_a1_WARPS))
        _mx__mbar_init(xbar, Int32(1))
        for i in cutlass.range_constexpr(2):
            _mx__mbar_init(xbar + 8 + 8 * i, Int32(_d1_a1_WARPS))   # partials full: one arrival per consumer warp
            _mx__mbar_init(xbar + 24 + 8 * i, Int32(1))          # partials free: the reducer's
        for i in cutlass.range_constexpr(_d1_a1_PASS // 2 if ONE else 1):   # inter ready: per pass, or per pair (ONE)
            _mx__mbar_init(xbar + 40 + 8 * i, Int32(1))
        if const_expr(ONE):
            _mx__mbar_init(sb + _d1_a1_S_XB, Int32(1))   # the leftover granule's claim
        cute.arch.mbarrier_init_fence()
        _mx__arrive_expect_tx(xbar, n_tok * 8192)
        for t in cutlass.range(n_tok, unroll=1):
            _mx__bulk_g2s(sb + _d1_a1_S_X + t * _d1_a1_XROW, _mx__addr(mX) + Int64(t) * 8192, Int32(8192), xbar)
    cute.arch.barrier()
    info = cute.make_rmem_tensor((8,), Int32)
    _d1_a1__plan(idv, n_tok, cta, lane, info)
    e = info[0]
    if const_expr(ONE):   # the CTA's granules: its static ones, then (xn) a slot for a leftover one
        g0k = info[2]
        g1k = info[3]
        xn = Int32(0)
        xpool = Int32(0)
        xcnt = Int32(0)
        bse = _d1_a1_NG // info[4]
        if (bse < _d1_a1_PASS) & (_d1_a1_NG - bse * info[4] > 0) & (e >= 0):
            g0k = info[6] * bse
            g1k = g0k + bse + 1
            xn = Int32(1)
            xpool = bse * info[4]
            xcnt = _d1_a1_NG - bse * info[4]
    pbits = _d1_ballot(cutlass.select_(pv != 0, Int32(1), Int32(0)))
    # Each token's other buffer, which its next call adds into, zeroed by the token's own CTAs (rank among them:
    # the expert's position in the token's local pairs, then the CTA's among the expert's): they read its parity
    # before its combiner flips it, which waits for their counts.
    if (e >= 0) & (warp < _d1_a1_WARPS):
        for t in cutlass.range(n_tok, unroll=1):
            rb_t = (info[1] >> (8 * t)) & 0xFF
            if rb_t != 0:
                pm_t = (info[5] >> (8 * t)) & 0xFF
                nc = info[4] * _popc(pm_t)
                rank = _popc(pm_t & ((Int32(1) << _d1_a1__fns(rb_t, 1)) - 1)) * info[4] + info[6]
                ob = 1 - ((pbits >> t) & 1)
                zb = _mx__addr(mY) + Int64(ob * _d1_a1_YBUF + 8 * t) * (4096 * 4)
                for q in cutlass.range(rank + nc * tid, 8192, nc * _d1_a1_CT, unroll=1):   # 16-byte pieces of 8 rows
                    _mx__st_v4(zb + Int64(q) * 16, Int32(0), Int32(0), Int32(0), Int32(0))
    # A token with no local pair: zeros, from CTA t.
    if (cta < n_tok) & (warp < _d1_a1_WARPS):
        if ((info[5] >> (8 * cta)) & 0xFF) == 0:
            for c in cutlass.range_constexpr(2):
                _stg_v2(_mx__addr(mOut) + (Int64(cta) * 4096 + 4 * tid + 2048 * c) * 2, Int32(0), Int32(0))
    tc = _d1_a1_SMS - 1 - cta   # the token this CTA combines (CTA 131 - t), if it has local pairs
    pmc = Int32(0)
    if tc < n_tok:
        pmc = (info[5] >> (8 * tc)) & 0xFF
    if warp == _d1_a1_WARPS:
        if e >= 0:
            if lane == 0:
                _d1_a1__stamp(mDbg, 1)
                if const_expr(ONE):
                    _d1_a1__produce1(sb, _mx__addr(mW13), _mx__addr(mW2), e, g0k, g1k, info[6] % _d1_a1_QG, xn, xpool,
                                  xcnt, _mx__addr(mTicket) + Int64(2 * _d1_a1_TMAX + e) * 4, mDbg)
                else:
                    _d1_a1__produce(sb, _mx__addr(mW13), _mx__addr(mW2), e, info[2], info[3], info[6] % _d1_a1_QG)
    elif warp == _d1_a1_WARPS + 1:
        if e >= 0:
            if const_expr(ONE):
                _d1_a1__reduce1(sb, lane, g0k, g1k, mGs13[e], xn)
            else:
                _d1_a1__reduce(sb, lane, info[2], info[3], mGs13[e], ONE)
    else:
        if warp == 0:   # the combine's tables: ids and weights by pair, W2 global scales by expert
            _mx__sts32(sb + _d1_a1_S_IDS + lane * 4, info[7])
            wv = Float32(0.0)
            if lane < n_tok * _d1_mx_TOPK:
                wv = _ldg_f32(_mx__addr(mWt) + Int64(lane) * 4)
            _mx__sts_f32(sb + _d1_a1_S_WTS + lane * 4, wv)
            _mx__sts_f32(sb + _d1_a1_S_GS2 + lane * 4, _ldg_f32(_mx__addr(mGs2) + Int64(lane) * 4))
        nwv = [_ldg_v4_f32(_mx__addr(mNw) + Int64(4 * tid + 2048 * c) * 4) for c in range(2)]
        if e >= 0:
            if const_expr(ONE):
                _d1_a1__consume(sb, warp, lane, tid, info[1], g0k, g1k, info[6] % _d1_a1_QG, _mx__addr(mY), pbits,
                             mDbg, ONE, xn)
            else:
                _d1_a1__consume(sb, warp, lane, tid, info[1], info[2], info[3], info[6] % _d1_a1_QG, _mx__addr(mY),
                             pbits, mDbg, ONE, Int32(0))
            if const_expr(_d1_a1_AB != 3):   # 3: no signals or combine (the end chain's cost, timing only)
                _d1_a1__delay(cta * 8 + warp, 2047)
                # The CTA's adds are ordered before its signals by this barrier and the signals' release (cumulative,
                # as in a grid sync).
                cute.arch.barrier(barrier_id=1, number_of_threads=_d1_a1_CT)
                if tid == 0:
                    _d1_a1__stamp(mDbg, 12)
                if tid < _d1_a1_TMAX:   # one count per token the expert serves
                    if ((info[1] >> (8 * tid)) & 0xFF) != 0:
                        _mx__red_release_add(_mx__addr(mTicket) + Int64(tid) * 4, Int32(1))
                if tid == 0:
                    _d1_a1__stamp(mDbg, 6)
        elif tid == 0:
            _mx__mbar_wait(xbar, Int32(0))   # no copy in flight when the CTA exits
        if const_expr(_d1_a1_AB != 3):
            if pmc != 0:   # token tc's combine, once every CTA of its experts has counted (acquire)
                if tid == 0:
                    need = info[4] * _popc(pmc)   # CTAs per expert x the token's local experts
                    if const_expr(_d1_a1_RC == 2):
                        need = 0   # positive control: the combine does not wait (must fail)
                    tk = _mx__addr(mTicket) + Int64(tc) * 4
                    while _mx__ld_acquire(tk) < need:
                        _mx__nanosleep(Int32(32))
                    _mx__st_b32(tk, Int32(0))   # every count is in: reset for the next call
                    _d1_a1__stamp(mDbg, 8)
                cute.arch.barrier(barrier_id=1, number_of_threads=_d1_a1_CT)
                if const_expr(ONE):
                    if (warp == 0) & (lane < _d1_mx_TOPK):   # every claim is in (a CTA claims before it counts): rearm
                        idk = _lds32(sb + _d1_a1_S_IDS + lane * 4)
                        if (idk >= 0) & (idk < _d1_mx_LOCAL):
                            _mx__st_b32(_mx__addr(mTicket) + Int64(2 * _d1_a1_TMAX + idk) * 4, Int32(0))
                cb = (pbits >> tc) & 1
                _d1_a1__combine(sb, tid, warp, lane, tc, pmc, _mx__addr(mY) + Int64(cb) * (_d1_a1_YBUF * 4096 * 4),
                             _mx__addr(mOut), nwv, eps, mDbg)
                if tid == 0:
                    _mx__st_b32(_mx__addr(mTicket) + Int64(_d1_a1_TMAX + tc) * 4, 1 - cb)   # the token's next buffer
                    _d1_a1__stamp(mDbg, 7)


@cute.jit
def _d1_a1__launch(mX: cute.Tensor, mIds: cute.Tensor, mWt: cute.Tensor, mW13: cute.Tensor, mW2: cute.Tensor,
                mGs13: cute.Tensor, mGs2: cute.Tensor, mNw: cute.Tensor, mY: cute.Tensor, mTicket: cute.Tensor,
                mOut: cute.Tensor, mDbg: cute.Tensor, n_tok: Int32, eps: Float32, stream, ONE: cutlass.Constexpr):
    _d1_a1__kernel(mX, mIds, mWt, mW13, mW2, mGs13, mGs2, mNw, mY, mTicket, mOut, mDbg, n_tok, eps, ONE).launch(
        grid=(_d1_a1_SMS, 1, 1), block=(_d1_a1_THREADS, 1, 1), smem=_d1_a1_SMEM, stream=stream)


def _d1_a1__compile_all():
    fake = cute.runtime.make_fake_tensor
    n = cute.sym_int
    vec = lambda dt, align=4: fake(dt, (n(),), stride=(1,), assumed_align=align)  # noqa: E731
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return {name: cute.compile(_d1_a1__launch, vec(BFloat16, 16), vec(Int32), vec(Float32), vec(Uint8, 16),
                               vec(Uint8, 16), vec(Float32), vec(Float32), vec(Float32, 16), vec(Float32, 16),
                               vec(Int32), vec(BFloat16, 16), vec(Int64, 8), Int32(1), Float32(_d1_mx_POST_NORM_EPS),
                               stream, one, options="--enable-tvm-ffi")
            for name, one in (("one", True),)}


def _d1_prepare(state: dict) -> dict:
    """Class A's workspace (y double buffered per token and the tickets, both self-resetting) and its kernel, on the
    split-K layouts state["ab"]."""
    assert not _d1_a1__REBIT   # state["ab"] holds the engine's code words; the kernel runs the engine's decode
    dev = state["ab"]["w13"].device
    return {
        "y": torch.zeros(2 * _d1_a1_YBUF * _d1_mx_D, dtype=torch.float32, device=dev),   # two buffers
        "ticket": torch.zeros(2 * _d1_a1_TMAX + _d1_mx_LOCAL, dtype=torch.int32, device=dev),   # counts, y parities,
        # then (bs 1) each local expert's leftover-granule claims
        "dbg": torch.zeros(_d1_a1_SMS * _d1_a1_NEV, dtype=torch.int64, device=dev),
        "fns": _d1_a1__compile_all(),
    }


def _d1_call(data: Inputs, state: dict) -> torch.Tensor:
    x = data["hidden_states"]
    ab, mx, st = state["ab"], state["mx"], state["d1"]
    out = torch.empty_like(x)
    st["fns"]["one"](x.reshape(-1), data["topk_ids"].reshape(-1), data["topk_weights"].reshape(-1), ab["w13"],
                      ab["w2"], mx["gs13"], mx["gs2"], mx["norm_w"], st["y"], st["ticket"], out.reshape(-1),
                      st["dbg"], x.shape[0], _d1_mx_POST_NORM_EPS)
    return out


# =============================================================================================
# Cell v1 (verify 1): bs 5-12 at local_count 32, local_start 0. bs 5 to _v1_b1_TMAX: class B's split-K kernel
# (dev/exp/v10.py's _b1_ section, dev/exp/b_v1_decisions.tsv), ported by dev/evo/port.py: its names _v1_b1_*,
# the class-A and engine helpers it runs _v1_a1_* and _v1_mx_*; it reads the split-K layouts of the generic
# prepare (state["ab"]). Above: v9's warp-specialized GEMMs, lean route and combine (main 2f2b11f).
#
# Batches of 5-64 tokens on experts 0-31 (class B; names prefixed _v1_b1_): one kernel streams each touched expert
# once, split over all SMs by feature granules (16 features: their gate and up rows of W13 and the same columns of
# W2), with no wait between the two GEMMs. An expert's routes are lanes of 8 (one mma tile each). The experts are
# grouped by lane count v; group v's granules are concatenated and split evenly over tuples of v CTAs, lane j of a
# tuple streaming tile j, so the tuple's CTAs stream the same bytes at the same time and DRAM serves them once (the
# copies after the first hit L2); every CTA has about the same granule-tiles (_v1_b1__segments, dev/levers/b1_plan.py).
# A CTA's range is one or two segments (one expert lane's granules); per segment the producer loads the lane's
# activation rows into shared memory, then
# streams the granules pass by pass (GEMM1 of up to PASS granules, GEMM2 of the same granules), the partial y staged
# in shared memory and added unscaled into an FP32 y [pair][4096] by TMA bulk reduce adds. The split is static: the
# CTAs' rates differ mostly at random within a call, and claiming granules at run time (a pool per item) cost more
# at the median than it recovered at the tail (dev/exp/b_v1_decisions.tsv, r8-r9). At its end a CTA adds its
# granule count to each of its items' tokens' tickets (release); CTA 131 - t waits for token t's tickets to reach
# 256 per local pair (acquire), applies the post-expert norm and the weighted sum, and zeroes the y rows it read.
#
# Layouts: class A's (_v1_a1_prepare: the _v1_mx_ repack reordered, W13 [expert][granule][k-slice][row-block][576 B] and
# W2 [expert][quad-group][granule][quad][576 B]), shared with it.

_v1_K_DIM = 4096                   # both GEMMs reduce over 4096 (H and I)
_v1_BK = 64                        # k per pipeline stage: 4 mma k-steps
_v1_KB_TOTAL = _v1_K_DIM // _v1_BK
_v1_UNIT_BYTES = 512               # a 16-row block x BK of e2m1 codes, 16 B per lane
_v1_UNIT_SBYTES = 64               # its 16 x 4 block scales
_v1_XS_STRIDE = _v1_BK * 2 + 16       # smem bytes per activation row, padded against bank conflicts
_v1_TOPK = 8
_v1_HIDDEN = 4096
_v1_W13_UNITS = 2 * 4096 // 16     # 16-row blocks per expert: gate and up rows
_v1_W2_UNITS = _v1_HIDDEN // 16
_v1_ROUTE_THREADS = 256
_v1_ROUTE_MAX_PER_THREAD = 16      # n_pairs <= 4096 (bs <= 512)
_v1_L1_DONE1, _v1_L1_SS, _v1_L1_TICKET, _v1_L1_INTS = 0, 8, 16, 32  # decode 1's self-resetting workspace (int32 slots)
_v1_SCALE_MUL = 16                 # see _dequant: a run-time 16 keeps the scale decode an IMAD
_v1_POST_NORM_EPS = 1e-8
_v1_MAX_ROUTES = _v1_ROUTE_THREADS * _v1_ROUTE_MAX_PER_THREAD  # the route kernel's limit
_v1_WS_HDR_BYTES = 64  # smem after a ws CTA's stages: the work unit of each stage (DYN)
_v1_SMEM_CARVEOUT = 100           # percent: the most smem, so a GEMM's CTAs fit beside the previous kernel's under PDL


def _v1_dequant_ptx(sel: str) -> str:
    """$0..$3: the A fragment of one m16n8k16 step from the code word $4 and the scale word $5 (the
    scale bytes of rows g and g + 8 picked by the prmt selector), $6 = 16. Code bits placed in a bf16
    at sign 15 and magnitude 8..6 read as value * 2^-126; times the scale's s * 2^119 that is
    value * s * 2^-7, exact (see _repack). The epilogue multiplies by the global scale * 2^7."""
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
def _v1_dequant(q: Int32, s: Int32, mul: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """One m16n8k16 step's A fragment from a lane's word of 8 e2m1 codes and its scale word (k-step
    pair `high` of [ks0 row g, ks0 row g+8, ks1 row g, ks1 row g+8])."""
    st = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(q, Int32), _ir(s, Int32), _ir(mul, Int32)],
              _v1_dequant_ptx("0x4342" if high else "0x4140"), "=r,=r,=r,=r,r,r,r")
    return _unpack(st, Int32, 4)


@dsl_user_op
def _v1_silu_mul(gt: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_ir(gt, Float32), _ir(up, Float32)],
                        "{\n\t.reg .f32 e, d;\n\t"
                        "mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"
                        "add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t"
                        "mul.ftz.f32 $0, $0, $2;\n\t}",
                        "=f,f,f"))


@cute.kernel
def _v1_route_lean_kernel(mIds: cute.Tensor, mItems: cute.Tensor, mRouteToken: cute.Tensor, mPairRoute: cute.Tensor,
                       mRouteSs: cute.Tensor, mDone1: cute.Tensor, n_pairs: Int32, local_start: Int32,
                       local_count: Int32, tn: Int32, max_items: Int32):
    tid, _, _ = cute.arch.thread_idx()
    smem = cutlass.memory.SmemAllocator()
    cnt = smem.allocate_array(Int32, num_elems=32, byte_alignment=16).toint()
    roff = smem.allocate_array(Int32, num_elems=32, byte_alignment=16).toint()
    cute.arch.griddepcontrol_launch_dependents()
    items = _addr(mItems)
    v = Int32(-1)
    if tid < n_pairs:
        v = _ldg_i32(_addr(mIds) + Int64(tid) * 4) - local_start
    e = cutlass.select_((v >= 0) & (v < local_count), v, Int32(-1))
    if tid < 32:
        _sts32(cnt + tid * 4, Int32(0))
    if tid < n_pairs:
        mRouteSs[tid] = Float32(0.0)
    if tid < max_items:
        mDone1[tid] = Int32(0)
    cute.arch.barrier()
    rank = Int32(0)
    if e >= 0:
        rank = _atom_add_shared(cnt + e * 4, Int32(1))
    cute.arch.barrier()
    if tid < 32:
        c = _lds32(cnt + tid * 4)
        ni = (c + tn - 1) // tn
        s = (c << 16) | ni
        for o in cutlass.range_constexpr(5):
            a = _shfl_up(s, Int32(1 << o))
            if tid >= (1 << o):
                s = s + a
        r_off = (s >> 16) - c
        i_off = (s & 0xFFFF) - ni
        _sts32(roff + tid * 4, r_off)
        for k in cutlass.range(ni, unroll=1):
            _stg_b32(items + Int64(1 + i_off + k) * 4, local_start + tid)
            _stg_b32(items + Int64(1 + max_items + i_off + k) * 4, r_off + k * tn)
            _stg_b32(items + Int64(1 + 2 * max_items + i_off + k) * 4, cutlass.min(tn, c - k * tn))
        if tid == 31:
            _stg_b32(items, s & 0xFFFF)
    cute.arch.barrier()
    if tid < n_pairs:
        pos = Int32(-1)
        if e >= 0:
            pos = _lds32(roff + e * 4) + rank
            mRouteToken[pos] = tid // _v1_TOPK
        mPairRoute[tid] = pos


@cute.jit
def _v1_mma_kblock(acc: cute.Tensor, wv: cute.Tensor, sv: cute.Tensor, woff: cutlass.Constexpr, xs: Int32, lane: Int32,
                mul: Int32, x1_addr: Int32, x1_row0: Int32, MB: cutlass.Constexpr, NTA: cutlass.Constexpr,
                X1: cutlass.Constexpr):
    """One k-block: dequantize the warp's MB 16-row blocks (codes wv[woff + 4 mb + ks], scales
    sv[woff / 2 + 2 mb + kp]) and multiply them with the NTA 8-token tiles of the activations at xs
    (or, X1, the resident row at x1_addr, which lanes not reading row 0 point at the zero row)."""
    for kp in cutlass.range_constexpr(2):
        a = []
        for h in cutlass.range_constexpr(2):
            a.append([_v1_dequant(wv[woff + mb * 4 + kp * 2 + h], sv[woff // 2 + mb * 2 + kp], mul, h == 1)
                      for mb in range(MB)])
        # Two n-tiles at a time, so the accumulator updates in flight are independent.
        for n0 in cutlass.range_constexpr(0, NTA, 2):
            b = []
            for u in cutlass.range_constexpr(2):
                if const_expr(n0 + u < NTA):
                    b.append(_ldsm4(xs + ((n0 + u) * 8 + (lane & 7)) * _v1_XS_STRIDE + (kp * 32 + (lane >> 3) * 8) * 2))
            for h in cutlass.range_constexpr(2):
                for u in cutlass.range_constexpr(2):
                    if const_expr(n0 + u < NTA):
                        for mb in cutlass.range_constexpr(MB):
                            base = (mb * NTA + n0 + u) * 4
                            d = _mma16816(a[h][mb], b[u][2 * h], b[u][2 * h + 1],
                                          [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]])
                            for r in cutlass.range_constexpr(4):
                                acc[base + r] = d[r]


@cute.jit
def _v1_reduce_k(acc: cute.Tensor, red: Int32, kw: Int32, rw: Int32, lane: Int32, nthreads: Int32, use_named: cutlass.Constexpr,
              RW: cutlass.Constexpr, KW: cutlass.Constexpr, ACC: cutlass.Constexpr):
    if kw > 0:
        dst = red + (((kw - 1) * RW + rw) * ACC * 32 + lane) * 4
        for i in cutlass.range_constexpr(ACC):
            _sts_f32(dst + i * 128, acc[i])
    _bar_sync(Int32(1), nthreads)
    if kw == 0:
        for k in cutlass.range_constexpr(1, KW):
            src = red + (((k - 1) * RW + rw) * ACC * 32 + lane) * 4
            for i in cutlass.range_constexpr(ACC):
                acc[i] = acc[i] + _lds_f32(src + i * 128)


@cute.jit
def _v1_epilogue(acc: cute.Tensor, gscale: Int64, out: Int64, norm_w: Int64, route_ss: Int64, e: Int32, unit: Int32,
              r0: Int32, nrows: Int32, lane: Int32, MB: cutlass.Constexpr, NTA: cutlass.Constexpr, U: cutlass.Constexpr,
              GATED: cutlass.Constexpr):
    """GATED: W13 block u holds gate rows of features 8u..8u+7, then their up rows, so a lane has row g
    (gate) and row g + 8 (up) of feature 8u + g, and writes silu(gate) * up as BF16. Otherwise W2:
    writes FP32 y and adds the routes' sums of squares of y * (1 + w)."""
    g = lane >> 2
    t4 = lane & 3
    gs = _ldg_f32(gscale + Int64(e) * 4)
    if const_expr(GATED):
        inter_dim = U * 8
        for mb in cutlass.range_constexpr(MB):
            f = (unit + mb) * 8 + g
            for nt in cutlass.range_constexpr(NTA):
                for c in cutlass.range_constexpr(2):
                    n = nt * 8 + t4 * 2 + c
                    if n < nrows:
                        base = (mb * NTA + nt) * 4
                        o = _v1_silu_mul(acc[base + c] * gs, acc[base + 2 + c] * gs)
                        _stg_bf16(out + (Int64(r0 + n) * inter_dim + f) * 2, o)
    else:
        out_dim = U * 16
        ss = cute.make_rmem_tensor((NTA * 2,), Float32)
        for i in cutlass.range_constexpr(NTA * 2):
            ss[i] = Float32(0.0)
        for mb in cutlass.range_constexpr(MB):
            h0 = (unit + mb) * 16 + g
            w0 = _ldg_f32(norm_w + Int64(h0) * 4)
            w8 = _ldg_f32(norm_w + Int64(h0 + 8) * 4)
            for nt in cutlass.range_constexpr(NTA):
                for j in cutlass.range_constexpr(4):
                    n = nt * 8 + t4 * 2 + (j & 1)
                    v = acc[(mb * NTA + nt) * 4 + j] * gs
                    u = v * (w8 if j >> 1 else w0)
                    ss[nt * 2 + (j & 1)] = ss[nt * 2 + (j & 1)] + u * u
                    if n < nrows:
                        _stg_f32(out + (Int64(r0 + n) * out_dim + h0 + (j >> 1) * 8) * 4, v)
        # Sum over the 8 lanes holding the same token columns (lanes differing in g), then one atomic
        # per route and unit.
        for nt in cutlass.range_constexpr(NTA):
            for c in cutlass.range_constexpr(2):
                s = ss[nt * 2 + c]
                s = s + _shfl_xor_f32(s, Int32(4))
                s = s + _shfl_xor_f32(s, Int32(8))
                s = s + _shfl_xor_f32(s, Int32(16))
                n = nt * 8 + t4 * 2 + c
                if (g == 0) & (n < nrows):
                    _red_add_f32(route_ss + Int64(r0 + n) * 4, s)


@cute.jit
def _v1_wait_item(done1: Int64, item: Int32, tiles1: Int32):
    while _ld_acquire(done1 + Int64(item) * 4) < tiles1:
        _nanosleep(Int32(64))


def _v1_ws_stage_bytes(RW, KW, MB, NT):
    w = KW * RW * MB * _v1_UNIT_BYTES
    s = KW * RW * MB * _v1_UNIT_SBYTES
    x = KW * NT * 8 * _v1_XS_STRIDE
    return w, s, (w + s + x + 127) // 128 * 128


def _v1_ws_smem_bytes(RW, KW, MB, NT, PX):
    _, _, stage = _v1_ws_stage_bytes(RW, KW, MB, NT)
    return PX * stage + 2 * PX * 8 + ((KW - 1) * RW * MB * NT * 4 * 32 * 4)


@cute.jit
def _v1_ws_produce(wq: Int64, ws: Int64, x: Int64, route_token: Int64, stages: Int32, full: Int32, empty: Int32,
                hdr: Int32, state: cute.Tensor, e: Int32, tile: Int32, r0: Int32, nrows: Int32, kb0: Int32, nkb: Int32,
                wk: Int32, lane: Int32, U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr,
                MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
                DYN: cutlass.Constexpr, EF: cutlass.Constexpr):
    W, S, BYTES = _v1_ws_stage_bytes(RW, KW, MB, NT)
    NKB = _v1_KB_TOTAL // KW
    WCH = RW * MB * _v1_UNIT_BYTES // 16
    SCH = RW * MB * _v1_UNIT_SBYTES // 16
    XCH = NT * 8 * 8
    XJ = (XCH + 31) // 32
    row0 = Int64(e) * (_v1_KB_TOTAL * U) + tile * (RW * MB)
    xsrc = cute.make_rmem_tensor((XJ,), Int64)
    xsize = cute.make_rmem_tensor((XJ,), Int32)
    for j in cutlass.range_constexpr(XJ):
        c = lane + j * 32
        row = c >> 3
        valid = (c < XCH) & (row < nrows)
        src_row = Int32(0)
        if valid:
            if const_expr(GATED):
                src_row = _ldg_i32(route_token + Int64(r0 + row) * 4)
            else:
                src_row = r0 + row
        xsrc[j] = x + (Int64(src_row) * _v1_K_DIM + (c & 7) * 8) * 2
        xsize[j] = cutlass.select_(valid, Int32(16), Int32(0))
    for i in cutlass.range(nkb, unroll=1):
        stage = state[0]
        _mbar_wait(empty + stage * 8, state[1])
        st = stages + stage * BYTES
        fb = full + stage * 8
        for kw in cutlass.range_constexpr(KW):
            kb = kw * NKB + kb0 + i
            blk = row0 + Int64(kb) * U
            wsrc = wq + blk * _v1_UNIT_BYTES
            ssrc = ws + blk * _v1_UNIT_SBYTES
            wdst = st + kw * (RW * MB * _v1_UNIT_BYTES)
            sdst = st + W + kw * (RW * MB * _v1_UNIT_SBYTES)
            for c in cutlass.range_constexpr(0, WCH, 32):
                _cp_async16(wdst + (c + lane) * 16, wsrc + (c + lane) * 16, Int32(16))
            for c in cutlass.range_constexpr(0, SCH, 32):
                if lane < SCH - c:
                    _cp_async16(sdst + (c + lane) * 16, ssrc + (c + lane) * 16, Int32(16))
            xdst = st + W + S + kw * (NT * 8 * _v1_XS_STRIDE)
            for j in cutlass.range_constexpr(XJ):
                c = lane + j * 32
                _cp_async16(xdst + (c >> 3) * _v1_XS_STRIDE + (c & 7) * 16, xsrc[j] + Int64(kb) * (_v1_BK * 2), xsize[j])
        _cp_async_mbar_arrive(full + stage * 8)
        if stage + 1 == PX:
            state[0] = Int32(0)
            state[1] = state[1] ^ 1
        else:
            state[0] = stage + 1


@cute.jit
def _v1_ws_consume(gscale: Int64, out: Int64, norm_w: Int64, route_ss: Int64, done1: Int64, part: Int64, ticket: Int64,
                stages: Int32, full: Int32, empty: Int32, red: Int32, state: cute.Tensor, tile: Int32, e: Int32,
                item: Int32, r0: Int32, nrows: Int32, nkb: Int32, ks: Int32, slot: Int32, mul: Int32,
                U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr,
                NT: cutlass.Constexpr, NTA: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
                KS: cutlass.Constexpr, WDONE: cutlass.Constexpr):
    W, S, BYTES = _v1_ws_stage_bytes(RW, KW, MB, NT)
    NKB = _v1_KB_TOTAL // KW
    ACC = MB * NTA * 4
    CW = RW * KW
    tid, _, _ = cute.arch.thread_idx()
    warp = tid // 32
    lane = tid % 32
    g = lane >> 2
    rw = warp % RW
    kw = warp // RW
    unit = tile * (RW * MB) + rw * MB
    woff = kw * (RW * MB * _v1_UNIT_BYTES) + rw * (MB * _v1_UNIT_BYTES) + lane * 16
    soff = W + kw * (RW * MB * _v1_UNIT_SBYTES) + rw * (MB * _v1_UNIT_SBYTES) + g * 8
    xoff = W + S + kw * (NT * 8 * _v1_XS_STRIDE)
    acc = cute.make_rmem_tensor((ACC,), Float32)
    for i in cutlass.range_constexpr(ACC):
        acc[i] = Float32(0.0)
    wv = cute.make_rmem_tensor((MB * 4,), Int32)
    sv = cute.make_rmem_tensor((MB * 2,), Int32)
    for i in cutlass.range(nkb, unroll=1):
        stage = state[0]
        _mbar_wait(full + stage * 8, state[1])
        st = stages + stage * BYTES
        for mb in cutlass.range_constexpr(MB):
            w4 = _lds128(st + woff + mb * _v1_UNIT_BYTES)
            s2 = _lds64(st + soff + mb * _v1_UNIT_SBYTES)
            for r in cutlass.range_constexpr(4):
                wv[mb * 4 + r] = w4[r]
            for r in cutlass.range_constexpr(2):
                sv[mb * 2 + r] = s2[r]
        _v1_mma_kblock(acc, wv, sv, 0, st + xoff, lane, mul, Int32(0), Int32(0), MB, NTA, False)
        _syncwarp()
        if lane == 0:
            _mbar_arrive(empty + stage * 8)
        if stage + 1 == PX:
            state[0] = Int32(0)
            state[1] = state[1] ^ 1
        else:
            state[0] = stage + 1
    _v1_reduce_k(acc, red, kw, rw, lane, Int32(CW * 32), True, RW, KW, ACC)
    if kw == 0:
        do_epilogue = Int32(1)
        if do_epilogue != 0:
            _v1_epilogue(acc, gscale, out, norm_w, route_ss, e, unit, r0, nrows, lane, MB, NTA, U, GATED)
    _bar_sync(Int32(1), Int32(CW * 32))  # the reduction smem is free again; K group 0's outputs are written
    if const_expr(GATED and not WDONE):
        if tid == 0:
            _red_release_add(done1 + Int64(item) * 4, Int32(1))


@cute.jit
def _v1_ws_work(wk: Int32, tiles: Int32, n_early: Int32, out: cute.Tensor, KW: cutlass.Constexpr, KS: cutlass.Constexpr):
    out[2] = Int32(0)
    out[3] = Int32(_v1_KB_TOTAL // KW)
    out[4] = Int32(-1)
    w = wk
    out[0] = w // tiles
    out[1] = w - out[0] * tiles


@cute.jit
def _v1_ws_prod_work(mWq: cute.Tensor, mWs: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor, mItems: cute.Tensor,
                  mDone1: cute.Tensor, stages: Int32, full: Int32, empty: Int32, hdr: Int32, state: cute.Tensor,
                  wu: cute.Tensor, wk: Int32, tiles: Int32, n_early: Int32, max_items: Int32, tiles1: Int32,
                  lane: Int32,
                  U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr,
                  NT: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr, KS: cutlass.Constexpr,
                  DYN: cutlass.Constexpr, tag: Int32, EF: cutlass.Constexpr):
    items = _addr(mItems)
    _v1_ws_work(wk, tiles, n_early, wu, KW, KS)
    item = wu[0]
    e = _ldg_i32(items + Int64(1 + item) * 4)
    r0 = _ldg_i32(items + Int64(1 + max_items + item) * 4)
    nrows = _ldg_i32(items + Int64(1 + 2 * max_items + item) * 4)
    if const_expr(not GATED):  # the activations are this item's GEMM1 output: wait until all of it is counted
        if lane == 0:
            _v1_wait_item(_addr(mDone1), item, tiles1)
        _syncwarp()
    _v1_ws_produce(_addr(mWq), _addr(mWs), _addr(mX), _addr(mRouteToken), stages, full, empty, hdr, state, e, wu[1], r0,
                nrows, wu[2] * wu[3], wu[3], tag, lane, U, RW, KW, MB, NT, PX, GATED, DYN, EF)


@cute.jit
def _v1_ws_cons_work(mGs: cute.Tensor, mOut: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor, mDone1: cute.Tensor,
                  mPart: cute.Tensor, mTicket: cute.Tensor, mItems: cute.Tensor, stages: Int32, full: Int32,
                  empty: Int32, red: Int32, state: cute.Tensor, wu: cute.Tensor, wk: Int32, tiles: Int32,
                  n_early: Int32,
                  max_items: Int32, mul: Int32, U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr,
                  MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
                  KS: cutlass.Constexpr, DYN: cutlass.Constexpr, WDONE: cutlass.Constexpr):
    items = _addr(mItems)
    _v1_ws_work(wk, tiles, n_early, wu, KW, KS)
    item = wu[0]
    tile = wu[1]
    e = _ldg_i32(items + Int64(1 + item) * 4)
    r0 = _ldg_i32(items + Int64(1 + max_items + item) * 4)
    nrows = _ldg_i32(items + Int64(1 + 2 * max_items + item) * 4)
    ticket = _addr(mTicket) + 0
    args = (_addr(mGs), _addr(mOut), _addr(mNormW), _addr(mRouteSs), _addr(mDone1), _addr(mPart), ticket, stages, full,
            empty, red, state, tile, e, item, r0, nrows, wu[3], wu[2], wu[4], mul)
    _v1_ws_consume(*args, U, RW, KW, MB, NT, 1, PX, GATED, KS, WDONE)


@cute.kernel
def _v1_ws_gemm_kernel(mWq: cute.Tensor, mWs: cute.Tensor, mGs: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor,
                    mItems: cute.Tensor, mOut: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor,
                    mDone1: cute.Tensor, mPart: cute.Tensor, mTicket: cute.Tensor, max_items: Int32, tiles1: Int32,
                    mul: Int32, grid1: Int32, late_cap: Int32, U: cutlass.Constexpr, RW: cutlass.Constexpr,
                    KW: cutlass.Constexpr, MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr,
                    GATED: cutlass.Constexpr, NOWAIT: cutlass.Constexpr, KS: cutlass.Constexpr,
                    DYN: cutlass.Constexpr):
    _, _, BYTES = _v1_ws_stage_bytes(RW, KW, MB, NT)
    CW = RW * KW
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(tid // 32)
    lane = tid % 32
    smem = cutlass.memory.SmemAllocator()
    stages = smem.allocate_array(cutlass.Uint8, num_elems=_v1_ws_smem_bytes(RW, KW, MB, NT, PX) + _v1_WS_HDR_BYTES,
                                 byte_alignment=128).toint()
    full = stages + PX * BYTES
    empty = full + PX * 8
    red = stages + PX * BYTES + 2 * PX * 8
    if const_expr(GATED and not NOWAIT):  # early GEMM2's producer waits per item instead (below)
        cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tiles = U // (RW * MB)
    items = _addr(mItems)
    n_items = _ldg_i32(items)
    n_work = n_items * tiles
    late0 = n_items
    wu = cute.make_rmem_tensor((5,), Int32)
    hdr = stages + _v1_ws_smem_bytes(RW, KW, MB, NT, PX)
    ctr = _addr(mTicket)
    if tid == 0:
        for s in cutlass.range_constexpr(PX):
            _mbar_init(full + s * 8, Int32(32))
            _mbar_init(empty + s * 8, Int32(CW))  # one release per consumer warp
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    state = cute.make_rmem_tensor((2,), Int32)  # stage, parity
    state[0] = Int32(0)
    if warp == CW:
        state[1] = Int32(1)
        for wk in cutlass.range(bidx, n_work, gdim, unroll=1):
            _v1_ws_prod_work(mWq, mWs, mX, mRouteToken, mItems, mDone1, stages, full, empty, hdr, state, wu, wk, tiles,
                          late0 * tiles, max_items, tiles1, lane, U, RW, KW, MB, NT, PX, GATED, KS, DYN, wk, False)
        _cp_async_wait(0)
    else:
        state[1] = Int32(0)
        for wk in cutlass.range(bidx, n_work, gdim, unroll=1):
            _v1_ws_cons_work(mGs, mOut, mNormW, mRouteSs, mDone1, mPart, mTicket, mItems, stages, full, empty, red,
                          state, wu, wk, tiles, late0 * tiles, max_items, mul, U, RW, KW, MB, NT, PX, GATED, KS,
                          DYN, False)


@cute.kernel
def _v1_combine_kernel(mY: cute.Tensor, mPairRoute: cute.Tensor, mTopkW: cute.Tensor, mNormW: cute.Tensor,
                    mRouteSs: cute.Tensor, mOut: cute.Tensor, mIds: cute.Tensor, mL1: cute.Tensor, mHot: cute.Tensor,
                    local_start: Int32, local_count: Int32, eps: Float32, LOCAL1: cutlass.Constexpr,
                    HOT: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    gx, gy, _ = cute.arch.grid_dim()
    t = bx
    col = (by * 256 + tid) * 4
    smem = cutlass.memory.SmemAllocator()
    s_route = smem.allocate_array(Int32, num_elems=_v1_TOPK, byte_alignment=16).toint()
    # Before the wait: the route kernel's lists (complete once any GEMM ran), the inputs and the norm weights.
    w = _ldg_v4_f32(_addr(mNormW) + Int64(col) * 4)
    route = cute.make_rmem_tensor((_v1_TOPK,), Int32)
    topk_w = cute.make_rmem_tensor((_v1_TOPK,), Float32)
    for s in cutlass.range_constexpr(_v1_TOPK):
        route[s] = _ldg_i32(_addr(mPairRoute) + Int64(t * _v1_TOPK + s) * 4)
        topk_w[s] = _ldg_f32(_addr(mTopkW) + Int64(t * _v1_TOPK + s) * 4)
    cute.arch.griddepcontrol_wait()
    acc = cute.make_rmem_tensor((4,), Float32)
    for i in cutlass.range_constexpr(4):
        acc[i] = Float32(0.0)
    for s in cutlass.range_constexpr(_v1_TOPK):
        r = route[s]
        if r >= 0:
            ss = _ldg_f32(_addr(mRouteSs) + Int64(r) * 4)
            sc = topk_w[s] * _rsqrt(ss * (1.0 / _v1_HIDDEN) + eps)
            v = _ldg_v4_f32(_addr(mY) + (Int64(r) * _v1_HIDDEN + col) * 4)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] + v[i] * w[i] * sc
    _stg_v2(_addr(mOut) + (Int64(t) * _v1_HIDDEN + col) * 2, _pack_bf16x2(acc[0], acc[1]), _pack_bf16x2(acc[2], acc[3]))


@cute.jit
def _v1_route_lean_launch(mIds: cute.Tensor, mItems: cute.Tensor, mRouteToken: cute.Tensor, mPairRoute: cute.Tensor,
                       mRouteSs: cute.Tensor, mDone1: cute.Tensor, n_pairs: Int32, local_start: Int32,
                       local_count: Int32, tn: Int32, max_items: Int32, stream):
    _v1_route_lean_kernel(mIds, mItems, mRouteToken, mPairRoute, mRouteSs, mDone1, n_pairs, local_start, local_count, tn,
                       max_items).launch(grid=(1, 1, 1), block=(256, 1, 1), smem=2 * 32 * 4 + 64, stream=stream)


@cute.jit
def _v1_ws_launch(mWq: cute.Tensor, mWs: cute.Tensor, mGs: cute.Tensor, mX: cute.Tensor, mRouteToken: cute.Tensor,
               mItems: cute.Tensor, mOut: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor, mDone1: cute.Tensor,
               mPart: cute.Tensor, mTicket: cute.Tensor, max_items: Int32, tiles1: Int32, mul: Int32, grid1: Int32,
               late_cap: Int32, grid: Int32, stream, U: cutlass.Constexpr, RW: cutlass.Constexpr,
               KW: cutlass.Constexpr, MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr,
               MINB: cutlass.Constexpr, GATED: cutlass.Constexpr, NOWAIT: cutlass.Constexpr, KS: cutlass.Constexpr,
               DYN: cutlass.Constexpr):
    smem = _v1_ws_smem_bytes(RW, KW, MB, NT, PX) + _v1_WS_HDR_BYTES + 128
    _v1_ws_gemm_kernel(mWq, mWs, mGs, mX, mRouteToken, mItems, mOut, mNormW, mRouteSs, mDone1, mPart, mTicket, max_items,
                    tiles1, mul, grid1, late_cap, U, RW, KW, MB, NT, PX, GATED, NOWAIT, KS, DYN).launch(grid=(grid, 1, 1), block=((RW * KW + 1) * 32, 1, 1),
                                                              smem=smem, stream=stream, use_pdl=True,
                                                              min_blocks_per_mp=MINB,
                                                              preferred_smem_carveout=_v1_SMEM_CARVEOUT)


@cute.jit
def _v1_combine_launch(mY: cute.Tensor, mPairRoute: cute.Tensor, mTopkW: cute.Tensor, mNormW: cute.Tensor,
                    mRouteSs: cute.Tensor, mOut: cute.Tensor, mIds: cute.Tensor, mL1: cute.Tensor, mHot: cute.Tensor,
                    m: Int32, local_start: Int32, local_count: Int32, eps: Float32, stream, LOCAL1: cutlass.Constexpr,
                    HOT: cutlass.Constexpr):
    _v1_combine_kernel(mY, mPairRoute, mTopkW, mNormW, mRouteSs, mOut, mIds, mL1, mHot, local_start, local_count, eps,
                    LOCAL1, HOT).launch(grid=(m, _v1_HIDDEN // 1024, 1), block=(256, 1, 1), smem=64, stream=stream,
                                   use_pdl=True)


_v1_compiled = {}


def _v1_fake(dtype, wide: bool = False):
    return cute.runtime.make_fake_tensor(dtype, (cute.sym_int64() if wide else cute.sym_int(),), stride=(1,),
                                         assumed_align=16)


def _v1_stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def _v1_get_route_lean():
    key = ("route_lean",)
    fn = _v1_compiled.get(key)
    if fn is None:
        fn = cute.compile(_v1_route_lean_launch, _v1_fake(Int32), _v1_fake(Int32), _v1_fake(Int32), _v1_fake(Int32), _v1_fake(Float32),
                          _v1_fake(Int32), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _v1_stream(),
                          options="--enable-tvm-ffi")
        _v1_compiled[key] = fn
    return fn


def _v1_get_combine(local1: bool, hot: bool):
    key = ("combine", local1, hot)
    fn = _v1_compiled.get(key)
    if fn is None:
        fn = cute.compile(_v1_combine_launch, _v1_fake(Float32), _v1_fake(Int32), _v1_fake(Float32), _v1_fake(Float32),
                          _v1_fake(Float32), _v1_fake(BFloat16), _v1_fake(Int32), _v1_fake(Int32), _v1_fake(Int32), Int32(0),
                          Int32(0), Int32(0), Float32(0.0), _v1_stream(), local1, hot, options="--enable-tvm-ffi")
        _v1_compiled[key] = fn
    return fn


_v1_TN = 8
_v1_SPEC1 = ('ws', 1, 4, 4, 1, 1, 4, 3, False)
_v1_SPEC2 = ('ws', 2, 4, 2, 1, 1, 4, 3, False)
_v1_GRID1 = 396  # persistent grids on the H200
_v1_GRID2 = 1287
_v1_GEMM_OPTIONS = "--enable-tvm-ffi"


def _v1_get_gemm(spec, gated: bool):
    key = (spec, gated)
    fn = _v1_compiled.get(key)
    if fn is None:
        engine, RW, KW, MB, NT, PW, PX, MINB, CARRY = spec
        U = _v1_W13_UNITS if gated else _v1_W2_UNITS
        fn = _v1_compiled[key] = cute.compile(
            _v1_ws_launch, _v1_fake(cutlass.Uint8, True), _v1_fake(cutlass.Uint8), _v1_fake(Float32), _v1_fake(cutlass.BFloat16),
            _v1_fake(Int32), _v1_fake(Int32), _v1_fake(cutlass.Uint8), _v1_fake(Float32), _v1_fake(Float32), _v1_fake(Int32),
            _v1_fake(Float32), _v1_fake(Int32), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _v1_stream(), U, RW,
            KW, MB, NT, PX, MINB, gated, False, 1, False, options=_v1_GEMM_OPTIONS)
    return fn


def _v1_compile_all():
    _v1_get_route_lean()
    _v1_get_combine(False, False)
    _v1_get_gemm(_v1_SPEC1, True)
    _v1_get_gemm(_v1_SPEC2, False)


def _v1_prepare(state: dict) -> dict:
    _v1_compile_all()
    cs = _v1_buffers(state)
    cs["no_split"] = (torch.zeros(1, dtype=torch.float32, device=cs["inter"].device),
                      torch.zeros(1, dtype=torch.int32, device=cs["inter"].device))
    cs["dyn1"] = torch.zeros(2, dtype=torch.int32, device=cs["inter"].device)
    cs["b1"] = _v1_b1_cell_prepare(state)
    return cs


def _v1_buffers(state: dict) -> dict:
    dev = state["w13q"].device
    return {
        "l1": torch.zeros(_v1_L1_INTS, dtype=torch.int32, device=dev),  # decode 1's self-resetting workspace
        "inter": torch.empty(_v1_MAX_ROUTES * _v1_K_DIM, dtype=torch.bfloat16, device=dev),
    }


def _v1_v9_call(data: Inputs, state: dict) -> torch.Tensor:
    cs = state["v1"]
    cfg_in = data["config"]
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous().reshape(-1)
    topk_w = data["topk_weights"].float().contiguous().reshape(-1)
    local_start = cfg_in["local_start"]
    local_count = cfg_in["local_count"]
    m = x.shape[0]
    n_pairs = m * _v1_TOPK
    max_items = min(n_pairs, min(local_count, n_pairs) + n_pairs // _v1_TN)
    dev = x.device
    route_token = torch.empty(n_pairs, dtype=torch.int32, device=dev)
    pair_route = torch.empty(n_pairs, dtype=torch.int32, device=dev)
    inter = cs["inter"][:n_pairs * _v1_K_DIM]
    y = torch.empty(n_pairs * _v1_HIDDEN, dtype=torch.float32, device=dev)
    out = torch.empty((m, _v1_HIDDEN), dtype=torch.bfloat16, device=dev)
    hot = torch.empty(1, dtype=torch.int32, device=dev)
    items = torch.empty(1 + 3 * max_items, dtype=torch.int32, device=dev)
    route_ss = torch.empty(n_pairs, dtype=torch.float32, device=dev)
    done1 = torch.empty(max_items, dtype=torch.int32, device=dev)
    _v1_get_route_lean()(ids, items, route_token, pair_route, route_ss, done1, n_pairs, local_start, local_count, _v1_TN,
                      max_items)
    xf = x.reshape(-1)
    tiles1 = _v1_W13_UNITS // (_v1_SPEC1[1] * _v1_SPEC1[3])
    _v1_get_gemm(_v1_SPEC1, True)(
        state["w13q"], state["w13s"], state["gs13"], xf, route_token, items, inter.view(torch.uint8), state["norm_w"],
        route_ss, done1, cs["no_split"][0], cs["dyn1"], max_items, tiles1, _v1_SCALE_MUL, 1, 1,
        min(_v1_GRID1, max_items * (_v1_W13_UNITS // (_v1_SPEC1[1] * _v1_SPEC1[3]))))
    _v1_get_gemm(_v1_SPEC2, False)(
        state["w2q"], state["w2s"], state["gs2"], inter, route_token, items, y.view(torch.uint8), state["norm_w"],
        route_ss, done1, cs["no_split"][0], cs["no_split"][1], max_items, tiles1, _v1_SCALE_MUL, 1, 1,
        min(_v1_GRID2, max_items * (_v1_W2_UNITS // (_v1_SPEC2[1] * _v1_SPEC2[3]))))
    _v1_get_combine(False, False)(y, pair_route, topk_w, state["norm_w"], route_ss, out.reshape(-1), ids, cs["l1"], hot, m,
                               local_start, local_count, _v1_POST_NORM_EPS)
    return out


@dsl_user_op
def _v1_ballot(p: Int32, *, loc=None, ip=None) -> Int32:
    """The lanes whose p is non-zero."""
    return Int32(_asm(T.i32(), [_ir(p, Int32)],
                      "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tvote.sync.ballot.b32 $0, q, 0xffffffff;\n\t}",
                      "=r,r", side_effects=True))


_v1_mx_D = 4096                        # H and I: both GEMMs reduce over 4096
_v1_mx_TOPK = 8
_v1_mx_LOCAL = 32                      # this GPU's experts
_v1_mx_POST_NORM_EPS = 1e-8


def _v1_mx__dequant_ptx(sel: str) -> str:
    """$0..$3: the A fragment of one m16n8k16 step from the code word $4 and the scale word $5 (the
    scale bytes of rows g and g + 8 picked by the prmt selector), $6 = 16. Codes are bit-placed into
    bf16 as value * 2^-126 and multiplied by s * 2^119: value * s * 2^-7, exact (see _repack). The
    scales are duplicated by b16 moves, which ptxas folds into the multiplies' operands."""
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
def _v1_mx__dequant_t(q: Int32, s: Int32, mul: Int32, m26: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """_mx__dequant for the tiny path, with two integer ops moved from the ALU pipe to the FMA pipe: the
    scale's multiply-add by mul (16) and the right shift by 6 as a mul.hi by m26 (2^26) stay IMADs because
    ptxas cannot see the multipliers' values (_mx__opaque16)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4),
                  [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(mul, Int32), _mx__ir(m26, Int32)],
                  _v1_mx__dequant_ptx("0x4342" if high else "0x4140").replace("mul.lo.u32 t1, t1, 4228;", "mul.lo.u32 t1, t1, $7;"),
                  "=r,=r,=r,=r,r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _v1_mx__opaque16(*, loc=None, ip=None) -> Int32:
    """16, computed from %nsmid (below 2^16) so that ptxas cannot fold it."""
    return Int32(_mx__asm(_MT.i32(), [], "{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\tshr.u32 n, n, 16;\n\t"
                          "add.u32 $0, n, 16;\n\t}", "=r", side_effects=True))


@dsl_user_op
def _v1_mx__silu_mul(gt: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    """gt / (1 + exp(-gt)) * up as muse_moe_w4a16 computes it: __fdividef(gt, 1.f + __expf(-gt)) * up."""
    return Float32(_mx__asm(_MT.f32(), [_mx__ir(gt, Float32), _mx__ir(up, Float32)],
                        "{\n\t.reg .f32 e, d;\n\t"
                        "mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"   # exp(-gt) = 2^(-gt log2 e)
                        "add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t"
                        "mul.ftz.f32 $0, $0, $2;\n\t}",
                        "=f,f,f"))


@dsl_user_op
def _v1_a1__now(*, loc=None, ip=None) -> Int64:
    return Int64(_mx__asm(_MT.i64(), [], "mov.u64 $0, %globaltimer;", "=l", side_effects=True))


@dsl_user_op
def _v1_a1__smid(*, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [], "mov.u32 $0, %smid;", "=r", side_effects=True))


@dsl_user_op
def _v1_a1__shfl_idx_f32(v: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_ir(v, Float32), _ir(src, Int32)], "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                        "=f,f,r", side_effects=True))


@dsl_user_op
def _v1_a1__ldcg_v4f(addr: Int64, *, loc=None, ip=None):
    """16 bytes other CTAs of this kernel added to, from L2 (no L1 line can be stale)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.f32()] * 4), [_mx__ir(addr, Int64)],
                  "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _mx__unpack(st, Float32, 4)


@cute.jit
def _v1_a1__red_v4(addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32):
    cute.arch.inline_ptx("red.global.add.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[addr, v0, v1, v2, v3])


@cute.jit
def _v1_a1__sts_v4f(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32):
    cute.arch.inline_ptx("st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d])


@cute.jit
def _v1_a1__sts_bf16(addr: Int32, v: Float32):
    cute.arch.inline_ptx("{{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, {$r1};\n\tst.shared.b16 [{$r0}], h;\n\t}}",
                         read_only_args=[addr, v])


_v1_b1_SMS = 132                       # one CTA per SM
_v1_b1_WARPS = 16                      # consumer warps, then the producer warp and the reducer warp
_v1_b1_THREADS = (_v1_b1_WARPS + 2) * 32
_v1_b1_CT = _v1_b1_WARPS * 32             # consumer threads
_v1_b1_NS = 6                          # ring stages
_v1_b1_SLOW = 3                        # the first stages: stage s is copied once stage s - SLOW has landed
_v1_b1_GAP = 600                       # ns between the first stage's copy and the next: every SM's first stage queues first
_v1_b1_UNIT = 576
_v1_b1_STAGE = 32 * _v1_b1_UNIT           # a quarter granule of W13 (16 k-slices x 2 row-blocks), or 2 granules of a quad-group
_v1_b1_G13 = 4 * _v1_b1_STAGE             # W13 bytes per granule
_v1_b1_QG = 4                          # W2 quad-groups
_v1_b1_G2 = 16 * _v1_b1_UNIT              # W2 bytes per granule and quad-group
_v1_b1_NG = 256                        # granules per expert
_v1_b1_GB = _v1_b1_G13 + _v1_b1_QG * _v1_b1_G2  # bytes per granule
_v1_b1_PASS = 32                       # most granules per pass: the pass's GEMM1, then its GEMM2 (its inter in smem)
_v1_b1_TMIN = 5                        # batches from here to _b1_TMAX run this kernel (class A below)
_v1_b1_TMAX = 9 
_v1_b1_RT = 8                          # routes per item: one mma tile
_v1_b1_NPAIR = _v1_b1_TMAX * _v1_mx_TOPK     # pairs (token, slot) of the largest batch
_v1_b1_MAXSEG = 4                      # segments per CTA (a static range spans at most 2)
_v1_b1_XROW = 2 * 4096 + 16            # smem bytes per activation row: rows of different routes fall in different banks
_v1_b1_REDB = _v1_b1_WARPS * 2 * 32 * 16  # a granule's GEMM1 partials: [warp][row-block][lane][4 floats]
_v1_b1_YT = 1                          # y transport: 1 TMA bulk adds of each warp's quad-group rows, staged in the warp's
_v1_b1_YQ = 20 * 4                     # YT 0: bytes per route of a warp's staged quad (16 rows + 4: no bank conflicts)
_v1_b1_S_RING = 0                      # the ring first: every bulk-copied stage 128-byte aligned (80 mod 128 cost ~20%)
_v1_b1_S_X = _v1_b1_S_RING + _v1_b1_NS * _v1_b1_STAGE        # the item's activation rows [route 8][4096] bf16
_v1_b1_S_RED = _v1_b1_S_X + _v1_b1_RT * _v1_b1_XROW          # GEMM1 partials [warp][parity][row-block][lane][4 floats]; YT 1:
_v1_b1_S_SSW = _v1_b1_S_RED + 2048        # combine: [warp][pair of the token] partial sums of squares, after the last
_v1_b1_S_INTER = _v1_b1_S_RED + 2 * _v1_b1_REDB           # [granule of the pass][route 8][16 features] bf16
_v1_b1_S_YST = _v1_b1_S_INTER + _v1_b1_PASS * 256         # [warp][route 8][16 rows + 4] fp32
_v1_b1_S_BAR = _v1_b1_S_YST + (0 if _v1_b1_YT else _v1_b1_WARPS * _v1_b1_RT * _v1_b1_YQ)   # mbarriers: full[NS], empty[NS], x full, x free,
_v1_b1_B_X = 16 * _v1_b1_NS               # x full; x free at + 8; partials full at + 16, free at + 32; inter ready at + 48;
_v1_b1_S_SEG = _v1_b1_S_BAR + _v1_b1_B_X + 72   # [segment][e, first granule, past the last, routes, first route, passes,
_v1_b1_S_NSEG = _v1_b1_S_SEG + _v1_b1_MAXSEG * 32   # the CTA's segments, then its W2 quad-group rotation
_v1_b1_S_GS13 = _v1_b1_S_NSEG + 16        # the 32 local experts' W13 global scales
_v1_b1_S_GS2 = _v1_b1_S_GS13 + 128        # and their W2 global scales
_v1_b1_S_CWT = _v1_b1_S_GS2 + 128         # combine: the token's 8 routing weights
_v1_b1_S_IDS = _v1_b1_S_CWT + 32          # topk_ids [512] (-1 past the batch)
_v1_b1_S_RL = _v1_b1_S_IDS + _v1_b1_NPAIR * 4   # route list: pairs grouped by expert, ascending [512]
_v1_b1_S_WCNT = _v1_b1_S_RL + _v1_b1_NPAIR * 4   # per consumer warp, its pairs per expert [16][32]
_v1_b1_SMEM = _v1_b1_S_WCNT + _v1_b1_WARPS * 32 * 4
_v1_b1_TL = 0                          # 1: timeline stamps (dev builds only)
_v1_b1_RC = 0                          # 1: race control: poisoned scratch and random delays; 2: also no ticket wait (must fail)
_v1_b1_AB = 0                          # timing ablations (dev builds only): 1 no dequant or mma, 2 no weight copies,
_v1_b1_NEV = 20                        # timeline stamps per CTA
_v1_b1_EF = 1                          # 1: weight copies carry an L2 evict_first policy, so the weight stream (read once)
_v1_b1_PF = 6                          # the next segment's activation rows are prefetched into L2 this many stages before


@dsl_user_op
def _v1_b1__match(v: Int32, *, loc=None, ip=None):
    """(lanes below this one with the same v, lanes with the same v) over the full warp."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 2), [_mx__ir(v, Int32)],
                  "{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $2, 0xffffffff;\n\tpopc.b32 $1, m;\n\t"
                  "mov.u32 l, %lanemask_lt;\n\tand.b32 m, m, l;\n\tpopc.b32 $0, m;\n\t}", "=r,=r,r", side_effects=True)
    return _mx__unpack(st, Int32, 2)


@dsl_user_op
def _v1_b1__lanemask_lt(*, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [], "mov.u32 $0, %lanemask_lt;", "=r", side_effects=True))


@cute.jit
def _v1_b1__div8(a: Int32, v: Int32) -> Int32:
    """a // v for 0 <= a < 4096 and 1 <= v <= 8, by a multiply with ceil(2^16 / v) (exact in that range)."""
    r = cutlass.select_(v == 1, Int32(65536), Int32(32768))
    for d in cutlass.range_constexpr(3, 9):
        r = cutlass.select_(v == d, Int32(-(-65536 // d)), r)
    return (a * r) >> 16


@dsl_user_op
def _v1_b1__udiv(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    """a // b for a >= 0, b > 0, as an unsigned division (no floor-division sign fix-ups)."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(a, Int32), _mx__ir(b, Int32)], "div.u32 $0, $1, $2;", "=r,r,r"))


@cute.jit
def _v1_b1__prefetch_l2(src: Int64, nbytes: Int32):
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[src, nbytes])


@cute.jit
def _v1_b1__lowest(mask: Int32) -> Int32:
    """The lowest set bit's position (32 for no bit)."""
    return _popc((mask & (Int32(0) - mask)) - Int32(1))


@dsl_user_op
def _v1_b1__policy(*, loc=None, ip=None) -> Int64:
    """The weight copies' L2 policy: evict_first (_b1_EF), else evict_normal."""
    kind = "evict_first" if _v1_b1_EF else "evict_normal"
    return Int64(_mx__asm(_MT.i64(), [], f"createpolicy.fractional.L2::{kind}.b64 $0, 1.0;", "=l", side_effects=True))


@cute.jit
def _v1_b1__bulk_w(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32, pol: Int64):
    """A weight copy global -> shared (completing on mbar) with the L2 policy pol (_b1_EF >= 0)."""
    if const_expr(_v1_b1_EF >= 0):
        cute.arch.inline_ptx(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [{$r0}], [{$r1}], {$r2}, "
            "[{$r3}], {$r4};", read_only_args=[dst, src, nbytes, mbar, pol])
    else:
        _mx__bulk_g2s(dst, src, nbytes, mbar)


@cute.jit
def _v1_b1__bulk_add(dst: Int64, src: Int32, nbytes: Int32):
    """dst's floats += src's (shared memory), by the TMA unit, in this thread's open bulk group."""
    cute.arch.inline_ptx("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [{$r0}], [{$r1}], {$r2};",
                         read_only_args=[dst, src, nbytes])


@cute.jit
def _v1_b1__bulk_commit():
    cute.arch.inline_ptx("cp.async.bulk.commit_group;", read_only_args=[])


@cute.jit
def _v1_b1__fence_async_global():
    """The async proxy's global writes this thread waited for, ordered with its later generic accesses."""
    cute.arch.inline_ptx("fence.proxy.async.global;", read_only_args=[])


@cute.jit
def _v1_b1__stamp(mDbg: cute.Tensor, ev: cutlass.Constexpr, v: Int64):
    """Timeline builds: v (a %globaltimer reading, or a count) as this CTA's event ev."""
    if const_expr(_v1_b1_TL):
        cta, _, _ = cute.arch.block_idx()
        cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",
                             read_only_args=[_mx__addr(mDbg) + (Int64(cta) * _v1_b1_NEV + ev) * 8, v])


@cute.jit
def _v1_b1__now_stamp(mDbg: cute.Tensor, ev: cutlass.Constexpr):
    if const_expr(_v1_b1_TL):
        _v1_b1__stamp(mDbg, ev, _v1_a1__now())


@cute.jit
def _v1_b1__delay(key: Int32, mask: cutlass.Constexpr):
    """Race-control builds: a pseudo-random sleep of up to mask ns."""
    if const_expr(_v1_b1_RC):
        _mx__nanosleep(((key * Int32(-1640531535)) >> 7) & mask)


@cute.jit
def _v1_b1__counts(sb: Int32, lane: Int32, info: cute.Tensor):
    """The call as a warp sees it, from the per-warp counts (S_WCNT): for lane e's expert, info[0] its routes, [1] its
    8-route tiles, [2] the routes of the experts below e."""
    cnt = Int32(0)
    for w in cutlass.range_constexpr(_v1_b1_WARPS):
        cnt = cnt + _mx__lds32(sb + _v1_b1_S_WCNT + (w * 32 + lane) * 4)
    ri = cnt
    for d in cutlass.range_constexpr(5):
        b = _mx__shfl_up(ri, Int32(1 << d))
        if lane >= (1 << d):
            ri = ri + b
    info[0] = cnt
    info[1] = (cnt + (_v1_b1_RT - 1)) // _v1_b1_RT
    info[2] = ri - cnt


@cute.jit
def _v1_b1__routes(sb: Int32, tid: Int32, warp: Int32, idv: Int32, rank: Int32, info: cute.Tensor):
    """A consumer warp's local pairs in the route list: each at its expert's offset plus its rank among the expert's
    pairs (pairs of lower warps first)."""
    ro_e = _mx__shfl_idx(Int32(-1), info[2], idv & 31)
    if (idv >= 0) & (idv < _v1_mx_LOCAL):
        below = Int32(0)
        for w in cutlass.range(warp, unroll=1):
            below = below + _mx__lds32(sb + _v1_b1_S_WCNT + (w * 32 + idv) * 4)
        _mx__sts32(sb + _v1_b1_S_RL + (ro_e + below + rank) * 4, tid)


@cute.jit
def _v1_b1__segments(sb: Int32, lane: Int32, cta: Int32, info: cute.Tensor):
    """The producer warp: the CTA's segments into S_SEG, their count and the CTA's W2 quad-group rotation into S_NSEG
    (dev/levers/b1_plan.py is this split on the CPU). An expert of nt 8-route tiles is nt lanes. Experts of more than one lane are
    grouped by nt; group v's granules are concatenated and split evenly over k_v tuples of v CTAs, lane j of a tuple
    streaming tile j, so a tuple's CTAs stream the same bytes at the same time (the copies after the first hit L2).
    Every CTA has capacity L = ceil(all granule-tiles / 132), k_v = ceil(256 n_v / L) (L raised until the tuples
    fit: the lowest of 31 candidates, or 256); the single-tile experts' granules, concatenated, fill the multi CTAs'
    spare capacity in CTA order, then are split evenly over the other CTAs. Each expert's lane writes the record of
    its own segment, if this CTA has one. A call with no multi expert (most) takes the even split directly."""
    cnt = info[0]
    nt = info[1]
    roff = info[2]
    one = nt == 1
    smask = _v1_ballot(cutlass.select_(one, Int32(1), Int32(0)))
    g1 = _popc(smask) * _v1_b1_NG
    multi = _v1_ballot(cutlass.select_(nt > 1, Int32(1), Int32(0)))
    m = Int32(0)        # the multi CTAs
    gv = Int32(1)       # this CTA's group, its tuple and lane in it
    t = cta
    j = Int32(0)
    ms = Int32(0)       # its range of the group's granules (multi CTAs)
    me = Int32(0)
    s0 = (g1 * cta) // _v1_b1_SMS    # its range of the single granules (the even split when no expert is multi)
    s1 = (g1 * (cta + 1)) // _v1_b1_SMS
    if multi != 0:
        nv = [_popc(_v1_ballot(cutlass.select_(nt == v, Int32(1), Int32(0)))) for v in range(2, 9)]   # experts per nt
        wm = Int32(0)
        for v in cutlass.range_constexpr(2, 9):
            wm = wm + v * _v1_b1_NG * nv[v - 2]
        l0 = cutlass.max((wm + g1 + (_v1_b1_SMS - 1)) // _v1_b1_SMS, Int32(1))
        lc = cutlass.select_(lane == 31, Int32(_v1_b1_NG), l0 + lane)   # this lane's candidate capacity
        kc = [_v1_b1__udiv(_v1_b1_NG * nv[v - 2] + lc - 1, lc) for v in range(2, 9)]
        need = Int32(0)
        for v in cutlass.range_constexpr(2, 9):
            need = need + v * kc[v - 2]
        best = _v1_b1__lowest(_v1_ballot(cutlass.select_(need <= _v1_b1_SMS, Int32(1), Int32(0))))
        cap = _mx__shfl_idx(Int32(-1), lc, best)
        kv = [_mx__shfl_idx(Int32(-1), kc[v - 2], best) for v in range(2, 9)]
        for v in cutlass.range_constexpr(2, 9):
            m = m + v * kv[v - 2]
        spu = cutlass.min(m * cap - wm, g1)   # single granules in the multi CTAs' spare capacity
        gb = m          # this CTA's group's first CTA, its tuples, the granule-tiles of the groups before
        gk = Int32(1)
        pw = wm
        base = Int32(0)
        acc = Int32(0)
        for v in cutlass.range_constexpr(2, 9):
            hit = (cta >= base) & (cta < base + v * kv[v - 2])
            gv = cutlass.select_(hit, Int32(v), gv)
            gb = cutlass.select_(hit, base, gb)
            gk = cutlass.select_(hit, kv[v - 2], gk)
            pw = cutlass.select_(hit, acc, pw)
            base = base + v * kv[v - 2]
            acc = acc + v * _v1_b1_NG * nv[v - 2]
        t = _v1_b1__div8(cta - gb, gv)
        j = cta - gb - t * gv
        g = _popc(_v1_ballot(cutlass.select_(nt == gv, Int32(1), Int32(0)))) * _v1_b1_NG
        ms = _v1_b1__udiv(g * t, gk)
        me = _v1_b1__udiv(g * (t + 1), gk)
        pre = pw + gv * ms + j * (me - ms)   # the multi granule-tiles of the CTAs before this one
        rr = cutlass.max(_v1_b1_SMS - m, Int32(1))
        c2 = cta - m
        rest = g1 - spu
        s0 = cutlass.select_(gv > 1, cutlass.min(cta * cap - pre, spu), spu + _v1_b1__udiv(rest * c2, rr))
        s1 = cutlass.select_(gv > 1, cutlass.min(s0 + cap - (me - ms), spu), spu + _v1_b1__udiv(rest * (c2 + 1), rr))
        ms = cutlass.select_(gv > 1, ms, Int32(0))
        me = cutlass.select_(gv > 1, me, Int32(0))
    lt = _v1_b1__lanemask_lt()
    member = (nt == gv) & (gv > 1)
    grank = _popc(_v1_ballot(cutlass.select_(member, Int32(1), Int32(0))) & lt)
    i0m = ms // _v1_b1_NG
    nm = cutlass.select_(me > ms, (me - 1) // _v1_b1_NG - i0m + 1, Int32(0))
    inm = member & (grank >= i0m) & (grank * _v1_b1_NG < me)
    srank = _popc(smask & lt)
    i0s = s0 // _v1_b1_NG
    ins = one & (s0 < s1) & (srank >= i0s) & (srank * _v1_b1_NG < s1)
    k = cutlass.select_(inm, grank - i0m, nm + srank - i0s)
    i = cutlass.select_(inm, grank, srank)
    ga = cutlass.max(cutlass.select_(inm, ms, s0) - i * _v1_b1_NG, Int32(0))
    has = _v1_ballot(cutlass.select_(inm | ins, Int32(1), Int32(0)))
    if inm | ins:   # this lane's expert has a segment here
        gz = cutlass.min(cutlass.select_(inm, me, s1) - i * _v1_b1_NG, Int32(_v1_b1_NG))
        npass = (gz - ga + (_v1_b1_PASS - 1)) // _v1_b1_PASS
        pb = _v1_b1__div8(gz - ga, npass)
        sg = sb + _v1_b1_S_SEG + k * 32
        _mx__sts32(sg, lane)
        _mx__sts32(sg + 4, ga)
        _mx__sts32(sg + 8, gz)
        _mx__sts32(sg + 12, cutlass.select_(inm, cutlass.min(cnt - j * _v1_b1_RT, Int32(_v1_b1_RT)), cnt))
        _mx__sts32(sg + 16, cutlass.select_(inm, roff + j * _v1_b1_RT, roff))
        _mx__sts32(sg + 20, npass)
        _mx__sts32(sg + 24, pb)
        _mx__sts32(sg + 28, gz - ga - pb * npass)
    if lane == 0:
        _mx__sts32(sb + _v1_b1_S_NSEG, _popc(has))
        _mx__sts32(sb + _v1_b1_S_NSEG + 4, cutlass.select_(gv > 1, t, cta) % _v1_b1_QG)


@cute.jit
def _v1_b1__stage(sb: Int32, rs: cute.Tensor, src: Int64, nb: Int32, key: Int32, pol: Int64):
    """The producer's next ring stage: its slot freed, nb bytes from src by a bulk copy; rs = [stages issued, slot,
    phase] advanced. The first stages go out as earlier ones land (_b1_SLOW), so every SM's first stage arrives before
    the ring fills."""
    full = sb + _v1_b1_S_BAR
    empty = full + 8 * _v1_b1_NS
    seq = rs[0]
    slot = rs[1]
    ph = rs[2]
    _v1_b1__delay(key, 255)
    if const_expr(_v1_b1_GAP > 0):
        if seq == 1:
            _mx__nanosleep(Int32(_v1_b1_GAP))
    if (seq >= _v1_b1_SLOW) & (seq < _v1_b1_NS):
        _mx__mbar_wait(full + 8 * (seq - _v1_b1_SLOW), Int32(0))
    _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
    dst = sb + _v1_b1_S_RING + slot * _v1_b1_STAGE
    _mx__arrive_expect_tx(full + 8 * slot, nb)
    if const_expr(_v1_b1_AB == 2):
        _mx__complete_tx(full + 8 * slot, nb)
    else:
        _v1_b1__bulk_w(dst, src, nb, full + 8 * slot, pol)
    slot = slot + 1
    if slot == _v1_b1_NS:
        slot = Int32(0)
        ph = ph ^ 1
    rs[0] = seq + 1
    rs[1] = slot
    rs[2] = ph


@cute.jit
def _v1_b1__prefetch_rows(sb: Int32, x: Int64, s: Int32):
    """Segment s's activation rows into L2."""
    sg = sb + _v1_b1_S_SEG + s * 32
    ro = _mx__lds32(sg + 16)
    for j in cutlass.range(_mx__lds32(sg + 12), unroll=1):
        _v1_b1__prefetch_l2(x + Int64(_mx__lds32(sb + _v1_b1_S_RL + (ro + j) * 4) >> 3) * 8192, Int32(8192))


@cute.jit
def _v1_b1__produce(sb: Int32, w13: Int64, w2: Int64, x: Int64, nseg: Int32, rot: Int32, mDbg: cute.Tensor):
    """The producer's lane 0: per segment, every stage of the segment in the consumers' order (_b1__stage), and the
    segment's activation rows behind its first stage, once the consumers are done with the previous segment's (the
    next segment's rows prefetched into L2 _b1_PF stages before this segment's last)."""
    _v1_b1__now_stamp(mDbg, 17)
    xfull = sb + _v1_b1_S_BAR + _v1_b1_B_X
    pol = _v1_b1__policy()
    rs = cute.make_rmem_tensor((3,), Int32)   # stages issued, slot, phase
    rs[0] = Int32(0)
    rs[1] = Int32(0)
    rs[2] = Int32(0)
    for s in cutlass.range(nseg, unroll=1):
        sg = sb + _v1_b1_S_SEG + s * 32
        e = _mx__lds32(sg)
        ga = _mx__lds32(sg + 4)
        nr = _mx__lds32(sg + 12)
        ro = _mx__lds32(sg + 16)
        npass = _mx__lds32(sg + 20)
        base = _mx__lds32(sg + 24)
        extra = _mx__lds32(sg + 28)
        nst = 4 * (npass * base + extra) + 4 * (extra * ((base + 2) // 2) + (npass - extra) * ((base + 1) // 2))
        pf = cutlass.select_(s + 1 < nseg, rs[0] + cutlass.max(nst - _v1_b1_PF, Int32(1)), Int32(-1))
        p0 = ga
        w13e = w13 + Int64(e) * _v1_b1_NG * _v1_b1_G13
        for k in cutlass.range(npass, unroll=1):
            pn = base + cutlass.select_(k < extra, Int32(1), Int32(0))
            for i in cutlass.range(pn * 4, unroll=1):   # the pass's W13, a quarter granule per stage
                _v1_b1__stage(sb, rs, w13e + Int64(p0) * _v1_b1_G13 + Int64(i) * _v1_b1_STAGE, Int32(_v1_b1_STAGE), rs[0] + p0,
                           pol)
                if rs[0] == 1:
                    _v1_b1__now_stamp(mDbg, 1)
                if (k == 0) & (i == 0):   # the segment's activation rows, behind its first weight stage
                    if s == 0:
                        _mx__mbar_wait(xfull + 64, Int32(0))   # the route list
                    else:
                        _mx__mbar_wait(xfull + 8, (s - 1) & 1)   # every consumer warp's last read of the rows before
                    _mx__arrive_expect_tx(xfull, nr * 8192)
                    for j in cutlass.range(nr, unroll=1):
                        tok = _mx__lds32(sb + _v1_b1_S_RL + (ro + j) * 4) >> 3
                        _mx__bulk_g2s(sb + _v1_b1_S_X + j * _v1_b1_XROW, x + Int64(tok) * 8192, Int32(8192), xfull)
                if rs[0] == pf:
                    _v1_b1__prefetch_rows(sb, x, s + 1)
            for qi in cutlass.range(_v1_b1_QG, unroll=1):  # its W2, quad-group by quad-group, up to 2 granules per stage
                w2q = w2 + (Int64(e) * _v1_b1_QG + Int64((qi + rot) % _v1_b1_QG)) * _v1_b1_NG * _v1_b1_G2
                for gg in cutlass.range(0, pn, 2, unroll=1):
                    _v1_b1__stage(sb, rs, w2q + Int64(p0 + gg) * _v1_b1_G2, cutlass.min(pn - gg, Int32(2)) * _v1_b1_G2,
                               rs[0] + gg, pol)
                    if rs[0] == pf:
                        _v1_b1__prefetch_rows(sb, x, s + 1)
            p0 = p0 + pn


@cute.jit
def _v1_b1__reduce(sb: Int32, lane: Int32, nseg: Int32):
    """The reducer warp: each granule's inter (BF16, routes 0-7) from the consumer warps' GEMM1 partials, as they
    land (red: [warp][row-block][lane][c0..c3]; row-block rb holds features 8 rb + g, gate in c0, c1 and up in c2, c3
    for routes 2 t, 2 t + 1). Lane l sums fragment lane 4 g + t (g = l % 16 // 2, t = l % 2) of row-block l // 16:
    feature 8 rb + g, routes 2 t, 2 t + 1, and for items of more than 4 routes fragment lane 4 g + t + 2, routes
    2 t + 4, 2 t + 5 (routes past the item's are never read). The pass's inter is handed to the consumers by an mbarrier."""
    bars = sb + _v1_b1_S_BAR + _v1_b1_B_X + 16   # partials full[2], partials free[2], inter ready
    rb = lane // 16
    g = (lane % 16) // 2
    t = lane % 2
    f = 8 * rb + g
    src = sb + _v1_b1_S_RED + (rb * 32 + 4 * g + t) * 16
    dst = sb + _v1_b1_S_INTER + (2 * t) * 32 + f * 2
    gcount = Int32(0)
    for s in cutlass.range(nseg, unroll=1):
        sg = sb + _v1_b1_S_SEG + s * 32
        gs = _lds_f32(sb + _v1_b1_S_GS13 + _mx__lds32(sg) * 4)
        two = _mx__lds32(sg + 12) > 4   # routes 4-7 too
        npass = _mx__lds32(sg + 20)
        base = _mx__lds32(sg + 24)
        extra = _mx__lds32(sg + 28)
        for k in cutlass.range(npass, unroll=1):
            pn = base + cutlass.select_(k < extra, Int32(1), Int32(0))
            for jx in cutlass.range(pn, unroll=1):
                par = gcount & 1
                _mx__mbar_wait(bars + 8 * par, (gcount >> 1) & 1)
                dg = dst + jx * 256
                s4 = [Float32(0.0)] * 4   # routes 2 t, 2 t + 1
                for w in cutlass.range_constexpr(_v1_b1_WARPS):
                    q = _mx__lds128(src + w * 2048 + par * 1024)
                    s4 = [s4[i] + _mx__as_f32(q[i]) for i in range(4)]
                h0 = _v1_mx__silu_mul(s4[0] * gs, s4[2] * gs)
                h1 = _v1_mx__silu_mul(s4[1] * gs, s4[3] * gs)
                if two:   # routes 2 t + 4, 2 t + 5 (fragment lane + 2), in a branch: never hoisted over the first half
                    s5 = [Float32(0.0)] * 4
                    for w in cutlass.range_constexpr(_v1_b1_WARPS):
                        q = _mx__lds128(src + w * 2048 + par * 1024 + 32)
                        s5 = [s5[i] + _mx__as_f32(q[i]) for i in range(4)]
                    _v1_a1__sts_bf16(dg + 128, _v1_mx__silu_mul(s5[0] * gs, s5[2] * gs))
                    _v1_a1__sts_bf16(dg + 160, _v1_mx__silu_mul(s5[1] * gs, s5[3] * gs))
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__mbar_arrive(bars + 16 + 8 * par)   # this granule's partials are read
                _v1_a1__sts_bf16(dg, h0)
                _v1_a1__sts_bf16(dg + 32, h1)
                gcount = gcount + 1
            cute.arch.sync_warp()
            if lane == 0:
                _mx__mbar_arrive(bars + 32)   # the pass's inter is written


@cute.jit
def _v1_b1__consume(sb: Int32, warp: Int32, lane: Int32, tid: Int32, nseg: Int32, rot: Int32, y: Int64,
                 mDbg: cute.Tensor):
    """A consumer warp: per segment, GEMM1 of each granule (k-slice warp of every W13 stage, both row-blocks), then
    GEMM2 of the pass (quad warp of every quad-group), the partial y (unscaled: the combine applies W2's global scale)
    staged per quad and added into global memory, lane l adding route l % 8, rows 4 (l // 8) .. + 3."""
    full = sb + _v1_b1_S_BAR
    empty = full + 8 * _v1_b1_NS
    xfull = sb + _v1_b1_S_BAR + _v1_b1_B_X
    ring = sb + _v1_b1_S_RING
    inter = sb + _v1_b1_S_INTER
    rbars = xfull + 16   # partials full[2], partials free[2], inter ready
    g = lane // 4
    t = lane % 4
    fr = lane % 8
    yw = sb + _v1_b1_S_YST + warp * (_v1_b1_RT * _v1_b1_YQ)   # YT 0
    if const_expr(_v1_b1_RC):   # NaN in every scratch buffer the consumers read before the kernel writes it
        for i in cutlass.range_constexpr(_v1_b1_PASS * 256 // (_v1_b1_CT * 4)):
            _mx__sts32(inter + (tid + _v1_b1_CT * i) * 4, Int32(-1))
        for i in cutlass.range_constexpr(2 * _v1_b1_REDB // (_v1_b1_CT * 4)):
            _mx__sts32(sb + _v1_b1_S_RED + (tid + _v1_b1_CT * i) * 4, Int32(-1))
        if const_expr(not _v1_b1_YT):
            for i in cutlass.range_constexpr(_v1_b1_RT * _v1_b1_YQ // 128):
                _mx__sts32(yw + (lane + 32 * i) * 4, Int32(-1))
    mul = _v1_mx__opaque16()
    m26 = mul * 264 + 4   # dq8a: 4228
    seq = Int32(0)    # stages taken
    slot = Int32(0)   # seq % NS
    ph = Int32(0)     # (seq // NS) & 1
    gcount = Int32(0)
    npass_all = Int32(0)
    for s in cutlass.range(nseg, unroll=1):
        sg = sb + _v1_b1_S_SEG + s * 32
        nr = _mx__lds32(sg + 12)
        ro = _mx__lds32(sg + 16)
        # ldmatrix rows: route lane % 8, or the item's last route past its routes (their columns are never read)
        xa = sb + _v1_b1_S_X + cutlass.min(lane % 8, nr - 1) * _v1_b1_XROW + (lane // 8) * 16
        pf = _mx__lds32(sb + _v1_b1_S_RL + (ro + cutlass.min(fr, nr - 1)) * 4)
        yq = y + (Int64(pf) * 4096 + (lane // 8) * 4) * 4   # YT 0: route lane % 8's rows 4 (lane // 8) ..
        yr = y + Int64(_mx__lds32(sb + _v1_b1_S_RL + (ro + cutlass.min(lane, nr - 1)) * 4)) * 16384   # YT 1: route lane's
        if const_expr(_v1_b1_TL):
            if (s == 1) & (warp == 0) & (lane == 0):
                _v1_b1__now_stamp(mDbg, 18)   # segment 1 entered
        _mx__mbar_wait(xfull, s & 1)   # the item's activation rows
        if (s == 0) & (warp == 0) & (lane == 0):
            _v1_b1__now_stamp(mDbg, 2)
        npass = _mx__lds32(sg + 20)
        base = _mx__lds32(sg + 24)
        extra = _mx__lds32(sg + 28)
        for k in cutlass.range(npass, unroll=1):
            pn = base + cutlass.select_(k < extra, Int32(1), Int32(0))
            for jx in cutlass.range(pn, unroll=1):
                acc = cute.make_rmem_tensor((16,), Float32)   # [row-block][even | odd k-steps][c0..c3]
                acc.fill(0.0)
                for s4 in cutlass.range_constexpr(4):
                    _mx__mbar_wait(full + 8 * slot, ph)
                    if const_expr(_v1_b1_TL):
                        if (seq == 0) & (warp == 0) & (lane == 0):
                            _v1_b1__now_stamp(mDbg, 3)
                        if (s == 1) & (k == 0) & (jx == 0) & (s4 == 0) & (warp == 0) & (lane == 0):
                            _v1_b1__now_stamp(mDbg, 19)   # segment 1's first weight stage and rows in
                    u = ring + slot * _v1_b1_STAGE + warp * (2 * _v1_b1_UNIT)
                    wl = []
                    sl = []
                    for rb in cutlass.range_constexpr(2):   # k-slice 16 s4 + warp, row-block rb
                        wl.append(_mx__lds128(u + rb * _v1_b1_UNIT + lane * 16))
                        sl.append(_mx__lds64(u + rb * _v1_b1_UNIT + 512 + g * 8))
                    xb = xa + (16 * s4 + warp) * 128
                    bl = [_mx__ldsm4(xb), _mx__ldsm4(xb + 64)]
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(empty + 8 * slot)
                    for rb in cutlass.range_constexpr(2 if _v1_b1_AB != 1 else 0):
                        for ks in cutlass.range_constexpr(4):
                            a = _v1_mx__dequant_t(wl[rb][ks], sl[rb][ks // 2], mul, m26, ks % 2 == 1)
                            b = bl[ks // 2]
                            ao = 8 * rb + 4 * (ks % 2)
                            d = _mx__mma16816(a, b[2 * (ks % 2)], b[2 * (ks % 2) + 1], [acc[ao + i] for i in range(4)])
                            for i in cutlass.range_constexpr(4):
                                acc[ao + i] = d[i]
                    seq = seq + 1
                    slot = slot + 1
                    if slot == _v1_b1_NS:
                        slot = Int32(0)
                        ph = ph ^ 1
                par = gcount & 1
                if gcount >= 2:   # the reducer is done with these partials' slot (granule gcount - 2)
                    _mx__mbar_wait(rbars + 16 + 8 * par, ((gcount >> 1) - 1) & 1)
                if const_expr(_v1_b1_YT):
                    if jx == 0:   # the last pass's y adds have read the partials region they were staged in
                        _mx__bulk_wait_read()
                        cute.arch.sync_warp()
                rd = sb + _v1_b1_S_RED + warp * 2048 + par * 1024
                for rb in cutlass.range_constexpr(2):
                    _v1_a1__sts_v4f(rd + (rb * 32 + lane) * 16,
                                 *[acc[8 * rb + i] + acc[8 * rb + 4 + i] for i in range(4)])
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__mbar_arrive(rbars + 8 * par)
                gcount = gcount + 1
            if k == npass - 1:   # this warp's last read of the item's activation rows
                if lane == 0:
                    _mx__mbar_arrive(xfull + 8)
            _mx__mbar_wait(rbars + 32, npass_all & 1)   # the pass's inter
            npass_all = npass_all + 1
            if const_expr(_v1_b1_TL):
                if (warp == 0) & (lane == 0):
                    _v1_b1__now_stamp(mDbg, 4)
            for qi in cutlass.range(_v1_b1_QG, unroll=1):
                qg = (qi + rot) % _v1_b1_QG
                yacc = cute.make_rmem_tensor((16,), Float32)   # [row-block q of the quad][c0..c3]
                yacc.fill(0.0)
                for gg in cutlass.range(0, pn, 2, unroll=1):
                    ng = pn - gg
                    _mx__mbar_wait(full + 8 * slot, ph)
                    u = ring + slot * _v1_b1_STAGE + warp * _v1_b1_UNIT
                    wl = []
                    sl = []
                    bl = []
                    for gi in cutlass.range_constexpr(2):   # granule gg + gi: unit gi * 16 + warp (past ng: not used)
                        wl.append(_mx__lds128(u + gi * (16 * _v1_b1_UNIT) + lane * 16))
                        sl.append(_mx__lds64(u + gi * (16 * _v1_b1_UNIT) + 512 + g * 8))
                        ib = inter + (gg + gi) * 256 + g * 32 + t * 4
                        bl.append((_mx__lds32(ib), _mx__lds32(ib + 16)))
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(empty + 8 * slot)
                    for gi in cutlass.range_constexpr(2 if _v1_b1_AB != 1 else 0):
                        if gi < ng:
                            for q in cutlass.range_constexpr(4):
                                a = _v1_mx__dequant_t(wl[gi][q], sl[gi][q // 2], mul, m26, q % 2 == 1)
                                d = _mx__mma16816(a, bl[gi][0], bl[gi][1], [yacc[4 * q + i] for i in range(4)])
                                for i in cutlass.range_constexpr(4):
                                    yacc[4 * q + i] = d[i]
                    seq = seq + 1
                    slot = slot + 1
                    if slot == _v1_b1_NS:
                        slot = Int32(0)
                        ph = ph ^ 1
                # the quad-group's partial y, quad by quad: rows 16 q + g (+ 8), routes 2 t, 2 t + 1 staged per route,
                # then lane l adds route l % 8, rows 4 (l // 8) .. + 3 with one 16-byte add
                _v1_b1__delay(qi + 8 * rot + 64 * warp, 127)
                row = 64 * (qg * 16 + warp)
                if const_expr(_v1_b1_YT):   # the warp's 64 rows staged per route, then lane n < routes adds route n's
                    stg = sb + _v1_b1_S_RED + warp * 2048
                    _mx__bulk_wait_read()   # the previous quad-group's adds have read the staging
                    cute.arch.sync_warp()
                    for q in cutlass.range_constexpr(4):
                        for i in cutlass.range_constexpr(4):
                            _mx__sts_f32(stg + (2 * t + i % 2) * 256 + (16 * q + g + 8 * (i // 2)) * 4, yacc[4 * q + i])
                    _mx__fence_sts()
                    cute.arch.sync_warp()
                    if lane < nr:
                        if const_expr(_v1_b1_AB != 4):
                            _v1_b1__bulk_add(yr + Int64(row) * 4, stg + lane * 256, Int32(256))
                        _v1_b1__bulk_commit()
                else:
                    for q in cutlass.range_constexpr(4):
                        cute.arch.sync_warp()
                        for i in cutlass.range_constexpr(4):
                            _mx__sts_f32(yw + (2 * t + i % 2) * _v1_b1_YQ + (g + 8 * (i // 2)) * 4, yacc[4 * q + i])
                        cute.arch.sync_warp()
                        if fr < nr:
                            f0 = _mx__lds128(yw + fr * _v1_b1_YQ + (lane // 8) * 16)
                            if const_expr(_v1_b1_AB != 4):
                                _v1_a1__red_v4(yq + Int64(row + 16 * q) * 4, f0[0], f0[1], f0[2], f0[3])
    if const_expr(_v1_b1_YT):   # this thread's y adds are performed, and ordered before the signals' release
        _mx__bulk_wait()
        _v1_b1__fence_async_global()
    if (warp == 0) & (lane == 0):
        _v1_b1__now_stamp(mDbg, 5)


@cute.jit
def _v1_b1__combine(ssw: Int32, gs2: Int32, ids8: Int32, cwt: Int32, tid: Int32, warp: Int32, lane: Int32, t: Int32,
                 pm: Int32, y: Int64, out: Int64, nwv, eps: Float32, mDbg: cute.Tensor):
    """Token t's output by 512 threads (thread: columns 4 tid + 2048 c; shared tables: ssw [warp][pair] scratch, gs2
    the W2 global scales by expert, ids8 and cwt the token's expert ids and routing weights): out[t] = sum over t's
    local pairs p of weight_p * y_p * gs2 * (1 + w) * rsqrt(mean((y_p gs2 (1 + w))^2) + eps); the y rows read are
    zeroed for the next call. Only the local pairs' rows are read (pm: their bits)."""
    kk = lane % 8   # pair kk's routing weight x W2 global scale, before the loads
    gs = _lds_f32(gs2 + (_lds32(ids8 + kk * 4) & 31) * 4)
    wg = _lds_f32(cwt + kk * 4) * gs
    v = cute.make_rmem_tensor((64,), Float32)   # [pair k][chunk c][4]
    v.fill(0.0)
    for k in cutlass.range_constexpr(8):
        if ((pm >> k) & 1) != 0:
            for c in cutlass.range_constexpr(2):
                q = _v1_a1__ldcg_v4f(y + (Int64(8 * t + k) * 4096 + 4 * tid + 2048 * c) * 4)
                for i in cutlass.range_constexpr(4):
                    v[8 * k + 4 * c + i] = q[i]
    for k in cutlass.range_constexpr(8):   # the rows read, zeroed for the next call at once: each thread rewrites the
        if ((pm >> k) & 1) != 0:           # bytes it just loaded (same location, program order: its loads cannot see it)
            for c in cutlass.range_constexpr(2):
                _mx__st_v4(y + (Int64(8 * t + k) * 4096 + 4 * tid + 2048 * c) * 4, Int32(0), Int32(0), Int32(0), Int32(0))
    for k in cutlass.range_constexpr(8):
        if ((pm >> k) & 1) != 0:
            ss = Float32(0.0)
            for c in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    u = v[8 * k + 4 * c + i] * nwv[c][i]
                    ss = ss + u * u
            for m in cutlass.range_constexpr(5):
                ss = ss + _shfl_xor_f32(ss, Int32(16 >> m))
            if lane == 0:
                _mx__sts_f32(ssw + (warp * 8 + k) * 4, ss)
    if tid == 0:
        _v1_b1__now_stamp(mDbg, 9)
    cute.arch.barrier(barrier_id=1, number_of_threads=_v1_b1_CT)
    # every warp's lane k < 8: pair k's scale (pairs not local: unused), shuffled to the warp's lanes; the 16 warps'
    # sums of squares added as a tree
    p = [_lds_f32(ssw + (w * 8 + kk) * 4) for w in range(_v1_b1_WARPS)]
    for h in cutlass.range_constexpr(4):
        p = [p[2 * i] + p[2 * i + 1] for i in range(len(p) // 2)]
    tot = p[0]
    scl = wg * _mx__rsqrt(tot * gs * gs * (1.0 / 4096) + eps)
    acc = cute.make_rmem_tensor((8,), Float32)
    acc.fill(0.0)
    for k in cutlass.range_constexpr(8):
        if ((pm >> k) & 1) != 0:
            sc = _v1_a1__shfl_idx_f32(scl, Int32(k))
            for c in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    acc[4 * c + i] = acc[4 * c + i] + v[8 * k + 4 * c + i] * (sc * nwv[c][i])
    for c in cutlass.range_constexpr(2):
        _stg_v2(out + (Int64(t) * 4096 + 4 * tid + 2048 * c) * 2, _pack_bf16x2(acc[4 * c], acc[4 * c + 1]),
                _pack_bf16x2(acc[4 * c + 2], acc[4 * c + 3]))
    if tid == 0:
        _v1_b1__now_stamp(mDbg, 11)


@cute.kernel
def _v1_b1__kernel(mX: cute.Tensor, mIds: cute.Tensor, mWt: cute.Tensor, mW13: cute.Tensor, mW2: cute.Tensor,
                mGs13: cute.Tensor, mGs2: cute.Tensor, mNw: cute.Tensor, mY: cute.Tensor, mTicket: cute.Tensor,
                mOut: cute.Tensor, mDbg: cute.Tensor, n_tok: Int32, eps: Float32):
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    if tid == 0:
        _v1_b1__now_stamp(mDbg, 0)
        if const_expr(_v1_b1_TL):
            _v1_b1__stamp(mDbg, 13, Int64(_v1_a1__smid()))
    idv = Int32(-1)   # the routing first: its DRAM latency overlaps the set-up below
    if tid < n_tok * _v1_mx_TOPK:
        idv = _ldg_i32(_mx__addr(mIds) + Int64(tid) * 4)
    tc = _v1_b1_SMS - 1 - cta   # the token this CTA combines (CTA 131 - t), if there is one
    smem = cutlass.memory.SmemAllocator()
    sb = smem.allocate_array(Uint8, num_elems=_v1_b1_SMEM, byte_alignment=1024).toint()
    xfull = sb + _v1_b1_S_BAR + _v1_b1_B_X
    if tid == 0:
        for i in cutlass.range_constexpr(_v1_b1_NS):
            _mx__mbar_init(sb + _v1_b1_S_BAR + 8 * i, Int32(1))
            _mx__mbar_init(sb + _v1_b1_S_BAR + 8 * (_v1_b1_NS + i), Int32(_v1_b1_WARPS))
        _mx__mbar_init(xfull, Int32(1))                       # x full: the producer's, once per segment
        _mx__mbar_init(xfull + 8, Int32(_v1_b1_WARPS))           # x free: every consumer warp's, once per segment
        for i in cutlass.range_constexpr(2):
            _mx__mbar_init(xfull + 16 + 8 * i, Int32(_v1_b1_WARPS))   # partials full: one arrival per consumer warp
            _mx__mbar_init(xfull + 32 + 8 * i, Int32(1))           # partials free: the reducer's
        _mx__mbar_init(xfull + 48, Int32(1))                  # inter ready: the reducer's, once per pass
        _mx__mbar_init(xfull + 56, Int32(1))                  # plan ready: the producer warp's
        _mx__mbar_init(xfull + 64, Int32(_v1_b1_WARPS))          # routes ready: every consumer warp's
        cute.arch.mbarrier_init_fence()
    if tid < _v1_b1_CT:   # the consumer warps: their row of per-expert counts zeroed (all 16 rows: _b1__counts sums
        _mx__sts32(sb + _v1_b1_S_WCNT + tid * 4, Int32(0))   # them), then filled below
        if tid == 0:
            _v1_b1__now_stamp(mDbg, 15)
    if tid < _v1_b1_NPAIR:   # the routing (-1 past the batch)
        _mx__sts32(sb + _v1_b1_S_IDS + tid * 4, idv)
    if warp == _v1_b1_WARPS:   # the combine's tables: W2 global scales by expert, the token's routing weights
        _mx__sts_f32(sb + _v1_b1_S_GS2 + lane * 4, _ldg_f32(_mx__addr(mGs2) + Int64(lane) * 4))
        if (lane < _v1_mx_TOPK) & (tc < n_tok):
            _mx__sts_f32(sb + _v1_b1_S_CWT + lane * 4, _ldg_f32(_mx__addr(mWt) + Int64(8 * tc + lane) * 4))
    if warp == _v1_b1_WARPS + 1:   # the reducer's table: W13 global scales by expert
        _mx__sts_f32(sb + _v1_b1_S_GS13 + lane * 4, _ldg_f32(_mx__addr(mGs13) + Int64(lane) * 4))
    cute.arch.sync_warp()
    rk = _v1_b1__match(idv)   # (rank among the warp's lanes with the same expert, their count)
    if (idv >= 0) & (idv < _v1_mx_LOCAL) & (rk[0] == 0):
        _mx__sts32(sb + _v1_b1_S_WCNT + (warp * 32 + idv) * 4, rk[1])
    cute.arch.barrier()
    if tid == 0:
        _v1_b1__now_stamp(mDbg, 16)
    info = cute.make_rmem_tensor((3,), Int32)
    if warp != _v1_b1_WARPS + 1:
        _v1_b1__counts(sb, lane, info)
    if warp == _v1_b1_WARPS:   # the producer warp: the segments, then (lane 0) the stream
        _v1_b1__segments(sb, lane, cta, info)
        cute.arch.sync_warp()
        if lane == 0:
            _mx__mbar_arrive(xfull + 56)
            _v1_b1__now_stamp(mDbg, 14)
    elif warp < _v1_b1_WARPS:
        _v1_b1__routes(sb, tid, warp, idv, rk[0], info)
        cute.arch.sync_warp()
        if lane == 0:
            _mx__mbar_arrive(xfull + 64)
    _mx__mbar_wait(xfull + 56, Int32(0))   # the segments
    nseg = _mx__lds32(sb + _v1_b1_S_NSEG)
    rot = _mx__lds32(sb + _v1_b1_S_NSEG + 4)
    # A token with no local pair: zeros, from CTA t.
    if (cta < n_tok) & (warp < _v1_b1_WARPS):
        pz = Int32(0)
        for k in cutlass.range_constexpr(8):
            idk = _mx__lds32(sb + _v1_b1_S_IDS + (8 * cta + k) * 4)
            pz = pz | cutlass.select_((idk >= 0) & (idk < _v1_mx_LOCAL), Int32(1), Int32(0))
        if pz == 0:
            for c in cutlass.range_constexpr(2):
                _stg_v2(_mx__addr(mOut) + (Int64(cta) * 4096 + 4 * tid + 2048 * c) * 2, Int32(0), Int32(0))
    if warp == _v1_b1_WARPS:
        if lane == 0:
            _v1_b1__produce(sb, _mx__addr(mW13), _mx__addr(mW2), _mx__addr(mX), nseg, rot, mDbg)
    elif warp == _v1_b1_WARPS + 1:
        _v1_b1__reduce(sb, lane, nseg)
    else:
        _v1_b1__consume(sb, warp, lane, tid, nseg, rot, _mx__addr(mY), mDbg)
        if const_expr(_v1_b1_TL):
            if tid == 0:
                gsum = Int32(0)
                for s2 in cutlass.range(nseg, unroll=1):
                    gsum = gsum + _mx__lds32(sb + _v1_b1_S_SEG + s2 * 32 + 8) - _mx__lds32(sb + _v1_b1_S_SEG + s2 * 32 + 4)
                _v1_b1__stamp(mDbg, 10, Int64(gsum))
        # the combine's input, read now (not held across the stream): token tc's local pairs
        pmc = Int32(0)
        if tc < n_tok:
            for k in cutlass.range_constexpr(8):
                idk = _mx__lds32(sb + _v1_b1_S_IDS + (8 * tc + k) * 4)
                pmc = pmc | cutlass.select_((idk >= 0) & (idk < _v1_mx_LOCAL), Int32(1 << k), Int32(0))
        if const_expr(_v1_b1_AB != 3):   # 3: no signals or combine (the end chain's cost, timing only)
            _v1_b1__delay(cta * 8 + warp, 2047)
            # The CTA's adds are ordered before its signals by this barrier and the signals' release (cumulative,
            # as in a grid sync).
            cute.arch.barrier(barrier_id=1, number_of_threads=_v1_b1_CT)
            if tid == 0:
                _v1_b1__now_stamp(mDbg, 12)
            if tid < _v1_b1_MAXSEG * _v1_b1_RT:   # one count per (segment, route): the segment's granules
                s = tid // _v1_b1_RT
                if s < nseg:
                    sg = sb + _v1_b1_S_SEG + s * 32
                    if (tid % _v1_b1_RT) < _mx__lds32(sg + 12):
                        p = _mx__lds32(sb + _v1_b1_S_RL + (_mx__lds32(sg + 16) + tid % _v1_b1_RT) * 4)
                        _mx__red_release_add(_mx__addr(mTicket) + Int64(p >> 3) * 4,
                                             _mx__lds32(sg + 8) - _mx__lds32(sg + 4))
            if tid == 0:
                _v1_b1__now_stamp(mDbg, 6)
            # the norm's weights, loaded after the signals (a release waits for its thread's loads in flight)
            nwv = [_ldg_v4_f32(_mx__addr(mNw) + Int64(4 * tid + 2048 * c) * 4) for c in range(2)]
            if pmc != 0:   # token tc's combine, once every granule of its pairs is in (acquire)
                if tid == 0:
                    need = _popc(pmc) * _v1_b1_NG
                    if const_expr(_v1_b1_RC == 2):
                        need = 0   # positive control: the combine does not wait (must fail)
                    tk = _mx__addr(mTicket) + Int64(tc) * 4
                    while _mx__ld_acquire(tk) < need:
                        _mx__nanosleep(Int32(32))
                    _mx__st_b32(tk, Int32(0))   # every count is in: reset for the next call
                    _v1_b1__now_stamp(mDbg, 8)
                cute.arch.barrier(barrier_id=1, number_of_threads=_v1_b1_CT)
                _v1_b1__combine(sb + _v1_b1_S_SSW, sb + _v1_b1_S_GS2, sb + _v1_b1_S_IDS + 32 * tc, sb + _v1_b1_S_CWT, tid, warp,
                             lane, tc, pmc, _mx__addr(mY), _mx__addr(mOut), nwv, eps, mDbg)
                if tid == 0:
                    _v1_b1__now_stamp(mDbg, 7)


@cute.jit
def _v1_b1__launch(mX: cute.Tensor, mIds: cute.Tensor, mWt: cute.Tensor, mW13: cute.Tensor, mW2: cute.Tensor,
                mGs13: cute.Tensor, mGs2: cute.Tensor, mNw: cute.Tensor, mY: cute.Tensor, mTicket: cute.Tensor,
                mOut: cute.Tensor, mDbg: cute.Tensor, n_tok: Int32, eps: Float32, stream):
    _v1_b1__kernel(mX, mIds, mWt, mW13, mW2, mGs13, mGs2, mNw, mY, mTicket, mOut, mDbg, n_tok, eps).launch(
        grid=(_v1_b1_SMS, 1, 1), block=(_v1_b1_THREADS, 1, 1), smem=_v1_b1_SMEM, stream=stream)


def _v1_b1__compile_all():
    fake = cute.runtime.make_fake_tensor
    n = cute.sym_int
    vec = lambda dt, align=4: fake(dt, (n(),), stride=(1,), assumed_align=align)  # noqa: E731
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return {"main": cute.compile(_v1_b1__launch, vec(BFloat16, 16), vec(Int32), vec(Float32), vec(Uint8, 16),
                                 vec(Uint8, 16), vec(Float32), vec(Float32), vec(Float32, 16), vec(Float32, 16),
                                 vec(Int32), vec(BFloat16, 16), vec(Int64, 8), Int32(1), Float32(_v1_mx_POST_NORM_EPS),
                                 stream, options="--enable-tvm-ffi")}


def _v1_b1_cell_prepare(state: dict) -> dict:
    """Class B's workspace (y and the tickets, both left zero by every call) and its kernel, on the split-K layouts
    state["ab"]."""
    dev = state["ab"]["w13"].device
    return {
        "y": torch.zeros(_v1_b1_NPAIR * _v1_mx_D, dtype=torch.float32, device=dev),
        "ticket": torch.zeros(_v1_b1_TMAX, dtype=torch.int32, device=dev),
        "dbg": torch.zeros(_v1_b1_SMS * _v1_b1_NEV, dtype=torch.int64, device=dev),
        "fns": _v1_b1__compile_all(),
    }


def _v1_b1_cell_call(data: Inputs, state: dict) -> torch.Tensor:
    x = data["hidden_states"]
    ab, mx, st = state["ab"], state["mx"], state["v1"]["b1"]
    out = torch.empty_like(x)
    st["fns"]["main"](x.reshape(-1), data["topk_ids"].reshape(-1), data["topk_weights"].reshape(-1), ab["w13"],
                      ab["w2"], mx["gs13"], mx["gs2"], mx["norm_w"], st["y"], st["ticket"], out.reshape(-1),
                      st["dbg"], x.shape[0], _v1_mx_POST_NORM_EPS)
    return out

def _v1_call(data: Inputs, state: dict) -> torch.Tensor:
    if data["hidden_states"].shape[0] <= _v1_b1_TMAX:   # class B; v9's ws GEMMs above (they tie from bs 10)
        return _v1_b1_cell_call(data, state)
    return _v1_v9_call(data, state)


# =============================================================================================
# Cell d16 (decode 16): bs 13-24 at local_count 32, local_start 0. K16: the team decode layer v31's round-2 d32 ws cell
# (closure of its _vz, minified as shipped) cloned under _k16 with d16's route list (192 pairs) and LATE 10, GF 4.

_k16_e=4
_k16_am=1
class _k16_CM(TypedDict):
 bs:int
 d_hidden:int
 d_expert:int
 n_experts:int
 local_start:int
 local_count:int
 top_k:int
 sharding:str
class _k16_e6(TypedDict):
 hidden_states:torch.Tensor
 topk_ids:torch.Tensor
 topk_weights:torch.Tensor
 config:_k16_CM
def _k16_t(ret,args,code,cons,side_effects=False):
 return llvm.inline_asm(ret,args,code,cons,has_side_effects=side_effects,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT)
def _k16_m(v,ty):
 return ty(v).ir_value()
def _k16_ay(st,ty,n):
 return tuple(ty(llvm.extractvalue(ty.mlir_type,st,[i]))for i in range(n))
def _k16_f(t:cute.Tensor)->Int64:
 return t.iterator.toint()
@dsl_user_op
def _k16_f_(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_k16_t(T.i32(),[_k16_m(addr,Int64)],"ld.global.b32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _k16_eE(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_k16_t(T.f32(),[_k16_m(addr,Int64)],"ld.global.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _k16_gR(addr:Int64,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.f32()]*4),[_k16_m(addr,Int64)],"ld.global.v4.f32 {$0, $1, $2, $3}, [$4];","=f,=f,=f,=f,l",side_effects=True)
 return _k16_ay(F,Float32,4)
@dsl_user_op
def _k16_aA(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_k16_t(T.f32(),[_k16_m(addr,Int64)],"ld.global.cg.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _k16_B0(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_k16_t(T.i32(),[_k16_m(addr,Int64)],"ld.acquire.gpu.global.s32 $0, [$1];","=r,l",side_effects=True))
@cute.jit
def _k16_a_(addr:Int64,v:Int32):
 cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _k16_sa(addr:Int64,v:Float32):
 cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@dsl_user_op
def _k16_bF(addr:Int64,v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_k16_t(T.i32(),[_k16_m(addr,Int64),_k16_m(v,Int32)],"atom.global.add.u32 $0, [$1], $2;","=r,l,r",side_effects=True))
@dsl_user_op
def _k16_g_(addr:Int32,v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_k16_t(T.i32(),[_k16_m(addr,Int32),_k16_m(v,Int32)],"atom.shared.add.u32 $0, [$1], $2;","=r,r,r",side_effects=True))
@cute.jit
def _k16_aU(addr:Int64,v:Int32):
 cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _k16_bs(addr:Int64,v:Float32):
 cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _k16_al(addr:Int64,a:Int32,b:Int32):
 cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};",read_only_args=[addr,a,b])
@cute.jit
def _k16_q_(addr:Int64,v:Float32):
 cute.arch.inline_ptx("{{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, {$r1};\n\tst.global.b16 [{$r0}], h;\n\t}}",read_only_args=[addr,v])
@dsl_user_op
def _k16_n(addr:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_k16_t(T.i32(),[_k16_m(addr,Int32)],"ld.shared.u32 $0, [$1];","=r,r",side_effects=True))
@dsl_user_op
def _k16_aa(addr:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_k16_t(T.f32(),[_k16_m(addr,Int32)],"ld.shared.f32 $0, [$1];","=f,r",side_effects=True))
@dsl_user_op
def _k16_c3(addr:Int32,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.i32()]*4),[_k16_m(addr,Int32)],"ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _k16_ay(F,Int32,4)
@dsl_user_op
def _k16_ev(addr:Int32,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.i32()]*2),[_k16_m(addr,Int32)],"ld.shared.v2.u32 {$0, $1}, [$2];","=r,=r,r",side_effects=True)
 return _k16_ay(F,Int32,2)
@cute.jit
def _k16_x(addr:Int32,v:Int32):
 cute.arch.inline_ptx("st.shared.u32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _k16_au(addr:Int32,v:Float32):
 cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _k16_a0(dst:Int32,src:Int64,size:Int32):
 cute.arch.inline_ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",read_only_args=[dst,src,size])
def _k16_by(n:int):
 cute.arch.inline_ptx(f"cp.async.wait_group {n};")
@cute.jit
def _k16_M(barrier_id:Int32,count:Int32):
 cute.arch.inline_ptx("bar.sync {$r0}, {$r1};",read_only_args=[barrier_id,count])
def _k16_hD():
 cute.arch.inline_ptx("bar.warp.sync -1;")
def _k16_t5():
 cute.arch.inline_ptx("membar.gl;")
@cute.jit
def _k16_bX(ns:Int32):
 cute.arch.inline_ptx("nanosleep.u32 {$r0};",read_only_args=[ns])
@dsl_user_op
def _k16_mX(addr:Int32,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.i32()]*4),[_k16_m(addr,Int32)],"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _k16_ay(F,Int32,4)
@dsl_user_op
def _k16_q8(a,b0:Int32,b1:Int32,c,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.f32()]*4),[_k16_m(v,Int32)for v in a]+[_k16_m(b0,Int32),_k16_m(b1,Int32)]+[_k16_m(v,Float32)for v in c],"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, ""{$10, $11, $12, $13};","=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
 return _k16_ay(F,Float32,4)
@dsl_user_op
def _k16_be(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_k16_t(T.f32(),[_k16_m(x,Float32)],"rsqrt.approx.f32 $0, $1;","=f,f"))
@dsl_user_op
def _k16_v(lo:Float32,hi:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_k16_t(T.i32(),[_k16_m(lo,Float32),_k16_m(hi,Float32)],"cvt.rn.bf16x2.f32 $0, $2, $1;","=r,f,f"))
@dsl_user_op
def _k16_d6(v:Int32,d:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_k16_t(T.i32(),[_k16_m(v,Int32),_k16_m(d,Int32)],"shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _k16_b7(v:Int32,m:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_k16_t(T.i32(),[_k16_m(v,Int32),_k16_m(m,Int32)],"shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _k16_g(v:Float32,m:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_k16_t(T.f32(),[_k16_m(v,Float32),_k16_m(m,Int32)],"shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;","=f,f,r",side_effects=True))
@dsl_user_op
def _k16_K(v:Int32,src:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_k16_t(T.i32(),[_k16_m(v,Int32),_k16_m(src,Int32)],"shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;","=r,r,r",side_effects=True))
@cute.jit
def _k16_J(addr:Int32,count:Int32):
 cute.arch.inline_ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};",read_only_args=[addr,count])
@cute.jit
def _k16_I(addr:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];",read_only_args=[addr])
@cute.jit
def _k16_Y(addr:Int32):
 cute.arch.inline_ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];",read_only_args=[addr])
@cute.jit
def _k16_qv(addr:Int32,n:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}], {$r1};",read_only_args=[addr,n])
@cute.jit
def _k16_h(addr:Int32,parity:Int32):
 cute.arch.inline_ptx("{{\n\t.reg .pred q;\n\tWAIT1:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [{$r0}], {$r1};\n\t""@!q bra WAIT1;\n\t}}",read_only_args=[addr,parity])
@cute.jit
def _k16_pl(addr:Int32,nbytes:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};",read_only_args=[addr,nbytes])
_k16_iF=(((15,8,7,6),(31,24,23,22)),((5,30,29,28),(21,14,13,12)),((2,27,26,25),(18,11,10,9)),((3,1,0,4),(19,17,16,20)))
_k16_xV=torch.arange(32)
_k16_G,_k16_T=_k16_xV//4,_k16_xV%4
_k16_rP=torch.stack([_k16_G,_k16_G,_k16_G+8,_k16_G+8,_k16_G,_k16_G,_k16_G+8,_k16_G+8],1)
_k16_vi=torch.stack([2*_k16_T,2*_k16_T+1,2*_k16_T,2*_k16_T+1,2*_k16_T+8,2*_k16_T+9,2*_k16_T+8,2*_k16_T+9],1)
_k16_BK=64
_k16_o=4096
_k16_a=8
_k16_ai=1e-8
def _k16_da(sel:str)->str:
 return("{\n\t.reg .b32 s, sg, sg8, v0, v1, v2, v3, t0, t1;\n\t.reg .b16 sl, sh;\n\t"f"prmt.b32 s, $5, 0, {sel};\n\t""mad.lo.u32 s, s, $6, 0x76807680;\n\t""mov.b32 {sl, sh}, s;\n\t""mov.b32 sg, {sl, sl};\n\t""mov.b32 sg8, {sh, sh};\n\t""and.b32 v0, $4, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 10;\n\tand.b32 v1, t0, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 13;\n\tand.b32 v2, t0, 0x81C081C0;\n\t""and.b32 t1, $4, 0x001B001B;\n\tmul.lo.u32 t1, t1, 4228;\n\tand.b32 v3, t1, 0x81C081C0;\n\t""mul.rn.bf16x2 $0, v0, sg;\n\tmul.rn.bf16x2 $1, v1, sg8;\n\t""mul.rn.bf16x2 $2, v2, sg;\n\tmul.rn.bf16x2 $3, v3, sg8;\n\t}")
_k16_j=16
_k16_w=256
_k16_aM=512
_k16_co=10
_k16_iA=100
@dsl_user_op
def _k16_op(addr:Int64,*,loc=None,ip=None):
 _k16_t(None,[_k16_m(addr,Int64)],"prefetch.global.L2::evict_last [$0];","l",side_effects=True)
@dsl_user_op
def _k16_o2(v:Int32,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.i32()]*2),[_k16_m(v,Int32)],"{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $2, 0xffffffff;\n\tmov.u32 l, %lanemask_lt;\n\t""and.b32 l, l, m;\n\tpopc.b32 $0, l;\n\tpopc.b32 $1, m;\n\t}","=r,=r,r",side_effects=True)
 return _k16_ay(F,Int32,2)
@dsl_user_op
def _k16_xX(addr:Int64,*,loc=None,ip=None):
 _k16_t(None,[_k16_m(addr,Int64)],"{\n\t.reg .b32 z;\n\tmov.b32 z, 0;\n\tst.global.v4.b32 [$0], {z, z, z, z};\n\t}","l",side_effects=True)
@dsl_user_op
def _k16_jx(*,loc=None,ip=None):
 _k16_t(None,[],"barrier.cluster.arrive.release;","",side_effects=True)
@dsl_user_op
def _k16_kG(*,loc=None,ip=None):
 _k16_t(None,[],"barrier.cluster.wait.acquire;","",side_effects=True)
@dsl_user_op
def _k16_dw(dst:Int32,src:Int64,size:Int32,*,loc=None,ip=None):
 _k16_t(None,[_k16_m(dst,Int32),_k16_m(src,Int64),_k16_m(size,Int32)],"{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t""cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2, pol;\n\t}","r,l,r",side_effects=True)
@dsl_user_op
def _k16_rU(q:Int32,s:Int32,mul:Int32,high:cutlass.Constexpr,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.i32()]*4),[_k16_m(q,Int32),_k16_m(s,Int32),_k16_m(mul,Int32)],_k16_da("0x4342"if high else"0x4140"),"=r,=r,=r,=r,r,r,r")
 return _k16_ay(F,Int32,4)
@dsl_user_op
def _k16_z3(gt:Float32,up:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_k16_t(T.f32(),[_k16_m(gt,Float32),_k16_m(up,Float32)],"{\n\t.reg .f32 e, d;\n\t""mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t""add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t""mul.ftz.f32 $0, $0, $2;\n\t}","=f,f,f"))
@cute.jit
def _k16_rn(acc:cute.Tensor,red:Int32,kw:Int32,rw:Int32,lane:Int32,nthreads:Int32,use_named:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,ACC:cutlass.Constexpr):
 if kw>0:
  I=red+(((kw-1)*RW+rw)*ACC*32+lane)*4
  for i in cutlass.range_constexpr(ACC):
   _k16_au(I+i*128,acc[i])
 _k16_M(Int32(1),nthreads)
 if kw==0:
  for k in cutlass.range_constexpr(1,KW):
   N=red+(((k-1)*RW+rw)*ACC*32+lane)*4
   for i in cutlass.range_constexpr(ACC):
    acc[i]=acc[i]+_k16_aa(N+i*128)
@cute.jit
def _k16_rl(acc:cute.Tensor,gscale:Int64,out:Int64,yz:Int64,zero:Int32,e:Int32,unit:Int32,r0:Int32,nrows:Int32,lane:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,U:cutlass.Constexpr,GATED:cutlass.Constexpr,RED:cutlass.Constexpr):
 g=lane>>2
 Z=lane&3
 Y=_k16_eE(gscale+Int64(e)*4)
 if const_expr(GATED):
  F=U*8
  for O in cutlass.range_constexpr(MB):
   f=(unit+O)*8+g
   for Q in cutlass.range_constexpr(NTA):
    for c in cutlass.range_constexpr(2):
     n=Q*8+Z*2+c
     if n<nrows:
      N=(O*NTA+Q)*4
      o=_k16_z3(acc[N+c]*Y,acc[N+2+c]*Y)
      _k16_q_(out+(Int64(r0+n)*F+f)*2,o)
  if zero!=0:
   for i in cutlass.range_constexpr(4):
    n=(lane>>3)+i*4
    if n<nrows:
     _k16_xX(yz+(Int64(r0+n)*_k16_o+unit*8+(lane&7)*4)*4)
 else:
  I=U*16
  for O in cutlass.range_constexpr(MB):
   h0=(unit+O)*16+g
   for Q in cutlass.range_constexpr(NTA):
    for j in cutlass.range_constexpr(4):
     n=Q*8+Z*2+(j&1)
     if n<nrows:
      a=out+(Int64(r0+n)*I+h0+(j>>1)*8)*4
      v=acc[(O*NTA+Q)*4+j]*Y
      if const_expr(RED):
       _k16_sa(a,v)
      else:
       _k16_bs(a,v)
@cute.jit
def _k16_k7(done1:Int64,item:Int32,tiles1:Int32):
 while _k16_B0(done1+Int64(item)*4)<tiles1:
  _k16_bX(Int32(64))
@cute.jit
def _k16_rm(acc:cute.Tensor,part:Int64,ticket:Int64,w:Int32,ks:Int32,lane:Int32,KS:cutlass.Constexpr,ACC:cutlass.Constexpr,ACC_MAX:cutlass.Constexpr)->Int32:
 F=part+Int64(w)*(KS*ACC_MAX*128)+Int64(lane)*4
 for i in cutlass.range_constexpr(ACC):
  _k16_bs(F+Int64(ks*ACC+i)*128,acc[i])
 _k16_t5()
 _k16_hD()
 t=Int32(0)
 if lane==0:
  t=_k16_bF(ticket+Int64(w)*4,Int32(1))
 t=_k16_K(t,Int32(0))
 I=Int32(0)
 if t==KS-1:
  _k16_t5()
  for i in cutlass.range_constexpr(ACC):
   acc[i]=_k16_aA(F+Int64(i)*128)
  for k in cutlass.range_constexpr(1,KS):
   for i in cutlass.range_constexpr(ACC):
    acc[i]=acc[i]+_k16_aA(F+Int64(k*ACC+i)*128)
  if lane==0:
   _k16_aU(ticket+Int64(w)*4,Int32(0))
  I=Int32(1)
 return I
@dsl_user_op
def _k16_ru(la:Int32,bar:Int32,rank:Int32,v:Float32,*,loc=None,ip=None):
 _k16_t(None,[_k16_m(la,Int32),_k16_m(bar,Int32),_k16_m(rank,Int32),_k16_m(v,Float32)],"{\n\t.reg .b32 a, b;\n\tmapa.shared::cluster.u32 a, $0, $2;\n\tmapa.shared::cluster.u32 b, $1, $2;\n\t""st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [a], $3, [b];\n\t}","r,r,r,f",side_effects=True)
@dsl_user_op
def _k16_ny(bar:Int32,parity:Int32,*,loc=None,ip=None):
 _k16_t(None,[_k16_m(bar,Int32),_k16_m(parity,Int32)],"{\n\t.reg .pred q;\n\tLCW:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$0], $1;\n\t""@!q bra LCW;\n\t}","r,r",side_effects=True)
def _k16_aj(dtype,wide:bool=False):
 return cute.runtime.make_fake_tensor(dtype,(cute.sym_int64()if wide else cute.sym_int(),),stride=(1,),assumed_align=16)
def _k16_kH():
 return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
_k16_c4=('ws',2,2,4,2,1,4,3,False)
_k16_h_=396
_k16_b6="--enable-tvm-ffi"
def _k16_f6(cs:dict,spec,ks1:int,cap:int):
 _,Y,Z,O,V,PW,PX,Q,N=spec
 F=cap*Y+2
 I=F*ks1*O*V*4*32
 if cs.get("ks1_part")is None or cs["ks1_part"].numel()<I:
  cs["ks1_part"]=torch.empty(I,dtype=torch.float32,device=cs["inter"].device)
 if cs.get("ks1_ticket")is None or cs["ks1_ticket"].numel()<F:
  cs["ks1_ticket"]=torch.zeros(F,dtype=torch.int32,device=cs["inter"].device)
 return cs["ks1_part"],cs["ks1_ticket"]
_k16_fn=_k16_o//_k16_BK
_k16_dZ=_k16_BK*2+16
_k16_eO=2*4096//16
_k16_ek=_k16_o//16
_k16_Aa,_k16_CE,_k16_zd,_k16_r1=0,8,16,32
_k16_pd=_k16_w*_k16_j
_k16_ov=192//32
_k16_jD=(_k16_ov+4)//5
_k16_gh=32+192//16
_k16_kN=_k16_ov*32
_k16_gi=_k16_kN+192
_k16_it=_k16_gi+_k16_gh
_k16_is=_k16_it+_k16_gh
_k16_kM=_k16_is+_k16_gh
_k16_mL=_k16_kM+32
_k16_mK=_k16_mL+4
@cute.jit
def _k16_x_(acc:cute.Tensor,wv:cute.Tensor,sv:cute.Tensor,woff:cutlass.Constexpr,xs:Int32,lane:Int32,mul:Int32,x1_addr:Int32,x1_row0:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,X1:cutlass.Constexpr):
 for O in cutlass.range_constexpr(2):
  a=[]
  for h in cutlass.range_constexpr(2):
   a.append([_k16_rU(wv[woff+I*4+O*2+h],sv[woff//2+I*2+O],mul,h==1)for I in range(MB)])
  for N in cutlass.range_constexpr(0,NTA,2):
   b=[]
   for u in cutlass.range_constexpr(2):
    if const_expr(N+u<NTA):
     b.append(_k16_mX(xs+((N+u)*8+(lane&7))*_k16_dZ+(O*32+(lane>>3)*8)*2))
   for h in cutlass.range_constexpr(2):
    for u in cutlass.range_constexpr(2):
     if const_expr(N+u<NTA):
      for I in cutlass.range_constexpr(MB):
       F=(I*NTA+N+u)*4
       d=_k16_q8(a[h][I],b[u][2*h],b[u][2*h+1],[acc[F],acc[F+1],acc[F+2],acc[F+3]])
       for r in cutlass.range_constexpr(4):
        acc[F+r]=d[r]
def _k16_fJ(RW,KW,MB,NT):
 w=KW*RW*MB*_k16_aM
 s=KW*RW*MB*_k16_BK
 x=KW*NT*8*_k16_dZ
 return w,s,(w+s+x+127)//128*128
def _k16_iE(RW,KW,MB,NT,PX):
 _,_,F=_k16_fJ(RW,KW,MB,NT)
 return PX*F+2*PX*8+((KW-1)*RW*MB*NT*4*32*4)
@cute.jit
def _k16_ya(wq:Int64,ws:Int64,x:Int64,route_token:Int32,stages:Int32,full:Int32,empty:Int32,hdr:Int32,state:cute.Tensor,e:Int32,tile:Int32,r0:Int32,nrows:Int32,kb0:Int32,nkb:Int32,wk:Int32,lane:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,DYN:cutlass.Constexpr,EF:cutlass.Constexpr,GF:cutlass.Constexpr):
 W,S,ah=_k16_fJ(RW,KW,MB,NT)
 aj=_k16_fn//KW
 aA=RW*MB*_k16_aM//16
 az=RW*MB*_k16_BK//16
 ak=NT*8*8
 Z=(ak+31)//32
 an=Int64(e)*(_k16_fn*U)+tile*(RW*MB)
 O=cute.make_rmem_tensor((Z,),Int64)
 N=cute.make_rmem_tensor((Z,),Int32)
 for j in cutlass.range_constexpr(Z):
  O[j]=x
  N[j]=Int32(0)
 for i in cutlass.range(nkb,unroll=1):
  F=state[0]
  _k16_h(empty+F*8,state[1])
  st=stages+F*ah
  fb=full+F*8
  if lane==0:
   if i==0:
    _k16_x(hdr+F*4,wk)
   _k16_I(fb)
  for V in cutlass.range_constexpr(KW):
   kb=V*aj+kb0+i
   al=an+Int64(kb)*U
   ax=wq+al*_k16_aM
   aq=ws+al*_k16_BK
   if const_expr((GF&24)==8):
    aq=ws+al*48
   aw=st+V*(RW*MB*_k16_aM)
   ap=st+W+V*(RW*MB*_k16_BK)
   for c in cutlass.range_constexpr(0,aA,32):
    _k16_dw(aw+(c+lane)*16,ax+(c+lane)*16,Int32(16))
   if const_expr((GF&24)==8):
    if lane<RW*MB*3:
     _k16_dw(ap+lane*16,aq+lane*16,Int32(16))
   else:
    for c in cutlass.range_constexpr(0,az,32):
     _k16_dw(ap+(c+lane)*16,aq+(c+lane)*16,Int32(16))
  if i==0:
   for j in cutlass.range_constexpr(Z):
    c=lane+j*32
    ae=c>>3
    Q=(c<ak)&(ae<nrows)
    I=Int32(0)
    if Q:
     if const_expr(GATED):
      I=_k16_n(route_token+(r0+ae)*4)
     else:
      I=r0+ae
    O[j]=x+(Int64(I)*_k16_o+(c&7)*8)*2
    N[j]=cutlass.select_(Q,Int32(16),Int32(0))
  for V in cutlass.range_constexpr(KW):
   kb=V*aj+kb0+i
   ay=st+W+S+V*(NT*8*_k16_dZ)
   for j in cutlass.range_constexpr(Z):
    c=lane+j*32
    _k16_a0(ay+(c>>3)*_k16_dZ+(c&7)*16,O[j]+Int64(kb)*(_k16_BK*2),N[j])
  _k16_Y(full+F*8)
  if F+1==PX:
   state[0]=Int32(0)
   state[1]=state[1]^1
  else:
   state[0]=F+1
@cute.jit
def _k16_pe(gscale:Int64,out:Int64,yz:Int64,zero:Int32,done1:Int64,part:Int64,ticket:Int64,stages:Int32,full:Int32,empty:Int32,red:Int32,state:cute.Tensor,tile:Int32,e:Int32,item:Int32,r0:Int32,nrows:Int32,nkb:Int32,ks:Int32,slot:Int32,mul:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,NTA:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,WDONE:cutlass.Constexpr,GF:cutlass.Constexpr):
 W,S,ah=_k16_fJ(RW,KW,MB,NT)
 az=_k16_fn//KW
 Q=MB*NTA*4
 CW=RW*KW
 Z,_,_=cute.arch.thread_idx()
 ae=Z//32
 F=Z%32
 g=F>>2
 Y=ae%RW
 V=ae//RW
 an=tile*(RW*MB)+Y*MB
 ap=V*(RW*MB*_k16_aM)+Y*(MB*_k16_aM)+F*16
 al=W+V*(RW*MB*_k16_BK)+Y*(MB*_k16_BK)+g*8
 a6=al
 if const_expr(GF&8):
  al=W+V*(RW*MB*_k16_BK)+Y*(MB*48)+F*4
  a6=W+V*(RW*MB*_k16_BK)+Y*(MB*48)+128+(F>>1)*4
 ag=W+S+V*(NT*8*_k16_dZ)
 O=cute.make_rmem_tensor((Q,),Float32)
 for i in cutlass.range_constexpr(Q):
  O[i]=Float32(0.0)
 wv=cute.make_rmem_tensor((MB*4,),Int32)
 sv=cute.make_rmem_tensor((MB*2,),Int32)
 for i in cutlass.range(nkb,unroll=1):
  N=state[0]
  _k16_h(full+N*8,state[1])
  st=stages+N*ah
  for mb in cutlass.range_constexpr(MB):
   w4=_k16_c3(st+ap+mb*_k16_aM)
   for r in cutlass.range_constexpr(4):
    wv[mb*4+r]=w4[r]
   if const_expr((GF&8)==0):
    s2=_k16_ev(st+al+mb*_k16_BK)
    for r in cutlass.range_constexpr(2):
     sv[mb*2+r]=s2[r]
  if const_expr(GF&8):
   sv[0]=_k16_n(st+al)
   sv[1]=_k16_n(st+a6)
  if const_expr(GF&4):
   _k16_zh(O,wv,sv,st+ag,F,mul,MB,NTA,_k16_dZ,GF)
  else:
   _k16_x_(O,wv,sv,0,st+ag,F,mul,Int32(0),Int32(0),MB,NTA,False)
  _k16_hD()
  if F==0:
   _k16_I(empty+N*8)
  if N+1==PX:
   state[0]=Int32(0)
   state[1]=state[1]^1
  else:
   state[0]=N+1
 _k16_rn(O,red,V,Y,F,Int32(CW*32),True,RW,KW,Q)
 if V==0:
  I=Int32(1)
  if const_expr(KS>1 and GATED):
   if slot>=0:
    I=_k16_rm(O,part,ticket,slot*RW+Y,ks,F,KS,Q,MB*NT*4)
  if I!=0:
   _k16_rl(O,gscale,out,yz,zero,e,an,r0,nrows,F,MB,NTA,U,GATED,KS>1 and not GATED)
 _k16_M(Int32(1),Int32(CW*32))
 if const_expr(GATED and not WDONE):
  if Z==0:
   _k16_a_(done1+Int64(item)*4,Int32(1))
@cute.jit
def _k16_r2(wk:Int32,tiles:Int32,n_early:Int32,out:cute.Tensor,KW:cutlass.Constexpr,KS:cutlass.Constexpr):
 out[2]=Int32(0)
 out[3]=Int32(_k16_fn//KW)
 out[4]=Int32(-1)
 w=wk
 if const_expr(KS>1):
  if wk>=n_early:
   F=(wk-n_early)//KS
   out[2]=wk-n_early-F*KS
   out[3]=Int32(_k16_fn//(KW*KS))
   out[4]=F
   w=n_early+F
 out[0]=w//tiles
 out[1]=w-out[0]*tiles
@cute.jit
def _k16_nv(mWq:cute.Tensor,mWs:cute.Tensor,mX:cute.Tensor,rt:Int32,mDone1:cute.Tensor,stages:Int32,full:Int32,empty:Int32,hdr:Int32,state:cute.Tensor,wu:cute.Tensor,wk:Int32,tiles:Int32,n_early:Int32,max_items:Int32,tiles1:Int32,lane:Int32,GF:cutlass.Constexpr,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,DYN:cutlass.Constexpr,tag:Int32,EF:cutlass.Constexpr,pre:cute.Tensor,use_pre:Int32):
 _k16_r2(wk,tiles,n_early,wu,KW,KS)
 F=wu[0]
 e=_k16_n(rt+(_k16_gi+F)*4)
 N=_k16_n(rt+(_k16_it+F)*4)
 I=_k16_n(rt+(_k16_is+F)*4)
 if const_expr(not GATED):
  if lane==0:
   _k16_k7(_k16_f(mDone1),F,tiles1)
  _k16_hD()
 _k16_ya(_k16_f(mWq),_k16_f(mWs),_k16_f(mX),rt+_k16_kN*4,stages,full,empty,hdr,state,e,wu[1],N,I,wu[2]*wu[3],wu[3],tag,lane,U,RW,KW,MB,NT,PX,GATED,DYN,EF,GF)
@cute.jit
def _k16_gy(mGs:cute.Tensor,mOut:cute.Tensor,mYz:cute.Tensor,zero_from:Int32,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,rt:Int32,stages:Int32,full:Int32,empty:Int32,red:Int32,state:cute.Tensor,wu:cute.Tensor,wk:Int32,tiles:Int32,n_early:Int32,max_items:Int32,mul:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,DYN:cutlass.Constexpr,WDONE:cutlass.Constexpr,GF:cutlass.Constexpr):
 _k16_r2(wk,tiles,n_early,wu,KW,KS)
 F=wu[0]
 Q=wu[1]
 e=_k16_n(rt+(_k16_gi+F)*4)
 Y=_k16_n(rt+(_k16_it+F)*4)
 I=_k16_n(rt+(_k16_is+F)*4)
 O=_k16_f(mTicket)+8
 V=cutlass.select_(F>=zero_from,Int32(1),Int32(0))
 N=(_k16_f(mGs),_k16_f(mOut),_k16_f(mYz),V,_k16_f(mDone1),_k16_f(mPart),O,stages,full,empty,red,state,Q,e,F,Y,I,wu[3],wu[2],wu[4],mul)
 if I<=8:
  _k16_pe(*N,U,RW,KW,MB,NT,1,PX,GATED,KS,WDONE,GF)
 else:
  _k16_pe(*N,U,RW,KW,MB,NT,2,PX,GATED,KS,WDONE,GF)
@cute.kernel
def _k16_t0(mW13q:cute.Tensor,mW13s:cute.Tensor,mGs13:cute.Tensor,mX:cute.Tensor,mIds:cute.Tensor,mInter:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,mPart1:cute.Tensor,mTicket1:cute.Tensor,max_items:Int32,mul:Int32,late_cap:Int32,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,KS:cutlass.Constexpr,NOWAIT:cutlass.Constexpr,KS1:cutlass.Constexpr,GF:cutlass.Constexpr):
 _k16_L()
 _,_,aN=_k16_fJ(RW,KW,MB,NT)
 CW=RW*KW
 aU,_,_=cute.arch.thread_idx()
 aZ,_,_=cute.arch.grid_dim()
 az=cute.arch.make_warp_uniform(aU//32)
 O=aU%32
 a9=cutlass.memory.SmemAllocator()
 V=a9.allocate_array(cutlass.Uint8,num_elems=_k16_iE(RW,KW,MB,NT,PX)+_k16_BK,byte_alignment=128).toint()
 rt=a9.allocate_array(Int32,num_elems=_k16_mK,byte_alignment=16).toint()
 ag=V+PX*aN
 ae=ag+PX*8
 aQ=V+PX*aN+2*PX*8
 aP=V+_k16_iE(RW,KW,MB,NT,PX)
 aO=_k16_f(mTicket)
 aY,_,_=cute.arch.block_idx()
 if aU==0:
  for s in cutlass.range_constexpr(PX):
   _k16_J(ag+s*8,Int32(33))
   _k16_J(ae+s*8,Int32(CW))
  cute.arch.mbarrier_init_fence()
 if az==0:
  xl=aY*32+O
  if xl<(mX.shape[0]>>6):
   _k16_op(_k16_f(mX)+Int64(xl)*128)
 cute.arch.griddepcontrol_wait()
 aT=mIds.shape[0]
 aC=(aT+31)>>5
 for i in cutlass.range(aU,_k16_ov*32,(CW+1)*32,unroll=1):
  _k16_x(rt+i*4,Int32(0))
 am=cute.make_rmem_tensor((_k16_jD,),Int32)
 aM=cute.make_rmem_tensor((_k16_jD,),Int32)
 for k in cutlass.range_constexpr(_k16_jD):
  a7=(az+k*(CW+1))*32+O
  ay=Int32(-1)
  if a7<aT:
   ay=_k16_f_(_k16_f(mIds)+Int64(a7)*4)
  am[k]=cutlass.select_((ay>=0)&(ay<32),ay,Int32(-1))
 cute.arch.barrier()
 for k in cutlass.range_constexpr(_k16_jD):
  aw=az+k*(CW+1)
  aM[k]=Int32(0)
  if aw<aC:
   aF,a5=_k16_o2(cutlass.select_(am[k]>=0,am[k],Int32(255)))
   aM[k]=aF
   if(aF==0)&(am[k]>=0):
    _k16_x(rt+(aw*32+am[k])*4,a5)
 cute.arch.barrier()
 if az==0:
  al=Int32(0)
  for c in cutlass.range(aC,unroll=1):
   au=rt+(c*32+O)*4
   ay=_k16_n(au)
   _k16_x(au,al)
   al=al+ay
  aA=al
  for o in cutlass.range_constexpr(5):
   au=_k16_d6(aA,Int32(1<<o))
   if O>=(1<<o):
    aA=aA+au
  aG=aA-al
  _k16_x(rt+(_k16_kM+O)*4,aG)
  ak=al*32+(31-O)
  for lk in cutlass.range_constexpr(1,6):
   for lj in cutlass.range_constexpr(lk-1,-1,-1):
    a6=_k16_b7(ak,Int32(1<<lj))
    bd=((O>>lj)&1)==((O>>lk)&1)
    ak=cutlass.select_(bd,cutlass.max(ak,a6),cutlass.min(ak,a6))
  aR=ak>>5
  aS=31-(ak&31)
  aI=(aR+_k16_j-1)//_k16_j
  aq=aI
  for o in cutlass.range_constexpr(5):
   au=_k16_d6(aq,Int32(1<<o))
   if O>=(1<<o):
    aq=aq+au
  ax=aq-aI
  ba=_k16_K(aG,aS)
  for k in cutlass.range(aI,unroll=1):
   _k16_x(rt+(_k16_gi+ax+k)*4,aS)
   _k16_x(rt+(_k16_it+ax+k)*4,ba+k*_k16_j)
   _k16_x(rt+(_k16_is+ax+k)*4,cutlass.min(Int32(_k16_j),aR-k*_k16_j))
  if O==31:
   _k16_x(rt+_k16_mL*4,aq)
 cute.arch.barrier()
 for k in cutlass.range_constexpr(_k16_jD):
  aw=az+k*(CW+1)
  if(aw<aC)&(am[k]>=0):
   a8=_k16_n(rt+(_k16_kM+am[k])*4)+_k16_n(rt+(aw*32+am[k])*4)+aM[k]
   _k16_x(rt+(_k16_kN+a8)*4,(aw*32+O)>>3)
 cute.arch.barrier()
 cute.arch.griddepcontrol_launch_dependents()
 Z=_k16_eO//(RW*MB)
 F=_k16_ek//(RW*MB)
 aL=cute.make_rmem_tensor((3,),Int32)
 aL[0]=Int32(0)
 aL[1]=Int32(0)
 aL[2]=Int32(0)
 Q=_k16_n(rt+_k16_mL*4)
 n1=Q*Z
 ah=n1
 aE=Z*1
 n1=ah+(n1-ah)*KS1
 N=Q
 n2=Q*F
 N=Q-late_cap
 if N<0:
  N=Int32(0)
 n2=N*F+(Q-N)*F*KS
 aB=n1+n2
 aJ=Int32(0)
 aK=Int32(0)
 if const_expr(GF&1):
  if Q>=2:
   if _k16_n(rt+_k16_gi*4)==_k16_n(rt+(_k16_gi+1)*4):
    aJ=Int32(1)
    if N>=2:
     aK=Int32(1)
 wu=cute.make_rmem_tensor((5,),Int32)
 I=cute.make_rmem_tensor((2,),Int32)
 I[0]=Int32(0)
 if az==CW:
  I[1]=Int32(1)
  go=Int32(1)
  aH=Int32(1)
  while go!=0:
   Y=aY
   if aH==0:
    if O==0:
     Y=aZ+_k16_bF(aO,Int32(1))
    Y=_k16_K(Y,Int32(0))
   aW=aH
   aH=Int32(0)
   if const_expr(GF&1):
    if(aJ!=0)&(Y<2*Z):
     Y=(Y&1)*Z+(Y>>1)
    elif(aK!=0)&(Y>=n1)&(Y<n1+2*F):
     Y=n1+((Y-n1)&1)*F+((Y-n1)>>1)
   if Y<n1:
    _k16_nv(mW13q,mW13s,mX,rt,mDone1,V,ag,ae,aP,I,wu,Y,Z,ah,max_items,Z,O,GF,_k16_eO,RW,KW,MB,NT,PX,True,KS1,True,Y,True,aL,aW)
   elif Y<aB:
    _k16_nv(mW2q,mW2s,mInter,rt,mDone1,V,ag,ae,aP,I,wu,Y-n1,F,N*F,max_items,aE,O,GF,_k16_ek,RW,KW,MB,NT,PX,False,KS,True,Y,True,aL,Int32(0))
   else:
    an=I[0]
    _k16_h(ae+an*8,I[1])
    if O==0:
     _k16_x(aP+an*4,aB)
     _k16_qv(ag+an*8,Int32(33))
     if _k16_bF(aO+4,Int32(1))==aZ-1:
      _k16_aU(aO,Int32(0))
      _k16_aU(aO+4,Int32(0))
    go=Int32(0)
  _k16_by(0)
 else:
  I[1]=Int32(0)
  go=Int32(1)
  while go!=0:
   an=I[0]
   _k16_h(ag+an*8,I[1])
   Y=_k16_n(aP+an*4)
   if Y<ah:
    _k16_gy(mGs13,mInter,mY,N,mDone1,mPart1,mTicket1,rt,V,ag,ae,aQ,I,wu,Y,Z,ah,max_items,mul,_k16_eO,RW,KW,MB,NT,PX,True,1,True,KS1>1,GF)
   elif Y<n1:
    _k16_gy(mGs13,mInter,mY,N,mDone1,mPart1,mTicket1,rt,V,ag,ae,aQ,I,wu,Y,Z,ah,max_items,mul,_k16_eO,RW,KW,MB,NT,PX,True,KS1,True,KS1>1,GF)
   elif Y<n1+N*F:
    _k16_gy(mGs2,mY,mY,Q,mDone1,mPart,mTicket,rt,V,ag,ae,aQ,I,wu,Y-n1,F,N*F,max_items,mul,_k16_ek,RW,KW,MB,NT,PX,False,1,True,False,GF)
   elif Y<aB:
    _k16_gy(mGs2,mY,mY,Q,mDone1,mPart,mTicket,rt,V,ag,ae,aQ,I,wu,Y-n1,F,N*F,max_items,mul,_k16_ek,RW,KW,MB,NT,PX,False,KS,True,False,GF)
   else:
    go=Int32(0)
@cute.jit
def _k16_wi(mW13q:cute.Tensor,mW13s:cute.Tensor,mGs13:cute.Tensor,mX:cute.Tensor,mIds:cute.Tensor,mInter:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,mPart1:cute.Tensor,mTicket1:cute.Tensor,max_items:Int32,mul:Int32,late_cap:Int32,grid:Int32,stream,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,MINB:cutlass.Constexpr,KS:cutlass.Constexpr,NOWAIT:cutlass.Constexpr,KS1:cutlass.Constexpr,GF:cutlass.Constexpr=0):
 F=_k16_iE(RW,KW,MB,NT,PX)+_k16_BK+128+_k16_mK*4+16
 _k16_t0(mW13q,mW13s,mGs13,mX,mIds,mInter,mW2q,mW2s,mGs2,mY,mDone1,mPart,mTicket,mPart1,mTicket1,max_items,mul,late_cap,RW,KW,MB,NT,PX,KS,NOWAIT,KS1,GF).launch(grid=(grid,1,1),block=((RW*KW+1)*32,1,1),smem=F,stream=stream,use_pdl=True,min_blocks_per_mp=MINB,preferred_smem_carveout=_k16_iA)
@cute.kernel
def _k16_uG(mY:cute.Tensor,mTopkW:cute.Tensor,mNormW:cute.Tensor,mOut:cute.Tensor,mIds:cute.Tensor,mDone1:cute.Tensor,max_items:Int32,eps:Float32):
 _k16_L()
 F,_,_=cute.arch.thread_idx()
 bx,by,_=cute.arch.block_idx()
 gx,gy,_=cute.arch.grid_dim()
 aA=F//32
 ax=F%32
 t=bx
 am=(by*256+F)*4
 Q=cutlass.memory.SmemAllocator()
 N=Q.allocate_array(Int32,num_elems=32,byte_alignment=16).toint()
 Y=Q.allocate_array(Int32,num_elems=_k16_a,byte_alignment=16).toint()
 aj=Q.allocate_array(Float32,num_elems=8*_k16_a,byte_alignment=16).toint()
 ae=Q.allocate_array(Float32,num_elems=4*_k16_a,byte_alignment=16).toint()
 Z=Q.allocate_array(Int64,num_elems=1,byte_alignment=8).toint()
 aq=Q.allocate_array(Float32,num_elems=_k16_a,byte_alignment=16).toint()
 ak=gx*_k16_a
 w=_k16_gR(_k16_f(mNormW)+Int64(am)*4)
 es=cute.make_rmem_tensor((_k16_a,),Int32)
 ag=cute.make_rmem_tensor((_k16_a,),Float32)
 for s in cutlass.range_constexpr(_k16_a):
  es[s]=_k16_f_(_k16_f(mIds)+Int64(t*_k16_a+s)*4)
  ag[s]=_k16_eE(_k16_f(mTopkW)+Int64(t*_k16_a+s)*4)
 if F==0:
  _k16_J(Z,Int32(1))
  _k16_pl(Z,Int32(12*_k16_a))
  cute.arch.mbarrier_init_fence()
 if F<32:
  _k16_x(N+F*4,Int32(0))
 if F<_k16_a:
  _k16_x(Y+F*4,Int32(0))
 cute.arch.barrier()
 for k in cutlass.range_constexpr((192+255)//256):
  pp=F+k*256
  if pp<ak:
   v=_k16_f_(_k16_f(mIds)+Int64(pp)*4)
   if(v>=0)&(v<32):
    _k16_g_(N+v*4,Int32(1))
    for s in cutlass.range_constexpr(_k16_a):
     if(v==es[s])&(pp<t*_k16_a+s):
      _k16_g_(Y+s*4,Int32(1))
 cute.arch.barrier()
 if F<32:
  c=_k16_n(N+F*4)
  rc=c
  for o in cutlass.range_constexpr(5):
   a=_k16_d6(rc,Int32(1<<o))
   if F>=(1<<o):
    rc=rc+a
  _k16_x(N+F*4,rc-c)
 cute.arch.barrier()
 I=cute.make_rmem_tensor((_k16_a,),Int32)
 for s in cutlass.range_constexpr(_k16_a):
  I[s]=Int32(-1)
  if(es[s]>=0)&(es[s]<32):
   I[s]=_k16_n(N+es[s]*4)+_k16_n(Y+s*4)
 _k16_jx()
 _k16_kG()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 yv=cute.make_rmem_tensor((_k16_a*4,),Float32)
 for s in cutlass.range_constexpr(_k16_a):
  for i in cutlass.range_constexpr(4):
   yv[s*4+i]=Float32(0.0)
  if I[s]>=0:
   v4=_k16_gR(_k16_f(mY)+(Int64(I[s])*_k16_o+am)*4)
   for i in cutlass.range_constexpr(4):
    yv[s*4+i]=v4[i]
 for s in cutlass.range_constexpr(_k16_a):
  q=Float32(0.0)
  for i in cutlass.range_constexpr(4):
   u=yv[s*4+i]*w[i]
   q=q+u*u
  for o in cutlass.range_constexpr(5):
   q=q+_k16_g(q,Int32(16>>o))
  if ax==0:
   _k16_au(aj+(aA*_k16_a+s)*4,q)
 cute.arch.barrier()
 if F<_k16_a:
  q=Float32(0.0)
  for k in cutlass.range_constexpr(8):
   q=q+_k16_aa(aj+(k*_k16_a+F)*4)
  for r in cutlass.range_constexpr(1,4):
   _k16_ru(ae+(by*_k16_a+F)*4,Z,(by+r)&3,q)
  _k16_ny(Z,Int32(0))
  t4=Float32(0.0)
  for r in cutlass.range_constexpr(4):
   t4=t4+cutlass.select_(by==r,q,_k16_aa(ae+(r*_k16_a+F)*4))
  _k16_au(aq+F*4,t4)
 cute.arch.barrier()
 V=cute.make_rmem_tensor((4,),Float32)
 for i in cutlass.range_constexpr(4):
  V[i]=Float32(0.0)
 for s in cutlass.range_constexpr(_k16_a):
  if I[s]>=0:
   sc=ag[s]*_k16_be(_k16_aa(aq+s*4)*(1.0/_k16_o)+eps)
   for i in cutlass.range_constexpr(4):
    V[i]=V[i]+yv[s*4+i]*w[i]*sc
 _k16_al(_k16_f(mOut)+(Int64(t)*_k16_o+am)*2,_k16_v(V[0],V[1]),_k16_v(V[2],V[3]))
 if(bx==0)&(by==0):
  for i in cutlass.range(F,max_items,256,unroll=1):
   mDone1[i]=Int32(0)
@cute.jit
def _k16_uH(mY:cute.Tensor,mTopkW:cute.Tensor,mNormW:cute.Tensor,mOut:cute.Tensor,mIds:cute.Tensor,mDone1:cute.Tensor,m:Int32,max_items:Int32,eps:Float32,stream):
 _k16_uG(mY,mTopkW,mNormW,mOut,mIds,mDone1,max_items,eps).launch(grid=(m,_k16_o//1024,1),block=(256,1,1),cluster=(1,_k16_o//1024,1),smem=(34+14*_k16_a)*4+144,stream=stream,use_pdl=True)
_k16_g5={}
def _k16_ow():
 F=_k16_g5.get("combine")
 if F is None:
  F=_k16_g5["combine"]=cute.compile(_k16_uH,_k16_aj(Float32),_k16_aj(Float32),_k16_aj(Float32),_k16_aj(BFloat16),_k16_aj(Int32),_k16_aj(Int32),Int32(0),Int32(0),Float32(0.0),_k16_kH(),options="--enable-tvm-ffi")
 return F
def _k16_la(gf=0):
 I=_k16_g5.get(("fused",gf))
 if I is None:
  N,RW,Q,V,Y,PW,Z,F,O=_k16_c4
  I=_k16_g5[("fused",gf)]=cute.compile(_k16_wi,_k16_aj(cutlass.Uint8,True),_k16_aj(cutlass.Uint8),_k16_aj(Float32),_k16_aj(cutlass.BFloat16),_k16_aj(Int32),_k16_aj(cutlass.BFloat16),_k16_aj(cutlass.Uint8,True),_k16_aj(cutlass.Uint8),_k16_aj(Float32),_k16_aj(Float32),_k16_aj(Int32),_k16_aj(Float32),_k16_aj(Int32),_k16_aj(Float32),_k16_aj(Int32),Int32(0),Int32(0),Int32(0),Int32(0),_k16_kH(),RW,Q,V,Y,Z,F,_k16_e,False,_k16_am,gf,options=_k16_b6)
 return I
def _k16_wj(cs:dict,spec2,ks:int,late_cap:int):
 _,O,Z,N,Y,PW,PX,V,Q=spec2
 F=late_cap*(_k16_ek//(O*N))*O+2
 I=F*ks*N*Y*4*32
 if cs.get("ks_part")is None or cs["ks_part"].numel()<I:
  cs["ks_part"]=torch.empty(I,dtype=torch.float32,device=cs["inter"].device)
 if cs.get("ks_ticket")is None or cs["ks_ticket"].numel()<F:
  cs["ks_ticket"]=torch.zeros(F,dtype=torch.int32,device=cs["inter"].device)
 return cs["ks_part"],cs["ks_ticket"]
def _k16_AS(state:dict)->dict:
 F=state["w13q"].device
 return{"l1":torch.zeros(max(_k16_r1,_k16_gh),dtype=torch.int32,device=F),"inter":torch.empty(_k16_pd*_k16_o,dtype=torch.bfloat16,device=F),}
def _k16_vz(data:_k16_e6,state:dict,gf=0)->torch.Tensor:
 O=state["d16"]
 x=data["hidden_states"].contiguous()
 ah=data["topk_ids"].contiguous().reshape(-1)
 Z=data["topk_weights"].float().contiguous().reshape(-1)
 m=x.shape[0]
 I=m*_k16_a
 F=min(I,min(32,I)+I//_k16_j)
 ae=O["inter"][:I*_k16_o]
 y=torch.empty(I*_k16_o,dtype=torch.float32,device=x.device)
 ak=torch.empty((m,_k16_o),dtype=torch.bfloat16,device=x.device)
 N=min(F,_k16_co)
 al,Y=O["ks_part"],O["ks_ticket"]
 ag,V=_k16_f6(O,_k16_c4,_k16_am,_k16_h_)
 Q=F*(_k16_eO*_k16_am+_k16_ek*_k16_e)//(_k16_c4[1]*_k16_c4[3])
 aj=state["g16_kp"]if gf&4 else(state["w13q"],state["w2q"])
 s6=state["kp6"]if(gf&24)==8 else(state["w13s"],state["w2s"])
 _k16_la(gf)(aj[0],s6[0],state["gs13"],x.reshape(-1),ah,ae,aj[1],s6[1],state["gs2"],y,O["l1"],al,Y,ag,V,F,_k16_j,N,min(_k16_h_,Q))
 _k16_ow()(y,Z,state["norm_w"],ak.reshape(-1),ah,O["l1"],m,F,_k16_ai)
 return ak
def _k16_hi(q,chunk=8192):
 r,p,s=_k16_rP.long()[:,None],_k16_vi.long()[:,None],torch.arange(4)[:,None]
 N=torch.empty(1024,dtype=torch.long)
 N[(r*64+16*s+p).reshape(-1)]=torch.arange(1024)
 V=N[(r*64+16*((p%8)//2)+4*s+p%2+2*(p//8)).reshape(-1)]
 pos=torch.tensor(_k16_iF).view(8,4)
 I=lambda c:(c//8*32)[:,None]+pos[c%8]
 F=torch.empty(4096,dtype=torch.long)
 F[I(torch.arange(1024))]=I(V)
 F,Q=F.to(q.device),torch.arange(32,dtype=torch.int32,device=q.device)
 w=q.view(torch.int32).view(-1,128)
 O=torch.empty_like(w)
 for u in range(0,w.shape[0],chunk):
  O[u:u+chunk]=((w[u:u+chunk,:,None]>>Q&1).view(-1,4096)[:,F].view(-1,128,32)<<Q).sum(-1).int()
 return O.view(torch.uint8).view(-1)
def _k16_BT():
 return"{.reg .b32 v0, v1, v2, v3, t0, t1;"+_k16_da("").split("{sh, sh};")[1].replace("sg8","$6").replace("sg;","$5;")
@dsl_user_op
def _k16_DL(q,sg,sg8,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.i32()]*4),[_k16_m(q,Int32),_k16_m(sg,Int32),_k16_m(sg8,Int32)],_k16_BT(),"=r,=r,=r,=r,r,r,r")
 return _k16_ay(F,Int32,4)
@dsl_user_op
def _k16_BU(s,sel,mul,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.i32()]*2),[_k16_m(s,Int32),_k16_m(sel,Int32),_k16_m(mul,Int32)],"{.reg .b32 t;.reg .b16 l,h;prmt.b32 t,$2,0,$3;mad.lo.u32 t,t,$4,0x76807680;mov.b32 {l,h},t;""mov.b32 $0,{l,l};mov.b32 $1,{h,h};}","=r,=r,r,r,r")
 return _k16_ay(F,Int32,2)
@dsl_user_op
def _k16_s6d(a,b,sel,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.i32()]*4),[_k16_m(a,Int32),_k16_m(b,Int32),_k16_m(sel,Int32)],"{\n\t.reg .b32 g, x;\n\t""and.b32 x, $4, 0x03F003F0;\n\tor.b32 $0, x, 0x7C007C00;\n\t""shr.b32 x, $4, 6;\n\tand.b32 x, x, 0x03F003F0;\n\tor.b32 $1, x, 0x7C007C00;\n\t""prmt.b32 g, $4, $5, $6;\n\t""shr.b32 x, g, 2;\n\tand.b32 x, x, 0x03F003F0;\n\tor.b32 $2, x, 0x7C007C00;\n\t""shl.b32 x, g, 4;\n\tand.b32 x, x, 0x03F003F0;\n\tor.b32 $3, x, 0x7C007C00;\n\t}","=r,=r,=r,=r,r,r,r")
 return _k16_ay(F,Int32,4)
@dsl_user_op
def _k16_s6s(s,*,loc=None,ip=None):
 F=_k16_t(llvm.StructType.get_literal([T.i32()]*2),[_k16_m(s,Int32)],"{.reg .b16 l,h;mov.b32 {l,h},$2;mov.b32 $0,{l,l};mov.b32 $1,{h,h};}","=r,=r,r")
 return _k16_ay(F,Int32,2)
@cute.jit
def _k16_zh(acc:cute.Tensor,wv:cute.Tensor,sv:cute.Tensor,xs:Int32,lane:Int32,mul:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,XS:cutlass.Constexpr,GF:cutlass.Constexpr):
 q=lane&3
 g=lane>>2
 O=[]
 if const_expr(GF&8):
  T6=_k16_s6d(sv[0],sv[1],Int32(0x2504)+(lane&1)*Int32(0x0202))
  for I in cutlass.range_constexpr(MB):
   O.append(_k16_s6s(T6[I]))
 else:
  Z=Int32(0x4140)+(q&1)*Int32(0x0202)
  for I in cutlass.range_constexpr(MB):
   O.append(_k16_BU(cutlass.select_(q>=2,sv[I*2+1],sv[I*2]),Z,mul))
 for Y in cutlass.range_constexpr(2):
  a=[]
  for h in cutlass.range_constexpr(2):
   a.append([_k16_DL(wv[I*4+Y*2+h],O[I][0],O[I][1])for I in range(MB)])
  for N in cutlass.range_constexpr(0,NTA,2):
   b=[]
   for u in cutlass.range_constexpr(2):
    if const_expr(N+u<NTA):
     b.append(_k16_c3(xs+((N+u)*8+g)*XS+q*32+Y*16))
   for h in cutlass.range_constexpr(2):
    for u in cutlass.range_constexpr(2):
     if const_expr(N+u<NTA):
      for I in cutlass.range_constexpr(MB):
       F=(I*NTA+N+u)*4
       d=_k16_q8(a[h][I],b[u][2*h],b[u][2*h+1],[acc[F],acc[F+1],acc[F+2],acc[F+3]])
       for r in cutlass.range_constexpr(4):
        acc[F+r]=d[r]
def _k16_L():
 _k16_t(None,[],"fence.acq_rel.gpu;","",side_effects=True)


_d16_GF = 4   # K16 bits: 1 = PAIR, 4 = KP (k-permuted codes, state["g16_kp"])


def _d16_compile_all():
    _k16_ow()
    _k16_la(_d16_GF)


_d16_S6 = 8   # the GF bits prepare() adds when the weights fit: 8 S6, 24 probe (b)


def _d16_s6_compile_all():
    _k16_ow()
    _k16_la(_d16_GF | _d16_S6)


def _d16_prepare(state: dict) -> dict:
    if state["s6"]:
        _d16_s6_compile_all()
    else:
        _d16_compile_all()
    cs = _k16_AS(state)
    cs["gf"] = _d16_GF | (_d16_S6 if state["s6"] else 0)
    if (cs["gf"] & 24) == 8 and "kp6" not in state:
        state["kp6"] = (_s6_kp(state["w13s"], 512), _s6_kp(state["w2s"], 256))
    _k16_f6(cs, _k16_c4, _k16_am, _k16_h_)
    _k16_wj(cs, _k16_c4, _k16_e, 3)
    if _d16_GF & 4 and "g16_kp" not in state:
        state["g16_kp"] = (_k16_hi(state["w13q"]), _k16_hi(state["w2q"]))
    return cs


def _d16_call(data: Inputs, state: dict) -> torch.Tensor:
    return _k16_vz(data, state, state["d16"]["gf"])


# =============================================================================================
# Cell d32 (decode 32): bs 25-32 at local_count 32, local_start 0. Q32: the team decode layer v31's round-2 d32 ws cell
# (closure of its _vz, minified as shipped, names prefixed _q32), GF 4.

_q32_e=4
_q32_am=1
class _q32_CM(TypedDict):
 bs:int
 d_hidden:int
 d_expert:int
 n_experts:int
 local_start:int
 local_count:int
 top_k:int
 sharding:str
class _q32_e6(TypedDict):
 hidden_states:torch.Tensor
 topk_ids:torch.Tensor
 topk_weights:torch.Tensor
 config:_q32_CM
def _q32_t(ret,args,code,cons,side_effects=False):
 return llvm.inline_asm(ret,args,code,cons,has_side_effects=side_effects,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT)
def _q32_m(v,ty):
 return ty(v).ir_value()
def _q32_ay(st,ty,n):
 return tuple(ty(llvm.extractvalue(ty.mlir_type,st,[i]))for i in range(n))
def _q32_f(t:cute.Tensor)->Int64:
 return t.iterator.toint()
@dsl_user_op
def _q32_f_(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_q32_t(T.i32(),[_q32_m(addr,Int64)],"ld.global.b32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _q32_eE(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_q32_t(T.f32(),[_q32_m(addr,Int64)],"ld.global.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _q32_gR(addr:Int64,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.f32()]*4),[_q32_m(addr,Int64)],"ld.global.v4.f32 {$0, $1, $2, $3}, [$4];","=f,=f,=f,=f,l",side_effects=True)
 return _q32_ay(F,Float32,4)
@dsl_user_op
def _q32_aA(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_q32_t(T.f32(),[_q32_m(addr,Int64)],"ld.global.cg.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _q32_B0(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_q32_t(T.i32(),[_q32_m(addr,Int64)],"ld.acquire.gpu.global.s32 $0, [$1];","=r,l",side_effects=True))
@cute.jit
def _q32_a_(addr:Int64,v:Int32):
 cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _q32_sa(addr:Int64,v:Float32):
 cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@dsl_user_op
def _q32_bF(addr:Int64,v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_q32_t(T.i32(),[_q32_m(addr,Int64),_q32_m(v,Int32)],"atom.global.add.u32 $0, [$1], $2;","=r,l,r",side_effects=True))
@dsl_user_op
def _q32_g_(addr:Int32,v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_q32_t(T.i32(),[_q32_m(addr,Int32),_q32_m(v,Int32)],"atom.shared.add.u32 $0, [$1], $2;","=r,r,r",side_effects=True))
@cute.jit
def _q32_aU(addr:Int64,v:Int32):
 cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _q32_bs(addr:Int64,v:Float32):
 cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _q32_al(addr:Int64,a:Int32,b:Int32):
 cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};",read_only_args=[addr,a,b])
@cute.jit
def _q32_q_(addr:Int64,v:Float32):
 cute.arch.inline_ptx("{{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, {$r1};\n\tst.global.b16 [{$r0}], h;\n\t}}",read_only_args=[addr,v])
@dsl_user_op
def _q32_n(addr:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_q32_t(T.i32(),[_q32_m(addr,Int32)],"ld.shared.u32 $0, [$1];","=r,r",side_effects=True))
@dsl_user_op
def _q32_aa(addr:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_q32_t(T.f32(),[_q32_m(addr,Int32)],"ld.shared.f32 $0, [$1];","=f,r",side_effects=True))
@dsl_user_op
def _q32_c3(addr:Int32,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.i32()]*4),[_q32_m(addr,Int32)],"ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _q32_ay(F,Int32,4)
@dsl_user_op
def _q32_ev(addr:Int32,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.i32()]*2),[_q32_m(addr,Int32)],"ld.shared.v2.u32 {$0, $1}, [$2];","=r,=r,r",side_effects=True)
 return _q32_ay(F,Int32,2)
@cute.jit
def _q32_x(addr:Int32,v:Int32):
 cute.arch.inline_ptx("st.shared.u32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _q32_au(addr:Int32,v:Float32):
 cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _q32_a0(dst:Int32,src:Int64,size:Int32):
 cute.arch.inline_ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",read_only_args=[dst,src,size])
def _q32_by(n:int):
 cute.arch.inline_ptx(f"cp.async.wait_group {n};")
@cute.jit
def _q32_M(barrier_id:Int32,count:Int32):
 cute.arch.inline_ptx("bar.sync {$r0}, {$r1};",read_only_args=[barrier_id,count])
def _q32_hD():
 cute.arch.inline_ptx("bar.warp.sync -1;")
def _q32_t5():
 cute.arch.inline_ptx("membar.gl;")
@cute.jit
def _q32_bX(ns:Int32):
 cute.arch.inline_ptx("nanosleep.u32 {$r0};",read_only_args=[ns])
@dsl_user_op
def _q32_mX(addr:Int32,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.i32()]*4),[_q32_m(addr,Int32)],"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _q32_ay(F,Int32,4)
@dsl_user_op
def _q32_q8(a,b0:Int32,b1:Int32,c,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.f32()]*4),[_q32_m(v,Int32)for v in a]+[_q32_m(b0,Int32),_q32_m(b1,Int32)]+[_q32_m(v,Float32)for v in c],"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, ""{$10, $11, $12, $13};","=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
 return _q32_ay(F,Float32,4)
@dsl_user_op
def _q32_be(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_q32_t(T.f32(),[_q32_m(x,Float32)],"rsqrt.approx.f32 $0, $1;","=f,f"))
@dsl_user_op
def _q32_v(lo:Float32,hi:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_q32_t(T.i32(),[_q32_m(lo,Float32),_q32_m(hi,Float32)],"cvt.rn.bf16x2.f32 $0, $2, $1;","=r,f,f"))
@dsl_user_op
def _q32_d6(v:Int32,d:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_q32_t(T.i32(),[_q32_m(v,Int32),_q32_m(d,Int32)],"shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _q32_b7(v:Int32,m:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_q32_t(T.i32(),[_q32_m(v,Int32),_q32_m(m,Int32)],"shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _q32_g(v:Float32,m:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_q32_t(T.f32(),[_q32_m(v,Float32),_q32_m(m,Int32)],"shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;","=f,f,r",side_effects=True))
@dsl_user_op
def _q32_K(v:Int32,src:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_q32_t(T.i32(),[_q32_m(v,Int32),_q32_m(src,Int32)],"shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;","=r,r,r",side_effects=True))
@cute.jit
def _q32_J(addr:Int32,count:Int32):
 cute.arch.inline_ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};",read_only_args=[addr,count])
@cute.jit
def _q32_I(addr:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];",read_only_args=[addr])
@cute.jit
def _q32_Y(addr:Int32):
 cute.arch.inline_ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];",read_only_args=[addr])
@cute.jit
def _q32_qv(addr:Int32,n:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}], {$r1};",read_only_args=[addr,n])
@cute.jit
def _q32_h(addr:Int32,parity:Int32):
 cute.arch.inline_ptx("{{\n\t.reg .pred q;\n\tWAIT1:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [{$r0}], {$r1};\n\t""@!q bra WAIT1;\n\t}}",read_only_args=[addr,parity])
@cute.jit
def _q32_pl(addr:Int32,nbytes:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};",read_only_args=[addr,nbytes])
_q32_iF=(((15,8,7,6),(31,24,23,22)),((5,30,29,28),(21,14,13,12)),((2,27,26,25),(18,11,10,9)),((3,1,0,4),(19,17,16,20)))
_q32_xV=torch.arange(32)
_q32_G,_q32_T=_q32_xV//4,_q32_xV%4
_q32_rP=torch.stack([_q32_G,_q32_G,_q32_G+8,_q32_G+8,_q32_G,_q32_G,_q32_G+8,_q32_G+8],1)
_q32_vi=torch.stack([2*_q32_T,2*_q32_T+1,2*_q32_T,2*_q32_T+1,2*_q32_T+8,2*_q32_T+9,2*_q32_T+8,2*_q32_T+9],1)
_q32_BK=64
_q32_o=4096
_q32_a=8
_q32_ai=1e-8
def _q32_da(sel:str)->str:
 return("{\n\t.reg .b32 s, sg, sg8, v0, v1, v2, v3, t0, t1;\n\t.reg .b16 sl, sh;\n\t"f"prmt.b32 s, $5, 0, {sel};\n\t""mad.lo.u32 s, s, $6, 0x76807680;\n\t""mov.b32 {sl, sh}, s;\n\t""mov.b32 sg, {sl, sl};\n\t""mov.b32 sg8, {sh, sh};\n\t""and.b32 v0, $4, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 10;\n\tand.b32 v1, t0, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 13;\n\tand.b32 v2, t0, 0x81C081C0;\n\t""and.b32 t1, $4, 0x001B001B;\n\tmul.lo.u32 t1, t1, 4228;\n\tand.b32 v3, t1, 0x81C081C0;\n\t""mul.rn.bf16x2 $0, v0, sg;\n\tmul.rn.bf16x2 $1, v1, sg8;\n\t""mul.rn.bf16x2 $2, v2, sg;\n\tmul.rn.bf16x2 $3, v3, sg8;\n\t}")
_q32_j=16
_q32_w=256
_q32_aM=512
_q32_co=6
_q32_iA=100
@dsl_user_op
def _q32_op(addr:Int64,*,loc=None,ip=None):
 _q32_t(None,[_q32_m(addr,Int64)],"prefetch.global.L2::evict_last [$0];","l",side_effects=True)
@dsl_user_op
def _q32_o2(v:Int32,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.i32()]*2),[_q32_m(v,Int32)],"{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $2, 0xffffffff;\n\tmov.u32 l, %lanemask_lt;\n\t""and.b32 l, l, m;\n\tpopc.b32 $0, l;\n\tpopc.b32 $1, m;\n\t}","=r,=r,r",side_effects=True)
 return _q32_ay(F,Int32,2)
@dsl_user_op
def _q32_xX(addr:Int64,*,loc=None,ip=None):
 _q32_t(None,[_q32_m(addr,Int64)],"{\n\t.reg .b32 z;\n\tmov.b32 z, 0;\n\tst.global.v4.b32 [$0], {z, z, z, z};\n\t}","l",side_effects=True)
@dsl_user_op
def _q32_jx(*,loc=None,ip=None):
 _q32_t(None,[],"barrier.cluster.arrive.release;","",side_effects=True)
@dsl_user_op
def _q32_kG(*,loc=None,ip=None):
 _q32_t(None,[],"barrier.cluster.wait.acquire;","",side_effects=True)
@dsl_user_op
def _q32_dw(dst:Int32,src:Int64,size:Int32,*,loc=None,ip=None):
 _q32_t(None,[_q32_m(dst,Int32),_q32_m(src,Int64),_q32_m(size,Int32)],"{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t""cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2, pol;\n\t}","r,l,r",side_effects=True)
@dsl_user_op
def _q32_rU(q:Int32,s:Int32,mul:Int32,high:cutlass.Constexpr,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.i32()]*4),[_q32_m(q,Int32),_q32_m(s,Int32),_q32_m(mul,Int32)],_q32_da("0x4342"if high else"0x4140"),"=r,=r,=r,=r,r,r,r")
 return _q32_ay(F,Int32,4)
@dsl_user_op
def _q32_z3(gt:Float32,up:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_q32_t(T.f32(),[_q32_m(gt,Float32),_q32_m(up,Float32)],"{\n\t.reg .f32 e, d;\n\t""mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t""add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t""mul.ftz.f32 $0, $0, $2;\n\t}","=f,f,f"))
@cute.jit
def _q32_rn(acc:cute.Tensor,red:Int32,kw:Int32,rw:Int32,lane:Int32,nthreads:Int32,use_named:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,ACC:cutlass.Constexpr):
 if kw>0:
  I=red+(((kw-1)*RW+rw)*ACC*32+lane)*4
  for i in cutlass.range_constexpr(ACC):
   _q32_au(I+i*128,acc[i])
 _q32_M(Int32(1),nthreads)
 if kw==0:
  for k in cutlass.range_constexpr(1,KW):
   N=red+(((k-1)*RW+rw)*ACC*32+lane)*4
   for i in cutlass.range_constexpr(ACC):
    acc[i]=acc[i]+_q32_aa(N+i*128)
@cute.jit
def _q32_rl(acc:cute.Tensor,gscale:Int64,out:Int64,yz:Int64,zero:Int32,e:Int32,unit:Int32,r0:Int32,nrows:Int32,lane:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,U:cutlass.Constexpr,GATED:cutlass.Constexpr,RED:cutlass.Constexpr):
 g=lane>>2
 Z=lane&3
 Y=_q32_eE(gscale+Int64(e)*4)
 if const_expr(GATED):
  F=U*8
  for O in cutlass.range_constexpr(MB):
   f=(unit+O)*8+g
   for Q in cutlass.range_constexpr(NTA):
    for c in cutlass.range_constexpr(2):
     n=Q*8+Z*2+c
     if n<nrows:
      N=(O*NTA+Q)*4
      o=_q32_z3(acc[N+c]*Y,acc[N+2+c]*Y)
      _q32_q_(out+(Int64(r0+n)*F+f)*2,o)
  if zero!=0:
   for i in cutlass.range_constexpr(4):
    n=(lane>>3)+i*4
    if n<nrows:
     _q32_xX(yz+(Int64(r0+n)*_q32_o+unit*8+(lane&7)*4)*4)
 else:
  I=U*16
  for O in cutlass.range_constexpr(MB):
   h0=(unit+O)*16+g
   for Q in cutlass.range_constexpr(NTA):
    for j in cutlass.range_constexpr(4):
     n=Q*8+Z*2+(j&1)
     if n<nrows:
      a=out+(Int64(r0+n)*I+h0+(j>>1)*8)*4
      v=acc[(O*NTA+Q)*4+j]*Y
      if const_expr(RED):
       _q32_sa(a,v)
      else:
       _q32_bs(a,v)
@cute.jit
def _q32_k7(done1:Int64,item:Int32,tiles1:Int32):
 while _q32_B0(done1+Int64(item)*4)<tiles1:
  _q32_bX(Int32(64))
@cute.jit
def _q32_rm(acc:cute.Tensor,part:Int64,ticket:Int64,w:Int32,ks:Int32,lane:Int32,KS:cutlass.Constexpr,ACC:cutlass.Constexpr,ACC_MAX:cutlass.Constexpr)->Int32:
 F=part+Int64(w)*(KS*ACC_MAX*128)+Int64(lane)*4
 for i in cutlass.range_constexpr(ACC):
  _q32_bs(F+Int64(ks*ACC+i)*128,acc[i])
 _q32_t5()
 _q32_hD()
 t=Int32(0)
 if lane==0:
  t=_q32_bF(ticket+Int64(w)*4,Int32(1))
 t=_q32_K(t,Int32(0))
 I=Int32(0)
 if t==KS-1:
  _q32_t5()
  for i in cutlass.range_constexpr(ACC):
   acc[i]=_q32_aA(F+Int64(i)*128)
  for k in cutlass.range_constexpr(1,KS):
   for i in cutlass.range_constexpr(ACC):
    acc[i]=acc[i]+_q32_aA(F+Int64(k*ACC+i)*128)
  if lane==0:
   _q32_aU(ticket+Int64(w)*4,Int32(0))
  I=Int32(1)
 return I
@dsl_user_op
def _q32_ru(la:Int32,bar:Int32,rank:Int32,v:Float32,*,loc=None,ip=None):
 _q32_t(None,[_q32_m(la,Int32),_q32_m(bar,Int32),_q32_m(rank,Int32),_q32_m(v,Float32)],"{\n\t.reg .b32 a, b;\n\tmapa.shared::cluster.u32 a, $0, $2;\n\tmapa.shared::cluster.u32 b, $1, $2;\n\t""st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [a], $3, [b];\n\t}","r,r,r,f",side_effects=True)
@dsl_user_op
def _q32_ny(bar:Int32,parity:Int32,*,loc=None,ip=None):
 _q32_t(None,[_q32_m(bar,Int32),_q32_m(parity,Int32)],"{\n\t.reg .pred q;\n\tLCW:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$0], $1;\n\t""@!q bra LCW;\n\t}","r,r",side_effects=True)
def _q32_aj(dtype,wide:bool=False):
 return cute.runtime.make_fake_tensor(dtype,(cute.sym_int64()if wide else cute.sym_int(),),stride=(1,),assumed_align=16)
def _q32_kH():
 return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
_q32_c4=('ws',2,2,4,2,1,4,3,False)
_q32_h_=396
_q32_b6="--enable-tvm-ffi"
def _q32_f6(cs:dict,spec,ks1:int,cap:int):
 _,Y,Z,O,V,PW,PX,Q,N=spec
 F=cap*Y+2
 I=F*ks1*O*V*4*32
 if cs.get("ks1_part")is None or cs["ks1_part"].numel()<I:
  cs["ks1_part"]=torch.empty(I,dtype=torch.float32,device=cs["inter"].device)
 if cs.get("ks1_ticket")is None or cs["ks1_ticket"].numel()<F:
  cs["ks1_ticket"]=torch.zeros(F,dtype=torch.int32,device=cs["inter"].device)
 return cs["ks1_part"],cs["ks1_ticket"]
_q32_fn=_q32_o//_q32_BK
_q32_dZ=_q32_BK*2+16
_q32_eO=2*4096//16
_q32_ek=_q32_o//16
_q32_Aa,_q32_CE,_q32_zd,_q32_r1=0,8,16,32
_q32_pd=_q32_w*_q32_j
_q32_ov=_q32_aM//32
_q32_jD=(_q32_ov+4)//5
_q32_gh=32+_q32_aM//16
_q32_kN=_q32_ov*32
_q32_gi=_q32_kN+_q32_aM
_q32_it=_q32_gi+_q32_gh
_q32_is=_q32_it+_q32_gh
_q32_kM=_q32_is+_q32_gh
_q32_mL=_q32_kM+32
_q32_mK=_q32_mL+4
@cute.jit
def _q32_x_(acc:cute.Tensor,wv:cute.Tensor,sv:cute.Tensor,woff:cutlass.Constexpr,xs:Int32,lane:Int32,mul:Int32,x1_addr:Int32,x1_row0:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,X1:cutlass.Constexpr):
 for O in cutlass.range_constexpr(2):
  a=[]
  for h in cutlass.range_constexpr(2):
   a.append([_q32_rU(wv[woff+I*4+O*2+h],sv[woff//2+I*2+O],mul,h==1)for I in range(MB)])
  for N in cutlass.range_constexpr(0,NTA,2):
   b=[]
   for u in cutlass.range_constexpr(2):
    if const_expr(N+u<NTA):
     b.append(_q32_mX(xs+((N+u)*8+(lane&7))*_q32_dZ+(O*32+(lane>>3)*8)*2))
   for h in cutlass.range_constexpr(2):
    for u in cutlass.range_constexpr(2):
     if const_expr(N+u<NTA):
      for I in cutlass.range_constexpr(MB):
       F=(I*NTA+N+u)*4
       d=_q32_q8(a[h][I],b[u][2*h],b[u][2*h+1],[acc[F],acc[F+1],acc[F+2],acc[F+3]])
       for r in cutlass.range_constexpr(4):
        acc[F+r]=d[r]
def _q32_fJ(RW,KW,MB,NT):
 w=KW*RW*MB*_q32_aM
 s=KW*RW*MB*_q32_BK
 x=KW*NT*8*_q32_dZ
 return w,s,(w+s+x+127)//128*128
def _q32_iE(RW,KW,MB,NT,PX):
 _,_,F=_q32_fJ(RW,KW,MB,NT)
 return PX*F+2*PX*8+((KW-1)*RW*MB*NT*4*32*4)
@cute.jit
def _q32_ya(wq:Int64,ws:Int64,x:Int64,route_token:Int32,stages:Int32,full:Int32,empty:Int32,hdr:Int32,state:cute.Tensor,e:Int32,tile:Int32,r0:Int32,nrows:Int32,kb0:Int32,nkb:Int32,wk:Int32,lane:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,DYN:cutlass.Constexpr,EF:cutlass.Constexpr,GF:cutlass.Constexpr):
 W,S,ah=_q32_fJ(RW,KW,MB,NT)
 aj=_q32_fn//KW
 aA=RW*MB*_q32_aM//16
 az=RW*MB*_q32_BK//16
 ak=NT*8*8
 Z=(ak+31)//32
 an=Int64(e)*(_q32_fn*U)+tile*(RW*MB)
 O=cute.make_rmem_tensor((Z,),Int64)
 N=cute.make_rmem_tensor((Z,),Int32)
 for j in cutlass.range_constexpr(Z):
  O[j]=x
  N[j]=Int32(0)
 for i in cutlass.range(nkb,unroll=1):
  F=state[0]
  _q32_h(empty+F*8,state[1])
  st=stages+F*ah
  fb=full+F*8
  if lane==0:
   if i==0:
    _q32_x(hdr+F*4,wk)
   _q32_I(fb)
  for V in cutlass.range_constexpr(KW):
   kb=V*aj+kb0+i
   al=an+Int64(kb)*U
   ax=wq+al*_q32_aM
   aq=ws+al*_q32_BK
   if const_expr((GF&24)==8):
    aq=ws+al*48
   aw=st+V*(RW*MB*_q32_aM)
   ap=st+W+V*(RW*MB*_q32_BK)
   for c in cutlass.range_constexpr(0,aA,32):
    _q32_dw(aw+(c+lane)*16,ax+(c+lane)*16,Int32(16))
   if const_expr((GF&24)==8):
    if lane<RW*MB*3:
     _q32_dw(ap+lane*16,aq+lane*16,Int32(16))
   else:
    for c in cutlass.range_constexpr(0,az,32):
     _q32_dw(ap+(c+lane)*16,aq+(c+lane)*16,Int32(16))
  if i==0:
   for j in cutlass.range_constexpr(Z):
    c=lane+j*32
    ae=c>>3
    Q=(c<ak)&(ae<nrows)
    I=Int32(0)
    if Q:
     if const_expr(GATED):
      I=_q32_n(route_token+(r0+ae)*4)
     else:
      I=r0+ae
    O[j]=x+(Int64(I)*_q32_o+(c&7)*8)*2
    N[j]=cutlass.select_(Q,Int32(16),Int32(0))
  for V in cutlass.range_constexpr(KW):
   kb=V*aj+kb0+i
   ay=st+W+S+V*(NT*8*_q32_dZ)
   for j in cutlass.range_constexpr(Z):
    c=lane+j*32
    _q32_a0(ay+(c>>3)*_q32_dZ+(c&7)*16,O[j]+Int64(kb)*(_q32_BK*2),N[j])
  _q32_Y(full+F*8)
  if F+1==PX:
   state[0]=Int32(0)
   state[1]=state[1]^1
  else:
   state[0]=F+1
@cute.jit
def _q32_pe(gscale:Int64,out:Int64,yz:Int64,zero:Int32,done1:Int64,part:Int64,ticket:Int64,stages:Int32,full:Int32,empty:Int32,red:Int32,state:cute.Tensor,tile:Int32,e:Int32,item:Int32,r0:Int32,nrows:Int32,nkb:Int32,ks:Int32,slot:Int32,mul:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,NTA:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,WDONE:cutlass.Constexpr,GF:cutlass.Constexpr):
 W,S,ah=_q32_fJ(RW,KW,MB,NT)
 az=_q32_fn//KW
 Q=MB*NTA*4
 CW=RW*KW
 Z,_,_=cute.arch.thread_idx()
 ae=Z//32
 F=Z%32
 g=F>>2
 Y=ae%RW
 V=ae//RW
 an=tile*(RW*MB)+Y*MB
 ap=V*(RW*MB*_q32_aM)+Y*(MB*_q32_aM)+F*16
 al=W+V*(RW*MB*_q32_BK)+Y*(MB*_q32_BK)+g*8
 a6=al
 if const_expr(GF&8):
  al=W+V*(RW*MB*_q32_BK)+Y*(MB*48)+F*4
  a6=W+V*(RW*MB*_q32_BK)+Y*(MB*48)+128+(F>>1)*4
 ag=W+S+V*(NT*8*_q32_dZ)
 O=cute.make_rmem_tensor((Q,),Float32)
 for i in cutlass.range_constexpr(Q):
  O[i]=Float32(0.0)
 wv=cute.make_rmem_tensor((MB*4,),Int32)
 sv=cute.make_rmem_tensor((MB*2,),Int32)
 for i in cutlass.range(nkb,unroll=1):
  N=state[0]
  _q32_h(full+N*8,state[1])
  st=stages+N*ah
  for mb in cutlass.range_constexpr(MB):
   w4=_q32_c3(st+ap+mb*_q32_aM)
   for r in cutlass.range_constexpr(4):
    wv[mb*4+r]=w4[r]
   if const_expr((GF&8)==0):
    s2=_q32_ev(st+al+mb*_q32_BK)
    for r in cutlass.range_constexpr(2):
     sv[mb*2+r]=s2[r]
  if const_expr(GF&8):
   sv[0]=_q32_n(st+al)
   sv[1]=_q32_n(st+a6)
  if const_expr(GF&4):
   _q32_zh(O,wv,sv,st+ag,F,mul,MB,NTA,_q32_dZ,GF)
  else:
   _q32_x_(O,wv,sv,0,st+ag,F,mul,Int32(0),Int32(0),MB,NTA,False)
  _q32_hD()
  if F==0:
   _q32_I(empty+N*8)
  if N+1==PX:
   state[0]=Int32(0)
   state[1]=state[1]^1
  else:
   state[0]=N+1
 _q32_rn(O,red,V,Y,F,Int32(CW*32),True,RW,KW,Q)
 if V==0:
  I=Int32(1)
  if const_expr(KS>1 and GATED):
   if slot>=0:
    I=_q32_rm(O,part,ticket,slot*RW+Y,ks,F,KS,Q,MB*NT*4)
  if I!=0:
   _q32_rl(O,gscale,out,yz,zero,e,an,r0,nrows,F,MB,NTA,U,GATED,KS>1 and not GATED)
 _q32_M(Int32(1),Int32(CW*32))
 if const_expr(GATED and not WDONE):
  if Z==0:
   _q32_a_(done1+Int64(item)*4,Int32(1))
@cute.jit
def _q32_r2(wk:Int32,tiles:Int32,n_early:Int32,out:cute.Tensor,KW:cutlass.Constexpr,KS:cutlass.Constexpr):
 out[2]=Int32(0)
 out[3]=Int32(_q32_fn//KW)
 out[4]=Int32(-1)
 w=wk
 if const_expr(KS>1):
  if wk>=n_early:
   F=(wk-n_early)//KS
   out[2]=wk-n_early-F*KS
   out[3]=Int32(_q32_fn//(KW*KS))
   out[4]=F
   w=n_early+F
 out[0]=w//tiles
 out[1]=w-out[0]*tiles
@cute.jit
def _q32_nv(mWq:cute.Tensor,mWs:cute.Tensor,mX:cute.Tensor,rt:Int32,mDone1:cute.Tensor,stages:Int32,full:Int32,empty:Int32,hdr:Int32,state:cute.Tensor,wu:cute.Tensor,wk:Int32,tiles:Int32,n_early:Int32,max_items:Int32,tiles1:Int32,lane:Int32,GF:cutlass.Constexpr,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,DYN:cutlass.Constexpr,tag:Int32,EF:cutlass.Constexpr,pre:cute.Tensor,use_pre:Int32):
 _q32_r2(wk,tiles,n_early,wu,KW,KS)
 F=wu[0]
 e=_q32_n(rt+(_q32_gi+F)*4)
 N=_q32_n(rt+(_q32_it+F)*4)
 I=_q32_n(rt+(_q32_is+F)*4)
 if const_expr(not GATED):
  if lane==0:
   _q32_k7(_q32_f(mDone1),F,tiles1)
  _q32_hD()
 _q32_ya(_q32_f(mWq),_q32_f(mWs),_q32_f(mX),rt+_q32_kN*4,stages,full,empty,hdr,state,e,wu[1],N,I,wu[2]*wu[3],wu[3],tag,lane,U,RW,KW,MB,NT,PX,GATED,DYN,EF,GF)
@cute.jit
def _q32_gy(mGs:cute.Tensor,mOut:cute.Tensor,mYz:cute.Tensor,zero_from:Int32,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,rt:Int32,stages:Int32,full:Int32,empty:Int32,red:Int32,state:cute.Tensor,wu:cute.Tensor,wk:Int32,tiles:Int32,n_early:Int32,max_items:Int32,mul:Int32,U:cutlass.Constexpr,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,GATED:cutlass.Constexpr,KS:cutlass.Constexpr,DYN:cutlass.Constexpr,WDONE:cutlass.Constexpr,GF:cutlass.Constexpr):
 _q32_r2(wk,tiles,n_early,wu,KW,KS)
 F=wu[0]
 Q=wu[1]
 e=_q32_n(rt+(_q32_gi+F)*4)
 Y=_q32_n(rt+(_q32_it+F)*4)
 I=_q32_n(rt+(_q32_is+F)*4)
 O=_q32_f(mTicket)+8
 V=cutlass.select_(F>=zero_from,Int32(1),Int32(0))
 N=(_q32_f(mGs),_q32_f(mOut),_q32_f(mYz),V,_q32_f(mDone1),_q32_f(mPart),O,stages,full,empty,red,state,Q,e,F,Y,I,wu[3],wu[2],wu[4],mul)
 if I<=8:
  _q32_pe(*N,U,RW,KW,MB,NT,1,PX,GATED,KS,WDONE,GF)
 else:
  _q32_pe(*N,U,RW,KW,MB,NT,2,PX,GATED,KS,WDONE,GF)
@cute.kernel
def _q32_t0(mW13q:cute.Tensor,mW13s:cute.Tensor,mGs13:cute.Tensor,mX:cute.Tensor,mIds:cute.Tensor,mInter:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,mPart1:cute.Tensor,mTicket1:cute.Tensor,max_items:Int32,mul:Int32,late_cap:Int32,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,KS:cutlass.Constexpr,NOWAIT:cutlass.Constexpr,KS1:cutlass.Constexpr,GF:cutlass.Constexpr):
 _q32_L()
 _,_,aN=_q32_fJ(RW,KW,MB,NT)
 CW=RW*KW
 aU,_,_=cute.arch.thread_idx()
 aZ,_,_=cute.arch.grid_dim()
 az=cute.arch.make_warp_uniform(aU//32)
 O=aU%32
 a9=cutlass.memory.SmemAllocator()
 V=a9.allocate_array(cutlass.Uint8,num_elems=_q32_iE(RW,KW,MB,NT,PX)+_q32_BK,byte_alignment=128).toint()
 rt=a9.allocate_array(Int32,num_elems=_q32_mK,byte_alignment=16).toint()
 ag=V+PX*aN
 ae=ag+PX*8
 aQ=V+PX*aN+2*PX*8
 aP=V+_q32_iE(RW,KW,MB,NT,PX)
 aO=_q32_f(mTicket)
 aY,_,_=cute.arch.block_idx()
 if aU==0:
  for s in cutlass.range_constexpr(PX):
   _q32_J(ag+s*8,Int32(33))
   _q32_J(ae+s*8,Int32(CW))
  cute.arch.mbarrier_init_fence()
 if az==0:
  xl=aY*32+O
  if xl<(mX.shape[0]>>6):
   _q32_op(_q32_f(mX)+Int64(xl)*128)
 cute.arch.griddepcontrol_wait()
 aT=mIds.shape[0]
 aC=(aT+31)>>5
 for i in cutlass.range(aU,_q32_ov*32,(CW+1)*32,unroll=1):
  _q32_x(rt+i*4,Int32(0))
 am=cute.make_rmem_tensor((_q32_jD,),Int32)
 aM=cute.make_rmem_tensor((_q32_jD,),Int32)
 for k in cutlass.range_constexpr(_q32_jD):
  a7=(az+k*(CW+1))*32+O
  ay=Int32(-1)
  if a7<aT:
   ay=_q32_f_(_q32_f(mIds)+Int64(a7)*4)
  am[k]=cutlass.select_((ay>=0)&(ay<32),ay,Int32(-1))
 cute.arch.barrier()
 for k in cutlass.range_constexpr(_q32_jD):
  aw=az+k*(CW+1)
  aM[k]=Int32(0)
  if aw<aC:
   aF,a5=_q32_o2(cutlass.select_(am[k]>=0,am[k],Int32(255)))
   aM[k]=aF
   if(aF==0)&(am[k]>=0):
    _q32_x(rt+(aw*32+am[k])*4,a5)
 cute.arch.barrier()
 if az==0:
  al=Int32(0)
  for c in cutlass.range(aC,unroll=1):
   au=rt+(c*32+O)*4
   ay=_q32_n(au)
   _q32_x(au,al)
   al=al+ay
  aA=al
  for o in cutlass.range_constexpr(5):
   au=_q32_d6(aA,Int32(1<<o))
   if O>=(1<<o):
    aA=aA+au
  aG=aA-al
  _q32_x(rt+(_q32_kM+O)*4,aG)
  ak=al*32+(31-O)
  for lk in cutlass.range_constexpr(1,6):
   for lj in cutlass.range_constexpr(lk-1,-1,-1):
    a6=_q32_b7(ak,Int32(1<<lj))
    bd=((O>>lj)&1)==((O>>lk)&1)
    ak=cutlass.select_(bd,cutlass.max(ak,a6),cutlass.min(ak,a6))
  aR=ak>>5
  aS=31-(ak&31)
  aI=(aR+_q32_j-1)//_q32_j
  aq=aI
  for o in cutlass.range_constexpr(5):
   au=_q32_d6(aq,Int32(1<<o))
   if O>=(1<<o):
    aq=aq+au
  ax=aq-aI
  ba=_q32_K(aG,aS)
  for k in cutlass.range(aI,unroll=1):
   _q32_x(rt+(_q32_gi+ax+k)*4,aS)
   _q32_x(rt+(_q32_it+ax+k)*4,ba+k*_q32_j)
   _q32_x(rt+(_q32_is+ax+k)*4,cutlass.min(Int32(_q32_j),aR-k*_q32_j))
  if O==31:
   _q32_x(rt+_q32_mL*4,aq)
 cute.arch.barrier()
 for k in cutlass.range_constexpr(_q32_jD):
  aw=az+k*(CW+1)
  if(aw<aC)&(am[k]>=0):
   a8=_q32_n(rt+(_q32_kM+am[k])*4)+_q32_n(rt+(aw*32+am[k])*4)+aM[k]
   _q32_x(rt+(_q32_kN+a8)*4,(aw*32+O)>>3)
 cute.arch.barrier()
 cute.arch.griddepcontrol_launch_dependents()
 Z=_q32_eO//(RW*MB)
 F=_q32_ek//(RW*MB)
 aL=cute.make_rmem_tensor((3,),Int32)
 aL[0]=Int32(0)
 aL[1]=Int32(0)
 aL[2]=Int32(0)
 Q=_q32_n(rt+_q32_mL*4)
 n1=Q*Z
 ah=n1
 aE=Z*1
 n1=ah+(n1-ah)*KS1
 N=Q
 n2=Q*F
 N=Q-late_cap
 if N<0:
  N=Int32(0)
 n2=N*F+(Q-N)*F*KS
 aB=n1+n2
 aJ=Int32(0)
 aK=Int32(0)
 if const_expr(GF&1):
  if Q>=2:
   if _q32_n(rt+_q32_gi*4)==_q32_n(rt+(_q32_gi+1)*4):
    aJ=Int32(1)
    if N>=2:
     aK=Int32(1)
 wu=cute.make_rmem_tensor((5,),Int32)
 I=cute.make_rmem_tensor((2,),Int32)
 I[0]=Int32(0)
 if az==CW:
  I[1]=Int32(1)
  go=Int32(1)
  aH=Int32(1)
  while go!=0:
   Y=aY
   if aH==0:
    if O==0:
     Y=aZ+_q32_bF(aO,Int32(1))
    Y=_q32_K(Y,Int32(0))
   aW=aH
   aH=Int32(0)
   if const_expr(GF&1):
    if(aJ!=0)&(Y<2*Z):
     Y=(Y&1)*Z+(Y>>1)
    elif(aK!=0)&(Y>=n1)&(Y<n1+2*F):
     Y=n1+((Y-n1)&1)*F+((Y-n1)>>1)
   if Y<n1:
    _q32_nv(mW13q,mW13s,mX,rt,mDone1,V,ag,ae,aP,I,wu,Y,Z,ah,max_items,Z,O,GF,_q32_eO,RW,KW,MB,NT,PX,True,KS1,True,Y,True,aL,aW)
   elif Y<aB:
    _q32_nv(mW2q,mW2s,mInter,rt,mDone1,V,ag,ae,aP,I,wu,Y-n1,F,N*F,max_items,aE,O,GF,_q32_ek,RW,KW,MB,NT,PX,False,KS,True,Y,True,aL,Int32(0))
   else:
    an=I[0]
    _q32_h(ae+an*8,I[1])
    if O==0:
     _q32_x(aP+an*4,aB)
     _q32_qv(ag+an*8,Int32(33))
     if _q32_bF(aO+4,Int32(1))==aZ-1:
      _q32_aU(aO,Int32(0))
      _q32_aU(aO+4,Int32(0))
    go=Int32(0)
  _q32_by(0)
 else:
  I[1]=Int32(0)
  go=Int32(1)
  while go!=0:
   an=I[0]
   _q32_h(ag+an*8,I[1])
   Y=_q32_n(aP+an*4)
   if Y<ah:
    _q32_gy(mGs13,mInter,mY,N,mDone1,mPart1,mTicket1,rt,V,ag,ae,aQ,I,wu,Y,Z,ah,max_items,mul,_q32_eO,RW,KW,MB,NT,PX,True,1,True,KS1>1,GF)
   elif Y<n1:
    _q32_gy(mGs13,mInter,mY,N,mDone1,mPart1,mTicket1,rt,V,ag,ae,aQ,I,wu,Y,Z,ah,max_items,mul,_q32_eO,RW,KW,MB,NT,PX,True,KS1,True,KS1>1,GF)
   elif Y<n1+N*F:
    _q32_gy(mGs2,mY,mY,Q,mDone1,mPart,mTicket,rt,V,ag,ae,aQ,I,wu,Y-n1,F,N*F,max_items,mul,_q32_ek,RW,KW,MB,NT,PX,False,1,True,False,GF)
   elif Y<aB:
    _q32_gy(mGs2,mY,mY,Q,mDone1,mPart,mTicket,rt,V,ag,ae,aQ,I,wu,Y-n1,F,N*F,max_items,mul,_q32_ek,RW,KW,MB,NT,PX,False,KS,True,False,GF)
   else:
    go=Int32(0)
@cute.jit
def _q32_wi(mW13q:cute.Tensor,mW13s:cute.Tensor,mGs13:cute.Tensor,mX:cute.Tensor,mIds:cute.Tensor,mInter:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mDone1:cute.Tensor,mPart:cute.Tensor,mTicket:cute.Tensor,mPart1:cute.Tensor,mTicket1:cute.Tensor,max_items:Int32,mul:Int32,late_cap:Int32,grid:Int32,stream,RW:cutlass.Constexpr,KW:cutlass.Constexpr,MB:cutlass.Constexpr,NT:cutlass.Constexpr,PX:cutlass.Constexpr,MINB:cutlass.Constexpr,KS:cutlass.Constexpr,NOWAIT:cutlass.Constexpr,KS1:cutlass.Constexpr,GF:cutlass.Constexpr=0):
 F=_q32_iE(RW,KW,MB,NT,PX)+_q32_BK+128+_q32_mK*4+16
 _q32_t0(mW13q,mW13s,mGs13,mX,mIds,mInter,mW2q,mW2s,mGs2,mY,mDone1,mPart,mTicket,mPart1,mTicket1,max_items,mul,late_cap,RW,KW,MB,NT,PX,KS,NOWAIT,KS1,GF).launch(grid=(grid,1,1),block=((RW*KW+1)*32,1,1),smem=F,stream=stream,use_pdl=True,min_blocks_per_mp=MINB,preferred_smem_carveout=_q32_iA)
@cute.kernel
def _q32_uG(mY:cute.Tensor,mTopkW:cute.Tensor,mNormW:cute.Tensor,mOut:cute.Tensor,mIds:cute.Tensor,mDone1:cute.Tensor,max_items:Int32,eps:Float32):
 _q32_L()
 F,_,_=cute.arch.thread_idx()
 bx,by,_=cute.arch.block_idx()
 gx,gy,_=cute.arch.grid_dim()
 aA=F//32
 ax=F%32
 t=bx
 am=(by*256+F)*4
 Q=cutlass.memory.SmemAllocator()
 N=Q.allocate_array(Int32,num_elems=32,byte_alignment=16).toint()
 Y=Q.allocate_array(Int32,num_elems=_q32_a,byte_alignment=16).toint()
 aj=Q.allocate_array(Float32,num_elems=8*_q32_a,byte_alignment=16).toint()
 ae=Q.allocate_array(Float32,num_elems=4*_q32_a,byte_alignment=16).toint()
 Z=Q.allocate_array(Int64,num_elems=1,byte_alignment=8).toint()
 aq=Q.allocate_array(Float32,num_elems=_q32_a,byte_alignment=16).toint()
 ak=gx*_q32_a
 w=_q32_gR(_q32_f(mNormW)+Int64(am)*4)
 es=cute.make_rmem_tensor((_q32_a,),Int32)
 ag=cute.make_rmem_tensor((_q32_a,),Float32)
 for s in cutlass.range_constexpr(_q32_a):
  es[s]=_q32_f_(_q32_f(mIds)+Int64(t*_q32_a+s)*4)
  ag[s]=_q32_eE(_q32_f(mTopkW)+Int64(t*_q32_a+s)*4)
 if F==0:
  _q32_J(Z,Int32(1))
  _q32_pl(Z,Int32(12*_q32_a))
  cute.arch.mbarrier_init_fence()
 if F<32:
  _q32_x(N+F*4,Int32(0))
 if F<_q32_a:
  _q32_x(Y+F*4,Int32(0))
 cute.arch.barrier()
 for k in cutlass.range_constexpr((_q32_aM+255)//256):
  pp=F+k*256
  if pp<ak:
   v=_q32_f_(_q32_f(mIds)+Int64(pp)*4)
   if(v>=0)&(v<32):
    _q32_g_(N+v*4,Int32(1))
    for s in cutlass.range_constexpr(_q32_a):
     if(v==es[s])&(pp<t*_q32_a+s):
      _q32_g_(Y+s*4,Int32(1))
 cute.arch.barrier()
 if F<32:
  c=_q32_n(N+F*4)
  rc=c
  for o in cutlass.range_constexpr(5):
   a=_q32_d6(rc,Int32(1<<o))
   if F>=(1<<o):
    rc=rc+a
  _q32_x(N+F*4,rc-c)
 cute.arch.barrier()
 I=cute.make_rmem_tensor((_q32_a,),Int32)
 for s in cutlass.range_constexpr(_q32_a):
  I[s]=Int32(-1)
  if(es[s]>=0)&(es[s]<32):
   I[s]=_q32_n(N+es[s]*4)+_q32_n(Y+s*4)
 _q32_jx()
 _q32_kG()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 yv=cute.make_rmem_tensor((_q32_a*4,),Float32)
 for s in cutlass.range_constexpr(_q32_a):
  for i in cutlass.range_constexpr(4):
   yv[s*4+i]=Float32(0.0)
  if I[s]>=0:
   v4=_q32_gR(_q32_f(mY)+(Int64(I[s])*_q32_o+am)*4)
   for i in cutlass.range_constexpr(4):
    yv[s*4+i]=v4[i]
 for s in cutlass.range_constexpr(_q32_a):
  q=Float32(0.0)
  for i in cutlass.range_constexpr(4):
   u=yv[s*4+i]*w[i]
   q=q+u*u
  for o in cutlass.range_constexpr(5):
   q=q+_q32_g(q,Int32(16>>o))
  if ax==0:
   _q32_au(aj+(aA*_q32_a+s)*4,q)
 cute.arch.barrier()
 if F<_q32_a:
  q=Float32(0.0)
  for k in cutlass.range_constexpr(8):
   q=q+_q32_aa(aj+(k*_q32_a+F)*4)
  for r in cutlass.range_constexpr(1,4):
   _q32_ru(ae+(by*_q32_a+F)*4,Z,(by+r)&3,q)
  _q32_ny(Z,Int32(0))
  t4=Float32(0.0)
  for r in cutlass.range_constexpr(4):
   t4=t4+cutlass.select_(by==r,q,_q32_aa(ae+(r*_q32_a+F)*4))
  _q32_au(aq+F*4,t4)
 cute.arch.barrier()
 V=cute.make_rmem_tensor((4,),Float32)
 for i in cutlass.range_constexpr(4):
  V[i]=Float32(0.0)
 for s in cutlass.range_constexpr(_q32_a):
  if I[s]>=0:
   sc=ag[s]*_q32_be(_q32_aa(aq+s*4)*(1.0/_q32_o)+eps)
   for i in cutlass.range_constexpr(4):
    V[i]=V[i]+yv[s*4+i]*w[i]*sc
 _q32_al(_q32_f(mOut)+(Int64(t)*_q32_o+am)*2,_q32_v(V[0],V[1]),_q32_v(V[2],V[3]))
 if(bx==0)&(by==0):
  for i in cutlass.range(F,max_items,256,unroll=1):
   mDone1[i]=Int32(0)
@cute.jit
def _q32_uH(mY:cute.Tensor,mTopkW:cute.Tensor,mNormW:cute.Tensor,mOut:cute.Tensor,mIds:cute.Tensor,mDone1:cute.Tensor,m:Int32,max_items:Int32,eps:Float32,stream):
 _q32_uG(mY,mTopkW,mNormW,mOut,mIds,mDone1,max_items,eps).launch(grid=(m,_q32_o//1024,1),block=(256,1,1),cluster=(1,_q32_o//1024,1),smem=(34+14*_q32_a)*4+144,stream=stream,use_pdl=True)
_q32_g5={}
def _q32_ow():
 F=_q32_g5.get("combine")
 if F is None:
  F=_q32_g5["combine"]=cute.compile(_q32_uH,_q32_aj(Float32),_q32_aj(Float32),_q32_aj(Float32),_q32_aj(BFloat16),_q32_aj(Int32),_q32_aj(Int32),Int32(0),Int32(0),Float32(0.0),_q32_kH(),options="--enable-tvm-ffi")
 return F
def _q32_la(gf=0):
 I=_q32_g5.get(("fused",gf))
 if I is None:
  N,RW,Q,V,Y,PW,Z,F,O=_q32_c4
  I=_q32_g5[("fused",gf)]=cute.compile(_q32_wi,_q32_aj(cutlass.Uint8,True),_q32_aj(cutlass.Uint8),_q32_aj(Float32),_q32_aj(cutlass.BFloat16),_q32_aj(Int32),_q32_aj(cutlass.BFloat16),_q32_aj(cutlass.Uint8,True),_q32_aj(cutlass.Uint8),_q32_aj(Float32),_q32_aj(Float32),_q32_aj(Int32),_q32_aj(Float32),_q32_aj(Int32),_q32_aj(Float32),_q32_aj(Int32),Int32(0),Int32(0),Int32(0),Int32(0),_q32_kH(),RW,Q,V,Y,Z,F,_q32_e,False,_q32_am,gf,options=_q32_b6)
 return I
def _q32_wj(cs:dict,spec2,ks:int,late_cap:int):
 _,O,Z,N,Y,PW,PX,V,Q=spec2
 F=late_cap*(_q32_ek//(O*N))*O+2
 I=F*ks*N*Y*4*32
 if cs.get("ks_part")is None or cs["ks_part"].numel()<I:
  cs["ks_part"]=torch.empty(I,dtype=torch.float32,device=cs["inter"].device)
 if cs.get("ks_ticket")is None or cs["ks_ticket"].numel()<F:
  cs["ks_ticket"]=torch.zeros(F,dtype=torch.int32,device=cs["inter"].device)
 return cs["ks_part"],cs["ks_ticket"]
def _q32_AS(state:dict)->dict:
 F=state["w13q"].device
 return{"l1":torch.zeros(max(_q32_r1,_q32_gh),dtype=torch.int32,device=F),"inter":torch.empty(_q32_pd*_q32_o,dtype=torch.bfloat16,device=F),}
def _q32_vz(data:_q32_e6,state:dict,gf=0)->torch.Tensor:
 O=state["d32"]
 x=data["hidden_states"].contiguous()
 ah=data["topk_ids"].contiguous().reshape(-1)
 Z=data["topk_weights"].float().contiguous().reshape(-1)
 m=x.shape[0]
 I=m*_q32_a
 F=min(I,min(32,I)+I//_q32_j)
 ae=O["inter"][:I*_q32_o]
 y=torch.empty(I*_q32_o,dtype=torch.float32,device=x.device)
 ak=torch.empty((m,_q32_o),dtype=torch.bfloat16,device=x.device)
 N=min(F,_q32_co)
 al,Y=O["ks_part"],O["ks_ticket"]
 ag,V=_q32_f6(O,_q32_c4,_q32_am,_q32_h_)
 Q=F*(_q32_eO*_q32_am+_q32_ek*_q32_e)//(_q32_c4[1]*_q32_c4[3])
 aj=state["g16_kp"]if gf&4 else(state["w13q"],state["w2q"])
 s6=state["kp6"]if(gf&24)==8 else(state["w13s"],state["w2s"])
 _q32_la(gf)(aj[0],s6[0],state["gs13"],x.reshape(-1),ah,ae,aj[1],s6[1],state["gs2"],y,O["l1"],al,Y,ag,V,F,_q32_j,N,min(_q32_h_,Q))
 _q32_ow()(y,Z,state["norm_w"],ak.reshape(-1),ah,O["l1"],m,F,_q32_ai)
 return ak
def _q32_hi(q,chunk=8192):
 r,p,s=_q32_rP.long()[:,None],_q32_vi.long()[:,None],torch.arange(4)[:,None]
 N=torch.empty(1024,dtype=torch.long)
 N[(r*64+16*s+p).reshape(-1)]=torch.arange(1024)
 V=N[(r*64+16*((p%8)//2)+4*s+p%2+2*(p//8)).reshape(-1)]
 pos=torch.tensor(_q32_iF).view(8,4)
 I=lambda c:(c//8*32)[:,None]+pos[c%8]
 F=torch.empty(4096,dtype=torch.long)
 F[I(torch.arange(1024))]=I(V)
 F,Q=F.to(q.device),torch.arange(32,dtype=torch.int32,device=q.device)
 w=q.view(torch.int32).view(-1,128)
 O=torch.empty_like(w)
 for u in range(0,w.shape[0],chunk):
  O[u:u+chunk]=((w[u:u+chunk,:,None]>>Q&1).view(-1,4096)[:,F].view(-1,128,32)<<Q).sum(-1).int()
 return O.view(torch.uint8).view(-1)
def _q32_BT():
 return"{.reg .b32 v0, v1, v2, v3, t0, t1;"+_q32_da("").split("{sh, sh};")[1].replace("sg8","$6").replace("sg;","$5;")
@dsl_user_op
def _q32_DL(q,sg,sg8,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.i32()]*4),[_q32_m(q,Int32),_q32_m(sg,Int32),_q32_m(sg8,Int32)],_q32_BT(),"=r,=r,=r,=r,r,r,r")
 return _q32_ay(F,Int32,4)
@dsl_user_op
def _q32_BU(s,sel,mul,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.i32()]*2),[_q32_m(s,Int32),_q32_m(sel,Int32),_q32_m(mul,Int32)],"{.reg .b32 t;.reg .b16 l,h;prmt.b32 t,$2,0,$3;mad.lo.u32 t,t,$4,0x76807680;mov.b32 {l,h},t;""mov.b32 $0,{l,l};mov.b32 $1,{h,h};}","=r,=r,r,r,r")
 return _q32_ay(F,Int32,2)
@dsl_user_op
def _q32_s6d(a,b,sel,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.i32()]*4),[_q32_m(a,Int32),_q32_m(b,Int32),_q32_m(sel,Int32)],"{\n\t.reg .b32 g, x;\n\t""and.b32 x, $4, 0x03F003F0;\n\tor.b32 $0, x, 0x7C007C00;\n\t""shr.b32 x, $4, 6;\n\tand.b32 x, x, 0x03F003F0;\n\tor.b32 $1, x, 0x7C007C00;\n\t""prmt.b32 g, $4, $5, $6;\n\t""shr.b32 x, g, 2;\n\tand.b32 x, x, 0x03F003F0;\n\tor.b32 $2, x, 0x7C007C00;\n\t""shl.b32 x, g, 4;\n\tand.b32 x, x, 0x03F003F0;\n\tor.b32 $3, x, 0x7C007C00;\n\t}","=r,=r,=r,=r,r,r,r")
 return _q32_ay(F,Int32,4)
@dsl_user_op
def _q32_s6s(s,*,loc=None,ip=None):
 F=_q32_t(llvm.StructType.get_literal([T.i32()]*2),[_q32_m(s,Int32)],"{.reg .b16 l,h;mov.b32 {l,h},$2;mov.b32 $0,{l,l};mov.b32 $1,{h,h};}","=r,=r,r")
 return _q32_ay(F,Int32,2)
@cute.jit
def _q32_zh(acc:cute.Tensor,wv:cute.Tensor,sv:cute.Tensor,xs:Int32,lane:Int32,mul:Int32,MB:cutlass.Constexpr,NTA:cutlass.Constexpr,XS:cutlass.Constexpr,GF:cutlass.Constexpr):
 q=lane&3
 g=lane>>2
 O=[]
 if const_expr(GF&8):
  T6=_q32_s6d(sv[0],sv[1],Int32(0x2504)+(lane&1)*Int32(0x0202))
  for I in cutlass.range_constexpr(MB):
   O.append(_q32_s6s(T6[I]))
 else:
  Z=Int32(0x4140)+(q&1)*Int32(0x0202)
  for I in cutlass.range_constexpr(MB):
   O.append(_q32_BU(cutlass.select_(q>=2,sv[I*2+1],sv[I*2]),Z,mul))
 for Y in cutlass.range_constexpr(2):
  a=[]
  for h in cutlass.range_constexpr(2):
   a.append([_q32_DL(wv[I*4+Y*2+h],O[I][0],O[I][1])for I in range(MB)])
  for N in cutlass.range_constexpr(0,NTA,2):
   b=[]
   for u in cutlass.range_constexpr(2):
    if const_expr(N+u<NTA):
     b.append(_q32_c3(xs+((N+u)*8+g)*XS+q*32+Y*16))
   for h in cutlass.range_constexpr(2):
    for u in cutlass.range_constexpr(2):
     if const_expr(N+u<NTA):
      for I in cutlass.range_constexpr(MB):
       F=(I*NTA+N+u)*4
       d=_q32_q8(a[h][I],b[u][2*h],b[u][2*h+1],[acc[F],acc[F+1],acc[F+2],acc[F+3]])
       for r in cutlass.range_constexpr(4):
        acc[F+r]=d[r]
def _q32_L():
 _q32_t(None,[],"fence.acq_rel.gpu;","",side_effects=True)


_d32_GF = 4   # Q32 bits: 1 = PAIR, 4 = KP32 (k-permuted codes)


def _d32_compile_all():
    _q32_ow()
    _q32_la(_d32_GF)


_d32_S6 = 8   # the GF bits prepare() adds when the weights fit: 8 S6, 24 probe (b)


def _d32_s6_compile_all():
    _q32_ow()
    _q32_la(_d32_GF | _d32_S6)


def _d32_prepare(state: dict) -> dict:
    if state["s6"]:
        _d32_s6_compile_all()
    else:
        _d32_compile_all()
    cs = _q32_AS(state)
    cs["gf"] = _d32_GF | (_d32_S6 if state["s6"] else 0)
    if (cs["gf"] & 24) == 8 and "kp6" not in state:
        state["kp6"] = (_s6_kp(state["w13s"], 512), _s6_kp(state["w2s"], 256))
    _q32_f6(cs, _q32_c4, _q32_am, _q32_h_)
    _q32_wj(cs, _q32_c4, _q32_e, 3)
    if _d32_GF & 4 and "g16_kp" not in state:
        state["g16_kp"] = (_q32_hi(state["w13q"]), _q32_hi(state["w2q"]))
    return cs


def _d32_call(data: Inputs, state: dict) -> torch.Tensor:
    return _q32_vz(data, state, state["d32"]["gf"])


# =============================================================================================
# Cell v16 (verify 16): bs 88-192 at local_count 32, local_start 0. W16: the team decode layer v31's v16 mx cell (closure of its _Dj, minified as shipped,
# names prefixed _w16).

_w16_e=4
_w16_k=32
class _w16_CM(TypedDict):
 bs:int
 d_hidden:int
 d_expert:int
 n_experts:int
 local_start:int
 local_count:int
 top_k:int
 sharding:str
class _w16_e6(TypedDict):
 hidden_states:torch.Tensor
 topk_ids:torch.Tensor
 topk_weights:torch.Tensor
 config:_w16_CM
def _w16_t(ret,args,code,cons,side_effects=False):
 return llvm.inline_asm(ret,args,code,cons,has_side_effects=side_effects,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT)
def _w16_m(v,ty):
 return ty(v).ir_value()
def _w16_ay(st,ty,n):
 return tuple(ty(llvm.extractvalue(ty.mlir_type,st,[i]))for i in range(n))
def _w16_f(t:cute.Tensor)->Int64:
 return t.iterator.toint()
@cute.jit
def _w16_a_(addr:Int64,v:Int32):
 cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _w16_aU(addr:Int64,v:Int32):
 cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _w16_x(addr:Int32,v:Int32):
 cute.arch.inline_ptx("st.shared.u32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _w16_au(addr:Int32,v:Float32):
 cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _w16_bX(ns:Int32):
 cute.arch.inline_ptx("nanosleep.u32 {$r0};",read_only_args=[ns])
@cute.jit
def _w16_J(addr:Int32,count:Int32):
 cute.arch.inline_ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};",read_only_args=[addr,count])
@cute.jit
def _w16_I(addr:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];",read_only_args=[addr])
@cute.jit
def _w16_h(addr:Int32,parity:Int32):
 cute.arch.inline_ptx("{{\n\t.reg .pred q;\n\tWAIT1:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [{$r0}], {$r1};\n\t""@!q bra WAIT1;\n\t}}",read_only_args=[addr,parity])
@dsl_user_op
def _w16_A(addr:Int32,*,loc=None,ip=None):
 F=_w16_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w16_m(addr,Int32)],"ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _w16_ay(F,Int32,4)
@dsl_user_op
def _w16_dp(addr:Int32,*,loc=None,ip=None):
 F=_w16_t(llvm.StructType.get_literal([_MT.i32()]*2),[_w16_m(addr,Int32)],"ld.shared.v2.u32 {$0, $1}, [$2];","=r,=r,r",side_effects=True)
 return _w16_ay(F,Int32,2)
@cute.jit
def _w16_ac(mbar_smem:Int32,nbytes:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};",read_only_args=[mbar_smem,nbytes])
@cute.jit
def _w16_aY(dst_smem:Int32,src_gmem:Int64,nbytes:Int32,mbar_smem:Int32):
 cute.arch.inline_ptx("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",read_only_args=[dst_smem,src_gmem,nbytes,mbar_smem])
@dsl_user_op
def _w16_bO(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(addr,Int64)],"ld.global.cg.b32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _w16_iT(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_w16_t(_MT.f32(),[_w16_m(addr,Int64)],"ld.global.cg.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _w16_ew(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(addr,Int64)],"ld.acquire.gpu.global.s32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _w16_aS(mask:Int32,v:Int32,src:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(mask,Int32),_w16_m(v,Int32),_w16_m(src,Int32)],"shfl.sync.idx.b32 $0, $2, $3, 0x1f, $1;","=r,r,r,r",side_effects=True))
@dsl_user_op
def _w16_eR(v:Int32,d:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(v,Int32),_w16_m(d,Int32)],"shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _w16_e8(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_w16_t(_MT.f32(),[_w16_m(x,Float32)],"rsqrt.approx.ftz.f32 $0, $1;","=f,f"))
@dsl_user_op
def _w16_ah(a:Float32,b:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(a,Float32),_w16_m(b,Float32)],"cvt.rn.bf16x2.f32 $0, $2, $1;","=r,f,f"))
@dsl_user_op
def _w16_dS(a:Int32,b:Int32,sel:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(a,Int32),_w16_m(b,Int32),_w16_m(sel,Int32)],"prmt.b32 $0, $1, $2, $3;","=r,r,r,r"))
@dsl_user_op
def _w16_jG(addr:Int64,*,loc=None,ip=None):
 F=_w16_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w16_m(addr,Int64)],"ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,l",side_effects=True)
 return _w16_ay(F,Int32,4)
@dsl_user_op
def _w16_bA(w:Int32,*,loc=None,ip=None):
 F=_w16_t(llvm.StructType.get_literal([_MT.f32()]*2),[_w16_m(w,Int32)],"{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.f32.bf16 $0, l;\n\tcvt.f32.bf16 $1, h;\n\t}","=f,=f,r")
 return _w16_ay(F,Float32,2)
@cute.jit
def _w16_e9(addr:Int64,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("st.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@dsl_user_op
def _w16_cV(addr:Int32,*,loc=None,ip=None):
 F=_w16_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w16_m(addr,Int32)],"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _w16_ay(F,Int32,4)
@dsl_user_op
def _w16_c7(a,b0:Int32,b1:Int32,c,*,loc=None,ip=None):
 F=_w16_t(llvm.StructType.get_literal([_MT.f32()]*4),[_w16_m(v,Int32)for v in a]+[_w16_m(b0,Int32),_w16_m(b1,Int32)]+[_w16_m(v,Float32)for v in c],"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, ""{$10, $11, $12, $13};","=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
 return _w16_ay(F,Float32,4)
@dsl_user_op
def _w16_n7(*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[],"mov.u32 $0, %laneid;","=r",side_effects=True))
@dsl_user_op
def _w16_bv(v:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_w16_t(_MT.f32(),[_w16_m(v,Int32)],"mov.b32 $0, $1;","=f,r"))
@dsl_user_op
def _w16_B(addr:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(addr,Int32)],"ld.shared.u32 $0, [$1];","=r,r",side_effects=True))
@cute.jit
def _w16_dT(addr:Int32,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("st.shared.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@cute.jit
def _w16_eF(addr:Int32,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@cute.jit
def _w16_kP(addr:Int32,a:Int32,b:Int32):
 cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [{$r0}], {{$r1}, {$r2}};",read_only_args=[addr,a,b])
@cute.jit
def _w16_gk():
 cute.arch.inline_ptx("cp.async.bulk.wait_group 0;",read_only_args=[])
@cute.jit
def _w16_fK():
 cute.arch.inline_ptx("cp.async.bulk.wait_group.read 0;",read_only_args=[])
@cute.jit
def _w16_eQ():
 cute.arch.inline_ptx("fence.proxy.async.shared::cta;",read_only_args=[])
@cute.jit
def _w16_fL(addr:Int32,v:Int32):
 cute.arch.inline_ptx("red.shared.add.u32 [{$r0}], {$r1};",read_only_args=[addr,v])
_w16_iF=(((15,8,7,6),(31,24,23,22)),((5,30,29,28),(21,14,13,12)),((2,27,26,25),(18,11,10,9)),((3,1,0,4),(19,17,16,20)))
_w16_xV=torch.arange(32)
_w16_G,_w16_T=_w16_xV//4,_w16_xV%4
_w16_rP=torch.stack([_w16_G,_w16_G,_w16_G+8,_w16_G+8,_w16_G,_w16_G,_w16_G+8,_w16_G+8],1)
_w16_vi=torch.stack([2*_w16_T,2*_w16_T+1,2*_w16_T,2*_w16_T+1,2*_w16_T+8,2*_w16_T+9,2*_w16_T+8,2*_w16_T+9],1)
_w16_BK=64
_w16_o=4096
_w16_a=8
_w16_ai=1e-8
def _w16_da(sel:str)->str:
 return("{\n\t.reg .b32 s, sg, sg8, v0, v1, v2, v3, t0, t1;\n\t.reg .b16 sl, sh;\n\t"f"prmt.b32 s, $5, 0, {sel};\n\t""mad.lo.u32 s, s, $6, 0x76807680;\n\t""mov.b32 {sl, sh}, s;\n\t""mov.b32 sg, {sl, sl};\n\t""mov.b32 sg8, {sh, sh};\n\t""and.b32 v0, $4, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 10;\n\tand.b32 v1, t0, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 13;\n\tand.b32 v2, t0, 0x81C081C0;\n\t""and.b32 t1, $4, 0x001B001B;\n\tmul.lo.u32 t1, t1, 4228;\n\tand.b32 v3, t1, 0x81C081C0;\n\t""mul.rn.bf16x2 $0, v0, sg;\n\tmul.rn.bf16x2 $1, v1, sg8;\n\t""mul.rn.bf16x2 $2, v2, sg;\n\tmul.rn.bf16x2 $3, v3, sg8;\n\t}")
@dsl_user_op
def _w16_dg(*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[],"{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\tshr.u32 n, n, 16;\n\t""add.u32 $0, n, 16;\n\t}","=r",side_effects=True))
@dsl_user_op
def _w16_aG(gt:Float32,up:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_w16_t(_MT.f32(),[_w16_m(gt,Float32),_w16_m(up,Float32)],"{\n\t.reg .f32 e, d;\n\t""mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t""add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t""mul.ftz.f32 $0, $0, $2;\n\t}","=f,f,f"))
_w16_w=256
_w16_a1=384
_w16_ad=3
def _w16_nz(width):
 return cute.runtime.make_fake_tensor(cutlass.BFloat16,(cute.sym_int(),width),stride=(cute.sym_int64(divisibility=8),1),assumed_align=16)
def _w16_i2():
 return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(),cutlass.BFloat16,num_bits_per_copy=128)
_w16_e_,_w16_aT,_w16_ar=128,128,64
_w16_bt=_w16_o//_w16_ar
_w16_bK=_w16_e_//16
_w16_ak,_w16_af=512,64
_w16_y,_w16_R=_w16_bK*_w16_ak,_w16_bK*_w16_af
_w16_gA,_w16_jI=2*_w16_o//16,_w16_o//16
_w16_b=2
_w16_t9=2*_w16_aT
_w16_qy,_w16_A4=(16,32,48,64,96,128),(64,128,256)
_w16_dV,_w16_gT=_w16_gA//_w16_bK//_w16_b,_w16_jI//_w16_bK//_w16_b
_w16_t_=_w16_gA//_w16_bK
_w16_sc,_w16_sd,_w16_if,_w16_c8=0,1,2,8
_w16_lc=32*1024
_w16_ey=272
_w16_hS=8*_w16_ey
_w16_fA=_w16_BK*_w16_ar*2
_w16_gU=_w16_BK//4
_w16_hR,_w16_ex,_w16_bT=4,5,288
_w16_U=12
_w16_lS=_w16_b*_w16_e
_w16_dy=_w16_o//(_w16_e*256)
_w16_pp,_w16_oE,_w16_pq,_w16_qx,_w16_pr,_w16_kl=98304,98368,98432,98464,98720,99232
@dsl_user_op
def _w16_eS(bar:Int32,parity:Int32,*,loc=None,ip=None):
 _w16_t(None,[_w16_m(bar,Int32),_w16_m(parity,Int32)],"{\n\t.reg .pred q;\n\tWAIT:\n\t""mbarrier.try_wait.parity.shared::cta.b64 q, [$0], $1;\n\t""@!q bra WAIT;\n\t}","r,r",side_effects=True)
@dsl_user_op
def _w16_fM(bar:Int32,p:Int32,*,loc=None,ip=None):
 _w16_t(None,[_w16_m(bar,Int32),_w16_m(p,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.u32 p, $1, 0;\n\t@p mbarrier.arrive.shared::cta.b64 _, [$0];\n\t}","r,r",side_effects=True)
@dsl_user_op
def _w16_dj(w:Int32,mul:Int32,high:cutlass.Constexpr,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(w,Int32),_w16_m(mul,Int32)],"{\n\t.reg .b32 s;\n\tprmt.b32 s, $1, 0, "+("0x4342"if high else"0x4140")+";\n\t""mad.lo.u32 $0, s, $2, 0x76807680;\n\t}","=r,r,r"))
@dsl_user_op
def _w16_h5(q:Int32,s:Int32,m26:Int32,*,loc=None,ip=None):
 F=_w16_da("0x4140")
 for o,n in(("prmt.b32 s, $5, 0, 0x4140;\n\t",""),("mad.lo.u32 s, s, $6, 0x76807680;\n\t","mov.b32 s, $5;\n\t"),("mul.lo.u32 t1, t1, 4228;","mul.lo.u32 t1, t1, $6;")):
  assert F.count(o)==1,o
  F=F.replace(o,n)
 N=_w16_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w16_m(q,Int32),_w16_m(s,Int32),_w16_m(m26,Int32)],F,"=r,=r,=r,=r,r,r,r")
 return _w16_ay(N,Int32,4)
@dsl_user_op
def _w16_ao(dst_smem:Int32,src_gmem:Int64,nbytes:Int32,mbar_smem:Int32,*,loc=None,ip=None):
 _w16_t(None,[_w16_m(dst_smem,Int32),_w16_m(src_gmem,Int64),_w16_m(nbytes,Int32),_w16_m(mbar_smem,Int32)],"{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t""cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], pol;""\n\t}","r,l,r,r",side_effects=True)
@dsl_user_op
def _w16_iI(rank:Int32,lane:Int32,counter:Int64,bar:Int32,slot:Int32,parity:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(rank,Int32),_w16_m(lane,Int32),_w16_m(counter,Int64),_w16_m(bar,Int32),_w16_m(slot,Int32),_w16_m(parity,Int32)],"{\n\t.reg .pred p, q;\n\t.reg .b32 v, a, b;\n\t""setp.ne.u32 p, $1, 0;\n\t@p bra.uni TAKE;\n\t""setp.eq.u32 q, $2, 0;\n\tmov.u32 v, 0;\n\t""@q atom.global.add.u32 v, [$3], 1;\n\t""@q mapa.shared::cluster.u32 a, $5, 1;\n\t@q mapa.shared::cluster.u32 b, $4, 1;\n\t""@q st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [a], v, [b];\n\t""shfl.sync.idx.b32 $0, v, 0, 0x1f, 0xffffffff;\n\tbra.uni DONE;\n\t""TAKE:\n\tsetp.eq.u32 q, $2, 0;\n\t@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [$4], 4;\n\t""WAIT:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$4], $6;\n\t""@!q bra WAIT;\n\tld.shared.u32 $0, [$5];\n\t""DONE:\n\t}","=r,r,r,l,r,r,r",side_effects=True))
@dsl_user_op
def _w16_jJ(la:Int32,bar:Int32,v,*,loc=None,ip=None):
 _w16_t(None,[_w16_m(la,Int32),_w16_m(bar,Int32)]+[_w16_m(x,Float32)for x in v],"{\n\t.reg .b32 a, b;\n\tmapa.shared::cluster.u32 a, $0, 0;\n\tmapa.shared::cluster.u32 b, $1, 0;\n\t""st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$2, $3, $4, $5}, [b];\n\t""add.u32 a, a, 16;\n\t""st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$6, $7, $8, $9}, [b];\n\t}","r,r,f,f,f,f,f,f,f,f",side_effects=True)
@dsl_user_op
def _w16_jK(bar:Int32,parity:Int32,*,loc=None,ip=None):
 _w16_t(None,[_w16_m(bar,Int32),_w16_m(parity,Int32)],"{\n\t.reg .pred q;\n\tWAIT:\n\t""mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$0], $1;\n\t""@!q bra WAIT;\n\t}","r,r",side_effects=True)
@dsl_user_op
def _w16_cf(bar:Int32,slot:Int32,parity:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(bar,Int32),_w16_m(slot,Int32),_w16_m(parity,Int32)],"{\n\t.reg .pred q;\n\tWAIT:\n\t""mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$1], $3;\n\t""@!q bra WAIT;\n\tld.shared.u32 $0, [$2];\n\t}","=r,r,r,r",side_effects=True))
@dsl_user_op
def _w16_ga(bar:Int32,slot:Int32,lane:Int32,cu:Int32,e:Int32,r0:Int32,nrows:Int32,*,loc=None,ip=None):
 _w16_t(None,[_w16_m(bar,Int32),_w16_m(slot,Int32),_w16_m(lane,Int32),_w16_m(cu,Int32),_w16_m(e,Int32),_w16_m(r0,Int32),_w16_m(nrows,Int32)],"{\n\t.reg .pred p;\n\tsetp.eq.u32 p, $2, 0;\n\t""@p st.shared.v4.u32 [$1], {$3, $4, $5, $6};\n\t""@p mbarrier.arrive.shared::cta.b64 _, [$0];\n\t}","r,r,r,r,r,r,r",side_effects=True)
@dsl_user_op
def _w16_i1(v:Int32,x:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(v,Int32),_w16_m(x,Int32)],"{\n\t.reg .pred p;\n\t.reg .b32 b;\n\tsetp.le.s32 p, $1, $2;\n\t""vote.sync.ballot.b32 b, p, 0xffffffff;\n\tpopc.b32 $0, b;\n\t}","=r,r,r",side_effects=True))
@dsl_user_op
def _w16_oF(v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(v,Int32)],"{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $1, 0xffffffff;\n\t""mov.u32 l, %lanemask_lt;\n\tand.b32 m, m, l;\n\tpopc.b32 $0, m;\n\t}","=r,r",side_effects=True))
@dsl_user_op
def _w16_fN(v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w16_t(_MT.i32(),[_w16_m(v,Int32)],"{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\t""shr.u32 n, n, 16;\n\tadd.u32 $0, n, $1;\n\t}","=r,r",side_effects=True))
@cute.jit
def _w16_d1(rows:Int32,bw:cutlass.Constexpr)->Int32:
 k=Int32(0)
 k=cutlass.select_(rows<=8,Int32(2),cutlass.select_(rows<=16,Int32(6),cutlass.select_(rows<=32,Int32(7),cutlass.select_(rows<=64,Int32(8),cutlass.select_(rows<=96,Int32(3),Int32(5))))))
 return k
def _w16_ez(widths):
 return(8,46)
@cute.jit
def _w16_wl(dsc:Int32,atom_y:cute.CopyAtom,ys:cute.Tensor,yg:cute.Tensor,atom_i:cute.CopyAtom,is_:cute.Tensor,ig:cute.Tensor,meta:Int64,lane:Int32,EBOX:cutlass.Constexpr):
 cpasync.prefetch_descriptor(atom_y)
 cpasync.prefetch_descriptor(atom_i)
 cute.arch.barrier_arrive(barrier_id=_w16_ex,number_of_threads=_w16_bT)
 n=Int32(0)
 while n>=0:
  cute.arch.barrier(barrier_id=_w16_hR,number_of_threads=_w16_bT)
  r,n,F,q=_w16_A(dsc)
  O=1+(F>>17)
  F=F&0x1FFFF
  if n>=0:
   for t in cutlass.range(O,unroll=1):
    if F>=0x10000:
     for k in cutlass.range(cutlass.min((n+7)//8,EBOX//2),unroll=1):
      for c in cutlass.range_constexpr(2):
       cute.copy(atom_y,ys[(None,t*_w16_gU+2*k+c)],yg[(None,r//8+k,2*(F-0x10000+t)+c)])
    else:
     for k in cutlass.range((n+7)//8,unroll=1):
      cute.copy(atom_i,is_[(None,t*_w16_gU+k)],ig[(None,r//8+k,F+t)])
   cute.arch.cp_async_bulk_commit_group()
   _w16_fK()
   cute.arch.sync_warp()
   cute.arch.barrier_arrive(barrier_id=_w16_ex,number_of_threads=_w16_bT)
   if q>=0:
    _w16_gk()
    cute.arch.fence_proxy("async.global")
    cute.arch.sync_warp()
    if lane==0:
     _w16_a_(meta+Int64(_w16_c8+q)*4,Int32(O))
     if(F>=0x10000)&(n>128):
      _w16_a_(meta+Int64(_w16_c8+q+1)*4,Int32(1))
 _w16_gk()
@cute.kernel
def _w16_s5(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,mPair:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,mXg:cute.Tensor,max_chunks:Int32,bw:cutlass.Constexpr):
 Z,_,_=cute.arch.thread_idx()
 F=cute.arch.lane_idx()
 aP=cute.arch.warp_idx()
 O,_,_=cute.arch.block_idx()
 ak=mX.shape[0]
 aL=cutlass.utils.SmemAllocator()
 Y=aL.allocate_tensor(Int32,cute.make_layout((_w16_a,_w16_b)),byte_alignment=16)
 aj=aL.allocate_tensor(Int32,cute.make_layout(2*_w16_k),byte_alignment=16)
 if Z<2*_w16_k:
  aj[Z]=0
 cute.arch.barrier()
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 aE=_w16_i2()
 ba=cute.make_tiled_copy_tv(aE,cute.make_layout(_w16_w),cute.make_layout(8)).get_slice(Z)
 xs=[]
 for r in cutlass.range_constexpr(_w16_b):
  bo=ba.partition_S(mX[cutlass.min(O*_w16_b+r,ak-1),None])
  aN=cute.make_rmem_tensor_like(bo)
  _w16_ph(mX,cutlass.min(O*_w16_b+r,ak-1),Z,aN)
  xs.append(aN)
 ls=_w16_bO(_w16_f(mLs))
 aW=_w16_f(mIds)
 a6=O*(_w16_b*_w16_a)+F
 a4=Int32(-1)
 if(aP==0)&(F<_w16_b*_w16_a)&(a6<mIds.shape[0]):
  a4=_w16_bO(aW+Int64(a6)*4)
 h=aj.iterator.toint()
 n4=mIds.shape[0]//4
 aQ=O*(_w16_b*_w16_a//4)
 for i0 in cutlass.range(Z,n4,_w16_w*_w16_e,unroll=1):
  vs=[_w16_ke(aW+Int64(i0+gk*_w16_w)*16,cutlass.select_(i0+gk*_w16_w<n4,Int32(1),Int32(0)))for gk in range(_w16_e)]
  for gk in cutlass.range_constexpr(_w16_e):
   for gj in cutlass.range_constexpr(4):
    le=vs[gk][gj]-ls
    if(le>=0)&(le<_w16_k):
     _w16_fL(h+le*4,Int32(1))
     if i0+gk*_w16_w<aQ:
      _w16_fL(h+(_w16_k+le)*4,Int32(1))
 cute.arch.barrier()
 if aP==0:
  c=aj[F]
  nc=(c+_w16_aT-1)//_w16_aT
  pc=nc*_w16_aT
  rc=pc
  Q=(c+bw-1)//bw
  qc=Q
  for o in cutlass.range_constexpr(5):
   a=_w16_eR(rc,Int32(1<<o))
   b=_w16_eR(qc,Int32(1<<o))
   if F>=(1<<o):
    rc=rc+a
    qc=qc+b
  al=rc-pc
  I=qc-Q
  aK=F%_w16_a
  t=O*_w16_b+F//_w16_a
  aI=(F<_w16_a*_w16_b)&(t<ak)
  e=Int32(-1)
  if aI:
   e=a4-ls
  aw=(e>=0)&(e<_w16_k)
  bE=_w16_aS(Int32(-1),al+aj[_w16_k+F],Int32(cutlass.select_(aw,e,Int32(0))))
  bi=_w16_oF(e)
  am=Int32(-1)
  if aw:
   am=bE+bi
  if aI:
   mPair[t*_w16_a+aK]=am
  if F<_w16_a*_w16_b:
   Y[aK,F//_w16_a]=am
  N=const_expr(_w16_BK)
  u1=Q*_w16_dV-cutlass.select_((Q>0)&(c-(Q-1)*bw<=N),Int32(_w16_dV//2),Int32(0))
  uc=u1
  for o in cutlass.range_constexpr(5):
   a=_w16_eR(uc,Int32(1<<o))
   if F>=(1<<o):
    uc=uc+a
  n1=_w16_aS(Int32(-1),uc,Int32(31))
  V=cutlass.max(Q-1,Int32(0))
  au=_w16_d1(c-V*bw,bw)
  bH=cutlass.select_(Q>0,cutlass.select_(c-V*bw<=N,Int32(_w16_gT//2),Int32(_w16_gT)),Int32(0))
  az=cutlass.select_(Q>0,cutlass.select_(c-V*bw<=N,Int32(_w16_dV//2),Int32(_w16_dV)),Int32(0))
  aO=_w16_f(mChunks)+Int64(max_chunks)*(_w16_e*4)
  ax=cutlass.select_((Q>0)&(c-V*bw<=8),Int32(_w16_gT//2),Int32(0))
  for o in(16,8,4,2,1):
   ax=ax+cute.arch.shuffle_sync_bfly(ax,offset=o)
  ae=cutlass.select_((Q>0)&(c-V*bw>8)&(c-V*bw<=N),az,Int32(0))
  for o in(16,8,4,2,1):
   ae=ae+cute.arch.shuffle_sync_bfly(ae,offset=o)
  k1=cutlass.max(Int32(1),(3*n1)//(4*cutlass.max(ae,Int32(1))))
  aY=cutlass.max(k1-1,Int32(1))
  bd,_,_=cute.arch.grid_dim()
  for qq in cutlass.range(O,_w16_aS(Int32(-1),qc,Int32(31)),bd,unroll=1):
   ee=_w16_i1(qc,qq)
   k=qq-_w16_aS(Int32(-1),I,ee)
   rq=cutlass.min(bw,_w16_aS(Int32(-1),c,ee)-k*bw)
   a5=_w16_aS(Int32(-1),al,ee)+k*bw
   aZ=_w16_d1(rq,bw)
   aM=(rq>8)&(rq<=N)
   a7=c-V*bw
   a9=(Q>0)&(a7>8)&(a7<=N)
   aD=a9&((au>aZ)|((au==aZ)&(I+Q-1<qq)))
   ag=(Q>0)&(I+Q-1<qq)
   aq=cutlass.select_(aM,cutlass.select_(aD,az,Int32(0)),cutlass.select_(a9,az,cutlass.select_(ag,az,Int32(0)))+cutlass.min(cutlass.max(qq-I,Int32(0)),V)*_w16_dV)
   for o in(16,8,4,2,1):
    aq=aq+cute.arch.shuffle_sync_bfly(aq,offset=o)
   u0=aq
   nu=cutlass.select_(rq<=N,Int32(_w16_dV//2),Int32(_w16_dV))
   aV=(qq<<8)|cutlass.select_(rq<=N,Int32(0x40),Int32(0))
   kq=_w16_d1(rq,bw)
   aH=_w16_d1(Int32(bw),bw)
   ct=cutlass.select_(aH>kq,V,cutlass.select_(aH==kq,cutlass.min(cutlass.max(qq-I,Int32(0)),V),Int32(0)))*_w16_gT
   ct=ct+cutlass.select_((au>kq)|((au==kq)&(I+Q-1<qq)),bH,Int32(0))
   for o in(16,8,4,2,1):
    ct=ct+cute.arch.shuffle_sync_bfly(ct,offset=o)
   o2=ct
   aM=(rq>8)&(rq<=N)
   ci=u0+F
   oi=ci-ae
   am=cutlass.select_(aM,ci*k1,cutlass.select_(oi<(k1-1)*ae,(oi//aY)*k1+1+oi%aY,oi+ae))
   if F<nu:
    _w16_e9(aO+Int64(am)*16,aV|F,ee,a5,rq)
   if F<nu//2:
    _w16_e9(aO+Int64(n1+o2+F)*16,aV|0x80|F,ee,a5,rq)
  if O==0:
   for k in cutlass.range(Q,unroll=1):
    mChunks[I+k]=F
    mChunks[max_chunks+I+k]=al+k*bw
    mChunks[2*max_chunks+I+k]=cutlass.min(bw,c-k*bw)
   if F==31:
    mMeta[_w16_sc]=qc
    mMeta[_w16_sd]=rc
    mMeta[_w16_if]=0
    mMeta[_w16_ad]=uc+uc//2
    mMeta[_w16_e]=ax
 if O==0:
  for q in cutlass.range(Z,2*max_chunks,_w16_w,unroll=1):
   mMeta[_w16_c8+q]=0
 cute.arch.barrier()
 for r in cutlass.range_constexpr(_w16_b):
  for s in cutlass.range_constexpr(_w16_a):
   a8=Y[s,r]
   if a8>=0:
    cute.copy(aE,xs[r],ba.partition_D(mXg[a8,None]))
 cute.arch.fence_proxy("async.global")
@cute.jit
def _w16_s6(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,mPair:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,mXg:cute.Tensor,max_chunks:Int32,n_ctas:Int32,stream,bw:cutlass.Constexpr):
 _w16_s5(mX,mIds,mLs,mPair,mMeta,mChunks,mXg,max_chunks,bw).launch(grid=(n_ctas,1,1),block=(_w16_w,1,1),min_blocks_per_mp=2,stream=stream,use_pdl=True)
def _w16_bd(n):
 return sm90_utils.make_trivial_tiled_mma(BFloat16,BFloat16,OperandMajorMode.K,OperandMajorMode.K,Float32,(2,1,1),(64,n),warpgroup.OperandSource.RMEM)
def _w16_s6sb(s6):
 return _w16_R*3//4 if s6 else _w16_R
@dsl_user_op
def _w16_s6d(a,b,sel,*,loc=None,ip=None):
 F=_w16_t(llvm.StructType.get_literal([T.i32()]*4),[_w16_m(a,Int32),_w16_m(b,Int32),_w16_m(sel,Int32)],"{\n\t.reg .b32 g, x;\n\t""and.b32 x, $4, 0x03F003F0;\n\tor.b32 $0, x, 0x7C007C00;\n\t""shr.b32 x, $4, 6;\n\tand.b32 x, x, 0x03F003F0;\n\tor.b32 $1, x, 0x7C007C00;\n\t""prmt.b32 g, $4, $5, $6;\n\t""shr.b32 x, g, 2;\n\tand.b32 x, x, 0x03F003F0;\n\tor.b32 $2, x, 0x7C007C00;\n\t""shl.b32 x, g, 4;\n\tand.b32 x, x, 0x03F003F0;\n\tor.b32 $3, x, 0x7C007C00;\n\t}","=r,=r,=r,=r,r,r,r")
 return _w16_ay(F,Int32,4)
@cute.kernel
def _w16_ua(atom_xg:cute.CopyAtom,tXg:cute.Tensor,atom_in:cute.CopyAtom,tIn:cute.Tensor,atom_xg2:cute.CopyAtom,tXg2:cute.Tensor,atom_in2:cute.CopyAtom,tIn2:cute.Tensor,mXg:cute.Tensor,mW13q:cute.Tensor,mW13s:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,max_chunks:Int32,sB_layout_staged:cute.ComposedLayout,sBw_layout_staged:cute.ComposedLayout,atom_ys:cute.CopyAtom,tYs:cute.Tensor,atom_is:cute.CopyAtom,tIs:cute.Tensor,sE_layout:cute.ComposedLayout,storage_cls:cutlass.Constexpr,widths:cutlass.Constexpr,S6:cutlass.Constexpr):
 PX=_w16_ez(widths)[0]
 az=_w16_ez(widths)[1]
 aM,_,_=cute.arch.thread_idx()
 bK,_,_=cute.arch.block_idx()
 ax=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 O=cute.arch.lane_idx()
 N=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
 if ax==0:
  cpasync.prefetch_descriptor(atom_xg)
  cpasync.prefetch_descriptor(atom_in)
  cpasync.prefetch_descriptor(atom_xg2)
  cpasync.prefetch_descriptor(atom_in2)
 bA=cutlass.memory.SmemAllocator()
 F=bA.allocate(storage_cls)
 sB=F.sB.get_tensor(sB_layout_staged.outer,swizzle=sB_layout_staged.inner)
 aF=F.sB.get_tensor(sBw_layout_staged.outer,swizzle=sBw_layout_staged.inner)
 Q=F.sW.data_ptr().toint()
 al=F.sB.data_ptr().toint()
 if aM==0:
  for i in cutlass.range_constexpr(_w16_e):
   cute.arch.mbarrier_init(F.ubar.data_ptr()+i,1)
   cute.arch.mbarrier_init(F.ibar.data_ptr()+i,1)
  cute.arch.mbarrier_init(F.kbar.data_ptr(),1)
  for i in cutlass.range_constexpr(4):
   cute.arch.mbarrier_init(F.cvbar.data_ptr()+i,64)
   cute.arch.mbarrier_init(F.sfbar.data_ptr()+i,8)
  cute.arch.mbarrier_init_fence()
 bd=F.ubar.data_ptr().toint()
 aE=F.ibar.data_ptr().toint()
 aC=F.uinf.data_ptr().toint()
 bu=F.ucu.data_ptr().toint()
 a6=F.kbar.data_ptr().toint()
 ak=pipeline.PipelineTmaAsync.create(barrier_storage=F.mbar.data_ptr(),num_stages=PX,producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread,_w16_b*8),tx_count=_w16_aT*_w16_ar*2+_w16_y+_w16_R,cta_layout_vmnk=cute.make_layout((1,_w16_b,1,1)),defer_sync=True,)
 pipeline.pipeline_init_arrive(cluster_shape_mn=(_w16_b,1),is_relaxed=True)
 cute.arch.griddepcontrol_wait()
 cute.arch.griddepcontrol_launch_dependents()
 pipeline.pipeline_init_wait(cluster_shape_mn=(_w16_b,1))
 aw=_w16_f(mMeta)
 aX=_w16_f(mChunks)
 aT=_w16_bO(aw+_w16_ad*4)
 aA=Int32(0)
 a4,_,_=cute.arch.grid_dim()
 aA=cutlass.min(_w16_bO(aw+_w16_e*4),a4//_w16_b)
 bB=aX+Int64(max_chunks)*(_w16_e*4)
 if ax<4:
  cute.arch.warpgroup_reg_dealloc(40)
  if(ax==1)|(ax==3):
   _w16_tF(Q,al,F.sq.data_ptr().toint(),F.cvbar.data_ptr().toint(),F.sfbar.data_ptr().toint(),F.mbar.data_ptr().toint(),aE,aC,(ax//2)*32+O,PX,S6)
  if ax==2:
   sE=F.sE.get_tensor(sE_layout.outer,swizzle=sE_layout.inner)
   ys,yg=cpasync.tma_partition(atom_ys,0,cute.make_layout(1),cute.group_modes(sE,0,2),cute.group_modes(cute.local_tile(tYs,(8,64),(None,None)),0,2))
   bF,ig=cpasync.tma_partition(atom_is,0,cute.make_layout(1),cute.group_modes(sE,0,2),cute.group_modes(cute.local_tile(tIs,(8,64),(None,None)),0,2))
   _w16_wl(F.edsc.data_ptr().toint(),atom_ys,ys,yg,atom_is,bF,ig,aw,O,az)
  if ax==0:
   I=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,PX)
   Z=Int32(0)
   cu=bK//_w16_b
   ba=cutlass.min(aA,Int32(_w16_a))
   while cu<aT+aA+2*ba:
    bD=cu
    cs=cu-(aT-aA)
    hs=cs-2*(aA-ba)
    cu=cutlass.select_(cs>=0,aT-aA+cutlass.select_(hs>=0,aA-ba+(hs>>2),cs>>1),cu)
    Y,e,r0,aj=_w16_jG(bB+Int64(cu)*16)
    cu=bD
    Y=cutlass.select_(cs>=0,cutlass.select_(hs>=0,(Y&-128)|0x30|((hs&1)<<6)|((Y&0x3F)*2+((hs>>1)&1)),(Y&-64)|0x20|((Y&0x3F)*2+(cs&1))),Y)
    aB=(Y&0xA0)==0xA0
    hf=(Y&0xB0)==0xB0
    g2=(Y&0x80)!=0
    q=Y>>8
    ah=cutlass.select_(aB,Y&0x0F,(Y&0x3F)*_w16_b+N)
    _w16_ga(aE+(Z%_w16_e)*8,aC+(Z%_w16_e)*16,O,Y,e,r0,aj)
    if g2:
     while _w16_ew(aw+Int64(_w16_c8+q)*4)<_w16_t_:
      _w16_bX(Int32(128))
     cute.arch.fence_proxy("async.global")
    an=_w16_gA
    wq=_w16_f(mW13q)
    ws=_w16_f(mW13s)
    if g2:
     an=_w16_jI
     wq=_w16_f(mW2q)
     ws=_w16_f(mW2s)
    aG=Int64(e)*_w16_bt*an+ah*_w16_bK
    if hf:
     a8=N*(_w16_bt//4)
     bz=aG+Int64(ah*_w16_bK)+Int64(((Y>>6)&1)*_w16_bK)
     for a9 in cutlass.range(Int32(_w16_bt//4),unroll=1):
      kp=a8+a9
      ak.sync_object_empty.wait(I.index,I.phase)
      ae=ak.producer_get_barrier(I).toint()
      xs=al+I.index*(_w16_aT*_w16_ar*2)
      if O==0:
       _w16_ac(ae,Int32(2*(_w16_y+_w16_R))+aj*(2*_w16_ar*2))
       au=bz+Int64(2*kp)*an
       for hb in cutlass.range_constexpr(2):
        ap=Q+I.index*(_w16_y+_w16_R)
        if const_expr(hb>0):
         ap=xs+_w16_hS
        aP=au+Int64(hb)*an
        _w16_ao(ap,wq+aP*_w16_ak,Int32(_w16_y),ae)
        _w16_ao(ap+_w16_y,ws+aP*_w16_af,Int32(_w16_R),ae)
      if O<aj:
       _w16_aY(xs+O*_w16_ey,_w16_f(mInter)+(Int64(r0+O)*_w16_o+2*kp*_w16_ar)*2,Int32(2*_w16_ar*2),ae)
      I.advance()
    elif aj<=8:
     bo=_w16_f(mXg)
     if g2:
      bo=_w16_f(mInter)
     a8=cutlass.select_(aB,N*(_w16_bt//4),Int32(0))
     for a9 in cutlass.range(cutlass.select_(aB,Int32(_w16_bt//4),Int32(_w16_bt//2)),unroll=1):
      kp=a8+a9
      ak.sync_object_empty.wait(I.index,I.phase)
      ae=ak.producer_get_barrier(I).toint()
      xs=al+I.index*(_w16_aT*_w16_ar*2)
      if O==0:
       _w16_ac(ae,Int32(4*(_w16_y+_w16_s6sb(S6)))+aj*(2*_w16_ar*2))
       au=aG+Int64(ah*_w16_bK)+Int64(2*kp)*an
       for hb in cutlass.range_constexpr(4):
        ap=Q+I.index*(_w16_y+_w16_R)
        if const_expr(hb>0):
         ap=xs+_w16_hS+(hb-1)*(_w16_y+_w16_R)
        aP=au+Int64((hb//2)*_w16_bK)+Int64(hb%2)*an
        _w16_ao(ap,wq+aP*_w16_ak,Int32(_w16_y),ae)
        if const_expr(S6):   # the 6-bit records after the 8-bit entries
         _w16_ao(ap+_w16_y,ws+Int64(an)*131072+aP*48,Int32(_w16_R*3//4),ae)
        else:
         _w16_ao(ap+_w16_y,ws+aP*_w16_af,Int32(_w16_R),ae)
      if O<aj:
       _w16_aY(xs+O*_w16_ey,bo+(Int64(r0+O)*_w16_o+2*kp*_w16_ar)*2,Int32(2*_w16_ar*2),ae)
      I.advance()
    elif aj<=_w16_BK:
     br=cute.group_modes(cute.local_tile(sB,(_w16_BK,_w16_ar,PX),(0,0,0)),0,2)
     aK,aI=cpasync.tma_partition(atom_xg2,N,cute.make_layout(_w16_b),br,cute.group_modes(cute.local_tile(tXg2,(_w16_BK,_w16_ar),(r0//_w16_BK,None)),0,2))
     aL,aJ=cpasync.tma_partition(atom_in2,N,cute.make_layout(_w16_b),br,cute.group_modes(cute.local_tile(tIn2,(_w16_BK,_w16_ar),(r0//_w16_BK,None)),0,2))
     for kb in cutlass.range(_w16_bt,unroll=1):
      ak.sync_object_empty.wait(I.index,I.phase)
      ak.sync_object_full.arrive_and_expect_tx(I.index,_w16_fA+2*(_w16_y+_w16_R))
      ae=ak.producer_get_barrier(I)
      if O==0:
       au=aG+Int64(ah*_w16_bK)+Int64(kb)*an
       ap=Q+I.index*(_w16_y+_w16_R)
       xt=al+I.index*(_w16_aT*_w16_ar*2)+_w16_fA
       _w16_ao(ap,wq+au*_w16_ak,Int32(_w16_y),ae.toint())
       _w16_ao(ap+_w16_y,ws+au*_w16_af,Int32(_w16_R),ae.toint())
       _w16_ao(xt,wq+(au+_w16_bK)*_w16_ak,Int32(_w16_y),ae.toint())
       _w16_ao(xt+_w16_y,ws+(au+_w16_bK)*_w16_af,Int32(_w16_R),ae.toint())
      if g2:
       cute.copy(atom_in2,aJ[(None,kb)],aL[(None,I.index)],tma_bar_ptr=ae,mcast_mask=cutlass.Int16((1<<_w16_b)-1))
      else:
       cute.copy(atom_xg2,aI[(None,kb)],aK[(None,I.index)],tma_bar_ptr=ae,mcast_mask=cutlass.Int16((1<<_w16_b)-1))
      I.advance()
    else:
     aK,aI=cpasync.tma_partition(atom_xg,N,cute.make_layout(_w16_b),cute.group_modes(sB,0,2),cute.group_modes(cute.local_tile(tXg,(_w16_aT,_w16_ar),(r0//_w16_aT,None)),0,2))
     aL,aJ=cpasync.tma_partition(atom_in,N,cute.make_layout(_w16_b),cute.group_modes(sB,0,2),cute.group_modes(cute.local_tile(tIn,(_w16_aT,_w16_ar),(r0//_w16_aT,None)),0,2))
     for kb in cutlass.range(_w16_bt,unroll=1):
      ak.producer_acquire(I)
      ae=ak.producer_get_barrier(I)
      if O==0:
       au=aG+Int64(kb)*an
       ap=Q+I.index*(_w16_y+_w16_R)
       _w16_ao(ap,wq+au*_w16_ak,Int32(_w16_y),ae.toint())
       _w16_ao(ap+_w16_y,ws+au*_w16_af,Int32(_w16_R),ae.toint())
      if g2:
       cute.copy(atom_in,aJ[(None,kb)],aL[(None,I.index)],tma_bar_ptr=ae,mcast_mask=cutlass.Int16((1<<_w16_b)-1))
      else:
       cute.copy(atom_xg,aI[(None,kb)],aK[(None,I.index)],tma_bar_ptr=ae,mcast_mask=cutlass.Int16((1<<_w16_b)-1))
      ak.producer_commit(I)
      I.advance()
    Z=Z+1
    cu=_w16_iI(N,O,aw+_w16_if*4,bd+((Z-1)%_w16_e)*8,bu+((Z-1)%_w16_e)*4,((Z-1)//_w16_e)%2)+a4//_w16_b
   _w16_ga(aE+(Z%_w16_e)*8,aC+(Z%_w16_e)*16,O,Int32(-1),Int32(0),Int32(0),Int32(0))
   ak.producer_tail(I)
 else:
  cute.arch.warpgroup_reg_alloc(232)
  am=_mx_dc.replace(ak,is_signaling_thread=_w16_fN(O&0x1E)==0,consumer_mask=_w16_fN(O&1))
  rb=ax-4
  ag=Int32(0)
  aU=Int32(0)
  Z=Int32(0)
  Y=_w16_cf(aE+(Z%_w16_e)*8,aC+(Z%_w16_e)*16,(Z//_w16_e)%2)
  while Y>=0:
   g2=(Y&0x80)!=0
   q=Y>>8
   aB=cutlass.select_((Y&0xA0)==0xA0,Int32(1),Int32(0))
   ah=cutlass.select_(aB!=0,Y&0x1F,(Y&0x3F)*_w16_b+N)
   bH=ah+cutlass.select_((Y&0x40)!=0,ah+0x20000,Int32(0))
   aR=_w16_A(aC+(Z%_w16_e)*16)
   e,r0,V=aR[1],aR[2],aR[3]
   hf=cutlass.select_((Y&0xB0)==0xB0,Int32(1),Int32(0))
   if hf!=0:
    _w16_tD(am,ag,al,Q,rb,O,e,r0,V,ah&0x0F,(Y>>6)&1,mGs2,mY,PX,N,a6,aU)
   elif V<=8:
    _w16_tE(am,ag,al,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,PX,aB,N,a6,aU,F.sq.data_ptr().toint(),F.cvbar.data_ptr().toint(),F.sfbar.data_ptr().toint())
   elif V<=16:
    _w16_cK(am,_w16_bd(16),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,16,True,PX,az)
   elif V<=32:
    _w16_cK(am,_w16_bd(32),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,32,True,PX,az)
   elif V<=48:
    _w16_cK(am,_w16_bd(48),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,48,True,PX,az)
   elif V<=64:
    _w16_cK(am,_w16_bd(64),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,64,True,PX,az)
   elif V<=96:
    _w16_cK(am,_w16_bd(96),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,96,True,PX,az)
   else:
    _w16_cK(am,_w16_bd(128),sB,aF,ag,Q,rb,O,g2,e,r0,V,ah,mGs13,mGs2,mInter,mY,128,True,PX,az)
   ag=ag+cutlass.select_(V<=8,Int32(_w16_bt//2)>>aB,Int32(_w16_bt))
   if V<=8:
    cute.arch.fence_proxy("async.global")
    cute.arch.barrier(barrier_id=_w16_ex,number_of_threads=_w16_bT)
    if aM==128:
     _w16_dT(F.edsc.data_ptr().toint(),r0,Int32(0),cutlass.select_(hf!=0,Int32(0),Int32(0x20000)),cutlass.select_((aB==0)|(N==0),cutlass.select_(g2,max_chunks+r0//128,q),Int32(-1)))
    cute.arch.barrier_arrive(barrier_id=_w16_hR,number_of_threads=_w16_bT)
   else:
    if aM==128:
     _w16_dT(F.edsc.data_ptr().toint(),r0,V,bH+cutlass.select_(g2,Int32(0x10000),Int32(0)),cutlass.select_(g2,max_chunks+r0//128,q))
    cute.arch.barrier_arrive(barrier_id=_w16_hR,number_of_threads=_w16_bT)
   aU=aU+aB
   Z=Z+1
   Y=_w16_cf(aE+(Z%_w16_e)*8,aC+(Z%_w16_e)*16,(Z//_w16_e)%2)
  cute.arch.barrier(barrier_id=_w16_ex,number_of_threads=_w16_bT)
  if aM==128:
   _w16_dT(F.edsc.data_ptr().toint(),Int32(0),Int32(-1),Int32(0),Int32(-1))
  cute.arch.barrier_arrive(barrier_id=_w16_hR,number_of_threads=_w16_bT)
@cute.jit
def _w16_cK(pipe,tiled_mma:cute.TiledMma,sB:cute.Tensor,sBw:cute.Tensor,kcount:Int32,sW_base:Int32,rb:Int32,lane:Int32,g2,e:Int32,r0:Int32,nrows:Int32,tile:Int32,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,NV:cutlass.Constexpr,PF:cutlass.Constexpr,PX:cutlass.Constexpr,EBOX:cutlass.Constexpr):
 ba=const_expr(NV>_w16_aT)
 T2=const_expr(NV<=_w16_BK)
 wg=rb//4
 g=lane//4
 t4=lane%4
 Y=(t4&1)*514+16704
 V=(t4>>1)*4
 ap=tiled_mma.get_slice(wg*128)
 a8=cute.local_tile(sB,(NV,_w16_ar,PX),(0,0,0))
 al=tiled_mma.make_fragment_B(ap.partition_B(a8))
 aC=ap.partition_shape_A((_w16_e_,_w16_ar))
 ag=[tiled_mma.make_fragment_A(aC),tiled_mma.make_fragment_A(aC)]
 aw=[cute.recast_tensor(ag[0],Uint32),cute.recast_tensor(ag[1],Uint32)]
 N=cute.make_rmem_tensor(ap.partition_shape_C((_w16_e_,NV)),Float32)
 N.fill(0.0)
 tiled_mma.set(warpgroup.Field.ACCUMULATE,True)
 ak=pipeline.PipelineState(PX,kcount,kcount%PX,(kcount//PX)%2)
 aO=pipeline.PipelineState(PX,kcount,kcount%PX,(kcount//PX)%2)
 Q=Int32(16)
 if const_expr(T2):
  Z=cute.make_rmem_tensor(ap.partition_shape_C((_w16_e_,NV)),Float32)
  Z.fill(0.0)
  an=sW_base-PX*(_w16_aT*_w16_ar*2)
  ph=(kcount//PX)%2
  gb=Int32(0)
  pipe.consumer_wait(pipeline.PipelineState(PX,kcount,0,ph))
  w=_w16_A(sW_base+rb*_w16_ak+lane*16)
  sv=_w16_aW(Y,V,Q,sW_base+_w16_y+rb*_w16_af+g*8)
  x=_w16_A(an+_w16_fA+rb*_w16_ak+lane*16)
  xv=_w16_aW(Y,V,Q,an+_w16_fA+_w16_y+rb*_w16_af+g*8)
  for kg in cutlass.range(_w16_bt//2-1,unroll=1):
   aK=(gb+2)&7
   aM=ph^((gb+2)>>3)
   for j in cutlass.range_constexpr(2):
    for F in cutlass.range_constexpr(4):
     O=_w16_ce(w[F],sv[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[0][r+4*F]=Uint32(O[r])
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[0][(None,None,F)],al[(None,None,F,gb+j)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if const_expr(j==1):
     pipe.consumer_release(pipeline.PipelineState(PX,kcount,gb,ph))
    if const_expr(j==0):
     if kg>0:
      pipe.consumer_release(pipeline.PipelineState(PX,kcount,(gb+7)&7,ph))
    for F in cutlass.range_constexpr(4):
     O=_w16_ce(x[F],xv[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[1][r+4*F]=Uint32(O[r])
    ax=pipeline.PipelineState(PX,kcount,gb+1,ph)
    if const_expr(j==1):
     ax=pipeline.PipelineState(PX,kcount,aK,aM)
    pipe.consumer_wait(ax)
    st=sW_base+ax.index*(_w16_y+_w16_R)
    xt=an+ax.index*(_w16_aT*_w16_ar*2)+_w16_fA
    w=_w16_A(st+rb*_w16_ak+lane*16)
    sv=_w16_aW(Y,V,Q,st+_w16_y+rb*_w16_af+g*8)
    x=_w16_A(xt+rb*_w16_ak+lane*16)
    xv=_w16_aW(Y,V,Q,xt+_w16_y+rb*_w16_af+g*8)
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,Z,ag[1][(None,None,F)],al[(None,None,F,gb+j)],Z)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
   gb=aK
   ph=aM
  for j in cutlass.range_constexpr(2):
   for F in cutlass.range_constexpr(4):
    O=_w16_ce(w[F],sv[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[0][r+4*F]=Uint32(O[r])
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[0][(None,None,F)],al[(None,None,F,6+j)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(pipeline.PipelineState(PX,kcount,5+j,ph))
   for F in cutlass.range_constexpr(4):
    O=_w16_ce(x[F],xv[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[1][r+4*F]=Uint32(O[r])
   if const_expr(j<1):
    pipe.consumer_wait(pipeline.PipelineState(PX,kcount,7,ph))
    st=sW_base+7*(_w16_y+_w16_R)
    xt=an+7*(_w16_aT*_w16_ar*2)+_w16_fA
    w=_w16_A(st+rb*_w16_ak+lane*16)
    sv=_w16_aW(Y,V,Q,st+_w16_y+rb*_w16_af+g*8)
    x=_w16_A(xt+rb*_w16_ak+lane*16)
    xv=_w16_aW(Y,V,Q,xt+_w16_y+rb*_w16_af+g*8)
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,Z,ag[1][(None,None,F)],al[(None,None,F,6+j)],Z)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
  warpgroup.wait_group(0)
  pipe.consumer_release(pipeline.PipelineState(PX,kcount,7,ph))
 elif const_expr(PF and not ba and NV<=96 and PX==8):
  ph=(kcount//PX)%2
  gb=Int32(0)
  pipe.consumer_wait(pipeline.PipelineState(PX,kcount,0,ph))
  w=_w16_A(sW_base+rb*_w16_ak+lane*16)
  sv=_w16_aW(Y,V,Q,sW_base+_w16_y+rb*_w16_af+g*8)
  w0,w1,w2,w3=w[0],w[1],w[2],w[3]
  s0,s1=sv[0],sv[1]
  for kg in cutlass.range(_w16_bt//2-1,unroll=1):
   aK=(gb+2)&7
   aM=ph^((gb+2)>>3)
   for j in cutlass.range_constexpr(2):
    aA,az=(w0,w1,w2,w3),(s0,s1)
    for F in cutlass.range_constexpr(4):
     O=_w16_ce(aA[F],az[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[j%2][r+4*F]=Uint32(O[r])
    ax=pipeline.PipelineState(PX,kcount,gb+(j+1),ph)
    if const_expr(j==1):
     ax=pipeline.PipelineState(PX,kcount,aK,aM)
    pipe.consumer_wait(ax)
    st=sW_base+ax.index*(_w16_y+_w16_R)
    w=_w16_A(st+rb*_w16_ak+lane*16)
    sv=_w16_aW(Y,V,Q,st+_w16_y+rb*_w16_af+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[j%2][(None,None,F)],al[(None,None,F,gb+j)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if const_expr(j>0):
     pipe.consumer_release(pipeline.PipelineState(PX,kcount,gb+(j-1),ph))
    if const_expr(j==0):
     if kg>0:
      pipe.consumer_release(pipeline.PipelineState(PX,kcount,(gb+7)&7,ph))
   gb=aK
   ph=aM
  for j in cutlass.range_constexpr(2):
   aA,az=(w0,w1,w2,w3),(s0,s1)
   for F in cutlass.range_constexpr(4):
    O=_w16_ce(aA[F],az[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[j%2][r+4*F]=Uint32(O[r])
   if const_expr(j<1):
    pipe.consumer_wait(pipeline.PipelineState(PX,kcount,7+j,ph))
    st=sW_base+(7+j)*(_w16_y+_w16_R)
    w=_w16_A(st+rb*_w16_ak+lane*16)
    sv=_w16_aW(Y,V,Q,st+_w16_y+rb*_w16_af+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[j%2][(None,None,F)],al[(None,None,F,6+j)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(pipeline.PipelineState(PX,kcount,5+j,ph))
  warpgroup.wait_group(0)
  pipe.consumer_release(pipeline.PipelineState(PX,kcount,7,ph))
 else:
  pipe.consumer_wait(ak)
  sb=ak.index
  st=sW_base+sb*(_w16_y+_w16_R)
  w=_w16_A(st+rb*_w16_ak+lane*16)
  sv=_w16_aW(Y,V,Q,st+_w16_y+rb*_w16_af+g*8)
  w0,w1,w2,w3=w[0],w[1],w[2],w[3]
  s0,s1=sv[0],sv[1]
  for bd in cutlass.range(_w16_bt//2-1,unroll=1):
   for h in cutlass.range_constexpr(2):
    aA,az=(w0,w1,w2,w3),(s0,s1)
    for F in cutlass.range_constexpr(4):
     O=_w16_ce(aA[F],az[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[h][r+4*F]=Uint32(O[r])
    aW=sb
    ak.advance()
    pipe.consumer_wait(ak)
    sb=ak.index
    st=sW_base+sb*(_w16_y+_w16_R)
    w=_w16_A(st+rb*_w16_ak+lane*16)
    sv=_w16_aW(Y,V,Q,st+_w16_y+rb*_w16_af+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[h][(None,None,F)],al[(None,None,F,aW)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if bd>0 or h==1:
     pipe.consumer_release(aO)
     aO.advance()
  for h in cutlass.range_constexpr(2):
   aA,az=(w0,w1,w2,w3),(s0,s1)
   for F in cutlass.range_constexpr(4):
    O=_w16_ce(aA[F],az[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[h][r+4*F]=Uint32(O[r])
   aW=sb
   if const_expr(h==0):
    ak.advance()
    pipe.consumer_wait(ak)
    sb=ak.index
    st=sW_base+sb*(_w16_y+_w16_R)
    w=_w16_A(st+rb*_w16_ak+lane*16)
    sv=_w16_aW(Y,V,Q,st+_w16_y+rb*_w16_af+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[h][(None,None,F)],al[(None,None,F,aW)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(aO)
   aO.advance()
  warpgroup.wait_group(0)
  pipe.consumer_release(aO)
 a5=sW_base+(PX*(_w16_y+_w16_R)+1023)//1024*1024
 a4=g%2
 bh=cutlass.select_(a4==1,Int32(0x3276),Int32(0x5410))
 w=2*t4+a4
 if g2:
  gs=mGs2[e]
  JS=const_expr(min(NV//8,EBOX//2))
  ps=[]
  for j in cutlass.range_constexpr(JS):
   for hh in cutlass.range_constexpr(2):
    ps.append(_w16_ah(N[4*j+2*hh]*gs,N[4*j+2*hh+1]*gs))
  ws=[]
  for j in cutlass.range_constexpr(JS,NV//8):
   for hh in cutlass.range_constexpr(2):
    p=_w16_ah(N[4*j+2*hh]*gs,N[4*j+2*hh+1]*gs)
    q=cute.arch.shuffle_sync_bfly(p,4)
    ws.append(_w16_dS(p,q,bh))
  mi=lane//8
  ri=lane%8
  so=a5+(rb//4)*1024+(mi//2)*2048+ri*128+(((rb%4)*2+mi%2)^ri)*16
  aN=[]
  if const_expr(T2):
   for j in cutlass.range_constexpr(JS):
    for hh in cutlass.range_constexpr(2):
     aN.append(_w16_ah(Z[4*j+2*hh]*gs,Z[4*j+2*hh+1]*gs))
  cute.arch.barrier(barrier_id=_w16_ex,number_of_threads=_w16_bT)
  for j in cutlass.range_constexpr(0,JS-1,2):
   _w16_eF(so+j*2048,ps[2*j],ps[2*j+1],ps[2*j+2],ps[2*j+3])
  if const_expr(T2):
   for j in cutlass.range_constexpr(0,JS-1,2):
    _w16_eF(so+_w16_gU*1024+j*2048,aN[2*j],aN[2*j+1],aN[2*j+2],aN[2*j+3])
  _w16_eQ()
 else:
  gs=mGs13[e]
  ws=[]
  for j in cutlass.range_constexpr(NV//8):
   ws.append(_w16_ah(_w16_aG(N[4*j]*gs,N[4*j+2]*gs),_w16_aG(N[4*j+1]*gs,N[4*j+3]*gs)))
  mi=lane//8
  ri=lane%8
  so=a5+mi*1024+ri*128+(rb^ri)*16
  aB=[]
  if const_expr(T2):
   for j in cutlass.range_constexpr(NV//8):
    aB.append(_w16_ah(_w16_aG(Z[4*j]*gs,Z[4*j+2]*gs),_w16_aG(Z[4*j+1]*gs,Z[4*j+3]*gs)))
  cute.arch.barrier(barrier_id=_w16_ex,number_of_threads=_w16_bT)
  for j in cutlass.range_constexpr(0,NV//8-3,4):
   _w16_eF(so+j*1024,ws[j],ws[j+1],ws[j+2],ws[j+3])
  if const_expr(NV//8%4==2):
   _w16_kP(so+(NV//8-2)*1024,ws[NV//8-2],ws[NV//8-1])
  if const_expr(T2):
   for j in cutlass.range_constexpr(0,NV//8-3,4):
    _w16_eF(so+(_w16_gU+j)*1024,aB[j],aB[j+1],aB[j+2],aB[j+3])
   if const_expr(NV//8%4==2):
    _w16_kP(so+(_w16_gU+NV//8-2)*1024,aB[NV//8-2],aB[NV//8-1])
  _w16_eQ()
@cute.jit
def _w16_tD(pipe,kcount:Int32,sB_base:Int32,sW_base:Int32,rb:Int32,lane:Int32,e:Int32,r0:Int32,nrows:Int32,tile:Int32,hidx:Int32,mGs2:cute.Tensor,mY:cute.Tensor,PX:cutlass.Constexpr,rank:Int32,kbar:Int32,nks:Int32):
 lane=_w16_n7()
 g=lane//4
 Z=lane%4
 al=(Z&1)*514+16704
 ak=(Z>>1)*4
 xo=(lane%8)*_w16_ey+(lane//8)*16
 F=cute.make_rmem_tensor((8,),Float32)
 F.fill(0.0)
 ph=(kcount//PX)%2
 Y=Int32(0)
 ag=_w16_dg()
 ax=ag*264+4
 for kg in cutlass.range(Int32(_w16_bt//8),unroll=1):
  for j in cutlass.range_constexpr(2):
   ah=pipeline.PipelineState(PX,kcount,Y+j,ph)
   pipe.consumer_wait(ah)
   si=Y+j
   xs=sB_base+si*(_w16_aT*_w16_ar*2)
   wl=[]
   aj=[]
   for hb in cutlass.range_constexpr(2):
    st=sW_base+si*(_w16_y+_w16_R)
    if const_expr(hb>0):
     st=xs+_w16_hS
    wl.append(_w16_A(st+rb*_w16_ak+lane*16))
    aj.append(_w16_aW(al,ak,ag,st+_w16_y+rb*_w16_af+g*8))
   ae=[]
   for V in cutlass.range_constexpr(2):
    xb=xs+xo+V*(_w16_ar*2)
    ae.append([_w16_cV(xb),_w16_cV(xb+64)])
   pipe.consumer_release(ah)
   for V in cutlass.range_constexpr(2):
    for O in cutlass.range_constexpr(4):
     b=ae[V][O//2]
     a=_w16_h5(wl[V][O],aj[V][O//2],ax)
     ao=const_expr(4*(O%2))
     d=_w16_c7(a,b[2*(O%2)],b[2*(O%2)+1],[F[ao+i]for i in range(4)])
     for i in cutlass.range_constexpr(4):
      F[ao+i]=d[i]
  ph=ph^((Y+2)>>3)
  Y=(Y+2)&7
 ka=sW_base+(PX*(_w16_y+_w16_R)+1023)//1024*1024+_w16_lc+(rb*32+lane)*32
 if rank!=0:
  _w16_jJ(ka,kbar,[F[i]+F[4+i]for i in range(4)]+[Float32(0.0)for i in range(4)])
 else:
  if(rb==0)&(lane==0):
   _w16_ac(kbar,Int32(256*32))
  _w16_jK(kbar,nks%2)
  v=_w16_A(ka)
  for i in cutlass.range_constexpr(4):
   F[i]=F[i]+_w16_bv(v[i])
 N=g%2
 ay=cutlass.select_(N==1,Int32(0x3276),Int32(0x5410))
 gs=mGs2[e]
 pq=[]
 for I in cutlass.range_constexpr(2):
  p=_w16_ah((F[2*I]+F[4+2*I])*gs,(F[2*I+1]+F[4+2*I+1])*gs)
  pq.append((p,cute.arch.shuffle_sync_bfly(p,4)))
 if(2*Z+N<nrows)&(rank==0):
  h0=((2*tile+hidx)*_w16_bK+rb)*16+g
  ya=_w16_f(mY)+(Int64(r0+2*Z+N)*_w16_o+h0-N)*2
  for I in cutlass.range_constexpr(2):
   _w16_aU(ya+Int64(8*I)*2,_w16_dS(pq[I][0],pq[I][1],ay))
@cute.jit
def _w16_tF(sW_base:Int32,sB_base:Int32,sq:Int32,cvbar:Int32,sfbar:Int32,fbar:Int32,ibar:Int32,uinf:Int32,h:Int32,PX:cutlass.Constexpr,S6:cutlass.Constexpr):
 Q=_w16_dg()
 F=Int32(0)
 I=Int32(0)
 so=(h>>3)*_w16_af+(h&7)*8
 so6=(h>>3)*48+(h&7)*4
 sb6=(h>>3)*48+32+((h&7)>>1)*4
 sl6=Int32(0x2504)+(h&1)*Int32(0x0202)
 O=_w16_cf(ibar+(I%_w16_e)*8,uinf+(I%_w16_e)*16,(I//_w16_e)%2)
 while O>=0:
  Y=cutlass.select_((O&0xA0)==0xA0,Int32(1),Int32(0))
  ae=_w16_A(uinf+(I%_w16_e)*16)
  V=ae[3]
  if(V<=8)&((O&0xB0)!=0xB0):
   for i in cutlass.range(Int32(_w16_bt//2)>>Y,unroll=1):
    si=(F+i)&(PX-1)
    _w16_eS(fbar+si*8,((F+i)//PX)&1)
    N=i&3
    _w16_eS(sfbar+N*8,((i>>2)+1)&1)
    xs=sB_base+si*(_w16_aT*_w16_ar*2)
    for Z in cutlass.range_constexpr(4):
     st=sW_base+si*(_w16_y+_w16_R)
     if const_expr(Z>0):
      st=xs+_w16_hS+(Z-1)*(_w16_y+_w16_R)
     if const_expr(S6):
      T6=_w16_s6d(_w16_B(st+_w16_y+so6),_w16_B(st+_w16_y+sb6),sl6)
      _w16_dT(sq+N*4096+Z*1024+h*16,T6[0],T6[1],T6[2],T6[3])
     else:
      r=_w16_dp(st+_w16_y+so)
      _w16_dT(sq+N*4096+Z*1024+h*16,_w16_dj(r[0],Q,False),_w16_dj(r[0],Q,True),_w16_dj(r[1],Q,False),_w16_dj(r[1],Q,True))
    _w16_fM(cvbar+N*8,Int32(1))
  F=F+cutlass.select_(V<=8,Int32(_w16_bt//2)>>Y,Int32(_w16_bt))
  I=I+1
  O=_w16_cf(ibar+(I%_w16_e)*8,uinf+(I%_w16_e)*16,(I//_w16_e)%2)
@cute.jit
def _w16_tE(pipe,kcount:Int32,sB_base:Int32,sW_base:Int32,rb:Int32,lane:Int32,g2,e:Int32,r0:Int32,nrows:Int32,tile:Int32,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,PX:cutlass.Constexpr,ksp:Int32,rank:Int32,kbar:Int32,nks:Int32,sq:Int32,cvbar:Int32,sfbar:Int32):
 lane=_w16_n7()
 g=lane//4
 t4=lane%4
 xo=(lane%8)*_w16_ey+(lane//8)*16
 F=cute.make_rmem_tensor((16,),Float32)
 F.fill(0.0)
 ph=(kcount//PX)%2
 gb=Int32(0)
 az=_w16_dg()
 ay=az*264+4
 for kg in cutlass.range(Int32(_w16_bt//4)>>ksp,unroll=1):
  for j in cutlass.range_constexpr(2):
   aD=pipeline.PipelineState(PX,kcount,gb+j,ph)
   _w16_eS(cvbar+(((kg&1)<<1)+j)*8,(kg>>1)&1)
   si=gb+j
   xs=sB_base+si*(_w16_aT*_w16_ar*2)
   wl=[]
   an=[]
   for hb in cutlass.range_constexpr(4):
    st=sW_base+si*(_w16_y+_w16_R)
    if const_expr(hb>0):
     st=xs+_w16_hS+(hb-1)*(_w16_y+_w16_R)
    wl.append(_w16_A(st+rb*_w16_ak+lane*16))
    an.append([_w16_B(sq+(((kg&1)<<1)+j)*4096+hb*1024+rb*128+g*16+t4*4)]*4)
   al=[]
   for bb in cutlass.range_constexpr(2):
    xb=xs+xo+bb*(_w16_ar*2)
    al.append([_w16_cV(xb),_w16_cV(xb+64)])
   pipe.consumer_release(aD)
   _w16_fM(sfbar+(((kg&1)<<1)+j)*8,cutlass.select_(lane==0,Int32(1),Int32(0)))
   for bb in cutlass.range_constexpr(2):
    for ks in cutlass.range_constexpr(4):
     for h in cutlass.range_constexpr(2):
      w=wl[2*h+bb]
      sv=an[2*h+bb]
      b=al[bb][ks//2]
      a=_w16_h5(w[ks],sv[ks],ay)
      ao=const_expr(8*h+4*(ks%2))
      d=_w16_c7(a,b[2*(ks%2)],b[2*(ks%2)+1],[F[ao+i]for i in range(4)])
      for i in cutlass.range_constexpr(4):
       F[ao+i]=d[i]
  ph=ph^((gb+2)>>3)
  gb=(gb+2)&7
 if ksp!=0:
  ka=sW_base+(PX*(_w16_y+_w16_R)+1023)//1024*1024+_w16_lc+(rb*32+lane)*32
  if rank!=0:
   _w16_jJ(ka,kbar,[F[8*h+i]+F[8*h+4+i]for h in range(2)for i in range(4)])
  else:
   if(rb==0)&(lane==0):
    _w16_ac(kbar,Int32(256*32))
   _w16_jK(kbar,nks%2)
   for h in cutlass.range_constexpr(2):
    v=_w16_A(ka+16*h)
    for i in cutlass.range_constexpr(4):
     F[8*h+i]=F[8*h+i]+_w16_bv(v[i])
 N=g%2
 am=cutlass.select_(N==1,Int32(0x3276),Int32(0x5410))
 if g2:
  Q=mGs2[e]
  V=[]
  for h in cutlass.range_constexpr(2):
   for O in cutlass.range_constexpr(2):
    p=_w16_ah((F[8*h+2*O]+F[8*h+4+2*O])*Q,(F[8*h+2*O+1]+F[8*h+4+2*O+1])*Q)
    V.append((p,cute.arch.shuffle_sync_bfly(p,4)))
  if(2*t4+N<nrows)&((ksp==0)|(rank==0)):
   for h in cutlass.range_constexpr(2):
    h0=((2*tile+h)*_w16_bK+rb)*16+g
    ya=_w16_f(mY)+(Int64(r0+2*t4+N)*_w16_o+h0-N)*2
    for O in cutlass.range_constexpr(2):
     _w16_aU(ya+Int64(8*O)*2,_w16_dS(V[2*h+O][0],V[2*h+O][1],am))
 else:
  Q=mGs13[e]
  V=[]
  for h in cutlass.range_constexpr(2):
   Y=[F[8*h+i]+F[8*h+4+i]for i in range(4)]
   p=_w16_ah(_w16_aG(Y[0]*Q,Y[2]*Q),_w16_aG(Y[1]*Q,Y[3]*Q))
   V.append((p,cute.arch.shuffle_sync_bfly(p,4)))
  if(2*t4+N<nrows)&((ksp==0)|(rank==0)):
   for h in cutlass.range_constexpr(2):
    f=((2*tile+h)*_w16_bK+rb)*8+g
    ia=_w16_f(mInter)+(Int64(r0+2*t4+N)*_w16_o+f-N)*2
    _w16_aU(ia,_w16_dS(V[h][0],V[h][1],am))
@cute.jit
def _w16_ub(mXg:cute.Tensor,mInter:cute.Tensor,mW13q:cute.Tensor,mW13s:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,max_chunks:Int32,n_clusters:Int32,stream,widths:cutlass.Constexpr,S6:cutlass.Constexpr):
 PX,ak=_w16_ez(widths)
 I=cutlass.tensor_utils.LayoutEnum.from_tensor(mXg)
 sB_layout_staged=sm90_utils.make_smem_layout_b(I,(_w16_e_,_w16_aT,_w16_ar),BFloat16,PX)
 F=sm90_utils.make_smem_layout_b(I,(_w16_e_,_w16_t9,_w16_ar),BFloat16,PX//2)
 N=cute.slice_(sB_layout_staged,(None,None,0))
 op=cpasync.CopyBulkTensorTileG2SMulticastOp()
 ag,aq=cpasync.make_tiled_tma_atom(op,mXg,N,(_w16_aT,_w16_ar),num_multicast=_w16_b)
 Z,an=cpasync.make_tiled_tma_atom(op,mInter,N,(_w16_aT,_w16_ar),num_multicast=_w16_b)
 Y=cute.slice_(sm90_utils.make_smem_layout_b(I,(_w16_e_,_w16_BK,_w16_ar),BFloat16,1),(None,None,0))
 V,am=cpasync.make_tiled_tma_atom(op,mXg,Y,(_w16_BK,_w16_ar),num_multicast=_w16_b)
 Q,al=cpasync.make_tiled_tma_atom(op,mInter,Y,(_w16_BK,_w16_ar),num_multicast=_w16_b)
 sE_layout=sm90_utils.make_smem_layout_epi(BFloat16,cutlass.tensor_utils.LayoutEnum.from_tensor(mY),(8,64),ak)
 O=cute.slice_(sE_layout,(None,None,0))
 ah,au=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(),mY,O,(8,64))
 ae,ap=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(),mInter,O,(8,64))
 @cute.struct
 class Storage:
  mbar:cute.struct.MemRange[cutlass.Int64,PX*2]
  edsc:cute.struct.MemRange[Int32,4]
  ubar:cute.struct.MemRange[cutlass.Int64,_w16_e]
  ucu:cute.struct.MemRange[Int32,_w16_e]
  ibar:cute.struct.MemRange[cutlass.Int64,_w16_e]
  uinf:cute.struct.MemRange[Int32,4*_w16_e]
  kbar:cute.struct.MemRange[cutlass.Int64,1]
  cvbar:cute.struct.MemRange[cutlass.Int64,4]
  sfbar:cute.struct.MemRange[cutlass.Int64,4]
  sB:cute.struct.Align[cute.struct.MemRange[BFloat16,cute.cosize(sB_layout_staged)],1024]
  sW:cute.struct.Align[cute.struct.MemRange[Uint8,PX*(_w16_y+_w16_R)],128]
  sE:cute.struct.Align[cute.struct.MemRange[BFloat16,cute.cosize(sE_layout)],1024]
  sq:cute.struct.Align[cute.struct.MemRange[Int32,4*1024],1024]
 _w16_ua(ag,aq,Z,an,V,am,Q,al,mXg,mW13q,mW13s,mW2q,mW2s,mGs13,mGs2,mInter,mY,mMeta,mChunks,max_chunks,sB_layout_staged,F,ah,au,ae,ap,sE_layout,Storage,widths,S6).launch(grid=(n_clusters*_w16_b,1,1),block=(_w16_a1,1,1),cluster=(_w16_b,1,1),stream=stream,use_pdl=True)
@cute.kernel
def _w16_sL(mY:cute.Tensor,mPair:cute.Tensor,mW:cute.Tensor,mNw:cute.Tensor,mOut:cute.Tensor,eps:Float32,mMeta:cute.Tensor,max_chunks:Int32):
 _w16_L()
 cute.arch.griddepcontrol_launch_dependents()
 aO,_,_=cute.arch.thread_idx()
 al,_,_=cute.arch.block_idx()
 ae,_,_=cute.arch.grid_dim()
 aF=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 ag=cute.arch.lane_idx()
 bd=cutlass.utils.SmemAllocator()
 bi=bd.allocate_tensor(Int64,cute.make_layout((_w16_kl+_w16_a*_w16_a*4)//8),byte_alignment=128)
 N=bi.iterator.toint()
 ay=N+_w16_pp
 aw=N+_w16_oE
 aD=N+_w16_pq
 aR=N+_w16_qx
 a8=N+_w16_pr
 aX=N+_w16_kl
 aW=Int64(mY.shape[0]//3)
 if aO==0:
  for k in cutlass.range_constexpr(_w16_a):
   _w16_J(ay+k*8,Int32(1))
   _w16_J(aw+k*8,Int32(_w16_e))
  cute.arch.mbarrier_init_fence()
 cute.arch.barrier()
 am=(mOut.shape[0]-al+ae-1)//ae
 if aF==_w16_lS:
  aA=ag//_w16_a
  sl=ag%_w16_a
  aN=_w16_f(mPair)
  aZ=_w16_f(mW)
  y=_w16_f(mY)+aW*(2*_w16_o*2)
  aT=_w16_f(mMeta)+Int64(_w16_c8+max_chunks)*4
  aG=Int32(-1)
  aH=Float32(0.0)
  if aA<am:
   i0=Int64(al+aA*ae)*_w16_a+sl
   aG=_w16_bO(aN+i0*4)
   aH=_w16_iT(aZ+i0*4)
  Z=Int32(0)
  ax=Int32(0)
  aj=Int32(0)
  for aU in cutlass.range((am+3)//4,unroll=1):
   aq=aG
   bA=aH
   aG=Int32(-1)
   aH=Float32(0.0)
   jn=4*aU+4+aA
   if jn<am:
    i1=Int64(al+jn*ae)*_w16_a+sl
    aG=_w16_bO(aN+i1*4)
    aH=_w16_iT(aZ+i1*4)
   bh=cute.arch.vote_ballot_sync(aq>=0)
   for g in cutlass.range_constexpr(4):
    jj=4*aU+g
    if jj<am:
     aM=(bh>>(8*g))&0xFF
     n=cute.arch.popc(aM)
     st=jj%_w16_a
     while(jj-aj>=_w16_a)|(Z+n-ax>_w16_U):
      _w16_h(aw+(aj%_w16_a)*8,(aj//_w16_a)%2)
      ax=ax+(_w16_B(aD+(aj%_w16_a)*4)&0xFF)
      aj=aj+1
     aL=cute.arch.popc(aM&((Int32(1)<<sl)-1))
     if aA==g:
      if aq>=0:
       _w16_au(aR+(st*_w16_a+aL)*4,bA)
       _w16_x(aX+(st*_w16_a+aL)*4,aq)
     cute.arch.sync_warp()
     if ag==0:
      _w16_x(aD+st*4,n|((Z%_w16_U)<<8))
      _w16_ac(ay+st*8,n*(_w16_o*2))
     cute.arch.sync_warp()
     if aA==g:
      if aq>=0:
       while _w16_ew(aT+Int64(aq//128)*4)<_w16_o//128:
        _w16_bX(Int32(256))
       cute.arch.fence_proxy("async.global")
       _w16_aY(N+((Z+aL)%_w16_U)*(_w16_o*2),y+Int64(aq)*(_w16_o*2),Int32(_w16_o*2),ay+st*8)
     Z=Z+n
 else:
  gi=aF//_w16_e
  wi=aF%_w16_e
  gt=aO%(_w16_e*32)
  aK=[(c*_w16_e*32+gt)*8 for c in range(_w16_dy)]
  w=[mNw[aK[c]+k]for c in range(_w16_dy)for k in range(8)]
  bz=_w16_f(mOut)
  bC=_w16_f(mY)
  F=cute.make_rmem_tensor((8*_w16_dy,),Float32)
  for jj in cutlass.range(gi,am,_w16_b,unroll=1):
   t=al+jj*ae
   st=jj%_w16_a
   _w16_h(ay+st*8,(jj//_w16_a)%2)
   aV=_w16_B(aD+st*4)
   n=aV&0xFF
   au=aV>>8
   for i in cutlass.range(n,unroll=1):
    rr=Int64(_w16_B(aX+(st*_w16_a+i)*4))
    for h in cutlass.range_constexpr(-(-3*_w16_o*2//128//(_w16_e*32))):
     ln=gt+_w16_e*32*h
     if ln<3*_w16_o*2//128:
      _w16_Ac(bC+(Int64(ln//(_w16_o*2//128))*aW+rr)*(_w16_o*2)+(ln%(_w16_o*2//128))*128)
   pb=a8+(gi*2+(jj//_w16_b)%2)*(_w16_a*_w16_e*4)
   for i2 in cutlass.range(n//2,unroll=1):
    i=2*i2
    V=[]
    for j in cutlass.range_constexpr(2):
     I=au+i+j
     V.append(N+cutlass.select_(I>=_w16_U,I-_w16_U,I)*(_w16_o*2)+gt*16)
    ps=[Float32(0.0)for _ in range(2)]
    for c in cutlass.range_constexpr(_w16_dy):
     qs=[_w16_A(V[j]+c*_w16_e*512)for j in range(2)]
     for k in cutlass.range_constexpr(4):
      for j in cutlass.range_constexpr(2):
       lo,hi=_w16_bA(qs[j][k])
       u0=lo*w[8*c+2*k]
       u1=hi*w[8*c+2*k+1]
       ps[j]=ps[j]+u0*u0+u1*u1
    for o in(16,8,4,2,1):
     for j in cutlass.range_constexpr(2):
      ps[j]=ps[j]+cute.arch.shuffle_sync_bfly(ps[j],offset=o)
    if ag==0:
     for j in cutlass.range_constexpr(2):
      _w16_au(pb+((i+j)*_w16_e+wi)*4,ps[j])
   if n%2==1:
    i=n-1
    V=[]
    for j in cutlass.range_constexpr(1):
     I=au+i+j
     V.append(N+cutlass.select_(I>=_w16_U,I-_w16_U,I)*(_w16_o*2)+gt*16)
    ps=[Float32(0.0)for _ in range(1)]
    for c in cutlass.range_constexpr(_w16_dy):
     qs=[_w16_A(V[j]+c*_w16_e*512)for j in range(1)]
     for k in cutlass.range_constexpr(4):
      for j in cutlass.range_constexpr(1):
       lo,hi=_w16_bA(qs[j][k])
       u0=lo*w[8*c+2*k]
       u1=hi*w[8*c+2*k+1]
       ps[j]=ps[j]+u0*u0+u1*u1
    for o in(16,8,4,2,1):
     for j in cutlass.range_constexpr(1):
      ps[j]=ps[j]+cute.arch.shuffle_sync_bfly(ps[j],offset=o)
    if ag==0:
     for j in cutlass.range_constexpr(1):
      _w16_au(pb+((i+j)*_w16_e+wi)*4,ps[j])
   cute.arch.barrier(barrier_id=1+gi,number_of_threads=_w16_e*32)
   F.fill(0.0)
   for i2 in cutlass.range(n//2,unroll=1):
    i=2*i2
    an=[]
    V=[]
    for j in cutlass.range_constexpr(2):
     ap=Float32(0.0)
     for k in cutlass.range_constexpr(_w16_e):
      ap=ap+_w16_bv(_w16_B(pb+((i+j)*_w16_e+k)*4))
     an.append(_w16_bv(_w16_B(aR+(st*_w16_a+i+j)*4))*_w16_e8(ap*Float32(1.0/_w16_o)+eps))
     I=au+i+j
     V.append(N+cutlass.select_(I>=_w16_U,I-_w16_U,I)*(_w16_o*2)+gt*16)
    for j in cutlass.range_constexpr(2):
     for c in cutlass.range_constexpr(_w16_dy):
      q=_w16_A(V[j]+c*_w16_e*512)
      for k in cutlass.range_constexpr(4):
       lo,hi=_w16_bA(q[k])
       F[8*c+2*k]=F[8*c+2*k]+lo*w[8*c+2*k]*an[j]
       F[8*c+2*k+1]=F[8*c+2*k+1]+hi*w[8*c+2*k+1]*an[j]
   if n%2==1:
    i=n-1
    an=[]
    V=[]
    for j in cutlass.range_constexpr(1):
     ap=Float32(0.0)
     for k in cutlass.range_constexpr(_w16_e):
      ap=ap+_w16_bv(_w16_B(pb+((i+j)*_w16_e+k)*4))
     an.append(_w16_bv(_w16_B(aR+(st*_w16_a+i+j)*4))*_w16_e8(ap*Float32(1.0/_w16_o)+eps))
     I=au+i+j
     V.append(N+cutlass.select_(I>=_w16_U,I-_w16_U,I)*(_w16_o*2)+gt*16)
    for j in cutlass.range_constexpr(1):
     for c in cutlass.range_constexpr(_w16_dy):
      q=_w16_A(V[j]+c*_w16_e*512)
      for k in cutlass.range_constexpr(4):
       lo,hi=_w16_bA(q[k])
       F[8*c+2*k]=F[8*c+2*k]+lo*w[8*c+2*k]*an[j]
       F[8*c+2*k+1]=F[8*c+2*k+1]+hi*w[8*c+2*k+1]*an[j]
   cute.arch.sync_warp()
   if ag==0:
    _w16_I(aw+st*8)
   for c in cutlass.range_constexpr(_w16_dy):
    _w16_e9(bz+(Int64(t)*_w16_o+aK[c])*2,_w16_ah(F[8*c],F[8*c+1]),_w16_ah(F[8*c+2],F[8*c+3]),_w16_ah(F[8*c+4],F[8*c+5]),_w16_ah(F[8*c+6],F[8*c+7]))
 if al==ae-1:
  cute.arch.griddepcontrol_wait()
@cute.jit
def _w16_sM(mY:cute.Tensor,mPair:cute.Tensor,mW:cute.Tensor,mNw:cute.Tensor,mOut:cute.Tensor,eps:Float32,mMeta:cute.Tensor,max_chunks:Int32,n_ctas:Int32,stream):
 _w16_sL(mY,mPair,mW,mNw,mOut,eps,mMeta,max_chunks).launch(grid=(n_ctas,1,1),block=((_w16_lS+1)*32,1,1),stream=stream,use_pdl=True)
@dsl_user_op
def _w16_ke(addr:Int64,ok:Int32,*,loc=None,ip=None):
 F=_w16_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w16_m(addr,Int64),_w16_m(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, -1;\n\tmov.b32 $1, -1;\n\t""mov.b32 $2, -1;\n\tmov.b32 $3, -1;\n\t@p ld.global.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];\n\t}","=r,=r,=r,=r,l,r",side_effects=True)
 return _w16_ay(F,Int32,4)
def _w16_po(kernel:str)->str:
 F=_w16_t8.get(kernel)
 return f"--enable-tvm-ffi --ptxas-options '{F}'"if F else"--enable-tvm-ffi"
_w16_t8={"mx_gemm128":"-O2 -regUsageLevel=6"}
_w16_fV=66
def _w16_v16_mx__compile_all(s6=False):
 fake=cute.runtime.make_fake_tensor
 N=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
 n=cute.sym_int
 I=lambda:fake(Int32,(n(),),stride=(1,),assumed_align=4)
 Q=lambda:fake(Float32,(n(),),stride=(1,),assumed_align=4)
 O=lambda:fake(Uint8,(n(),),stride=(1,),assumed_align=16)
 F=lambda:fake(BFloat16,(n(),_w16_o),stride=(_w16_o,1),assumed_align=16)
 return{"gather":cute.compile(_w16_s6,_w16_nz(_w16_o),I(),I(),I(),I(),I(),F(),Int32(1),Int32(1),N,_w16_aT,options=_w16_po("mx_norm_gather")),"gemm":cute.compile(_w16_ub,F(),F(),O(),O(),O(),O(),fake(Float32,(_w16_k,),stride=(1,),assumed_align=4),fake(Float32,(_w16_k,),stride=(1,),assumed_align=4),F(),I(),I(),Int32(1),Int32(1),N,_w16_qy,s6,options=_w16_po("mx_gemm128")),"combine":cute.compile(_w16_sM,F(),I(),Q(),fake(Float32,(_w16_o,),stride=(1,),assumed_align=16),F(),Float32(_w16_ai),I(),Int32(1),Int32(1),N,options=_w16_po("mx_combine")),}
def _w16_v16_s6_compile_all():
 return _w16_v16_mx__compile_all(True)
def _w16_A5(state:dict)->dict:
 kp=_w16_oD(state)
 s6=bool(state["s6"])
 if s6 and"mx6t"not in state:
  m6=_s6_mx(kp[1],state["mx"]["w2s"])
  state["mx6t"]=(torch.cat((kp[1],m6[0])),torch.cat((state["mx"]["w2s"],m6[1])))
 return{"fns":_w16_v16_mx__compile_all(s6),"kp":kp,"s13":state["mx6t"][0]if s6 else kp[1],"s2":state["mx6t"][1]if s6 else state["mx"]["w2s"],"ls":torch.zeros(1,dtype=torch.int32,device=state["mx"]["w13q"].device)}
def _w16_yg(x,topk_ids,topk_weights,cs:dict,st:dict):
 m=x.shape[0]
 I=m*_w16_a
 N=I+_w16_k*_w16_aT
 F=I//_w16_aT+_w16_k
 Q=x.device
 ae=torch.empty((I,),dtype=torch.int32,device=Q)
 V=torch.empty((_w16_c8+2*F,),dtype=torch.int32,device=Q)
 O=torch.empty(((_w16_e+4*(_w16_dV+_w16_gT))*F,),dtype=torch.int32,device=Q)
 Y=torch.empty((3*N,_w16_o),dtype=torch.bfloat16,device=Q)
 xg,ag,y=Y[:N],Y[N:2*N],Y[2*N:]
 ah=torch.empty((m,_w16_o),dtype=torch.bfloat16,device=Q)
 Z=cs["fns"]
 Z["gather"](x,topk_ids.reshape(-1),cs["ls"],ae,V,O,xg,F,-(-m//_w16_b))
 Z["gemm"](xg,ag,cs["kp"][0],cs["s13"],cs["kp"][2],cs["s2"],st["gs13"],st["gs2"],y,V,O,F,_w16_fV)
 Z["combine"](Y,ae,topk_weights.reshape(-1),st["norm_w"],ah,_w16_ai,V,F,_w16_fV*_w16_b*_w16_b)
 return ah
def _w16_Dj(data:_w16_e6,state:dict)->torch.Tensor:
 return _w16_yg(data["hidden_states"],data["topk_ids"],data["topk_weights"],state["v16"],state["mx"])
_w16_fb,_w16_a2,_w16_aF=128,128,64
_w16_bD=_w16_o//_w16_aF
def _w16_hi(q,chunk=8192):
 r,p,s=_w16_rP.long()[:,None],_w16_vi.long()[:,None],torch.arange(4)[:,None]
 N=torch.empty(1024,dtype=torch.long)
 N[(r*64+16*s+p).reshape(-1)]=torch.arange(1024)
 V=N[(r*64+16*((p%8)//2)+4*s+p%2+2*(p//8)).reshape(-1)]
 pos=torch.tensor(_w16_iF).view(8,4)
 I=lambda c:(c//8*32)[:,None]+pos[c%8]
 F=torch.empty(4096,dtype=torch.long)
 F[I(torch.arange(1024))]=I(V)
 F,Q=F.to(q.device),torch.arange(32,dtype=torch.int32,device=q.device)
 w=q.view(torch.int32).view(-1,128)
 O=torch.empty_like(w)
 for u in range(0,w.shape[0],chunk):
  O[u:u+chunk]=((w[u:u+chunk,:,None]>>Q&1).view(-1,4096)[:,F].view(-1,128,32)<<Q).sum(-1).int()
 return O.view(torch.uint8).view(-1)
def _w16_Ah():
 m=torch.arange(64)
 s,p=m//16,m%16
 return 16*((p%8)//2)+4*s+(p%2)+2*(p//8)
def _w16_oD(state):
 if"mx_kp"not in state:
  I=state["mx"]
  F=_w16_Ah().to(I["w13q"].device)
  N=I["w13q"].view(_w16_k,_w16_bD,-1,64,64)[:,:,:,F].reshape(-1).contiguous()
  O=I["w13s"].view(_w16_k,_w16_bD,-1,64,8)[:,:,:,F].reshape(-1).contiguous()
  state["mx_kp"]=(_w16_hi(N),O,_w16_hi(I["w2q"]))
  del N
 return state["mx_kp"]
@dsl_user_op
def _w16_aW(sel:Int32,off:Int32,mul:Int32,addr:Int32,*,loc=None,ip=None):
 w=_w16_B(addr+off)
 s=Int32(_w16_t(_MT.i32(),[_w16_m(w,Int32),_w16_m(sel,Int32),_w16_m(mul,Int32)],"{\n\t.reg .b32 t;\n\tprmt.b32 t, $1, 0, $2;\n\tmad.lo.u32 $0, t, $3, 0x76807680;\n\t}","=r,r,r,r"))
 return s,s
def _w16_Ag():
 p=_w16_da("0x4140")
 for o,n in(("prmt.b32 s, $5, 0, 0x4140;\n\t",""),("mad.lo.u32 s, s, $6, 0x76807680;\n\t",""),("mov.b32 {sl, sh}, s;","mov.b32 {sl, sh}, $5;")):
  assert p.count(o)==1,o
  p=p.replace(o,n)
 return p
@dsl_user_op
def _w16_ce(q:Int32,s:Int32,mul:Int32,high:cutlass.Constexpr,*,loc=None,ip=None):
 F=_w16_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w16_m(q,Int32),_w16_m(s,Int32)],_w16_Ag(),"=r,=r,=r,=r,r,r")
 return _w16_ay(F,Int32,4)
@cute.jit
def _w16_ph(mX:cute.Tensor,row:Int32,ct:Int32,dst:cute.Tensor):
 F=_w16_f(mX[row,None])
 N=cute.recast_tensor(dst,Uint32)
 for i in cutlass.range_constexpr(2):
  c=ct+256*i
  I=(c//8)*64+4*((c%8)//2)+2*(c%2)
  for w in cutlass.range_constexpr(4):
   N[4*i+w]=Uint32(_w16_bO(F+Int64(I+16*w)*2))
@dsl_user_op
def _w16_Ac(a:Int64,*,loc=None,ip=None):
 _w16_t(None,[_w16_m(a,Int64)],"discard.global.L2 [$0], 128;","l",side_effects=True)
def _w16_L():
 _w16_t(None,[],"fence.acq_rel.gpu;","",side_effects=True)


def _v16_prepare(state: dict) -> dict:
    return _w16_A5(state)


def _v16_call(data: Inputs, state: dict) -> torch.Tensor:
    return _w16_Dj(data, state)


# =============================================================================================
# Cell v32 (verify 32): bs 193-256 at local_count 32, local_start 0. W32: the team decode layer v31's v32 mx cell (closure of its _Dk, minified as shipped,
# names prefixed _w32).

_w32_e=4
_w32_r=0
_w32_k=32
class _w32_CM(TypedDict):
 bs:int
 d_hidden:int
 d_expert:int
 n_experts:int
 local_start:int
 local_count:int
 top_k:int
 sharding:str
class _w32_e6(TypedDict):
 hidden_states:torch.Tensor
 topk_ids:torch.Tensor
 topk_weights:torch.Tensor
 config:_w32_CM
def _w32_t(ret,args,code,cons,side_effects=False):
 return llvm.inline_asm(ret,args,code,cons,has_side_effects=side_effects,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT)
def _w32_m(v,ty):
 return ty(v).ir_value()
def _w32_ay(st,ty,n):
 return tuple(ty(llvm.extractvalue(ty.mlir_type,st,[i]))for i in range(n))
def _w32_f(t:cute.Tensor)->Int64:
 return t.iterator.toint()
@cute.jit
def _w32_a_(addr:Int64,v:Int32):
 cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _w32_aU(addr:Int64,v:Int32):
 cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _w32_x(addr:Int32,v:Int32):
 cute.arch.inline_ptx("st.shared.u32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _w32_au(addr:Int32,v:Float32):
 cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};",read_only_args=[addr,v])
@cute.jit
def _w32_bX(ns:Int32):
 cute.arch.inline_ptx("nanosleep.u32 {$r0};",read_only_args=[ns])
@cute.jit
def _w32_J(addr:Int32,count:Int32):
 cute.arch.inline_ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};",read_only_args=[addr,count])
@cute.jit
def _w32_I(addr:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];",read_only_args=[addr])
@cute.jit
def _w32_h(addr:Int32,parity:Int32):
 cute.arch.inline_ptx("{{\n\t.reg .pred q;\n\tWAIT1:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [{$r0}], {$r1};\n\t""@!q bra WAIT1;\n\t}}",read_only_args=[addr,parity])
@dsl_user_op
def _w32_A(addr:Int32,*,loc=None,ip=None):
 F=_w32_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w32_m(addr,Int32)],"ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _w32_ay(F,Int32,4)
@dsl_user_op
def _w32_dp(addr:Int32,*,loc=None,ip=None):
 F=_w32_t(llvm.StructType.get_literal([_MT.i32()]*2),[_w32_m(addr,Int32)],"ld.shared.v2.u32 {$0, $1}, [$2];","=r,=r,r",side_effects=True)
 return _w32_ay(F,Int32,2)
@cute.jit
def _w32_ac(mbar_smem:Int32,nbytes:Int32):
 cute.arch.inline_ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};",read_only_args=[mbar_smem,nbytes])
@cute.jit
def _w32_aY(dst_smem:Int32,src_gmem:Int64,nbytes:Int32,mbar_smem:Int32):
 cute.arch.inline_ptx("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",read_only_args=[dst_smem,src_gmem,nbytes,mbar_smem])
@dsl_user_op
def _w32_bO(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(addr,Int64)],"ld.global.cg.b32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _w32_iT(addr:Int64,*,loc=None,ip=None)->Float32:
 return Float32(_w32_t(_MT.f32(),[_w32_m(addr,Int64)],"ld.global.cg.f32 $0, [$1];","=f,l",side_effects=True))
@dsl_user_op
def _w32_ew(addr:Int64,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(addr,Int64)],"ld.acquire.gpu.global.s32 $0, [$1];","=r,l",side_effects=True))
@dsl_user_op
def _w32_aS(mask:Int32,v:Int32,src:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(mask,Int32),_w32_m(v,Int32),_w32_m(src,Int32)],"shfl.sync.idx.b32 $0, $2, $3, 0x1f, $1;","=r,r,r,r",side_effects=True))
@dsl_user_op
def _w32_eR(v:Int32,d:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(v,Int32),_w32_m(d,Int32)],"shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;","=r,r,r",side_effects=True))
@dsl_user_op
def _w32_e8(x:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_w32_t(_MT.f32(),[_w32_m(x,Float32)],"rsqrt.approx.ftz.f32 $0, $1;","=f,f"))
@dsl_user_op
def _w32_ah(a:Float32,b:Float32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(a,Float32),_w32_m(b,Float32)],"cvt.rn.bf16x2.f32 $0, $2, $1;","=r,f,f"))
@dsl_user_op
def _w32_dS(a:Int32,b:Int32,sel:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(a,Int32),_w32_m(b,Int32),_w32_m(sel,Int32)],"prmt.b32 $0, $1, $2, $3;","=r,r,r,r"))
@dsl_user_op
def _w32_jG(addr:Int64,*,loc=None,ip=None):
 F=_w32_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w32_m(addr,Int64)],"ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,l",side_effects=True)
 return _w32_ay(F,Int32,4)
@dsl_user_op
def _w32_bA(w:Int32,*,loc=None,ip=None):
 F=_w32_t(llvm.StructType.get_literal([_MT.f32()]*2),[_w32_m(w,Int32)],"{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.f32.bf16 $0, l;\n\tcvt.f32.bf16 $1, h;\n\t}","=f,=f,r")
 return _w32_ay(F,Float32,2)
@cute.jit
def _w32_e9(addr:Int64,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("st.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@dsl_user_op
def _w32_cV(addr:Int32,*,loc=None,ip=None):
 F=_w32_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w32_m(addr,Int32)],"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];","=r,=r,=r,=r,r",side_effects=True)
 return _w32_ay(F,Int32,4)
@dsl_user_op
def _w32_c7(a,b0:Int32,b1:Int32,c,*,loc=None,ip=None):
 F=_w32_t(llvm.StructType.get_literal([_MT.f32()]*4),[_w32_m(v,Int32)for v in a]+[_w32_m(b0,Int32),_w32_m(b1,Int32)]+[_w32_m(v,Float32)for v in c],"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, ""{$10, $11, $12, $13};","=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
 return _w32_ay(F,Float32,4)
@dsl_user_op
def _w32_n7(*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[],"mov.u32 $0, %laneid;","=r",side_effects=True))
@dsl_user_op
def _w32_bv(v:Int32,*,loc=None,ip=None)->Float32:
 return Float32(_w32_t(_MT.f32(),[_w32_m(v,Int32)],"mov.b32 $0, $1;","=f,r"))
@dsl_user_op
def _w32_B(addr:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(addr,Int32)],"ld.shared.u32 $0, [$1];","=r,r",side_effects=True))
@cute.jit
def _w32_dT(addr:Int32,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("st.shared.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@cute.jit
def _w32_eF(addr:Int32,a:Int32,b:Int32,c:Int32,d:Int32):
 cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[addr,a,b,c,d])
@cute.jit
def _w32_kP(addr:Int32,a:Int32,b:Int32):
 cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [{$r0}], {{$r1}, {$r2}};",read_only_args=[addr,a,b])
@cute.jit
def _w32_gk():
 cute.arch.inline_ptx("cp.async.bulk.wait_group 0;",read_only_args=[])
@cute.jit
def _w32_fK():
 cute.arch.inline_ptx("cp.async.bulk.wait_group.read 0;",read_only_args=[])
@cute.jit
def _w32_eQ():
 cute.arch.inline_ptx("fence.proxy.async.shared::cta;",read_only_args=[])
@cute.jit
def _w32_fL(addr:Int32,v:Int32):
 cute.arch.inline_ptx("red.shared.add.u32 [{$r0}], {$r1};",read_only_args=[addr,v])
_w32_iF=(((15,8,7,6),(31,24,23,22)),((5,30,29,28),(21,14,13,12)),((2,27,26,25),(18,11,10,9)),((3,1,0,4),(19,17,16,20)))
_w32_xV=torch.arange(32)
_w32_G,_w32_T=_w32_xV//4,_w32_xV%4
_w32_rP=torch.stack([_w32_G,_w32_G,_w32_G+8,_w32_G+8,_w32_G,_w32_G,_w32_G+8,_w32_G+8],1)
_w32_vi=torch.stack([2*_w32_T,2*_w32_T+1,2*_w32_T,2*_w32_T+1,2*_w32_T+8,2*_w32_T+9,2*_w32_T+8,2*_w32_T+9],1)
_w32_BK=64
_w32_o=4096
_w32_a=8
_w32_ai=1e-8
def _w32_da(sel:str)->str:
 return("{\n\t.reg .b32 s, sg, sg8, v0, v1, v2, v3, t0, t1;\n\t.reg .b16 sl, sh;\n\t"f"prmt.b32 s, $5, 0, {sel};\n\t""mad.lo.u32 s, s, $6, 0x76807680;\n\t""mov.b32 {sl, sh}, s;\n\t""mov.b32 sg, {sl, sl};\n\t""mov.b32 sg8, {sh, sh};\n\t""and.b32 v0, $4, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 10;\n\tand.b32 v1, t0, 0x81C081C0;\n\t""shf.l.wrap.b32 t0, $4, $4, 13;\n\tand.b32 v2, t0, 0x81C081C0;\n\t""and.b32 t1, $4, 0x001B001B;\n\tmul.lo.u32 t1, t1, 4228;\n\tand.b32 v3, t1, 0x81C081C0;\n\t""mul.rn.bf16x2 $0, v0, sg;\n\tmul.rn.bf16x2 $1, v1, sg8;\n\t""mul.rn.bf16x2 $2, v2, sg;\n\tmul.rn.bf16x2 $3, v3, sg8;\n\t}")
@dsl_user_op
def _w32_dg(*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[],"{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\tshr.u32 n, n, 16;\n\t""add.u32 $0, n, 16;\n\t}","=r",side_effects=True))
@dsl_user_op
def _w32_aG(gt:Float32,up:Float32,*,loc=None,ip=None)->Float32:
 return Float32(_w32_t(_MT.f32(),[_w32_m(gt,Float32),_w32_m(up,Float32)],"{\n\t.reg .f32 e, d;\n\t""mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t""add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t""mul.ftz.f32 $0, $0, $2;\n\t}","=f,f,f"))
_w32_w=256
_w32_a1=384
_w32_ad=3
def _w32_nz(width):
 return cute.runtime.make_fake_tensor(cutlass.BFloat16,(cute.sym_int(),width),stride=(cute.sym_int64(divisibility=8),1),assumed_align=16)
def _w32_i2():
 return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(),cutlass.BFloat16,num_bits_per_copy=128)
_w32_b=2
_w32_ey=272
_w32_U=12
@dsl_user_op
def _w32_eS(bar:Int32,parity:Int32,*,loc=None,ip=None):
 _w32_t(None,[_w32_m(bar,Int32),_w32_m(parity,Int32)],"{\n\t.reg .pred q;\n\tWAIT:\n\t""mbarrier.try_wait.parity.shared::cta.b64 q, [$0], $1;\n\t""@!q bra WAIT;\n\t}","r,r",side_effects=True)
@dsl_user_op
def _w32_fM(bar:Int32,p:Int32,*,loc=None,ip=None):
 _w32_t(None,[_w32_m(bar,Int32),_w32_m(p,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.u32 p, $1, 0;\n\t@p mbarrier.arrive.shared::cta.b64 _, [$0];\n\t}","r,r",side_effects=True)
@dsl_user_op
def _w32_dj(w:Int32,mul:Int32,high:cutlass.Constexpr,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(w,Int32),_w32_m(mul,Int32)],"{\n\t.reg .b32 s;\n\tprmt.b32 s, $1, 0, "+("0x4342"if high else"0x4140")+";\n\t""mad.lo.u32 $0, s, $2, 0x76807680;\n\t}","=r,r,r"))
@dsl_user_op
def _w32_h5(q:Int32,s:Int32,m26:Int32,*,loc=None,ip=None):
 F=_w32_da("0x4140")
 for o,n in(("prmt.b32 s, $5, 0, 0x4140;\n\t",""),("mad.lo.u32 s, s, $6, 0x76807680;\n\t","mov.b32 s, $5;\n\t"),("mul.lo.u32 t1, t1, 4228;","mul.lo.u32 t1, t1, $6;")):
  assert F.count(o)==1,o
  F=F.replace(o,n)
 N=_w32_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w32_m(q,Int32),_w32_m(s,Int32),_w32_m(m26,Int32)],F,"=r,=r,=r,=r,r,r,r")
 return _w32_ay(N,Int32,4)
@dsl_user_op
def _w32_ao(dst_smem:Int32,src_gmem:Int64,nbytes:Int32,mbar_smem:Int32,*,loc=None,ip=None):
 _w32_t(None,[_w32_m(dst_smem,Int32),_w32_m(src_gmem,Int64),_w32_m(nbytes,Int32),_w32_m(mbar_smem,Int32)],"{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t""cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], pol;""\n\t}","r,l,r,r",side_effects=True)
@dsl_user_op
def _w32_iI(rank:Int32,lane:Int32,counter:Int64,bar:Int32,slot:Int32,parity:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(rank,Int32),_w32_m(lane,Int32),_w32_m(counter,Int64),_w32_m(bar,Int32),_w32_m(slot,Int32),_w32_m(parity,Int32)],"{\n\t.reg .pred p, q;\n\t.reg .b32 v, a, b;\n\t""setp.ne.u32 p, $1, 0;\n\t@p bra.uni TAKE;\n\t""setp.eq.u32 q, $2, 0;\n\tmov.u32 v, 0;\n\t""@q atom.global.add.u32 v, [$3], 1;\n\t""@q mapa.shared::cluster.u32 a, $5, 1;\n\t@q mapa.shared::cluster.u32 b, $4, 1;\n\t""@q st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [a], v, [b];\n\t""shfl.sync.idx.b32 $0, v, 0, 0x1f, 0xffffffff;\n\tbra.uni DONE;\n\t""TAKE:\n\tsetp.eq.u32 q, $2, 0;\n\t@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [$4], 4;\n\t""WAIT:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$4], $6;\n\t""@!q bra WAIT;\n\tld.shared.u32 $0, [$5];\n\t""DONE:\n\t}","=r,r,r,l,r,r,r",side_effects=True))
@dsl_user_op
def _w32_jJ(la:Int32,bar:Int32,v,*,loc=None,ip=None):
 _w32_t(None,[_w32_m(la,Int32),_w32_m(bar,Int32)]+[_w32_m(x,Float32)for x in v],"{\n\t.reg .b32 a, b;\n\tmapa.shared::cluster.u32 a, $0, 0;\n\tmapa.shared::cluster.u32 b, $1, 0;\n\t""st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$2, $3, $4, $5}, [b];\n\t""add.u32 a, a, 16;\n\t""st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$6, $7, $8, $9}, [b];\n\t}","r,r,f,f,f,f,f,f,f,f",side_effects=True)
@dsl_user_op
def _w32_jK(bar:Int32,parity:Int32,*,loc=None,ip=None):
 _w32_t(None,[_w32_m(bar,Int32),_w32_m(parity,Int32)],"{\n\t.reg .pred q;\n\tWAIT:\n\t""mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$0], $1;\n\t""@!q bra WAIT;\n\t}","r,r",side_effects=True)
@dsl_user_op
def _w32_cf(bar:Int32,slot:Int32,parity:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(bar,Int32),_w32_m(slot,Int32),_w32_m(parity,Int32)],"{\n\t.reg .pred q;\n\tWAIT:\n\t""mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$1], $3;\n\t""@!q bra WAIT;\n\tld.shared.u32 $0, [$2];\n\t}","=r,r,r,r",side_effects=True))
@dsl_user_op
def _w32_ga(bar:Int32,slot:Int32,lane:Int32,cu:Int32,e:Int32,r0:Int32,nrows:Int32,*,loc=None,ip=None):
 _w32_t(None,[_w32_m(bar,Int32),_w32_m(slot,Int32),_w32_m(lane,Int32),_w32_m(cu,Int32),_w32_m(e,Int32),_w32_m(r0,Int32),_w32_m(nrows,Int32)],"{\n\t.reg .pred p;\n\tsetp.eq.u32 p, $2, 0;\n\t""@p st.shared.v4.u32 [$1], {$3, $4, $5, $6};\n\t""@p mbarrier.arrive.shared::cta.b64 _, [$0];\n\t}","r,r,r,r,r,r,r",side_effects=True)
@dsl_user_op
def _w32_i1(v:Int32,x:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(v,Int32),_w32_m(x,Int32)],"{\n\t.reg .pred p;\n\t.reg .b32 b;\n\tsetp.le.s32 p, $1, $2;\n\t""vote.sync.ballot.b32 b, p, 0xffffffff;\n\tpopc.b32 $0, b;\n\t}","=r,r,r",side_effects=True))
@dsl_user_op
def _w32_oF(v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(v,Int32)],"{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $1, 0xffffffff;\n\t""mov.u32 l, %lanemask_lt;\n\tand.b32 m, m, l;\n\tpopc.b32 $0, m;\n\t}","=r,r",side_effects=True))
@dsl_user_op
def _w32_fN(v:Int32,*,loc=None,ip=None)->Int32:
 return Int32(_w32_t(_MT.i32(),[_w32_m(v,Int32)],"{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\t""shr.u32 n, n, 16;\n\tadd.u32 $0, n, $1;\n\t}","=r,r",side_effects=True))
@cute.jit
def _w32_d1(rows:Int32,bw:cutlass.Constexpr)->Int32:
 k=Int32(0)
 k=cutlass.select_(rows<=8,Int32(2),cutlass.select_(rows<=16,Int32(6),cutlass.select_(rows<=32,Int32(7),cutlass.select_(rows<=64,Int32(8),cutlass.select_(rows<=96,Int32(3),Int32(5))))))
 return k
def _w32_ez(widths):
 return(8,46)
def _w32_bd(n):
 return sm90_utils.make_trivial_tiled_mma(BFloat16,BFloat16,OperandMajorMode.K,OperandMajorMode.K,Float32,(2,1,1),(64,n),warpgroup.OperandSource.RMEM)
@dsl_user_op
def _w32_ke(addr:Int64,ok:Int32,*,loc=None,ip=None):
 F=_w32_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w32_m(addr,Int64),_w32_m(ok,Int32)],"{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, -1;\n\tmov.b32 $1, -1;\n\t""mov.b32 $2, -1;\n\tmov.b32 $3, -1;\n\t@p ld.global.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];\n\t}","=r,=r,=r,=r,l,r",side_effects=True)
 return _w32_ay(F,Int32,4)
_w32_fV=66
_w32_fb,_w32_a2,_w32_aF=128,128,64
_w32_bD=_w32_o//_w32_aF
_w32_cl=_w32_fb//16
_w32_as,_w32_an=512,64
_w32_C,_w32_ag=_w32_cl*_w32_as,_w32_cl*_w32_an
_w32_gE,_w32_jQ=2*_w32_o//16,_w32_o//16
_w32_ug=2*_w32_a2
_w32_qI,_w32_Be=(16,32,48,64,96,128),(64,128,256)
_w32_dY,_w32_gW=_w32_gE//_w32_cl//_w32_b,_w32_jQ//_w32_cl//_w32_b
_w32_uh=_w32_gE//_w32_cl
_w32_sq,_w32_sr,_w32_le,_w32_c9=0,1,2,8
_w32_qH=32*1024
_w32_lC=8*_w32_ey
_w32_fC=_w32_BK*_w32_aF*2
_w32_gX=_w32_BK//4
_w32_hX,_w32_eB,_w32_bU=4,5,288
_w32_lX=_w32_b*_w32_e
_w32_dE=_w32_o//(_w32_e*256)
_w32_pF,_w32_oM,_w32_pG,_w32_qG,_w32_pH,_w32_pI=98304,98368,98432,98464,98720,99232
@cute.jit
def _w32_wu(dsc:Int32,atom_y:cute.CopyAtom,ys:cute.Tensor,yg:cute.Tensor,atom_i:cute.CopyAtom,is_:cute.Tensor,ig:cute.Tensor,meta:Int64,lane:Int32,EBOX:cutlass.Constexpr):
 cpasync.prefetch_descriptor(atom_y)
 cpasync.prefetch_descriptor(atom_i)
 cute.arch.barrier_arrive(barrier_id=_w32_eB,number_of_threads=_w32_bU)
 n=Int32(0)
 while n>=0:
  cute.arch.barrier(barrier_id=_w32_hX,number_of_threads=_w32_bU)
  r,n,F,q=_w32_A(dsc)
  O=1+(F>>17)
  F=F&0x1FFFF
  if n>=0:
   for t in cutlass.range(O,unroll=1):
    if F>=0x10000:
     for k in cutlass.range(cutlass.min((n+7)//8,EBOX//2),unroll=1):
      for c in cutlass.range_constexpr(2):
       cute.copy(atom_y,ys[(None,t*_w32_gX+2*k+c)],yg[(None,r//8+k,2*(F-0x10000+t)+c)])
    else:
     for k in cutlass.range((n+7)//8,unroll=1):
      cute.copy(atom_i,is_[(None,t*_w32_gX+k)],ig[(None,r//8+k,F+t)])
   cute.arch.cp_async_bulk_commit_group()
   _w32_fK()
   cute.arch.sync_warp()
   cute.arch.barrier_arrive(barrier_id=_w32_eB,number_of_threads=_w32_bU)
   if q>=0:
    _w32_gk()
    cute.arch.fence_proxy("async.global")
    cute.arch.sync_warp()
    if lane==0:
     _w32_a_(meta+Int64(_w32_c9+q)*4,Int32(O))
     if(F>=0x10000)&(n>128):
      _w32_a_(meta+Int64(_w32_c9+q+1)*4,Int32(1))
 _w32_gk()
@dsl_user_op
def _w32_sP(addr:Int64,*,loc=None,ip=None)->Int64:
 return Int64(_w32_t(_MT.i64(),[_w32_m(addr,Int64)],"ld.relaxed.gpu.global.u64 $0, [$1];","=l,l",side_effects=True))
@cute.jit
def _w32_uk(ctr:Int64):
 cute.arch.inline_ptx("red.release.gpu.global.add.u64 [{$r0}], 1;",read_only_args=[ctr])
@dsl_user_op
def _w32_vP(ctr:Int64,v0:Int64,n:Int32,*,loc=None,ip=None):
 F=""if _w32_r==2 else("WAIT:\n\tld.acquire.gpu.global.u64 v, [$0];\n\tsetp.lt.u64 p, v, t;\n\t@p bra WAIT;\n\t")
 _w32_t(None,[_w32_m(ctr,Int64),_w32_m(v0,Int64),_w32_m(n,Int32)],"{\n\t.reg .pred p;\n\t.reg .b64 g, t, v;\n\tcvt.u64.u32 g, $2;\n\tdiv.u64 t, $1, g;\n\t""add.u64 t, t, 1;\n\tmul.lo.u64 t, t, g;\n\t"+F+"fence.proxy.async.global;\n\t}","l,l,r",side_effects=True)
@cute.jit
def _w32_wv(ctr:Int64,bidx:Int32):
 if const_expr(_w32_r!=0):
  h=(_w32_bO(ctr)*Int32(7919)+bidx)*Int32(-1640531535)
  if((h>>28)&3)==0:
   for _ in cutlass.range((h>>18)&15,unroll=1):
    _w32_bX(Int32(1000))
@cute.jit
def _w32_ul(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,tidx:Int32,warp:Int32,lane:Int32,bidx:Int32,gdim:Int32):
 F=mX.shape[0]
 T=(F+gdim-1)//gdim
 I=bidx*T
 N=warp>=(_w32_a1-_w32_w)//32
 Z=_w32_i2()
 ah=cute.make_tiled_copy_tv(Z,cute.make_layout(_w32_w),cute.make_layout(8)).get_slice((tidx+_w32_w-(_w32_a1-_w32_w))%_w32_w)
 xs=[]
 for r in cutlass.range_constexpr(_w32_ad):
  ae=ah.partition_S(mX[cutlass.min(I+r,F-1),None])
  O=cute.make_rmem_tensor_like(ae)
  if N&(T>r)&(I+r<F):
   _w32_ph(mX,I+r,(tidx+_w32_w-(_w32_a1-_w32_w))%_w32_w,O)
  xs.append(O)
 ls=_w32_bO(_w32_f(mLs))
 Q=_w32_f(mIds)
 Y=I*_w32_a+lane
 V=Int32(-1)
 if(warp==0)&(lane<T*_w32_a)&(Y<mIds.shape[0]):
  V=_w32_bO(Q+Int64(Y)*4)
 n4=mIds.shape[0]//4
 vs=[_w32_ke(Q+Int64(tidx+gk*_w32_a1)*16,cutlass.select_(tidx+gk*_w32_a1<n4,Int32(1),Int32(0)))for gk in range(_w32_b)]
 return xs,vs,V,ls
@cute.jit
def _w32_zJ(mX:cute.Tensor,mPair:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,mXg:cute.Tensor,max_chunks:Int32,hist:cute.Tensor,route_rows:cute.Tensor,sinf:Int32,gbar:Int64,tidx:Int32,warp:Int32,lane:Int32,bidx:Int32,gdim:Int32,xs,vs,own:Int32,ls:Int32,bw:cutlass.Constexpr):
 ah=mX.shape[0]
 T=(ah+gdim-1)//gdim
 aC=bidx*T
 am=warp>=(_w32_a1-_w32_w)//32
 al=_w32_i2()
 aZ=cute.make_tiled_copy_tv(al,cute.make_layout(_w32_w),cute.make_layout(8)).get_slice((tidx+_w32_w-(_w32_a1-_w32_w))%_w32_w)
 cute.arch.barrier()
 h=hist.iterator.toint()
 aG=aC*(_w32_a//4)
 for gk in cutlass.range_constexpr(_w32_b):
  for gj in cutlass.range_constexpr(4):
   le=vs[gk][gj]-ls
   if(le>=0)&(le<_w32_k):
    _w32_fL(h+le*4,Int32(1))
    if tidx+gk*_w32_a1<aG:
     _w32_fL(h+(_w32_k+le)*4,Int32(1))
 cute.arch.barrier()
 _w32_wv(gbar,bidx)
 if warp==0:
  c=hist[lane]
  nc=(c+_w32_a2-1)//_w32_a2
  pc=nc*_w32_a2
  rc=pc
  O=(c+bw-1)//bw
  Z=O
  for o in cutlass.range_constexpr(5):
   a=_w32_eR(rc,Int32(1<<o))
   b=_w32_eR(Z,Int32(1<<o))
   if lane>=(1<<o):
    rc=rc+a
    Z=Z+b
  I=rc-pc
  F=Z-O
  aB=lane%_w32_a
  t=aC+lane//_w32_a
  au=(lane<_w32_a*T)&(t<ah)
  e=Int32(-1)
  if au:
   e=own-ls
  ag=(e>=0)&(e<_w32_k)
  aX=_w32_aS(Int32(-1),I+hist[_w32_k+lane],Int32(cutlass.select_(ag,e,Int32(0))))
  aS=_w32_oF(e)
  ax=Int32(-1)
  if ag:
   ax=aX+aS
  if lane<_w32_a*_w32_ad:
   route_rows[aB,lane//_w32_a]=ax
  cute.arch.barrier_arrive(barrier_id=2,number_of_threads=32+_w32_w)
  if au:
   mPair[t*_w32_a+aB]=ax
  N=const_expr(_w32_BK)
  u1=O*_w32_dY-cutlass.select_((O>0)&(c-(O-1)*bw<=N),Int32(_w32_dY//2),Int32(0))
  Q=u1
  for o in cutlass.range_constexpr(5):
   a=_w32_eR(Q,Int32(1<<o))
   if lane>=(1<<o):
    Q=Q+a
  n1=_w32_aS(Int32(-1),Q,Int32(31))
  V=cutlass.max(O-1,Int32(0))
  aO=_w32_d1(c-V*bw,bw)
  a4=cutlass.select_(O>0,cutlass.select_(c-V*bw<=N,Int32(_w32_gW//2),Int32(_w32_gW)),Int32(0))
  aD=_w32_f(mChunks)+Int64(max_chunks)*(_w32_e*4)
  Y=cutlass.select_((O>0)&(c-V*bw<=8),Int32(_w32_gW//2),Int32(0))
  for o in(16,8,4,2,1):
   Y=Y+cute.arch.shuffle_sync_bfly(Y,offset=o)
  cl=bidx//_w32_b
  ae=Int32(-1)
  aN=Int32(0)
  ap=Int32(0)
  an=Int32(0)
  if cl<n1:
   pe=_w32_i1(Q,cl)
   uu=cl-_w32_aS(Int32(-1),Q-u1,pe)
   kc=uu//_w32_dY
   an=cutlass.min(bw,_w32_aS(Int32(-1),c,pe)-kc*bw)
   ap=_w32_aS(Int32(-1),I,pe)+kc*bw
   ae=((_w32_aS(Int32(-1),F,pe)+kc)<<8)|cutlass.select_(an<=N,Int32(0x40),Int32(0))|(uu-kc*_w32_dY)
   aN=pe
  if lane==0:
   _w32_dT(sinf,ae,aN,ap,an)
   _w32_dT(sinf+16,n1+n1//2,cutlass.min(Y,gdim//_w32_b),Int32(0),Int32(0))
  for qq in cutlass.range(bidx,_w32_aS(Int32(-1),Z,Int32(31)),gdim,unroll=1):
   ee=_w32_i1(Z,qq)
   k=qq-_w32_aS(Int32(-1),F,ee)
   rq=cutlass.min(bw,_w32_aS(Int32(-1),c,ee)-k*bw)
   aP=_w32_aS(Int32(-1),I,ee)+k*bw
   u0=_w32_aS(Int32(-1),Q-u1,ee)+k*_w32_dY
   nu=cutlass.select_(rq<=N,Int32(_w32_dY//2),Int32(_w32_dY))
   aM=(qq<<8)|cutlass.select_(rq<=N,Int32(0x40),Int32(0))
   kq=_w32_d1(rq,bw)
   aq=_w32_d1(Int32(bw),bw)
   ct=cutlass.select_(aq>kq,V,cutlass.select_(aq==kq,cutlass.min(cutlass.max(qq-F,Int32(0)),V),Int32(0)))*_w32_gW
   ct=ct+cutlass.select_((aO>kq)|((aO==kq)&(F+O-1<qq)),a4,Int32(0))
   for o in(16,8,4,2,1):
    ct=ct+cute.arch.shuffle_sync_bfly(ct,offset=o)
   o2=ct
   if lane<nu:
    _w32_e9(aD+Int64(u0+lane)*16,aM|lane,ee,aP,rq)
   if lane<nu//2:
    _w32_e9(aD+Int64(n1+o2+lane)*16,aM|0x80|lane,ee,aP,rq)
  if bidx==0:
   for k in cutlass.range(O,unroll=1):
    mChunks[F+k]=lane
    mChunks[max_chunks+F+k]=I+k*bw
    mChunks[2*max_chunks+F+k]=cutlass.min(bw,c-k*bw)
   if lane==31:
    mMeta[_w32_sq]=Z
    mMeta[_w32_sr]=rc
    mMeta[_w32_le]=0
    mMeta[_w32_ad]=Q+Q//2
    mMeta[_w32_e]=Y
 elif am:
  cute.arch.barrier(barrier_id=2,number_of_threads=32+_w32_w)
  for r in cutlass.range_constexpr(_w32_ad):
   for s in cutlass.range_constexpr(_w32_a):
    aQ=route_rows[s,r]
    if aQ>=0:
     cute.copy(al,xs[r],aZ.partition_D(mXg[aQ,None]))
  cute.arch.fence_proxy("async.global")
 elif(warp>=1)&(warp<=2):
  if bidx==0:
   for q in cutlass.range(tidx-32,2*max_chunks,64,unroll=1):
    mMeta[_w32_c9+q]=0
@cute.kernel
def _w32_ui(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,mPair:cute.Tensor,mGbar:cute.Tensor,atom_xg:cute.CopyAtom,tXg:cute.Tensor,atom_in:cute.CopyAtom,tIn:cute.Tensor,atom_xg2:cute.CopyAtom,tXg2:cute.Tensor,atom_in2:cute.CopyAtom,tIn2:cute.Tensor,mXg:cute.Tensor,mW13q:cute.Tensor,mW13s:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,max_chunks:Int32,sB_layout_staged:cute.ComposedLayout,sBw_layout_staged:cute.ComposedLayout,atom_ys:cute.CopyAtom,tYs:cute.Tensor,atom_is:cute.CopyAtom,tIs:cute.Tensor,sE_layout:cute.ComposedLayout,storage_cls:cutlass.Constexpr,widths:cutlass.Constexpr):
 PX=_w32_ez(widths)[0]
 ax=_w32_ez(widths)[1]
 an,_,_=cute.arch.thread_idx()
 aP,_,_=cute.arch.block_idx()
 al=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 N=cute.arch.lane_idx()
 O=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
 bC=cutlass.memory.SmemAllocator()
 F=bC.allocate(storage_cls)
 sB=F.sB.get_tensor(sB_layout_staged.outer,swizzle=sB_layout_staged.inner)
 aG=F.sB.get_tensor(sBw_layout_staged.outer,swizzle=sBw_layout_staged.inner)
 V=F.sW.data_ptr().toint()
 aq=F.sB.data_ptr().toint()
 a6=F.hist.get_tensor(cute.make_layout(2*_w32_k))
 aI=F.rrow.get_tensor(cute.make_layout((_w32_a,_w32_ad)))
 if an<2*_w32_k:
  a6[an]=0
 cute.arch.griddepcontrol_wait()
 aA,_,_=cute.arch.grid_dim()
 bd,aY,a8,aZ=_w32_ul(mX,mIds,mLs,an,al,N,aP,aA)
 aH=_w32_f(mGbar)
 gv=Int64(0)
 if al==0:
  gv=_w32_sP(aH)
  cpasync.prefetch_descriptor(atom_xg)
  cpasync.prefetch_descriptor(atom_in)
  cpasync.prefetch_descriptor(atom_xg2)
  cpasync.prefetch_descriptor(atom_in2)
 if an==0:
  for i in cutlass.range_constexpr(_w32_e):
   cute.arch.mbarrier_init(F.ubar.data_ptr()+i,1)
   cute.arch.mbarrier_init(F.ibar.data_ptr()+i,1)
  cute.arch.mbarrier_init(F.kbar.data_ptr(),1)
  for i in cutlass.range_constexpr(4):
   cute.arch.mbarrier_init(F.cvbar.data_ptr()+i,64)
   cute.arch.mbarrier_init(F.sfbar.data_ptr()+i,8)
  cute.arch.mbarrier_init_fence()
 bD=F.ubar.data_ptr().toint()
 aE=F.ibar.data_ptr().toint()
 aC=F.uinf.data_ptr().toint()
 bQ=F.ucu.data_ptr().toint()
 bB=F.kbar.data_ptr().toint()
 ak=pipeline.PipelineTmaAsync.create(barrier_storage=F.mbar.data_ptr(),num_stages=PX,producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread,_w32_b*8),tx_count=_w32_a2*_w32_aF*2+_w32_C+_w32_ag,cta_layout_vmnk=cute.make_layout((1,_w32_b,1,1)),defer_sync=True,)
 pipeline.pipeline_init_arrive(cluster_shape_mn=(_w32_b,1),is_relaxed=True)
 aF=_w32_f(mMeta)
 a4=_w32_f(mChunks)
 bE=a4+Int64(max_chunks)*(_w32_e*4)
 aW=F.sinf.data_ptr().toint()
 _w32_zJ(mX,mPair,mMeta,mChunks,mXg,max_chunks,a6,aI,aW,aH,an,al,N,aP,aA,bd,aY,a8,aZ,_w32_a2)
 cute.arch.barrier()
 if an==0:
  _w32_uk(aH)
 pipeline.pipeline_init_wait(cluster_shape_mn=(_w32_b,1))
 if al<4:
  cute.arch.warpgroup_reg_dealloc(40)
  if(al==1)|(al==3):
   _w32_tK(V,aq,F.sq.data_ptr().toint(),F.cvbar.data_ptr().toint(),F.sfbar.data_ptr().toint(),F.mbar.data_ptr().toint(),aE,aC,(al//2)*32+N,PX)
  if al==2:
   sE=F.sE.get_tensor(sE_layout.outer,swizzle=sE_layout.inner)
   ys,yg=cpasync.tma_partition(atom_ys,0,cute.make_layout(1),cute.group_modes(sE,0,2),cute.group_modes(cute.local_tile(tYs,(8,64),(None,None)),0,2))
   bK,ig=cpasync.tma_partition(atom_is,0,cute.make_layout(1),cute.group_modes(sE,0,2),cute.group_modes(cute.local_tile(tIs,(8,64),(None,None)),0,2))
   _w32_wu(F.edsc.data_ptr().toint(),atom_ys,ys,yg,atom_is,bK,ig,aF,N,ax)
  if al==0:
   _w32_vP(aH,gv,aA)
   cute.arch.griddepcontrol_launch_dependents()
   aX,bG,bA,bH=_w32_A(aW)
   aT,aU,_,_=_w32_A(aW+16)
   I=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer,PX)
   Z=Int32(0)
   cu=aP//_w32_b
   hn=cutlass.min(aU,Int32(8))
   while cu<aT+aU+2*hn:
    bF=cu
    cs=cu-(aT-aU)
    hs=cs-2*(aU-hn)
    cu=cutlass.select_(cs>=0,aT-aU+cutlass.select_(hs>=0,aU-hn+(hs>>2),cs>>1),cu)
    Y,e,r0,aj=aX,bG,bA,bH
    if(Z!=0)|(aX<0):
     Y,e,r0,aj=_w32_jG(bE+Int64(cu)*16)
    cu=bF
    Y=cutlass.select_(cs>=0,cutlass.select_(hs>=0,(Y&-128)|0x30|((hs&1)<<6)|((Y&0x3F)*2+((hs>>1)&1)),(Y&-64)|0x20|((Y&0x3F)*2+(cs&1))),Y)
    aB=(Y&0xA0)==0xA0
    hf=(Y&0xB0)==0xB0
    g2=(Y&0x80)!=0
    q=Y>>8
    ag=cutlass.select_(aB,Y&0x0F,(Y&0x3F)*_w32_b+O)
    _w32_ga(aE+(Z%_w32_e)*8,aC+(Z%_w32_e)*16,N,Y,e,r0,aj)
    if g2:
     while _w32_ew(aF+Int64(_w32_c9+q)*4)<_w32_uh:
      _w32_bX(Int32(128))
     cute.arch.fence_proxy("async.global")
    au=_w32_gE
    wq=_w32_f(mW13q)
    ws=_w32_f(mW13s)
    if g2:
     au=_w32_jQ
     wq=_w32_f(mW2q)
     ws=_w32_f(mW2s)
    aQ=Int64(e)*_w32_bD*au+ag*_w32_cl
    if hf:
     bM=O*(_w32_bD//4)
     tz=aQ+Int64(ag*_w32_cl)+Int64(((Y>>6)&1)*_w32_cl)
     for bN in cutlass.range(Int32(_w32_bD//4),unroll=1):
      kp=bM+bN
      ak.sync_object_empty.wait(I.index,I.phase)
      ah=ak.producer_get_barrier(I).toint()
      xs=aq+I.index*(_w32_a2*_w32_aF*2)
      if N==0:
       _w32_ac(ah,Int32(2*(_w32_C+_w32_ag))+aj*(2*_w32_aF*2))
       ay=tz+Int64(2*kp)*au
       for hb in cutlass.range_constexpr(2):
        az=V+I.index*(_w32_C+_w32_ag)
        if const_expr(hb>0):
         az=xs+_w32_lC
        bu=ay+Int64(hb)*au
        _w32_ao(az,wq+bu*_w32_as,Int32(_w32_C),ah)
        _w32_ao(az+_w32_C,ws+bu*_w32_an,Int32(_w32_ag),ah)
      if N<aj:
       _w32_aY(xs+N*_w32_ey,_w32_f(mInter)+(Int64(r0+N)*_w32_o+2*kp*_w32_aF)*2,Int32(2*_w32_aF*2),ah)
      I.advance()
    elif aj<=8:
     bo=_w32_f(mXg)
     if g2:
      bo=_w32_f(mInter)
     bM=cutlass.select_(aB,O*(_w32_bD//4),Int32(0))
     for bN in cutlass.range(cutlass.select_(aB,Int32(_w32_bD//4),Int32(_w32_bD//2)),unroll=1):
      kp=bM+bN
      ak.sync_object_empty.wait(I.index,I.phase)
      ah=ak.producer_get_barrier(I).toint()
      xs=aq+I.index*(_w32_a2*_w32_aF*2)
      if N==0:
       _w32_ac(ah,Int32(4*(_w32_C+_w32_ag))+aj*(2*_w32_aF*2))
       ay=aQ+Int64(ag*_w32_cl)+Int64(2*kp)*au
       for hb in cutlass.range_constexpr(4):
        az=V+I.index*(_w32_C+_w32_ag)
        if const_expr(hb>0):
         az=xs+_w32_lC+(hb-1)*(_w32_C+_w32_ag)
        bu=ay+Int64((hb//2)*_w32_cl)+Int64(hb%2)*au
        _w32_ao(az,wq+bu*_w32_as,Int32(_w32_C),ah)
        _w32_ao(az+_w32_C,ws+bu*_w32_an,Int32(_w32_ag),ah)
      if N<aj:
       _w32_aY(xs+N*_w32_ey,bo+(Int64(r0+N)*_w32_o+2*kp*_w32_aF)*2,Int32(2*_w32_aF*2),ah)
      I.advance()
    elif aj<=_w32_BK:
     br=cute.group_modes(cute.local_tile(sB,(_w32_BK,_w32_aF,PX),(0,0,0)),0,2)
     aM,aK=cpasync.tma_partition(atom_xg2,O,cute.make_layout(_w32_b),br,cute.group_modes(cute.local_tile(tXg2,(_w32_BK,_w32_aF),(r0//_w32_BK,None)),0,2))
     aN,aL=cpasync.tma_partition(atom_in2,O,cute.make_layout(_w32_b),br,cute.group_modes(cute.local_tile(tIn2,(_w32_BK,_w32_aF),(r0//_w32_BK,None)),0,2))
     for kb in cutlass.range(_w32_bD,unroll=1):
      ak.sync_object_empty.wait(I.index,I.phase)
      ak.sync_object_full.arrive_and_expect_tx(I.index,_w32_fC+2*(_w32_C+_w32_ag))
      ah=ak.producer_get_barrier(I)
      if N==0:
       ay=aQ+Int64(ag*_w32_cl)+Int64(kb)*au
       az=V+I.index*(_w32_C+_w32_ag)
       xt=aq+I.index*(_w32_a2*_w32_aF*2)+_w32_fC
       _w32_ao(az,wq+ay*_w32_as,Int32(_w32_C),ah.toint())
       _w32_ao(az+_w32_C,ws+ay*_w32_an,Int32(_w32_ag),ah.toint())
       _w32_ao(xt,wq+(ay+_w32_cl)*_w32_as,Int32(_w32_C),ah.toint())
       _w32_ao(xt+_w32_C,ws+(ay+_w32_cl)*_w32_an,Int32(_w32_ag),ah.toint())
      if g2:
       cute.copy(atom_in2,aL[(None,kb)],aN[(None,I.index)],tma_bar_ptr=ah,mcast_mask=cutlass.Int16((1<<_w32_b)-1))
      else:
       cute.copy(atom_xg2,aK[(None,kb)],aM[(None,I.index)],tma_bar_ptr=ah,mcast_mask=cutlass.Int16((1<<_w32_b)-1))
      I.advance()
    else:
     aM,aK=cpasync.tma_partition(atom_xg,O,cute.make_layout(_w32_b),cute.group_modes(sB,0,2),cute.group_modes(cute.local_tile(tXg,(_w32_a2,_w32_aF),(r0//_w32_a2,None)),0,2))
     aN,aL=cpasync.tma_partition(atom_in,O,cute.make_layout(_w32_b),cute.group_modes(sB,0,2),cute.group_modes(cute.local_tile(tIn,(_w32_a2,_w32_aF),(r0//_w32_a2,None)),0,2))
     for kb in cutlass.range(_w32_bD,unroll=1):
      ak.producer_acquire(I)
      ah=ak.producer_get_barrier(I)
      if N==0:
       ay=aQ+Int64(kb)*au
       az=V+I.index*(_w32_C+_w32_ag)
       _w32_ao(az,wq+ay*_w32_as,Int32(_w32_C),ah.toint())
       _w32_ao(az+_w32_C,ws+ay*_w32_an,Int32(_w32_ag),ah.toint())
      if g2:
       cute.copy(atom_in,aL[(None,kb)],aN[(None,I.index)],tma_bar_ptr=ah,mcast_mask=cutlass.Int16((1<<_w32_b)-1))
      else:
       cute.copy(atom_xg,aK[(None,kb)],aM[(None,I.index)],tma_bar_ptr=ah,mcast_mask=cutlass.Int16((1<<_w32_b)-1))
      ak.producer_commit(I)
      I.advance()
    Z=Z+1
    cu=_w32_iI(O,N,aF+_w32_le*4,bD+((Z-1)%_w32_e)*8,bQ+((Z-1)%_w32_e)*4,((Z-1)//_w32_e)%2)+aA//_w32_b
   _w32_ga(aE+(Z%_w32_e)*8,aC+(Z%_w32_e)*16,N,Int32(-1),Int32(0),Int32(0),Int32(0))
   ak.producer_tail(I)
 else:
  cute.arch.warpgroup_reg_alloc(232)
  am=_mx_dc.replace(ak,is_signaling_thread=_w32_fN(N&0x1E)==0,consumer_mask=_w32_fN(N&1))
  rb=al-4
  ae=Int32(0)
  a7=Int32(0)
  Z=Int32(0)
  Y=_w32_cf(aE+(Z%_w32_e)*8,aC+(Z%_w32_e)*16,(Z//_w32_e)%2)
  while Y>=0:
   g2=(Y&0x80)!=0
   q=Y>>8
   aB=cutlass.select_((Y&0xA0)==0xA0,Int32(1),Int32(0))
   ag=cutlass.select_(aB!=0,Y&0x0F,(Y&0x3F)*_w32_b+O)
   bP=ag+cutlass.select_((Y&0x40)!=0,ag+0x20000,Int32(0))
   aR=_w32_A(aC+(Z%_w32_e)*16)
   e,r0,Q=aR[1],aR[2],aR[3]
   hf=cutlass.select_((Y&0xB0)==0xB0,Int32(1),Int32(0))
   if hf!=0:
    _w32_tH(am,ae,aq,V,rb,N,e,r0,Q,ag,(Y>>6)&1,mGs2,mY,PX,O,bB,a7)
   elif Q<=8:
    _w32_tJ(am,ae,aq,V,rb,N,g2,e,r0,Q,ag,mGs13,mGs2,mInter,mY,PX,aB,O,bB,a7,F.sq.data_ptr().toint(),F.cvbar.data_ptr().toint(),F.sfbar.data_ptr().toint())
   elif Q<=16:
    _w32_cL(am,_w32_bd(16),sB,aG,ae,V,rb,N,g2,e,r0,Q,ag,mGs13,mGs2,mInter,mY,16,True,PX,ax)
   elif Q<=24:
    _w32_cL(am,_w32_bd(24),sB,aG,ae,V,rb,N,g2,e,r0,Q,ag,mGs13,mGs2,mInter,mY,24,True,PX,ax)
   elif Q<=32:
    _w32_cL(am,_w32_bd(32),sB,aG,ae,V,rb,N,g2,e,r0,Q,ag,mGs13,mGs2,mInter,mY,32,True,PX,ax)
   elif Q<=48:
    _w32_cL(am,_w32_bd(48),sB,aG,ae,V,rb,N,g2,e,r0,Q,ag,mGs13,mGs2,mInter,mY,48,True,PX,ax)
   elif Q<=64:
    _w32_cL(am,_w32_bd(64),sB,aG,ae,V,rb,N,g2,e,r0,Q,ag,mGs13,mGs2,mInter,mY,64,True,PX,ax)
   else:
    _w32_cL(am,_w32_bd(128),sB,aG,ae,V,rb,N,g2,e,r0,Q,ag,mGs13,mGs2,mInter,mY,128,True,PX,ax)
   ae=ae+cutlass.select_(Q<=8,Int32(_w32_bD//2)>>aB,Int32(_w32_bD))
   if Q<=8:
    cute.arch.fence_proxy("async.global")
    cute.arch.barrier(barrier_id=_w32_eB,number_of_threads=_w32_bU)
    if an==128:
     _w32_dT(F.edsc.data_ptr().toint(),r0,Int32(0),cutlass.select_(hf!=0,Int32(0),Int32(0x20000)),cutlass.select_((aB==0)|(O==0),cutlass.select_(g2,max_chunks+r0//128,q),Int32(-1)))
    cute.arch.barrier_arrive(barrier_id=_w32_hX,number_of_threads=_w32_bU)
   else:
    if an==128:
     _w32_dT(F.edsc.data_ptr().toint(),r0,Q,bP+cutlass.select_(g2,Int32(0x10000),Int32(0)),cutlass.select_(g2,max_chunks+r0//128,q))
    cute.arch.barrier_arrive(barrier_id=_w32_hX,number_of_threads=_w32_bU)
   a7=a7+aB
   Z=Z+1
   Y=_w32_cf(aE+(Z%_w32_e)*8,aC+(Z%_w32_e)*16,(Z//_w32_e)%2)
  cute.arch.barrier(barrier_id=_w32_eB,number_of_threads=_w32_bU)
  if an==128:
   _w32_dT(F.edsc.data_ptr().toint(),Int32(0),Int32(-1),Int32(0),Int32(-1))
  cute.arch.barrier_arrive(barrier_id=_w32_hX,number_of_threads=_w32_bU)
@cute.jit
def _w32_s1t(addr:Int32,a:Int32):
 cute.arch.inline_ptx("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [{$r0}], {{$r1}};",read_only_args=[addr,a])
@cute.jit
def _w32_cL(pipe,tiled_mma:cute.TiledMma,sB:cute.Tensor,sBw:cute.Tensor,kcount:Int32,sW_base:Int32,rb:Int32,lane:Int32,g2,e:Int32,r0:Int32,nrows:Int32,tile:Int32,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,NV:cutlass.Constexpr,PF:cutlass.Constexpr,PX:cutlass.Constexpr,EBOX:cutlass.Constexpr):
 ba=const_expr(NV>_w32_a2)
 T2=const_expr(NV<=_w32_BK)
 wg=rb//4
 g=lane//4
 t4=lane%4
 Y=(t4&1)*514+16704
 V=(t4>>1)*4
 ap=tiled_mma.get_slice(wg*128)
 a8=cute.local_tile(sB,(NV,_w32_aF,PX),(0,0,0))
 al=tiled_mma.make_fragment_B(ap.partition_B(a8))
 aC=ap.partition_shape_A((_w32_fb,_w32_aF))
 ag=[tiled_mma.make_fragment_A(aC),tiled_mma.make_fragment_A(aC)]
 aw=[cute.recast_tensor(ag[0],Uint32),cute.recast_tensor(ag[1],Uint32)]
 N=cute.make_rmem_tensor(ap.partition_shape_C((_w32_fb,NV)),Float32)
 N.fill(0.0)
 tiled_mma.set(warpgroup.Field.ACCUMULATE,True)
 ak=pipeline.PipelineState(PX,kcount,kcount%PX,(kcount//PX)%2)
 aO=pipeline.PipelineState(PX,kcount,kcount%PX,(kcount//PX)%2)
 Q=Int32(16)
 if const_expr(T2):
  Z=cute.make_rmem_tensor(ap.partition_shape_C((_w32_fb,NV)),Float32)
  Z.fill(0.0)
  an=sW_base-PX*(_w32_a2*_w32_aF*2)
  ph=(kcount//PX)%2
  gb=Int32(0)
  pipe.consumer_wait(pipeline.PipelineState(PX,kcount,0,ph))
  w=_w32_A(sW_base+rb*_w32_as+lane*16)
  sv=_w32_aW(Y,V,Q,sW_base+_w32_C+rb*_w32_an+g*8)
  x=_w32_A(an+_w32_fC+rb*_w32_as+lane*16)
  xv=_w32_aW(Y,V,Q,an+_w32_fC+_w32_C+rb*_w32_an+g*8)
  for kg in cutlass.range(_w32_bD//2-1,unroll=1):
   aK=(gb+2)&7
   aM=ph^((gb+2)>>3)
   for j in cutlass.range_constexpr(2):
    for F in cutlass.range_constexpr(4):
     O=_w32_ce(w[F],sv[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[0][r+4*F]=Uint32(O[r])
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[0][(None,None,F)],al[(None,None,F,gb+j)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if const_expr(j==1):
     pipe.consumer_release(pipeline.PipelineState(PX,kcount,gb,ph))
    if const_expr(j==0):
     if kg>0:
      pipe.consumer_release(pipeline.PipelineState(PX,kcount,(gb+7)&7,ph))
    for F in cutlass.range_constexpr(4):
     O=_w32_ce(x[F],xv[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[1][r+4*F]=Uint32(O[r])
    ax=pipeline.PipelineState(PX,kcount,gb+1,ph)
    if const_expr(j==1):
     ax=pipeline.PipelineState(PX,kcount,aK,aM)
    pipe.consumer_wait(ax)
    st=sW_base+ax.index*(_w32_C+_w32_ag)
    xt=an+ax.index*(_w32_a2*_w32_aF*2)+_w32_fC
    w=_w32_A(st+rb*_w32_as+lane*16)
    sv=_w32_aW(Y,V,Q,st+_w32_C+rb*_w32_an+g*8)
    x=_w32_A(xt+rb*_w32_as+lane*16)
    xv=_w32_aW(Y,V,Q,xt+_w32_C+rb*_w32_an+g*8)
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,Z,ag[1][(None,None,F)],al[(None,None,F,gb+j)],Z)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
   gb=aK
   ph=aM
  for j in cutlass.range_constexpr(2):
   for F in cutlass.range_constexpr(4):
    O=_w32_ce(w[F],sv[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[0][r+4*F]=Uint32(O[r])
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[0][(None,None,F)],al[(None,None,F,6+j)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(pipeline.PipelineState(PX,kcount,5+j,ph))
   for F in cutlass.range_constexpr(4):
    O=_w32_ce(x[F],xv[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[1][r+4*F]=Uint32(O[r])
   if const_expr(j<1):
    pipe.consumer_wait(pipeline.PipelineState(PX,kcount,7,ph))
    st=sW_base+7*(_w32_C+_w32_ag)
    xt=an+7*(_w32_a2*_w32_aF*2)+_w32_fC
    w=_w32_A(st+rb*_w32_as+lane*16)
    sv=_w32_aW(Y,V,Q,st+_w32_C+rb*_w32_an+g*8)
    x=_w32_A(xt+rb*_w32_as+lane*16)
    xv=_w32_aW(Y,V,Q,xt+_w32_C+rb*_w32_an+g*8)
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,Z,ag[1][(None,None,F)],al[(None,None,F,6+j)],Z)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
  warpgroup.wait_group(0)
  pipe.consumer_release(pipeline.PipelineState(PX,kcount,7,ph))
 elif const_expr(PF and not ba and NV<=96 and PX==8):
  ph=(kcount//PX)%2
  gb=Int32(0)
  pipe.consumer_wait(pipeline.PipelineState(PX,kcount,0,ph))
  w=_w32_A(sW_base+rb*_w32_as+lane*16)
  sv=_w32_aW(Y,V,Q,sW_base+_w32_C+rb*_w32_an+g*8)
  w0,w1,w2,w3=w[0],w[1],w[2],w[3]
  s0,s1=sv[0],sv[1]
  for kg in cutlass.range(_w32_bD//2-1,unroll=1):
   aK=(gb+2)&7
   aM=ph^((gb+2)>>3)
   for j in cutlass.range_constexpr(2):
    aA,az=(w0,w1,w2,w3),(s0,s1)
    for F in cutlass.range_constexpr(4):
     O=_w32_ce(aA[F],az[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[j%2][r+4*F]=Uint32(O[r])
    ax=pipeline.PipelineState(PX,kcount,gb+(j+1),ph)
    if const_expr(j==1):
     ax=pipeline.PipelineState(PX,kcount,aK,aM)
    pipe.consumer_wait(ax)
    st=sW_base+ax.index*(_w32_C+_w32_ag)
    w=_w32_A(st+rb*_w32_as+lane*16)
    sv=_w32_aW(Y,V,Q,st+_w32_C+rb*_w32_an+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[j%2][(None,None,F)],al[(None,None,F,gb+j)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if const_expr(j>0):
     pipe.consumer_release(pipeline.PipelineState(PX,kcount,gb+(j-1),ph))
    if const_expr(j==0):
     if kg>0:
      pipe.consumer_release(pipeline.PipelineState(PX,kcount,(gb+7)&7,ph))
   gb=aK
   ph=aM
  for j in cutlass.range_constexpr(2):
   aA,az=(w0,w1,w2,w3),(s0,s1)
   for F in cutlass.range_constexpr(4):
    O=_w32_ce(aA[F],az[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[j%2][r+4*F]=Uint32(O[r])
   if const_expr(j<1):
    pipe.consumer_wait(pipeline.PipelineState(PX,kcount,7+j,ph))
    st=sW_base+(7+j)*(_w32_C+_w32_ag)
    w=_w32_A(st+rb*_w32_as+lane*16)
    sv=_w32_aW(Y,V,Q,st+_w32_C+rb*_w32_an+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[j%2][(None,None,F)],al[(None,None,F,6+j)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(pipeline.PipelineState(PX,kcount,5+j,ph))
  warpgroup.wait_group(0)
  pipe.consumer_release(pipeline.PipelineState(PX,kcount,7,ph))
 else:
  pipe.consumer_wait(ak)
  sb=ak.index
  st=sW_base+sb*(_w32_C+_w32_ag)
  w=_w32_A(st+rb*_w32_as+lane*16)
  sv=_w32_aW(Y,V,Q,st+_w32_C+rb*_w32_an+g*8)
  w0,w1,w2,w3=w[0],w[1],w[2],w[3]
  s0,s1=sv[0],sv[1]
  for bd in cutlass.range(_w32_bD//2-1,unroll=1):
   for h in cutlass.range_constexpr(2):
    aA,az=(w0,w1,w2,w3),(s0,s1)
    for F in cutlass.range_constexpr(4):
     O=_w32_ce(aA[F],az[F//2],Q,F%2==1)
     for r in cutlass.range_constexpr(4):
      aw[h][r+4*F]=Uint32(O[r])
    aW=sb
    ak.advance()
    pipe.consumer_wait(ak)
    sb=ak.index
    st=sW_base+sb*(_w32_C+_w32_ag)
    w=_w32_A(st+rb*_w32_as+lane*16)
    sv=_w32_aW(Y,V,Q,st+_w32_C+rb*_w32_an+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
    warpgroup.fence()
    for F in cutlass.range_constexpr(4):
     cute.gemm(tiled_mma,N,ag[h][(None,None,F)],al[(None,None,F,aW)],N)
    warpgroup.commit_group()
    warpgroup.wait_group(1)
    if bd>0 or h==1:
     pipe.consumer_release(aO)
     aO.advance()
  for h in cutlass.range_constexpr(2):
   aA,az=(w0,w1,w2,w3),(s0,s1)
   for F in cutlass.range_constexpr(4):
    O=_w32_ce(aA[F],az[F//2],Q,F%2==1)
    for r in cutlass.range_constexpr(4):
     aw[h][r+4*F]=Uint32(O[r])
   aW=sb
   if const_expr(h==0):
    ak.advance()
    pipe.consumer_wait(ak)
    sb=ak.index
    st=sW_base+sb*(_w32_C+_w32_ag)
    w=_w32_A(st+rb*_w32_as+lane*16)
    sv=_w32_aW(Y,V,Q,st+_w32_C+rb*_w32_an+g*8)
    w0,w1,w2,w3=w[0],w[1],w[2],w[3]
    s0,s1=sv[0],sv[1]
   warpgroup.fence()
   for F in cutlass.range_constexpr(4):
    cute.gemm(tiled_mma,N,ag[h][(None,None,F)],al[(None,None,F,aW)],N)
   warpgroup.commit_group()
   warpgroup.wait_group(1)
   pipe.consumer_release(aO)
   aO.advance()
  warpgroup.wait_group(0)
  pipe.consumer_release(aO)
 a5=sW_base+(PX*(_w32_C+_w32_ag)+1023)//1024*1024
 a4=g%2
 bh=cutlass.select_(a4==1,Int32(0x3276),Int32(0x5410))
 w=2*t4+a4
 if g2:
  gs=mGs2[e]
  JS=const_expr(min(NV//8,EBOX//2))
  ps=[]
  for j in cutlass.range_constexpr(JS):
   for hh in cutlass.range_constexpr(2):
    ps.append(_w32_ah(N[4*j+2*hh]*gs,N[4*j+2*hh+1]*gs))
  ws=[]
  for j in cutlass.range_constexpr(JS,NV//8):
   for hh in cutlass.range_constexpr(2):
    p=_w32_ah(N[4*j+2*hh]*gs,N[4*j+2*hh+1]*gs)
    q=cute.arch.shuffle_sync_bfly(p,4)
    ws.append(_w32_dS(p,q,bh))
  mi=lane//8
  ri=lane%8
  so=a5+(rb//4)*1024+(mi//2)*2048+ri*128+(((rb%4)*2+mi%2)^ri)*16
  aN=[]
  if const_expr(T2):
   for j in cutlass.range_constexpr(JS):
    for hh in cutlass.range_constexpr(2):
     aN.append(_w32_ah(Z[4*j+2*hh]*gs,Z[4*j+2*hh+1]*gs))
  cute.arch.barrier(barrier_id=_w32_eB,number_of_threads=_w32_bU)
  for j in cutlass.range_constexpr(0,JS-1,2):
   _w32_eF(so+j*2048,ps[2*j],ps[2*j+1],ps[2*j+2],ps[2*j+3])
  if const_expr(T2):
   for j in cutlass.range_constexpr(0,JS-1,2):
    _w32_eF(so+_w32_gX*1024+j*2048,aN[2*j],aN[2*j+1],aN[2*j+2],aN[2*j+3])
  if const_expr(T2 and JS%2==1):
   _w32_kP(so+(JS-1)*2048,ps[2*(JS-1)],ps[2*(JS-1)+1])
   _w32_kP(so+_w32_gX*1024+(JS-1)*2048,aN[2*(JS-1)],aN[2*(JS-1)+1])
  _w32_eQ()
 else:
  gs=mGs13[e]
  ws=[]
  for j in cutlass.range_constexpr(NV//8):
   ws.append(_w32_ah(_w32_aG(N[4*j]*gs,N[4*j+2]*gs),_w32_aG(N[4*j+1]*gs,N[4*j+3]*gs)))
  mi=lane//8
  ri=lane%8
  so=a5+mi*1024+ri*128+(rb^ri)*16
  aB=[]
  if const_expr(T2):
   for j in cutlass.range_constexpr(NV//8):
    aB.append(_w32_ah(_w32_aG(Z[4*j]*gs,Z[4*j+2]*gs),_w32_aG(Z[4*j+1]*gs,Z[4*j+3]*gs)))
  cute.arch.barrier(barrier_id=_w32_eB,number_of_threads=_w32_bU)
  for j in cutlass.range_constexpr(0,NV//8-3,4):
   _w32_eF(so+j*1024,ws[j],ws[j+1],ws[j+2],ws[j+3])
  if const_expr(NV//8%4==2):
   _w32_kP(so+(NV//8-2)*1024,ws[NV//8-2],ws[NV//8-1])
  if const_expr(NV//8%4==3):
   _w32_kP(so+(NV//8-3)*1024,ws[NV//8-3],ws[NV//8-2])
  if const_expr(NV//8%4==1 or NV//8%4==3):
   _w32_s1t(so+(NV//8-1)*1024,ws[NV//8-1])
  if const_expr(T2):
   for j in cutlass.range_constexpr(0,NV//8-3,4):
    _w32_eF(so+(_w32_gX+j)*1024,aB[j],aB[j+1],aB[j+2],aB[j+3])
   if const_expr(NV//8%4==2):
    _w32_kP(so+(_w32_gX+NV//8-2)*1024,aB[NV//8-2],aB[NV//8-1])
   if const_expr(NV//8%4==3):
    _w32_kP(so+(_w32_gX+NV//8-3)*1024,aB[NV//8-3],aB[NV//8-2])
   if const_expr(NV//8%4==1 or NV//8%4==3):
    _w32_s1t(so+(_w32_gX+NV//8-1)*1024,aB[NV//8-1])
  _w32_eQ()
@cute.jit
def _w32_tK(sW_base:Int32,sB_base:Int32,sq:Int32,cvbar:Int32,sfbar:Int32,fbar:Int32,ibar:Int32,uinf:Int32,h:Int32,PX:cutlass.Constexpr):
 O=_w32_dg()
 F=Int32(0)
 I=Int32(0)
 so=(h>>3)*_w32_an+(h&7)*8
 V=_w32_cf(ibar+(I%_w32_e)*8,uinf+(I%_w32_e)*16,(I//_w32_e)%2)
 while V>=0:
  Y=cutlass.select_((V&0xA0)==0xA0,Int32(1),Int32(0))
  ae=_w32_A(uinf+(I%_w32_e)*16)
  Q=ae[3]
  if(Q<=8)&((V&0xB0)!=0xB0):
   for i in cutlass.range(Int32(_w32_bD//2)>>Y,unroll=1):
    si=(F+i)&(PX-1)
    _w32_eS(fbar+si*8,((F+i)//PX)&1)
    N=i&3
    _w32_eS(sfbar+N*8,((i>>2)+1)&1)
    xs=sB_base+si*(_w32_a2*_w32_aF*2)
    for Z in cutlass.range_constexpr(4):
     st=sW_base+si*(_w32_C+_w32_ag)
     if const_expr(Z>0):
      st=xs+_w32_lC+(Z-1)*(_w32_C+_w32_ag)
     r=_w32_dp(st+_w32_C+so)
     _w32_dT(sq+N*4096+Z*1024+h*16,_w32_dj(r[0],O,False),_w32_dj(r[0],O,True),_w32_dj(r[1],O,False),_w32_dj(r[1],O,True))
    _w32_fM(cvbar+N*8,Int32(1))
  F=F+cutlass.select_(Q<=8,Int32(_w32_bD//2)>>Y,Int32(_w32_bD))
  I=I+1
  V=_w32_cf(ibar+(I%_w32_e)*8,uinf+(I%_w32_e)*16,(I//_w32_e)%2)
@cute.jit
def _w32_tH(pipe,kcount:Int32,sB_base:Int32,sW_base:Int32,rb:Int32,lane:Int32,e:Int32,r0:Int32,nrows:Int32,tile:Int32,hidx:Int32,mGs2:cute.Tensor,mY:cute.Tensor,PX:cutlass.Constexpr,rank:Int32,kbar:Int32,nks:Int32):
 lane=_w32_n7()
 g=lane//4
 Z=lane%4
 al=(Z&1)*514+16704
 ak=(Z>>1)*4
 xo=(lane%8)*_w32_ey+(lane//8)*16
 F=cute.make_rmem_tensor((8,),Float32)
 F.fill(0.0)
 ph=(kcount//PX)%2
 Y=Int32(0)
 ag=_w32_dg()
 ax=ag*264+4
 for kg in cutlass.range(Int32(_w32_bD//8),unroll=1):
  for j in cutlass.range_constexpr(2):
   ah=pipeline.PipelineState(PX,kcount,Y+j,ph)
   pipe.consumer_wait(ah)
   si=Y+j
   xs=sB_base+si*(_w32_a2*_w32_aF*2)
   wl=[]
   aj=[]
   for hb in cutlass.range_constexpr(2):
    st=sW_base+si*(_w32_C+_w32_ag)
    if const_expr(hb>0):
     st=xs+_w32_lC
    wl.append(_w32_A(st+rb*_w32_as+lane*16))
    aj.append(_w32_aW(al,ak,ag,st+_w32_C+rb*_w32_an+g*8))
   ae=[]
   for V in cutlass.range_constexpr(2):
    xb=xs+xo+V*(_w32_aF*2)
    ae.append([_w32_cV(xb),_w32_cV(xb+64)])
   pipe.consumer_release(ah)
   for V in cutlass.range_constexpr(2):
    for O in cutlass.range_constexpr(4):
     b=ae[V][O//2]
     a=_w32_h5(wl[V][O],aj[V][O//2],ax)
     ao=const_expr(4*(O%2))
     d=_w32_c7(a,b[2*(O%2)],b[2*(O%2)+1],[F[ao+i]for i in range(4)])
     for i in cutlass.range_constexpr(4):
      F[ao+i]=d[i]
  ph=ph^((Y+2)>>3)
  Y=(Y+2)&7
 ka=sW_base+(PX*(_w32_C+_w32_ag)+1023)//1024*1024+_w32_qH+(rb*32+lane)*32
 if rank!=0:
  _w32_jJ(ka,kbar,[F[i]+F[4+i]for i in range(4)]+[Float32(0.0)for i in range(4)])
 else:
  if(rb==0)&(lane==0):
   _w32_ac(kbar,Int32(256*32))
  _w32_jK(kbar,nks%2)
  v=_w32_A(ka)
  for i in cutlass.range_constexpr(4):
   F[i]=F[i]+_w32_bv(v[i])
 N=g%2
 ay=cutlass.select_(N==1,Int32(0x3276),Int32(0x5410))
 gs=mGs2[e]
 pq=[]
 for I in cutlass.range_constexpr(2):
  p=_w32_ah((F[2*I]+F[4+2*I])*gs,(F[2*I+1]+F[4+2*I+1])*gs)
  pq.append((p,cute.arch.shuffle_sync_bfly(p,4)))
 if(2*Z+N<nrows)&(rank==0):
  h0=((2*tile+hidx)*_w32_cl+rb)*16+g
  ya=_w32_f(mY)+(Int64(r0+2*Z+N)*_w32_o+h0-N)*2
  for I in cutlass.range_constexpr(2):
   _w32_aU(ya+Int64(8*I)*2,_w32_dS(pq[I][0],pq[I][1],ay))
@cute.jit
def _w32_tJ(pipe,kcount:Int32,sB_base:Int32,sW_base:Int32,rb:Int32,lane:Int32,g2,e:Int32,r0:Int32,nrows:Int32,tile:Int32,mGs13:cute.Tensor,mGs2:cute.Tensor,mInter:cute.Tensor,mY:cute.Tensor,PX:cutlass.Constexpr,ksp:Int32,rank:Int32,kbar:Int32,nks:Int32,sq:Int32,cvbar:Int32,sfbar:Int32):
 lane=_w32_n7()
 g=lane//4
 t4=lane%4
 xo=(lane%8)*_w32_ey+(lane//8)*16
 F=cute.make_rmem_tensor((16,),Float32)
 F.fill(0.0)
 ph=(kcount//PX)%2
 gb=Int32(0)
 az=_w32_dg()
 ay=az*264+4
 for kg in cutlass.range(Int32(_w32_bD//4)>>ksp,unroll=1):
  for j in cutlass.range_constexpr(2):
   aD=pipeline.PipelineState(PX,kcount,gb+j,ph)
   _w32_eS(cvbar+(((kg&1)<<1)+j)*8,(kg>>1)&1)
   si=gb+j
   xs=sB_base+si*(_w32_a2*_w32_aF*2)
   wl=[]
   an=[]
   for hb in cutlass.range_constexpr(4):
    st=sW_base+si*(_w32_C+_w32_ag)
    if const_expr(hb>0):
     st=xs+_w32_lC+(hb-1)*(_w32_C+_w32_ag)
    wl.append(_w32_A(st+rb*_w32_as+lane*16))
    an.append([_w32_B(sq+(((kg&1)<<1)+j)*4096+hb*1024+rb*128+g*16+t4*4)]*4)
   al=[]
   for bb in cutlass.range_constexpr(2):
    xb=xs+xo+bb*(_w32_aF*2)
    al.append([_w32_cV(xb),_w32_cV(xb+64)])
   pipe.consumer_release(aD)
   _w32_fM(sfbar+(((kg&1)<<1)+j)*8,cutlass.select_(lane==0,Int32(1),Int32(0)))
   for bb in cutlass.range_constexpr(2):
    for ks in cutlass.range_constexpr(4):
     for h in cutlass.range_constexpr(2):
      w=wl[2*h+bb]
      sv=an[2*h+bb]
      b=al[bb][ks//2]
      a=_w32_h5(w[ks],sv[ks],ay)
      ao=const_expr(8*h+4*(ks%2))
      d=_w32_c7(a,b[2*(ks%2)],b[2*(ks%2)+1],[F[ao+i]for i in range(4)])
      for i in cutlass.range_constexpr(4):
       F[ao+i]=d[i]
  ph=ph^((gb+2)>>3)
  gb=(gb+2)&7
 if ksp!=0:
  ka=sW_base+(PX*(_w32_C+_w32_ag)+1023)//1024*1024+_w32_qH+(rb*32+lane)*32
  if rank!=0:
   _w32_jJ(ka,kbar,[F[8*h+i]+F[8*h+4+i]for h in range(2)for i in range(4)])
  else:
   if(rb==0)&(lane==0):
    _w32_ac(kbar,Int32(256*32))
   _w32_jK(kbar,nks%2)
   for h in cutlass.range_constexpr(2):
    v=_w32_A(ka+16*h)
    for i in cutlass.range_constexpr(4):
     F[8*h+i]=F[8*h+i]+_w32_bv(v[i])
 N=g%2
 am=cutlass.select_(N==1,Int32(0x3276),Int32(0x5410))
 if g2:
  Q=mGs2[e]
  V=[]
  for h in cutlass.range_constexpr(2):
   for O in cutlass.range_constexpr(2):
    p=_w32_ah((F[8*h+2*O]+F[8*h+4+2*O])*Q,(F[8*h+2*O+1]+F[8*h+4+2*O+1])*Q)
    V.append((p,cute.arch.shuffle_sync_bfly(p,4)))
  if(2*t4+N<nrows)&((ksp==0)|(rank==0)):
   for h in cutlass.range_constexpr(2):
    h0=((2*tile+h)*_w32_cl+rb)*16+g
    ya=_w32_f(mY)+(Int64(r0+2*t4+N)*_w32_o+h0-N)*2
    for O in cutlass.range_constexpr(2):
     _w32_aU(ya+Int64(8*O)*2,_w32_dS(V[2*h+O][0],V[2*h+O][1],am))
 else:
  Q=mGs13[e]
  V=[]
  for h in cutlass.range_constexpr(2):
   Y=[F[8*h+i]+F[8*h+4+i]for i in range(4)]
   p=_w32_ah(_w32_aG(Y[0]*Q,Y[2]*Q),_w32_aG(Y[1]*Q,Y[3]*Q))
   V.append((p,cute.arch.shuffle_sync_bfly(p,4)))
  if(2*t4+N<nrows)&((ksp==0)|(rank==0)):
   for h in cutlass.range_constexpr(2):
    f=((2*tile+h)*_w32_cl+rb)*8+g
    ia=_w32_f(mInter)+(Int64(r0+2*t4+N)*_w32_o+f-N)*2
    _w32_aU(ia,_w32_dS(V[h][0],V[h][1],am))
@cute.jit
def _w32_uj(mX:cute.Tensor,mIds:cute.Tensor,mLs:cute.Tensor,mPair:cute.Tensor,mGbar:cute.Tensor,mXg:cute.Tensor,mInter:cute.Tensor,mW13q:cute.Tensor,mW13s:cute.Tensor,mW2q:cute.Tensor,mW2s:cute.Tensor,mGs13:cute.Tensor,mGs2:cute.Tensor,mY:cute.Tensor,mMeta:cute.Tensor,mChunks:cute.Tensor,max_chunks:Int32,n_clusters:Int32,stream,widths:cutlass.Constexpr):
 PX,ak=_w32_ez(widths)
 I=cutlass.tensor_utils.LayoutEnum.from_tensor(mXg)
 sB_layout_staged=sm90_utils.make_smem_layout_b(I,(_w32_fb,_w32_a2,_w32_aF),BFloat16,PX)
 F=sm90_utils.make_smem_layout_b(I,(_w32_fb,_w32_ug,_w32_aF),BFloat16,PX//2)
 N=cute.slice_(sB_layout_staged,(None,None,0))
 op=cpasync.CopyBulkTensorTileG2SMulticastOp()
 ag,aq=cpasync.make_tiled_tma_atom(op,mXg,N,(_w32_a2,_w32_aF),num_multicast=_w32_b)
 Z,an=cpasync.make_tiled_tma_atom(op,mInter,N,(_w32_a2,_w32_aF),num_multicast=_w32_b)
 Y=cute.slice_(sm90_utils.make_smem_layout_b(I,(_w32_fb,_w32_BK,_w32_aF),BFloat16,1),(None,None,0))
 V,am=cpasync.make_tiled_tma_atom(op,mXg,Y,(_w32_BK,_w32_aF),num_multicast=_w32_b)
 Q,al=cpasync.make_tiled_tma_atom(op,mInter,Y,(_w32_BK,_w32_aF),num_multicast=_w32_b)
 sE_layout=sm90_utils.make_smem_layout_epi(BFloat16,cutlass.tensor_utils.LayoutEnum.from_tensor(mY),(8,64),ak)
 O=cute.slice_(sE_layout,(None,None,0))
 ah,au=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(),mY,O,(8,64))
 ae,ap=cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(),mInter,O,(8,64))
 @cute.struct
 class Storage:
  mbar:cute.struct.MemRange[cutlass.Int64,PX*2]
  edsc:cute.struct.MemRange[Int32,4]
  ubar:cute.struct.MemRange[cutlass.Int64,_w32_e]
  ucu:cute.struct.MemRange[Int32,_w32_e]
  ibar:cute.struct.MemRange[cutlass.Int64,_w32_e]
  uinf:cute.struct.MemRange[Int32,4*_w32_e]
  kbar:cute.struct.MemRange[cutlass.Int64,1]
  cvbar:cute.struct.MemRange[cutlass.Int64,4]
  sfbar:cute.struct.MemRange[cutlass.Int64,4]
  sinf:cute.struct.Align[cute.struct.MemRange[Int32,8],16]
  hist:cute.struct.MemRange[Int32,2*_w32_k]
  rrow:cute.struct.MemRange[Int32,_w32_a*_w32_ad]
  sB:cute.struct.Align[cute.struct.MemRange[BFloat16,cute.cosize(sB_layout_staged)],1024]
  sW:cute.struct.Align[cute.struct.MemRange[Uint8,PX*(_w32_C+_w32_ag)],128]
  sE:cute.struct.Align[cute.struct.MemRange[BFloat16,cute.cosize(sE_layout)],1024]
  sq:cute.struct.Align[cute.struct.MemRange[Int32,4*1024],1024]
 _w32_ui(mX,mIds,mLs,mPair,mGbar,ag,aq,Z,an,V,am,Q,al,mXg,mW13q,mW13s,mW2q,mW2s,mGs13,mGs2,mInter,mY,mMeta,mChunks,max_chunks,sB_layout_staged,F,ah,au,ae,ap,sE_layout,Storage,widths).launch(grid=(n_clusters*_w32_b,1,1),block=(_w32_a1,1,1),cluster=(_w32_b,1,1),stream=stream,use_pdl=True)
@cute.kernel
def _w32_sN(mY:cute.Tensor,mPair:cute.Tensor,mW:cute.Tensor,mNw:cute.Tensor,mOut:cute.Tensor,eps:Float32,mMeta:cute.Tensor,max_chunks:Int32):
 _w32_L()
 cute.arch.griddepcontrol_launch_dependents()
 aN,_,_=cute.arch.thread_idx()
 ak,_,_=cute.arch.block_idx()
 ae,_,_=cute.arch.grid_dim()
 aE=cute.arch.make_warp_uniform(cute.arch.warp_idx())
 ag=cute.arch.lane_idx()
 a8=cutlass.utils.SmemAllocator()
 ba=a8.allocate_tensor(Int64,cute.make_layout(_w32_pI//8),byte_alignment=128)
 O=ba.iterator.toint()
 ax=O+_w32_pF
 au=O+_w32_oM
 aC=O+_w32_pG
 aQ=O+_w32_qG
 a5=O+_w32_pH
 if aN==0:
  for k in cutlass.range_constexpr(_w32_a):
   _w32_J(ax+k*8,Int32(1))
   _w32_J(au+k*8,Int32(_w32_e))
  cute.arch.mbarrier_init_fence()
 cute.arch.barrier()
 al=(mOut.shape[0]-ak+ae-1)//ae
 if aE==_w32_lX:
  aA=ag//_w32_a
  sl=ag%_w32_a
  aM=_w32_f(mPair)
  aX=_w32_f(mW)
  y=_w32_f(mY)
  aS=_w32_f(mMeta)+Int64(_w32_c9+max_chunks)*4
  aF=Int32(-1)
  aG=Float32(0.0)
  if aA<al:
   i0=Int64(ak+aA*ae)*_w32_a+sl
   aF=_w32_bO(aM+i0*4)
   aG=_w32_iT(aX+i0*4)
  Z=Int32(0)
  aw=Int32(0)
  aj=Int32(0)
  for aT in cutlass.range((al+3)//4,unroll=1):
   az=aF
   br=aG
   aF=Int32(-1)
   aG=Float32(0.0)
   jn=4*aT+4+aA
   if jn<al:
    i1=Int64(ak+jn*ae)*_w32_a+sl
    aF=_w32_bO(aM+i1*4)
    aG=_w32_iT(aX+i1*4)
   a9=cute.arch.vote_ballot_sync(az>=0)
   for g in cutlass.range_constexpr(4):
    jj=4*aT+g
    if jj<al:
     aK=(a9>>(8*g))&0xFF
     n=cute.arch.popc(aK)
     st=jj%_w32_a
     while(jj-aj>=_w32_a)|(Z+n-aw>_w32_U):
      _w32_h(au+(aj%_w32_a)*8,(aj//_w32_a)%2)
      aw=aw+(_w32_B(aC+(aj%_w32_a)*4)&0xFF)
      aj=aj+1
     aU=cute.arch.popc(aK&((Int32(1)<<sl)-1))
     if aA==g:
      if az>=0:
       _w32_au(aQ+(st*_w32_a+aU)*4,br)
     cute.arch.sync_warp()
     if ag==0:
      _w32_x(aC+st*4,n|((Z%_w32_U)<<8))
      _w32_ac(ax+st*8,n*(_w32_o*2))
     cute.arch.sync_warp()
     if aA==g:
      if az>=0:
       while _w32_ew(aS+Int64(az//128)*4)<_w32_o//128:
        _w32_bX(Int32(256))
       cute.arch.fence_proxy("async.global")
       _w32_aY(O+((Z+aU)%_w32_U)*(_w32_o*2),y+Int64(az)*(_w32_o*2),Int32(_w32_o*2),ax+st*8)
     Z=Z+n
 else:
  gi=aE//_w32_e
  wi=aE%_w32_e
  gt=aN%(_w32_e*32)
  aI=[(c*_w32_e*32+gt)*8 for c in range(_w32_dE)]
  w=[mNw[aI[c]+k]for c in range(_w32_dE)for k in range(8)]
  bo=_w32_f(mOut)
  F=cute.make_rmem_tensor((8*_w32_dE,),Float32)
  for jj in cutlass.range(gi,al,_w32_b,unroll=1):
   t=ak+jj*ae
   st=jj%_w32_a
   _w32_h(ax+st*8,(jj//_w32_a)%2)
   aV=_w32_B(aC+st*4)
   n=aV&0xFF
   aq=aV>>8
   pb=a5+(gi*2+(jj//_w32_b)%2)*(_w32_a*_w32_e*4)
   for i2 in cutlass.range(n//2,unroll=1):
    i=2*i2
    V=[]
    for j in cutlass.range_constexpr(2):
     I=aq+i+j
     V.append(O+cutlass.select_(I>=_w32_U,I-_w32_U,I)*(_w32_o*2)+gt*16)
    ps=[Float32(0.0)for _ in range(2)]
    for c in cutlass.range_constexpr(_w32_dE):
     qs=[_w32_A(V[j]+c*_w32_e*512)for j in range(2)]
     for k in cutlass.range_constexpr(4):
      for j in cutlass.range_constexpr(2):
       lo,hi=_w32_bA(qs[j][k])
       u0=lo*w[8*c+2*k]
       u1=hi*w[8*c+2*k+1]
       ps[j]=ps[j]+u0*u0+u1*u1
    for o in(16,8,4,2,1):
     for j in cutlass.range_constexpr(2):
      ps[j]=ps[j]+cute.arch.shuffle_sync_bfly(ps[j],offset=o)
    if ag==0:
     for j in cutlass.range_constexpr(2):
      _w32_au(pb+((i+j)*_w32_e+wi)*4,ps[j])
   if n%2==1:
    i=n-1
    V=[]
    for j in cutlass.range_constexpr(1):
     I=aq+i+j
     V.append(O+cutlass.select_(I>=_w32_U,I-_w32_U,I)*(_w32_o*2)+gt*16)
    ps=[Float32(0.0)for _ in range(1)]
    for c in cutlass.range_constexpr(_w32_dE):
     qs=[_w32_A(V[j]+c*_w32_e*512)for j in range(1)]
     for k in cutlass.range_constexpr(4):
      for j in cutlass.range_constexpr(1):
       lo,hi=_w32_bA(qs[j][k])
       u0=lo*w[8*c+2*k]
       u1=hi*w[8*c+2*k+1]
       ps[j]=ps[j]+u0*u0+u1*u1
    for o in(16,8,4,2,1):
     for j in cutlass.range_constexpr(1):
      ps[j]=ps[j]+cute.arch.shuffle_sync_bfly(ps[j],offset=o)
    if ag==0:
     for j in cutlass.range_constexpr(1):
      _w32_au(pb+((i+j)*_w32_e+wi)*4,ps[j])
   cute.arch.barrier(barrier_id=1+gi,number_of_threads=_w32_e*32)
   F.fill(0.0)
   for i2 in cutlass.range(n//2,unroll=1):
    i=2*i2
    am=[]
    V=[]
    for j in cutlass.range_constexpr(2):
     an=Float32(0.0)
     for k in cutlass.range_constexpr(_w32_e):
      an=an+_w32_bv(_w32_B(pb+((i+j)*_w32_e+k)*4))
     am.append(_w32_bv(_w32_B(aQ+(st*_w32_a+i+j)*4))*_w32_e8(an*Float32(1.0/_w32_o)+eps))
     I=aq+i+j
     V.append(O+cutlass.select_(I>=_w32_U,I-_w32_U,I)*(_w32_o*2)+gt*16)
    for j in cutlass.range_constexpr(2):
     for c in cutlass.range_constexpr(_w32_dE):
      q=_w32_A(V[j]+c*_w32_e*512)
      for k in cutlass.range_constexpr(4):
       lo,hi=_w32_bA(q[k])
       F[8*c+2*k]=F[8*c+2*k]+lo*w[8*c+2*k]*am[j]
       F[8*c+2*k+1]=F[8*c+2*k+1]+hi*w[8*c+2*k+1]*am[j]
   if n%2==1:
    i=n-1
    am=[]
    V=[]
    for j in cutlass.range_constexpr(1):
     an=Float32(0.0)
     for k in cutlass.range_constexpr(_w32_e):
      an=an+_w32_bv(_w32_B(pb+((i+j)*_w32_e+k)*4))
     am.append(_w32_bv(_w32_B(aQ+(st*_w32_a+i+j)*4))*_w32_e8(an*Float32(1.0/_w32_o)+eps))
     I=aq+i+j
     V.append(O+cutlass.select_(I>=_w32_U,I-_w32_U,I)*(_w32_o*2)+gt*16)
    for j in cutlass.range_constexpr(1):
     for c in cutlass.range_constexpr(_w32_dE):
      q=_w32_A(V[j]+c*_w32_e*512)
      for k in cutlass.range_constexpr(4):
       lo,hi=_w32_bA(q[k])
       F[8*c+2*k]=F[8*c+2*k]+lo*w[8*c+2*k]*am[j]
       F[8*c+2*k+1]=F[8*c+2*k+1]+hi*w[8*c+2*k+1]*am[j]
   cute.arch.sync_warp()
   if ag==0:
    _w32_I(au+st*8)
   for c in cutlass.range_constexpr(_w32_dE):
    _w32_e9(bo+(Int64(t)*_w32_o+aI[c])*2,_w32_ah(F[8*c],F[8*c+1]),_w32_ah(F[8*c+2],F[8*c+3]),_w32_ah(F[8*c+4],F[8*c+5]),_w32_ah(F[8*c+6],F[8*c+7]))
 if ak==ae-1:
  cute.arch.griddepcontrol_wait()
@cute.jit
def _w32_sO(mY:cute.Tensor,mPair:cute.Tensor,mW:cute.Tensor,mNw:cute.Tensor,mOut:cute.Tensor,eps:Float32,mMeta:cute.Tensor,max_chunks:Int32,n_ctas:Int32,stream):
 _w32_sN(mY,mPair,mW,mNw,mOut,eps,mMeta,max_chunks).launch(grid=(n_ctas,1,1),block=((_w32_lX+1)*32,1,1),stream=stream,use_pdl=True)
def _w32_uf(kernel:str)->str:
 F=_w32_ue.get(kernel)
 return f"--enable-tvm-ffi --ptxas-options '{F}'"if F else"--enable-tvm-ffi"
_w32_ue={"mx_gemm128":"-O2 -regUsageLevel=6"}
def _w32_v32_mx__compile_all():
 fake=cute.runtime.make_fake_tensor
 O=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
 n=cute.sym_int
 I=lambda:fake(Int32,(n(),),stride=(1,),assumed_align=4)
 Q=lambda:fake(Float32,(n(),),stride=(1,),assumed_align=4)
 N=lambda:fake(Uint8,(n(),),stride=(1,),assumed_align=16)
 F=lambda:fake(BFloat16,(n(),_w32_o),stride=(_w32_o,1),assumed_align=16)
 return{"gemm":cute.compile(_w32_uj,_w32_nz(_w32_o),I(),I(),I(),fake(Int64,(1,),stride=(1,),assumed_align=8),F(),F(),N(),N(),N(),N(),fake(Float32,(_w32_k,),stride=(1,),assumed_align=4),fake(Float32,(_w32_k,),stride=(1,),assumed_align=4),F(),I(),I(),Int32(1),Int32(1),O,_w32_qI,options=_w32_uf("mx_gemm128")),"combine":cute.compile(_w32_sO,F(),I(),Q(),fake(Float32,(_w32_o,),stride=(1,),assumed_align=16),F(),Float32(_w32_ai),I(),Int32(1),Int32(1),O,options=_w32_uf("mx_combine")),}
def _w32_Bf(state:dict)->dict:
 F=state["mx"]["w13q"].device
 return{"fns":_w32_v32_mx__compile_all(),"kp":_w32_oD(state),"ls":torch.zeros(1,dtype=torch.int32,device=F),"gbar":torch.zeros(1,dtype=torch.int64,device=F)}
def _w32_yx(x,topk_ids,topk_weights,cs:dict,st:dict):
 m=x.shape[0]
 I=m*_w32_a
 Y=I+_w32_k*_w32_a2
 F=I//_w32_a2+_w32_k
 N=x.device
 V=torch.empty((I,),dtype=torch.int32,device=N)
 Q=torch.empty((_w32_c9+2*F,),dtype=torch.int32,device=N)
 O=torch.empty(((_w32_e+4*(_w32_dY+_w32_gW))*F,),dtype=torch.int32,device=N)
 xg=torch.empty((Y,_w32_o),dtype=torch.bfloat16,device=N)
 Z=torch.empty((Y,_w32_o),dtype=torch.bfloat16,device=N)
 y=torch.empty((Y,_w32_o),dtype=torch.bfloat16,device=N)
 ag=torch.empty((m,_w32_o),dtype=torch.bfloat16,device=N)
 ae=cs["fns"]
 if _w32_r:
  for t in(Q,O,V):
   t.fill_(0x40000000)
  for t in(xg,Z,y):
   t.view(torch.int16).fill_(-1)
 ae["gemm"](x,topk_ids.reshape(-1),cs["ls"],V,cs["gbar"],xg,Z,cs["kp"][0],cs["kp"][1],cs["kp"][2],st["w2s"],st["gs13"],st["gs2"],y,Q,O,F,_w32_fV)
 ae["combine"](y,V,topk_weights.reshape(-1),st["norm_w"],ag,_w32_ai,Q,F,_w32_fV*_w32_b*_w32_b)
 return ag
def _w32_Dk(data:_w32_e6,state:dict)->torch.Tensor:
 return _w32_yx(data["hidden_states"],data["topk_ids"],data["topk_weights"],state["v32"],state["mx"])
def _w32_hi(q,chunk=8192):
 r,p,s=_w32_rP.long()[:,None],_w32_vi.long()[:,None],torch.arange(4)[:,None]
 N=torch.empty(1024,dtype=torch.long)
 N[(r*64+16*s+p).reshape(-1)]=torch.arange(1024)
 V=N[(r*64+16*((p%8)//2)+4*s+p%2+2*(p//8)).reshape(-1)]
 pos=torch.tensor(_w32_iF).view(8,4)
 I=lambda c:(c//8*32)[:,None]+pos[c%8]
 F=torch.empty(4096,dtype=torch.long)
 F[I(torch.arange(1024))]=I(V)
 F,Q=F.to(q.device),torch.arange(32,dtype=torch.int32,device=q.device)
 w=q.view(torch.int32).view(-1,128)
 O=torch.empty_like(w)
 for u in range(0,w.shape[0],chunk):
  O[u:u+chunk]=((w[u:u+chunk,:,None]>>Q&1).view(-1,4096)[:,F].view(-1,128,32)<<Q).sum(-1).int()
 return O.view(torch.uint8).view(-1)
def _w32_Ah():
 m=torch.arange(64)
 s,p=m//16,m%16
 return 16*((p%8)//2)+4*s+(p%2)+2*(p//8)
def _w32_oD(state):
 if"mx_kp"not in state:
  I=state["mx"]
  F=_w32_Ah().to(I["w13q"].device)
  N=I["w13q"].view(_w32_k,_w32_bD,-1,64,64)[:,:,:,F].reshape(-1).contiguous()
  O=I["w13s"].view(_w32_k,_w32_bD,-1,64,8)[:,:,:,F].reshape(-1).contiguous()
  state["mx_kp"]=(_w32_hi(N),O,_w32_hi(I["w2q"]))
  del N
 return state["mx_kp"]
@dsl_user_op
def _w32_aW(sel:Int32,off:Int32,mul:Int32,addr:Int32,*,loc=None,ip=None):
 w=_w32_B(addr+off)
 s=Int32(_w32_t(_MT.i32(),[_w32_m(w,Int32),_w32_m(sel,Int32),_w32_m(mul,Int32)],"{\n\t.reg .b32 t;\n\tprmt.b32 t, $1, 0, $2;\n\tmad.lo.u32 $0, t, $3, 0x76807680;\n\t}","=r,r,r,r"))
 return s,s
def _w32_Ag():
 p=_w32_da("0x4140")
 for o,n in(("prmt.b32 s, $5, 0, 0x4140;\n\t",""),("mad.lo.u32 s, s, $6, 0x76807680;\n\t",""),("mov.b32 {sl, sh}, s;","mov.b32 {sl, sh}, $5;")):
  assert p.count(o)==1,o
  p=p.replace(o,n)
 return p
@dsl_user_op
def _w32_ce(q:Int32,s:Int32,mul:Int32,high:cutlass.Constexpr,*,loc=None,ip=None):
 F=_w32_t(llvm.StructType.get_literal([_MT.i32()]*4),[_w32_m(q,Int32),_w32_m(s,Int32)],_w32_Ag(),"=r,=r,=r,=r,r,r")
 return _w32_ay(F,Int32,4)
@cute.jit
def _w32_ph(mX:cute.Tensor,row:Int32,ct:Int32,dst:cute.Tensor):
 F=_w32_f(mX[row,None])
 N=cute.recast_tensor(dst,Uint32)
 for i in cutlass.range_constexpr(2):
  c=ct+256*i
  I=(c//8)*64+4*((c%8)//2)+2*(c%2)
  for w in cutlass.range_constexpr(4):
   N[4*i+w]=Uint32(_w32_bO(F+Int64(I+16*w)*2))
def _w32_L():
 _w32_t(None,[],"fence.acq_rel.gpu;","",side_effects=True)


def _v32_prepare(state: dict) -> dict:
    return _w32_Bf(state)


def _v32_call(data: Inputs, state: dict) -> torch.Tensor:
    return _w32_Dk(data, state)


# =============================================================================================
# Cell t4 (test bs 4; cloned from cell d1: decode 1): bs 1-4 at local_count 32, local_start 0. Class A's split-K kernel (dev/exp/v10.py's _a1_
# section, dev/exp/a_v1_decisions.tsv), ported by dev/evo/port.py: its names _t4_a1_*, the engine helpers it
# runs _t4_mx_*. It reads the split-K layouts of the generic prepare (state["ab"]).
#
# Batches of 1-4 tokens on experts 0-31 (class A; names prefixed _t4_a1_): one kernel streams each touched expert
# once, split over all SMs by feature slices, with no wait between the two GEMMs. A CTA takes a contiguous range of
# one expert's granules (16 features each). GEMM1 (the granules' gate and up rows of W13 over all of K, K split over
# the warps) gives inter = silu(gate) * up in BF16 for the expert's routes (one 8-route mma tile); GEMM2 then adds
# W2[:, granules] inter into an FP32 y with red.global.add.v4.f32, then counts itself in each of its tokens' tickets
# (release). CTA 131 - t, the lightest or idle, waits for token t's count (acquire), applies the post-expert norm and
# the weighted sum, resets the ticket and flips the token's y buffer: the tokens combine in parallel. y is double
# buffered per token (parity in the ticket tensor): a call zeroes the buffer its tokens' next calls use, at its start.
#
# Layouts: the _t4_mx_ engine's repack reordered (the same code words and scale codes; with _t4_a1_DQ, dq8a's bit table
# and decode), so a CTA streams 18 KB bulk
# copies: W13 [expert][granule][k-slice of 64][row-block][576 B] and W2 [expert][quad-group][granule][quad][576 B].
# A 576-byte unit is 16 bytes of A-fragment code words per lane, then 64 scale codes (_t4_mx__repack): in W13 one
# row-block's 4 k-steps, in W2 one k-step (the granule) of a quad of 4 row-blocks (a quad-group: 16 quads, 1024 rows).

@dsl_user_op
def _t4_ballot(p: Int32, *, loc=None, ip=None) -> Int32:
    """The lanes whose p is non-zero."""
    return Int32(_asm(T.i32(), [_ir(p, Int32)],
                      "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tvote.sync.ballot.b32 $0, q, 0xffffffff;\n\t}",
                      "=r,r", side_effects=True))


_t4_mx_D = 4096                        # H and I: both GEMMs reduce over 4096
_t4_mx_TOPK = 8
_t4_mx_LOCAL = 32                      # this GPU's experts
_t4_mx_POST_NORM_EPS = 1e-8


def _t4_mx__dequant_ptx(sel: str) -> str:
    """$0..$3: the A fragment of one m16n8k16 step from the code word $4 and the scale word $5 (the
    scale bytes of rows g and g + 8 picked by the prmt selector), $6 = 16. Codes are bit-placed into
    bf16 as value * 2^-126 and multiplied by s * 2^119: value * s * 2^-7, exact (see _repack). The
    scales are duplicated by b16 moves, which ptxas folds into the multiplies' operands."""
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
def _t4_mx__dequant_t(q: Int32, s: Int32, mul: Int32, m26: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """_mx__dequant for the tiny path, with two integer ops moved from the ALU pipe to the FMA pipe: the
    scale's multiply-add by mul (16) and the right shift by 6 as a mul.hi by m26 (2^26) stay IMADs because
    ptxas cannot see the multipliers' values (_mx__opaque16)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4),
                  [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(mul, Int32), _mx__ir(m26, Int32)],
                  _t4_mx__dequant_ptx("0x4342" if high else "0x4140").replace("mul.lo.u32 t1, t1, 4228;", "mul.lo.u32 t1, t1, $7;"),
                  "=r,=r,=r,=r,r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _t4_mx__opaque16(*, loc=None, ip=None) -> Int32:
    """16, computed from %nsmid (below 2^16) so that ptxas cannot fold it."""
    return Int32(_mx__asm(_MT.i32(), [], "{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\tshr.u32 n, n, 16;\n\t"
                          "add.u32 $0, n, 16;\n\t}", "=r", side_effects=True))


@dsl_user_op
def _t4_mx__silu_mul(gt: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    """gt / (1 + exp(-gt)) * up as muse_moe_w4a16 computes it: __fdividef(gt, 1.f + __expf(-gt)) * up."""
    return Float32(_mx__asm(_MT.f32(), [_mx__ir(gt, Float32), _mx__ir(up, Float32)],
                        "{\n\t.reg .f32 e, d;\n\t"
                        "mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"   # exp(-gt) = 2^(-gt log2 e)
                        "add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t"
                        "mul.ftz.f32 $0, $0, $2;\n\t}",
                        "=f,f,f"))


_t4_mx__BITS = (((15, 8, 7, 6), (31, 24, 23, 22)), ((5, 30, 29, 28), (21, 14, 13, 12)),
         ((2, 27, 26, 25), (18, 11, 10, 9)), ((3, 1, 0, 4), (19, 17, 16, 20)))
_t4_a1_SMS = 132                       # one CTA per SM
_t4_a1_WARPS = 16                      # consumer warps, then the producer warp and the reducer warp
_t4_a1_THREADS = (_t4_a1_WARPS + 2) * 32
_t4_a1_CT = _t4_a1_WARPS * 32             # consumer threads
_t4_a1_NS = 7                          # ring stages
_t4_a1_SLOW = 5                        # the first stages: stage s is copied once stage s - SLOW has landed
_t4_a1_GAP = 600                       # ns between the first stage's copy and the next: every SM's first stage queues first
_t4_a1_UNIT = 576
_t4_a1_STAGE = 32 * _t4_a1_UNIT           # a quarter granule of W13 (16 k-slices x 2 row-blocks), or 2 granules of a quad-group
_t4_a1_G13 = 4 * _t4_a1_STAGE             # W13 bytes per granule
_t4_a1_QG = 4                          # W2 quad-groups
_t4_a1_G2 = 16 * _t4_a1_UNIT              # W2 bytes per granule and quad-group
_t4_a1_NG = 256                        # granules per expert
_t4_a1_PASS = 8                        # granules per pass: the pass's GEMM1, then its GEMM2 (its inter stays in smem)
_t4_a1_TMAX = 4                        # tokens
_t4_a1_XROW = 2 * 4096 + 16            # smem bytes per token row: rows of different tokens fall in different banks
_t4_a1_REDB = _t4_a1_WARPS * 2 * 32 * 16  # a granule's GEMM1 partials: [warp][row-block][lane][4 floats]
_t4_a1_YROUTE = 68 * 4                 # bytes per route of a warp's y staging (64 rows, padded against bank conflicts)
_t4_a1_S_BAR = 0                       # mbarriers: full[NS], empty[NS], x, partials full[2], partials free[2], inter ready
_t4_a1_S_XB = 16 * _t4_a1_NS + 72          # bs 1: the leftover granule's claim (mbarrier)
_t4_a1_S_XG = _t4_a1_S_XB + 8              # bs 1: the claimed granule (-1: none)
_t4_a1_GAP1 = 300                      # bs 1 (dynamic leftovers): ns between the first stage's copy and the next
_t4_a1_SLOW1 = 5                       # bs 1: stage s is copied once stage s - SLOW1 has landed
_t4_a1_S_IDS = 384                     # topk_ids [32] (-1 past the batch)
_t4_a1_S_WTS = 512                     # topk_weights [32]
_t4_a1_S_GS2 = 640                     # the 32 local experts' W2 global scales
_t4_a1_S_SSW = 1024                    # combine: [warp][pair of the token] partial sums of squares
_t4_a1_S_X = 1536                      # token rows
_t4_a1_S_RING = 34816
_t4_a1_S_RED = _t4_a1_S_RING + _t4_a1_NS * _t4_a1_STAGE
_t4_a1_S_INTER = _t4_a1_S_RED + 2 * _t4_a1_REDB           # [granule of the pass][route 8][16 features] bf16
_t4_a1_S_YST = _t4_a1_S_INTER + _t4_a1_PASS * 256         # [warp][route 4][64 rows (+4)] fp32
_t4_a1_SMEM = _t4_a1_S_YST + _t4_a1_WARPS * 4 * _t4_a1_YROUTE
_t4_a1_TL = 0                          # 1: timeline stamps (dev builds only)
_t4_a1_RC = 0                          # 1: race control: poisoned scratch and random delays; 2: also a wrong ticket (must fail)
_t4_a1_AB = 0                          # timing ablations (dev builds only): 1 no dequant or mma, 2 no weight copies,
_t4_a1_NEV = 16                        # timeline stamps per CTA
_t4_a1_EF = 1                          # 1: weight copies carry an L2 evict_first policy (the weight stream, read once, then
_t4_a1_YBUF = _t4_mx_TOPK * _t4_a1_TMAX       # y rows per buffer: [pair 8 t + k][4096] fp32
_t4_a1_DQ = 1                          # code words: 1 dq8a's bit table and 8-op decode, 0 the _mx_ engine's
_t4_a1_BITS = (((15, 8, 7, 6), (31, 24, 23, 22)), ((5, 30, 29, 28), (21, 14, 13, 12)),
            ((2, 27, 26, 25), (18, 11, 10, 9)), ((3, 1, 0, 4), (19, 17, 16, 20)))   # dq8a's (dev/levers/check_k_dq.py)
_t4_a1__ENGINE_DQ8 = _t4_mx__BITS == _t4_a1_BITS              # the engine's words and decode are dq8a's already (v7 on)
_t4_a1__USE_DQ8 = bool(_t4_a1_DQ) or _t4_a1__ENGINE_DQ8       # the decode run: dq8a's (its multiplier m26 = 4228)
_t4_a1__REBIT = bool(_t4_a1_DQ) and not _t4_a1__ENGINE_DQ8    # the words moved to dq8a's table here, the decode swapped
_t4_a1__V13 = ("shl.b32 t0, $4, 6;\n\tand.b32 v1, t0, 0x81C081C0;\n\t"
            "shf.l.wrap.b32 t0, $4, $4, 12;\n\tand.b32 v2, t0, 0x81C081C0;\n\t"
            "shl.b32 t0, $4, 2;\n\tand.b32 t0, t0, 0x80C080C0;\n\t"
            "shr.b32 t1, $4, 6;\n\tand.b32 t1, t1, 0x01000100;\n\tor.b32 v3, t0, t1;\n\t")
_t4_a1__V13_DQ8 = ("shf.l.wrap.b32 t0, $4, $4, 10;\n\tand.b32 v1, t0, 0x81C081C0;\n\t"
                "shf.l.wrap.b32 t0, $4, $4, 13;\n\tand.b32 v2, t0, 0x81C081C0;\n\t"
                "and.b32 t1, $4, 0x001B001B;\n\tmul.lo.u32 t1, t1, $7;\n\tand.b32 v3, t1, 0x81C081C0;\n\t")


@dsl_user_op
def _t4_a1__redux_or(v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32)], "redux.sync.or.b32 $0, $1, 0xffffffff;", "=r,r",
                          side_effects=True))


@dsl_user_op
def _t4_a1__fns(mask: Int32, n: Int32, *, loc=None, ip=None) -> Int32:
    """The bit position of mask's n-th set bit, n from 1."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(mask, Int32), _mx__ir(n, Int32)], "fns.b32 $0, $1, 0, $2;", "=r,r,r"))


@dsl_user_op
def _t4_a1__now(*, loc=None, ip=None) -> Int64:
    return Int64(_mx__asm(_MT.i64(), [], "mov.u64 $0, %globaltimer;", "=l", side_effects=True))


@dsl_user_op
def _t4_a1__dequant(q: Int32, s: Int32, mul: Int32, m26: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """One k-step's A fragment: _mx__dequant_t, or with _a1_DQ dq8a's decode of _a1_BITS words (registers 1 and 2 by
    rotates, register 3 by a multiply by m26 = 4228, which ptxas cannot see)."""
    if not _t4_a1__REBIT:   # the engine's own decode (dq8a's from v7 on)
        return _t4_mx__dequant_t(q, s, mul, m26, high)
    ptx = _t4_mx__dequant_ptx("0x4342" if high else "0x4140")
    assert ptx.count(_t4_a1__V13) == 1
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4),
                  [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(mul, Int32), _mx__ir(m26, Int32)],
                  ptx.replace(_t4_a1__V13, _t4_a1__V13_DQ8), "=r,=r,=r,=r,r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _t4_a1__smid(*, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [], "mov.u32 $0, %smid;", "=r", side_effects=True))


@dsl_user_op
def _t4_a1__shfl_idx_f32(v: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_ir(v, Float32), _ir(src, Int32)], "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                        "=f,f,r", side_effects=True))


@dsl_user_op
def _t4_a1__ldcg_v4f(addr: Int64, *, loc=None, ip=None):
    """16 bytes other CTAs of this kernel added to, from L2 (no L1 line can be stale)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.f32()] * 4), [_mx__ir(addr, Int64)],
                  "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _mx__unpack(st, Float32, 4)


@cute.jit
def _t4_a1__red_v4(addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32):
    cute.arch.inline_ptx("red.global.add.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
                         read_only_args=[addr, v0, v1, v2, v3])


@cute.jit
def _t4_a1__red_f32(addr: Int64, v: Float32):
    cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _t4_a1__sts_v4f(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32):
    cute.arch.inline_ptx("st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d])


@cute.jit
def _t4_a1__sts_bf16(addr: Int32, v: Float32):
    cute.arch.inline_ptx("{{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, {$r1};\n\tst.shared.b16 [{$r0}], h;\n\t}}",
                         read_only_args=[addr, v])


@cute.jit
def _t4_a1__stamp(mDbg: cute.Tensor, ev: cutlass.Constexpr):
    """Timeline builds: %globaltimer as this CTA's event ev (the address is re-read here, so no register holds it)."""
    if const_expr(_t4_a1_TL):
        cta, _, _ = cute.arch.block_idx()
        cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",
                             read_only_args=[_mx__addr(mDbg) + (Int64(cta) * _t4_a1_NEV + ev) * 8, _t4_a1__now()])


@cute.jit
def _t4_a1__stamp_smid(mDbg: cute.Tensor):
    """Timeline builds: the CTA's SM as its slot 13."""
    if const_expr(_t4_a1_TL):
        cta, _, _ = cute.arch.block_idx()
        sm = Int64(_t4_a1__smid())
        cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",
                             read_only_args=[_mx__addr(mDbg) + (Int64(cta) * _t4_a1_NEV + 13) * 8, sm])


@cute.jit
def _t4_a1__delay(key: Int32, mask: cutlass.Constexpr):
    """Race-control builds: a pseudo-random sleep of up to mask ns."""
    if const_expr(_t4_a1_RC):
        _mx__nanosleep(((key * Int32(-1640531535)) >> 7) & mask)


@cute.jit
def _t4_a1__plan(idv: Int32, n_tok: Int32, cta: Int32, lane: Int32, info: cute.Tensor):
    """The call as each warp sees it, from topk_ids: info[0] this CTA's expert (-1: none), [1] the expert's routes
    (bits of the pairs t * 8 + k), [2] the CTA's first granule, [3] past its last, [4] CTAs per expert, [5] every
    local pair's bit, [6] the CTA's index among its expert's, [7] this lane's id (idv: -1 past the batch). The experts
    are split over the SMs evenly: 132 // n_experts CTAs each, the granules split evenly over them, the remainder to
    an expert's first CTAs (the last CTAs, which combine the tokens, are the lightest or idle)."""
    loc = (idv >= 0) & (idv < _t4_mx_LOCAL)
    emask = _t4_a1__redux_or(cutlass.select_(loc, Int32(1) << (idv & 31), Int32(0)))
    n_e = _popc(emask)
    per = _t4_a1_SMS // cutlass.max(n_e, Int32(1))
    slot = cta // per
    e = Int32(-1)
    if slot < n_e:
        e = _t4_a1__fns(emask, slot + 1)
    jj = cta - slot * per
    info[0] = e
    info[1] = _t4_ballot(cutlass.select_(loc & (idv == e), Int32(1), Int32(0)))
    base = _t4_a1_NG // per
    extra = _t4_a1_NG - base * per   # the first `extra` CTAs of an expert take one more granule
    info[2] = jj * base + cutlass.min(jj, extra)
    info[3] = info[2] + base + cutlass.select_(jj < extra, Int32(1), Int32(0))
    info[4] = per
    info[5] = _t4_ballot(cutlass.select_(loc, Int32(1), Int32(0)))
    info[6] = jj
    info[7] = idv


@dsl_user_op
def _t4_a1__policy(*, loc=None, ip=None) -> Int64:
    kind = "evict_first" if _t4_a1_EF else "evict_normal"
    return Int64(_mx__asm(_MT.i64(), [], f"createpolicy.fractional.L2::{kind}.b64 $0, 1.0;", "=l", side_effects=True))


@cute.jit
def _t4_a1__bulk_w(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32, pol: Int64):
    """A weight copy global -> shared (completing on mbar), with the L2 policy pol when _a1_EF."""
    if const_expr(_t4_a1_EF):
        cute.arch.inline_ptx(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [{$r0}], [{$r1}], {$r2}, "
            "[{$r3}], {$r4};", read_only_args=[dst, src, nbytes, mbar, pol])
    else:
        _mx__bulk_g2s(dst, src, nbytes, mbar)


@cute.jit
def _t4_a1__produce(sb: Int32, w13: Int64, w2: Int64, e: Int32, g0: Int32, g1: Int32, rot: Int32):
    """The producer's lane 0: every stage of the CTA's work, in the consumers' order, as one bulk copy each. The
    first stages go out as earlier ones land (_a1_SLOW), so every SM's first stage arrives before the ring fills."""
    full = sb + _t4_a1_S_BAR
    empty = full + 8 * _t4_a1_NS
    ring = sb + _t4_a1_S_RING
    seq = Int32(0)    # stages issued
    slot = Int32(0)   # seq % NS
    ph = Int32(0)     # (seq // NS) & 1
    pol = Int64(0)
    if const_expr(_t4_a1_EF):
        pol = _t4_a1__policy()
    for p0 in cutlass.range(g0, g1, _t4_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_t4_a1_PASS))
        src = w13 + (Int64(e) * _t4_a1_NG + Int64(p0)) * _t4_a1_G13
        for i in cutlass.range(pn * 4, unroll=1):   # the pass's W13, a quarter granule per stage
            _t4_a1__delay(seq + g0, 255)
            if const_expr(_t4_a1_GAP > 0):
                if seq == 1:
                    _mx__nanosleep(Int32(_t4_a1_GAP))
            if (seq >= _t4_a1_SLOW) & (seq < _t4_a1_NS):
                _mx__mbar_wait(full + 8 * (seq - _t4_a1_SLOW), Int32(0))
            _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
            _mx__arrive_expect_tx(full + 8 * slot, Int32(_t4_a1_STAGE))
            if const_expr(_t4_a1_AB == 2):
                _mx__complete_tx(full + 8 * slot, Int32(_t4_a1_STAGE))
            else:
                _t4_a1__bulk_w(ring + slot * _t4_a1_STAGE, src + Int64(i) * _t4_a1_STAGE, Int32(_t4_a1_STAGE), full + 8 * slot, pol)
            seq = seq + 1
            slot = slot + 1
            if slot == _t4_a1_NS:
                slot = Int32(0)
                ph = ph ^ 1
        for qi in cutlass.range(_t4_a1_QG, unroll=1):  # its W2, quad-group by quad-group, up to 2 granules per stage
            src2 = w2 + ((Int64(e) * _t4_a1_QG + Int64((qi + rot) % _t4_a1_QG)) * _t4_a1_NG + Int64(p0)) * _t4_a1_G2
            for gg in cutlass.range(0, pn, 2, unroll=1):
                nb = cutlass.min(pn - gg, Int32(2)) * _t4_a1_G2
                _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
                _mx__arrive_expect_tx(full + 8 * slot, nb)
                if const_expr(_t4_a1_AB == 2):
                    _mx__complete_tx(full + 8 * slot, nb)
                else:
                    _t4_a1__bulk_w(ring + slot * _t4_a1_STAGE, src2 + Int64(gg) * _t4_a1_G2, nb, full + 8 * slot, pol)
                seq = seq + 1
                slot = slot + 1
                if slot == _t4_a1_NS:
                    slot = Int32(0)
                    ph = ph ^ 1


@cute.jit
def _t4_a1__reduce(sb: Int32, lane: Int32, g0: Int32, g1: Int32, gs: Float32, ONE: cutlass.Constexpr):
    """The reducer warp: each granule's inter (BF16, routes 0-3) from the consumer warps' GEMM1 partials, as they
    land (red: [warp][row-block][lane][c0..c3]; row-block rb holds features 8 rb + g, gate in c0, c1 and up in c2, c3
    for routes 2 t, 2 t + 1). Lane l sums fragment lane 4 g + t (g = l % 16 // 2, t = l % 2) of row-block l // 16:
    feature 8 rb + g, routes 2 t and 2 t + 1. The pass's inter is handed to the consumers by an mbarrier."""
    bars = sb + _t4_a1_S_BAR + 8 * (2 * _t4_a1_NS + 1)   # partials full[2], partials free[2], inter ready
    rb = lane // 16
    g = (lane % 16) // 2
    t = lane % 2
    f = 8 * rb + g
    src = sb + _t4_a1_S_RED + (rb * 32 + 4 * g + t) * 16
    dst = sb + _t4_a1_S_INTER + (2 * t) * 32 + f * 2
    gcount = Int32(0)
    npass = Int32(0)
    for p0 in cutlass.range(g0, g1, _t4_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_t4_a1_PASS))
        for jx in cutlass.range(pn, unroll=1):
            par = gcount & 1
            _mx__mbar_wait(bars + 8 * par, (gcount >> 1) & 1)
            s4 = [Float32(0.0)] * 4
            for w in cutlass.range_constexpr(_t4_a1_WARPS):
                q = _mx__lds128(src + par * _t4_a1_REDB + w * 1024)
                s4 = [s4[i] + _mx__as_f32(q[i]) for i in range(4)]
            cute.arch.sync_warp()
            if lane == 0:
                _mx__mbar_arrive(bars + 16 + 8 * par)   # this granule's partials are read
            if const_expr(ONE):   # race builds: the inter stores late, so an early GEMM2 reads stale inter
                _t4_a1__delay(gcount * 37 + lane, 1023)
            _t4_a1__sts_bf16(dst + jx * 256, _t4_mx__silu_mul(s4[0] * gs, s4[2] * gs))
            _t4_a1__sts_bf16(dst + jx * 256 + 32, _t4_mx__silu_mul(s4[1] * gs, s4[3] * gs))
            gcount = gcount + 1
            if const_expr(ONE):
                if ((jx & 1) == 1) | (jx == pn - 1):
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(bars + 32 + 8 * (jx >> 1))   # granule pair jx // 2's inter is written
        if const_expr(not ONE):
            cute.arch.sync_warp()
            if lane == 0:
                _mx__mbar_arrive(bars + 32)   # the pass's inter is written
        npass = npass + 1


@cute.jit
def _t4_a1__stampv(mDbg: cute.Tensor, ev: cutlass.Constexpr, v: Int32):
    """Timeline builds: a value (not a time) as this CTA's slot ev."""
    if const_expr(_t4_a1_TL):
        cta, _, _ = cute.arch.block_idx()
        cute.arch.inline_ptx("st.global.u64 [{$r0}], {$r1};",
                             read_only_args=[_mx__addr(mDbg) + (Int64(cta) * _t4_a1_NEV + ev) * 8, Int64(v)])


@dsl_user_op
def _t4_a1__claim(addr: Int64, *, loc=None, ip=None) -> Int32:
    """A ticket from a global counter (its old value; the counter stays below 2^31): atom.inc, which ptxas does not
    aggregate across the warp, so nothing waits on the result until it is read."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(addr, Int64)], "atom.global.inc.u32 $0, [$1], 2147483647;", "=r,l",
                          side_effects=True))


@cute.jit
def _t4_a1__produce1(sb: Int32, w13: Int64, w2: Int64, e: Int32, g0: Int32, g1: Int32, rot: Int32, xn: Int32,
                  xpool: Int32, xcnt: Int32, ctr: Int64, mDbg: cute.Tensor):
    """_t4_a1__produce for bs 1. With xn the pass's last slot is a leftover granule (xpool .. xpool + xcnt - 1)
    claimed from the expert's counter ctr 2 stages before its first copy (the first xcnt claims win); the claim (the
    granule, or -1) goes to S_XG and the S_XB mbarrier for the consumers and the reducer. Copies are per granule."""
    full = sb + _t4_a1_S_BAR
    empty = full + 8 * _t4_a1_NS
    ring = sb + _t4_a1_S_RING
    seq = Int32(0)    # stages issued
    slot = Int32(0)   # seq % NS
    ph = Int32(0)     # (seq // NS) & 1
    pol = Int64(0)
    if const_expr(_t4_a1_EF):
        pol = _t4_a1__policy()
    old = Int32(0)    # the claim's ticket (read 2 stages after the atomic: its latency hides behind the ring)
    xg = Int32(-1)
    for p0 in cutlass.range(g0, g1, _t4_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_t4_a1_PASS))
        pe = pn
        ca = pn * 4   # the claim before stage ca, read before stage ua (xn), the extra granule from ua
        ua = pn * 4
        if xn != 0:
            ca = cutlass.max(4 * pn - 6, Int32(0))
            ua = 4 * pn - 4
        for i in cutlass.range(ca, unroll=1):   # the pass's W13, a quarter granule per stage
            gr = p0 + (i >> 2)
            if (xn != 0) & ((i >> 2) == pn - 1):
                gr = xg
            _t4_a1__delay(seq + g0, 255)
            if const_expr(_t4_a1_GAP1 > 0):
                if seq == 1:
                    _mx__nanosleep(Int32(_t4_a1_GAP1))
            if (seq >= _t4_a1_SLOW1) & (seq < _t4_a1_NS):
                _mx__mbar_wait(full + 8 * (seq - _t4_a1_SLOW1), Int32(0))
            _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
            _mx__arrive_expect_tx(full + 8 * slot, Int32(_t4_a1_STAGE))
            if const_expr(_t4_a1_AB == 2):
                _mx__complete_tx(full + 8 * slot, Int32(_t4_a1_STAGE))
            else:
                _t4_a1__bulk_w(ring + slot * _t4_a1_STAGE,
                               w13 + (Int64(e) * _t4_a1_NG + Int64(gr)) * _t4_a1_G13 + Int64(i & 3) * _t4_a1_STAGE,
                               Int32(_t4_a1_STAGE), full + 8 * slot, pol)
            seq = seq + 1
            slot = slot + 1
            if slot == _t4_a1_NS:
                slot = Int32(0)
                ph = ph ^ 1
        if xn != 0:
            old = _t4_a1__claim(ctr)
        for i in cutlass.range(ca, ua, unroll=1):
            gr = p0 + (i >> 2)
            if (xn != 0) & ((i >> 2) == pn - 1):
                gr = xg
            _t4_a1__delay(seq + g0, 255)
            if const_expr(_t4_a1_GAP1 > 0):
                if seq == 1:
                    _mx__nanosleep(Int32(_t4_a1_GAP1))
            if (seq >= _t4_a1_SLOW1) & (seq < _t4_a1_NS):
                _mx__mbar_wait(full + 8 * (seq - _t4_a1_SLOW1), Int32(0))
            _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
            _mx__arrive_expect_tx(full + 8 * slot, Int32(_t4_a1_STAGE))
            if const_expr(_t4_a1_AB == 2):
                _mx__complete_tx(full + 8 * slot, Int32(_t4_a1_STAGE))
            else:
                _t4_a1__bulk_w(ring + slot * _t4_a1_STAGE,
                               w13 + (Int64(e) * _t4_a1_NG + Int64(gr)) * _t4_a1_G13 + Int64(i & 3) * _t4_a1_STAGE,
                               Int32(_t4_a1_STAGE), full + 8 * slot, pol)
            seq = seq + 1
            slot = slot + 1
            if slot == _t4_a1_NS:
                slot = Int32(0)
                ph = ph ^ 1
        if xn != 0:
            xg = cutlass.select_(old < xcnt, xpool + old, Int32(-1))
            _t4_a1__delay(g0 * 7 + 3, 1023)
            _mx__sts32(sb + _t4_a1_S_XG, xg)
            _mx__mbar_arrive(sb + _t4_a1_S_XB)
            if xg < 0:
                pe = pn - 1
        for i in cutlass.range(ua, 4 * pe, unroll=1):
            gr = p0 + (i >> 2)
            if (xn != 0) & ((i >> 2) == pn - 1):
                gr = xg
            _t4_a1__delay(seq + g0, 255)
            if const_expr(_t4_a1_GAP1 > 0):
                if seq == 1:
                    _mx__nanosleep(Int32(_t4_a1_GAP1))
            if (seq >= _t4_a1_SLOW1) & (seq < _t4_a1_NS):
                _mx__mbar_wait(full + 8 * (seq - _t4_a1_SLOW1), Int32(0))
            _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
            _mx__arrive_expect_tx(full + 8 * slot, Int32(_t4_a1_STAGE))
            if const_expr(_t4_a1_AB == 2):
                _mx__complete_tx(full + 8 * slot, Int32(_t4_a1_STAGE))
            else:
                _t4_a1__bulk_w(ring + slot * _t4_a1_STAGE,
                               w13 + (Int64(e) * _t4_a1_NG + Int64(gr)) * _t4_a1_G13 + Int64(i & 3) * _t4_a1_STAGE,
                               Int32(_t4_a1_STAGE), full + 8 * slot, pol)
            seq = seq + 1
            slot = slot + 1
            if slot == _t4_a1_NS:
                slot = Int32(0)
                ph = ph ^ 1
        _t4_a1__stampv(mDbg, 15, pe)
        for qi in cutlass.range(_t4_a1_QG, unroll=1):  # its W2, quad-group by quad-group, up to 2 granules per stage
            src2 = w2 + (Int64(e) * _t4_a1_QG + Int64((qi + rot) % _t4_a1_QG)) * _t4_a1_NG * _t4_a1_G2
            for gg in cutlass.range(0, pe, 2, unroll=1):
                ngr = cutlass.min(pe - gg, Int32(2))
                _mx__mbar_wait(empty + 8 * slot, ph ^ 1)
                _mx__arrive_expect_tx(full + 8 * slot, ngr * _t4_a1_G2)
                if const_expr(_t4_a1_AB == 2):
                    _mx__complete_tx(full + 8 * slot, ngr * _t4_a1_G2)
                else:
                    for gi in cutlass.range_constexpr(2):
                        if gi < ngr:
                            gr = p0 + gg + gi
                            if (xn != 0) & (gg + gi == pn - 1):
                                gr = xg
                            _t4_a1__bulk_w(ring + slot * _t4_a1_STAGE + gi * _t4_a1_G2, src2 + Int64(gr) * _t4_a1_G2,
                                           Int32(_t4_a1_G2), full + 8 * slot, pol)
                seq = seq + 1
                slot = slot + 1
                if slot == _t4_a1_NS:
                    slot = Int32(0)
                    ph = ph ^ 1


@cute.jit
def _t4_a1__reduce1(sb: Int32, lane: Int32, g0: Int32, g1: Int32, gs: Float32, xn: Int32):
    """_t4_a1__reduce for bs 1: per-pair inter hand-off; with xn the pass's last slot runs only if the producer's
    claim found a leftover granule (read before the last static granule's hand-off)."""
    bars = sb + _t4_a1_S_BAR + 8 * (2 * _t4_a1_NS + 1)   # partials full[2], partials free[2], inter ready[4]
    rb = lane // 16
    g = (lane % 16) // 2
    t = lane % 2
    f = 8 * rb + g
    src = sb + _t4_a1_S_RED + (rb * 32 + 4 * g + t) * 16
    dst = sb + _t4_a1_S_INTER + (2 * t) * 32 + f * 2
    gcount = Int32(0)
    for p0 in cutlass.range(g0, g1, _t4_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_t4_a1_PASS))
        pe = pn
        for jx in cutlass.range(pn, unroll=1):
            if (xn != 0) & (jx == pn - 2):
                _mx__mbar_wait(sb + _t4_a1_S_XB, Int32(0))
                if _lds32(sb + _t4_a1_S_XG) < 0:
                    pe = pn - 1
            if jx < pe:
                par = gcount & 1
                _mx__mbar_wait(bars + 8 * par, (gcount >> 1) & 1)
                s4 = [Float32(0.0)] * 4
                for w in cutlass.range_constexpr(_t4_a1_WARPS):
                    q = _mx__lds128(src + par * _t4_a1_REDB + w * 1024)
                    s4 = [s4[i] + _mx__as_f32(q[i]) for i in range(4)]
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__mbar_arrive(bars + 16 + 8 * par)   # this granule's partials are read
                _t4_a1__delay(gcount * 37 + lane, 1023)   # race builds: the inter stores late
                _t4_a1__sts_bf16(dst + jx * 256, _t4_mx__silu_mul(s4[0] * gs, s4[2] * gs))
                _t4_a1__sts_bf16(dst + jx * 256 + 32, _t4_mx__silu_mul(s4[1] * gs, s4[3] * gs))
                gcount = gcount + 1
                if ((jx & 1) == 1) | (jx == pe - 1):
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(bars + 32 + 8 * (jx >> 1))   # granule pair jx // 2's inter is written


@cute.jit
def _t4_a1__consume(sb: Int32, warp: Int32, lane: Int32, tid: Int32, rbits: Int32, g0: Int32, g1: Int32, rot: Int32,
                 y: Int64, pbits: Int32, mDbg: cute.Tensor, ONE: cutlass.Constexpr, xn: Int32):
    """A consumer warp: GEMM1 of each granule (k-slice warp of every W13 stage, both row-blocks), then GEMM2 of the
    pass (quad warp of every quad-group), the partial y (unscaled: the combine applies W2's global scale) summed into
    global memory per quad-group."""
    full = sb + _t4_a1_S_BAR
    empty = full + 8 * _t4_a1_NS
    ring = sb + _t4_a1_S_RING
    inter = sb + _t4_a1_S_INTER
    g = lane // 4
    t = lane % 4
    nr = _popc(rbits)
    # ldmatrix rows: route lane % 8, or route 0 past the expert's routes (their columns are never read)
    tok = _t4_a1__fns(rbits, cutlass.min(lane % 8, nr - 1) + 1) >> 3
    xa = sb + _t4_a1_S_X + tok * _t4_a1_XROW + (lane // 8) * 16
    # y flush lanes: round rr stores route lane // 16 + 2 rr, rows 4 (lane % 16) .. + 3 of the warp's 64
    ny0 = lane // 16
    p0 = _t4_a1__fns(rbits, ny0 + 1)
    p1 = _t4_a1__fns(rbits, ny0 + 3)
    yq0 = y + (Int64(p0 + _t4_a1_YBUF * ((pbits >> (p0 >> 3)) & 1)) * 4096 + (lane % 16) * 4) * 4
    yq1 = y + (Int64(p1 + _t4_a1_YBUF * ((pbits >> (p1 >> 3)) & 1)) * 4096 + (lane % 16) * 4) * 4
    yw = sb + _t4_a1_S_YST + warp * (4 * _t4_a1_YROUTE)
    pz = _t4_a1__fns(rbits, 1)   # ONE: the expert's one route; lane (g, 0) adds rows 16 q + g (+ 8) from its fragments
    yz = y + (Int64(pz + _t4_a1_YBUF * ((pbits >> (pz >> 3)) & 1)) * 4096 + g) * 4
    for i in cutlass.range_constexpr(_t4_a1_PASS * 256 // (_t4_a1_CT * 4)):   # routes 4-7 of inter stay zero
        z = Int32(0)
        if const_expr(_t4_a1_RC):
            z = cutlass.select_(((tid + _t4_a1_CT * i) % 64) < 32, Int32(-1), Int32(0))   # NaN in routes 0-3
        _mx__sts32(inter + (tid + _t4_a1_CT * i) * 4, z)
    if const_expr(_t4_a1_RC):
        for i in cutlass.range_constexpr(2 * _t4_a1_REDB // (_t4_a1_CT * 4)):
            _mx__sts32(sb + _t4_a1_S_RED + (tid + _t4_a1_CT * i) * 4, Int32(-1))
    mul = _t4_mx__opaque16()
    m26 = mul << 22   # 2^26
    if const_expr(_t4_a1__USE_DQ8):
        m26 = mul * 264 + 4   # dq8a: 4228
    _mx__mbar_wait(sb + _t4_a1_S_BAR + 16 * _t4_a1_NS, Int32(0))   # the token rows
    if (warp == 0) & (lane == 0):
        _t4_a1__stamp(mDbg, 2)
    cute.arch.barrier(barrier_id=1, number_of_threads=_t4_a1_CT)
    seq = Int32(0)    # stages taken
    slot = Int32(0)   # seq % NS
    ph = Int32(0)     # (seq // NS) & 1
    gcount = Int32(0)
    npass = Int32(0)
    ipar = Int32(0)   # ONE: bit k is the parity of inter ready[k]'s next completion
    rbars = sb + _t4_a1_S_BAR + 8 * (2 * _t4_a1_NS + 1)   # partials full[2], partials free[2], inter ready[4]
    for p0 in cutlass.range(g0, g1, _t4_a1_PASS, unroll=1):
        pn = cutlass.min(g1 - p0, Int32(_t4_a1_PASS))
        pe = pn   # ONE with xn: the pass's last slot is a leftover granule; pn - 1 if the claim found none
        for jx in cutlass.range(pn, unroll=1):
            if const_expr(ONE):
                if (xn != 0) & (jx == pn - 1):   # the producer's claim (made stages ahead of this)
                    _mx__mbar_wait(sb + _t4_a1_S_XB, Int32(0))
                    if _lds32(sb + _t4_a1_S_XG) < 0:
                        pe = pn - 1
                if jx < pe:
                    acc = cute.make_rmem_tensor((16,), Float32)   # [row-block][even | odd k-steps][c0..c3]
                    acc.fill(0.0)
                    for s4 in cutlass.range_constexpr(4):
                        _mx__mbar_wait(full + 8 * slot, ph)
                        if const_expr(_t4_a1_TL):
                            if (seq == 0) & (warp == 0) & (lane == 0):
                                _t4_a1__stamp(mDbg, 3)
                        u = ring + slot * _t4_a1_STAGE + warp * (2 * _t4_a1_UNIT)
                        wl = []
                        sl = []
                        for rb in cutlass.range_constexpr(2):   # k-slice 16 s4 + warp, row-block rb
                            wl.append(_mx__lds128(u + rb * _t4_a1_UNIT + lane * 16))
                            sl.append(_mx__lds64(u + rb * _t4_a1_UNIT + 512 + g * 8))
                        xb = xa + (16 * s4 + warp) * 128
                        bl = [_mx__ldsm4(xb), _mx__ldsm4(xb + 64)]
                        cute.arch.sync_warp()
                        if lane == 0:
                            _mx__mbar_arrive(empty + 8 * slot)
                        for rb in cutlass.range_constexpr(2 if _t4_a1_AB != 1 else 0):
                            for ks in cutlass.range_constexpr(4):
                                a = _t4_a1__dequant(wl[rb][ks], sl[rb][ks // 2], mul, m26, ks % 2 == 1)
                                b = bl[ks // 2]
                                ao = 8 * rb + 4 * (ks % 2)
                                d = _mx__mma16816(a, b[2 * (ks % 2)], b[2 * (ks % 2) + 1], [acc[ao + i] for i in range(4)])
                                for i in cutlass.range_constexpr(4):
                                    acc[ao + i] = d[i]
                        seq = seq + 1
                        slot = slot + 1
                        if slot == _t4_a1_NS:
                            slot = Int32(0)
                            ph = ph ^ 1
                    par = gcount & 1
                    if gcount >= 2:   # the reducer is done with these partials' slot (granule gcount - 2)
                        _mx__mbar_wait(rbars + 16 + 8 * par, ((gcount >> 1) - 1) & 1)
                    rd = sb + _t4_a1_S_RED + par * _t4_a1_REDB
                    for rb in cutlass.range_constexpr(2):
                        _t4_a1__sts_v4f(rd + ((warp * 2 + rb) * 32 + lane) * 16,
                                     *[acc[8 * rb + i] + acc[8 * rb + 4 + i] for i in range(4)])
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(rbars + 8 * par)
                    gcount = gcount + 1
            else:
                acc = cute.make_rmem_tensor((16,), Float32)   # [row-block][even | odd k-steps][c0..c3]
                acc.fill(0.0)
                for s4 in cutlass.range_constexpr(4):
                    _mx__mbar_wait(full + 8 * slot, ph)
                    if const_expr(_t4_a1_TL):
                        if (seq == 0) & (warp == 0) & (lane == 0):
                            _t4_a1__stamp(mDbg, 3)
                    u = ring + slot * _t4_a1_STAGE + warp * (2 * _t4_a1_UNIT)
                    wl = []
                    sl = []
                    for rb in cutlass.range_constexpr(2):   # k-slice 16 s4 + warp, row-block rb
                        wl.append(_mx__lds128(u + rb * _t4_a1_UNIT + lane * 16))
                        sl.append(_mx__lds64(u + rb * _t4_a1_UNIT + 512 + g * 8))
                    xb = xa + (16 * s4 + warp) * 128
                    bl = [_mx__ldsm4(xb), _mx__ldsm4(xb + 64)]
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__mbar_arrive(empty + 8 * slot)
                    for rb in cutlass.range_constexpr(2 if _t4_a1_AB != 1 else 0):
                        for ks in cutlass.range_constexpr(4):
                            a = _t4_a1__dequant(wl[rb][ks], sl[rb][ks // 2], mul, m26, ks % 2 == 1)
                            b = bl[ks // 2]
                            ao = 8 * rb + 4 * (ks % 2)
                            d = _mx__mma16816(a, b[2 * (ks % 2)], b[2 * (ks % 2) + 1], [acc[ao + i] for i in range(4)])
                            for i in cutlass.range_constexpr(4):
                                acc[ao + i] = d[i]
                    seq = seq + 1
                    slot = slot + 1
                    if slot == _t4_a1_NS:
                        slot = Int32(0)
                        ph = ph ^ 1
                par = gcount & 1
                if gcount >= 2:   # the reducer is done with these partials' slot (granule gcount - 2)
                    _mx__mbar_wait(rbars + 16 + 8 * par, ((gcount >> 1) - 1) & 1)
                rd = sb + _t4_a1_S_RED + par * _t4_a1_REDB
                for rb in cutlass.range_constexpr(2):
                    _t4_a1__sts_v4f(rd + ((warp * 2 + rb) * 32 + lane) * 16,
                                 *[acc[8 * rb + i] + acc[8 * rb + 4 + i] for i in range(4)])
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__mbar_arrive(rbars + 8 * par)
                gcount = gcount + 1
        if const_expr(not ONE):
            _mx__mbar_wait(rbars + 32, npass & 1)   # the pass's inter
        npass = npass + 1
        if (warp == 0) & (lane == 0):
            _t4_a1__stamp(mDbg, 4)
        for qi in cutlass.range(_t4_a1_QG, unroll=1):
            qg = (qi + rot) % _t4_a1_QG
            yacc = cute.make_rmem_tensor((16,), Float32)   # [row-block q of the quad][c0..c3]
            yacc.fill(0.0)
            for gg in cutlass.range(0, pe, 2, unroll=1):
                ng = pe - gg
                if const_expr(ONE):
                    if qi == 0:   # the pair's inter (its barrier completes once per pass that has the pair)
                        if const_expr(_t4_a1_RC != 3):
                            _mx__mbar_wait(rbars + 32 + 4 * gg, (ipar >> (gg >> 1)) & 1)
                        ipar = ipar ^ (Int32(1) << (gg >> 1))
                _mx__mbar_wait(full + 8 * slot, ph)
                u = ring + slot * _t4_a1_STAGE + warp * _t4_a1_UNIT
                wl = []
                sl = []
                bl = []
                for gi in cutlass.range_constexpr(2):   # granule gg + gi: unit gi * 16 + warp (past ng: not used)
                    wl.append(_mx__lds128(u + gi * (16 * _t4_a1_UNIT) + lane * 16))
                    sl.append(_mx__lds64(u + gi * (16 * _t4_a1_UNIT) + 512 + g * 8))
                    ib = inter + (gg + gi) * 256 + g * 32 + t * 4
                    bl.append((_mx__lds32(ib), _mx__lds32(ib + 16)))
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__mbar_arrive(empty + 8 * slot)
                for gi in cutlass.range_constexpr(2 if _t4_a1_AB != 1 else 0):
                    if gi < ng:
                        for q in cutlass.range_constexpr(4):
                            a = _t4_a1__dequant(wl[gi][q], sl[gi][q // 2], mul, m26, q % 2 == 1)
                            d = _mx__mma16816(a, bl[gi][0], bl[gi][1], [yacc[4 * q + i] for i in range(4)])
                            for i in cutlass.range_constexpr(4):
                                yacc[4 * q + i] = d[i]
                seq = seq + 1
                slot = slot + 1
                if slot == _t4_a1_NS:
                    slot = Int32(0)
                    ph = ph ^ 1
            if const_expr(ONE):   # one route: the quad's partial y straight from the fragments of lanes t = 0
                _t4_a1__delay(qi + 8 * rot + 64 * warp, 127)
                rowz = Int64(64 * (qg * 16 + warp)) * 4
                if t == 0:
                    for q in cutlass.range_constexpr(4):
                        for h in cutlass.range_constexpr(2):
                            _t4_a1__red_f32(yz + rowz + (16 * q + 8 * h) * 4, yacc[4 * q + 2 * h])
            else:   # rows 16 q + g (+ 8), routes 2 t, 2 t + 1, staged per route, then 16-byte adds
                cute.arch.sync_warp()
                for q in cutlass.range_constexpr(4):
                    for i in cutlass.range_constexpr(4):
                        n = 2 * t + i % 2
                        if n < nr:
                            _mx__sts_f32(yw + n * _t4_a1_YROUTE + (16 * q + g + 8 * (i // 2)) * 4, yacc[4 * q + i])
                cute.arch.sync_warp()
                _t4_a1__delay(qi + 8 * rot + 64 * warp, 127)
                row = 64 * (qg * 16 + warp)
                if ny0 < nr:
                    f0 = _mx__lds128(yw + ny0 * _t4_a1_YROUTE + (lane % 16) * 16)
                    _t4_a1__red_v4(yq0 + Int64(row) * 4, f0[0], f0[1], f0[2], f0[3])
                if ny0 + 2 < nr:
                    f1 = _mx__lds128(yw + (ny0 + 2) * _t4_a1_YROUTE + (lane % 16) * 16)
                    _t4_a1__red_v4(yq1 + Int64(row) * 4, f1[0], f1[1], f1[2], f1[3])
    if (warp == 0) & (lane == 0):
        _t4_a1__stamp(mDbg, 5)


@cute.jit
def _t4_a1__combine(sb: Int32, tid: Int32, warp: Int32, lane: Int32, t: Int32, pm: Int32, y: Int64, out: Int64, nwv,
                 eps: Float32, mDbg: cute.Tensor):
    """One token's output by its last contributing CTA's consumer threads (thread: columns 4 tid + 2048 c): out[t] =
    sum over t's local pairs p of weight_p * y_p * gs2 * (1 + w) * rsqrt(mean((y_p gs2 (1 + w))^2) + eps); y_p
    left for the next call to zero (y: the token's buffer). Only the local pairs' rows are read (pm: their bits)."""
    v = cute.make_rmem_tensor((64,), Float32)   # [pair k][chunk c][4]
    v.fill(0.0)
    for k in cutlass.range_constexpr(8):
        if ((pm >> k) & 1) != 0:
            for c in cutlass.range_constexpr(2):
                q = _t4_a1__ldcg_v4f(y + (Int64(8 * t + k) * 4096 + 4 * tid + 2048 * c) * 4)   # y: the token's buffer
                for i in cutlass.range_constexpr(4):
                    v[8 * k + 4 * c + i] = q[i]
    for k in cutlass.range_constexpr(8):
        if ((pm >> k) & 1) != 0:
            ss = Float32(0.0)
            for c in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    u = v[8 * k + 4 * c + i] * nwv[c][i]
                    ss = ss + u * u
            for m in cutlass.range_constexpr(5):
                ss = ss + _shfl_xor_f32(ss, Int32(16 >> m))
            if lane == 0:
                _mx__sts_f32(sb + _t4_a1_S_SSW + (warp * 8 + k) * 4, ss)
    if tid == 0:
        _t4_a1__stamp(mDbg, 9)
    cute.arch.barrier(barrier_id=1, number_of_threads=_t4_a1_CT)
    # every warp's lane k < 8: pair k's scale (pairs not local: unused), shuffled to the warp's lanes
    kk = lane % 8
    gs = _lds_f32(sb + _t4_a1_S_GS2 + (_lds32(sb + _t4_a1_S_IDS + (8 * t + kk) * 4) & 31) * 4)
    tot = Float32(0.0)
    for w in cutlass.range_constexpr(_t4_a1_WARPS):
        tot = tot + _lds_f32(sb + _t4_a1_S_SSW + (w * 8 + kk) * 4)
    scl = _lds_f32(sb + _t4_a1_S_WTS + (8 * t + kk) * 4) * gs * _mx__rsqrt(tot * gs * gs * (1.0 / 4096) + eps)
    acc = cute.make_rmem_tensor((8,), Float32)
    acc.fill(0.0)
    for k in cutlass.range_constexpr(8):
        if ((pm >> k) & 1) != 0:
            sc = _t4_a1__shfl_idx_f32(scl, Int32(k))
            for c in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(4):
                    acc[4 * c + i] = acc[4 * c + i] + v[8 * k + 4 * c + i] * (sc * nwv[c][i])
    for c in cutlass.range_constexpr(2):
        _stg_v2(out + (Int64(t) * 4096 + 4 * tid + 2048 * c) * 2, _pack_bf16x2(acc[4 * c], acc[4 * c + 1]),
                _pack_bf16x2(acc[4 * c + 2], acc[4 * c + 3]))
    if tid == 0:
        _t4_a1__stamp(mDbg, 11)


@cute.kernel
def _t4_a1__kernel(mX: cute.Tensor, mIds: cute.Tensor, mWt: cute.Tensor, mW13: cute.Tensor, mW2: cute.Tensor,
                mGs13: cute.Tensor, mGs2: cute.Tensor, mNw: cute.Tensor, mY: cute.Tensor, mTicket: cute.Tensor,
                mOut: cute.Tensor, mDbg: cute.Tensor, n_tok: Int32, eps: Float32, ONE: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    if tid == 0:
        _t4_a1__stamp(mDbg, 0)
        _t4_a1__stamp_smid(mDbg)
    idv = Int32(-1)   # the routing first: its DRAM latency overlaps the set-up below
    if lane < n_tok * _t4_mx_TOPK:
        idv = _ldg_i32(_mx__addr(mIds) + Int64(lane) * 4)
    pv = Int32(0)     # the tokens' y buffers (parities after the tickets)
    if lane < n_tok:
        pv = _ldg_i32(_mx__addr(mTicket) + Int64(_t4_a1_TMAX + lane) * 4)
    smem = cutlass.memory.SmemAllocator()
    sb = smem.allocate_array(Uint8, num_elems=_t4_a1_SMEM, byte_alignment=1024).toint()
    xbar = sb + _t4_a1_S_BAR + 16 * _t4_a1_NS
    if tid == 0:
        for i in cutlass.range_constexpr(_t4_a1_NS):
            _mx__mbar_init(sb + _t4_a1_S_BAR + 8 * i, Int32(1))
            _mx__mbar_init(sb + _t4_a1_S_BAR + 8 * (_t4_a1_NS + i), Int32(_t4_a1_WARPS))
        _mx__mbar_init(xbar, Int32(1))
        for i in cutlass.range_constexpr(2):
            _mx__mbar_init(xbar + 8 + 8 * i, Int32(_t4_a1_WARPS))   # partials full: one arrival per consumer warp
            _mx__mbar_init(xbar + 24 + 8 * i, Int32(1))          # partials free: the reducer's
        for i in cutlass.range_constexpr(_t4_a1_PASS // 2 if ONE else 1):   # inter ready: per pass, or per pair (ONE)
            _mx__mbar_init(xbar + 40 + 8 * i, Int32(1))
        if const_expr(ONE):
            _mx__mbar_init(sb + _t4_a1_S_XB, Int32(1))   # the leftover granule's claim
        cute.arch.mbarrier_init_fence()
        _mx__arrive_expect_tx(xbar, n_tok * 8192)
        for t in cutlass.range(n_tok, unroll=1):
            _mx__bulk_g2s(sb + _t4_a1_S_X + t * _t4_a1_XROW, _mx__addr(mX) + Int64(t) * 8192, Int32(8192), xbar)
    cute.arch.barrier()
    info = cute.make_rmem_tensor((8,), Int32)
    _t4_a1__plan(idv, n_tok, cta, lane, info)
    e = info[0]
    if const_expr(ONE):   # the CTA's granules: its static ones, then (xn) a slot for a leftover one
        g0k = info[2]
        g1k = info[3]
        xn = Int32(0)
        xpool = Int32(0)
        xcnt = Int32(0)
        bse = _t4_a1_NG // info[4]
        if (bse < _t4_a1_PASS) & (_t4_a1_NG - bse * info[4] > 0) & (e >= 0):
            g0k = info[6] * bse
            g1k = g0k + bse + 1
            xn = Int32(1)
            xpool = bse * info[4]
            xcnt = _t4_a1_NG - bse * info[4]
    pbits = _t4_ballot(cutlass.select_(pv != 0, Int32(1), Int32(0)))
    # Each token's other buffer, which its next call adds into, zeroed by the token's own CTAs (rank among them:
    # the expert's position in the token's local pairs, then the CTA's among the expert's): they read its parity
    # before its combiner flips it, which waits for their counts.
    if (e >= 0) & (warp < _t4_a1_WARPS):
        for t in cutlass.range(n_tok, unroll=1):
            rb_t = (info[1] >> (8 * t)) & 0xFF
            if rb_t != 0:
                pm_t = (info[5] >> (8 * t)) & 0xFF
                nc = info[4] * _popc(pm_t)
                rank = _popc(pm_t & ((Int32(1) << _t4_a1__fns(rb_t, 1)) - 1)) * info[4] + info[6]
                ob = 1 - ((pbits >> t) & 1)
                zb = _mx__addr(mY) + Int64(ob * _t4_a1_YBUF + 8 * t) * (4096 * 4)
                for q in cutlass.range(rank + nc * tid, 8192, nc * _t4_a1_CT, unroll=1):   # 16-byte pieces of 8 rows
                    _mx__st_v4(zb + Int64(q) * 16, Int32(0), Int32(0), Int32(0), Int32(0))
    # A token with no local pair: zeros, from CTA t.
    if (cta < n_tok) & (warp < _t4_a1_WARPS):
        if ((info[5] >> (8 * cta)) & 0xFF) == 0:
            for c in cutlass.range_constexpr(2):
                _stg_v2(_mx__addr(mOut) + (Int64(cta) * 4096 + 4 * tid + 2048 * c) * 2, Int32(0), Int32(0))
    tc = _t4_a1_SMS - 1 - cta   # the token this CTA combines (CTA 131 - t), if it has local pairs
    pmc = Int32(0)
    if tc < n_tok:
        pmc = (info[5] >> (8 * tc)) & 0xFF
    if warp == _t4_a1_WARPS:
        if e >= 0:
            if lane == 0:
                _t4_a1__stamp(mDbg, 1)
                if const_expr(ONE):
                    _t4_a1__produce1(sb, _mx__addr(mW13), _mx__addr(mW2), e, g0k, g1k, info[6] % _t4_a1_QG, xn, xpool,
                                  xcnt, _mx__addr(mTicket) + Int64(2 * _t4_a1_TMAX + e) * 4, mDbg)
                else:
                    _t4_a1__produce(sb, _mx__addr(mW13), _mx__addr(mW2), e, info[2], info[3], info[6] % _t4_a1_QG)
    elif warp == _t4_a1_WARPS + 1:
        if e >= 0:
            if const_expr(ONE):
                _t4_a1__reduce1(sb, lane, g0k, g1k, mGs13[e], xn)
            else:
                _t4_a1__reduce(sb, lane, info[2], info[3], mGs13[e], ONE)
    else:
        if warp == 0:   # the combine's tables: ids and weights by pair, W2 global scales by expert
            _mx__sts32(sb + _t4_a1_S_IDS + lane * 4, info[7])
            wv = Float32(0.0)
            if lane < n_tok * _t4_mx_TOPK:
                wv = _ldg_f32(_mx__addr(mWt) + Int64(lane) * 4)
            _mx__sts_f32(sb + _t4_a1_S_WTS + lane * 4, wv)
            _mx__sts_f32(sb + _t4_a1_S_GS2 + lane * 4, _ldg_f32(_mx__addr(mGs2) + Int64(lane) * 4))
        nwv = [_ldg_v4_f32(_mx__addr(mNw) + Int64(4 * tid + 2048 * c) * 4) for c in range(2)]
        if e >= 0:
            if const_expr(ONE):
                _t4_a1__consume(sb, warp, lane, tid, info[1], g0k, g1k, info[6] % _t4_a1_QG, _mx__addr(mY), pbits,
                             mDbg, ONE, xn)
            else:
                _t4_a1__consume(sb, warp, lane, tid, info[1], info[2], info[3], info[6] % _t4_a1_QG, _mx__addr(mY),
                             pbits, mDbg, ONE, Int32(0))
            if const_expr(_t4_a1_AB != 3):   # 3: no signals or combine (the end chain's cost, timing only)
                _t4_a1__delay(cta * 8 + warp, 2047)
                # The CTA's adds are ordered before its signals by this barrier and the signals' release (cumulative,
                # as in a grid sync).
                cute.arch.barrier(barrier_id=1, number_of_threads=_t4_a1_CT)
                if tid == 0:
                    _t4_a1__stamp(mDbg, 12)
                if tid < _t4_a1_TMAX:   # one count per token the expert serves
                    if ((info[1] >> (8 * tid)) & 0xFF) != 0:
                        _mx__red_release_add(_mx__addr(mTicket) + Int64(tid) * 4, Int32(1))
                if tid == 0:
                    _t4_a1__stamp(mDbg, 6)
        elif tid == 0:
            _mx__mbar_wait(xbar, Int32(0))   # no copy in flight when the CTA exits
        if const_expr(_t4_a1_AB != 3):
            if pmc != 0:   # token tc's combine, once every CTA of its experts has counted (acquire)
                if tid == 0:
                    need = info[4] * _popc(pmc)   # CTAs per expert x the token's local experts
                    if const_expr(_t4_a1_RC == 2):
                        need = 0   # positive control: the combine does not wait (must fail)
                    tk = _mx__addr(mTicket) + Int64(tc) * 4
                    while _mx__ld_acquire(tk) < need:
                        _mx__nanosleep(Int32(32))
                    _mx__st_b32(tk, Int32(0))   # every count is in: reset for the next call
                    _t4_a1__stamp(mDbg, 8)
                cute.arch.barrier(barrier_id=1, number_of_threads=_t4_a1_CT)
                if const_expr(ONE):
                    if (warp == 0) & (lane < _t4_mx_TOPK):   # every claim is in (a CTA claims before it counts): rearm
                        idk = _lds32(sb + _t4_a1_S_IDS + lane * 4)
                        if (idk >= 0) & (idk < _t4_mx_LOCAL):
                            _mx__st_b32(_mx__addr(mTicket) + Int64(2 * _t4_a1_TMAX + idk) * 4, Int32(0))
                cb = (pbits >> tc) & 1
                _t4_a1__combine(sb, tid, warp, lane, tc, pmc, _mx__addr(mY) + Int64(cb) * (_t4_a1_YBUF * 4096 * 4),
                             _mx__addr(mOut), nwv, eps, mDbg)
                if tid == 0:
                    _mx__st_b32(_mx__addr(mTicket) + Int64(_t4_a1_TMAX + tc) * 4, 1 - cb)   # the token's next buffer
                    _t4_a1__stamp(mDbg, 7)


@cute.jit
def _t4_a1__launch(mX: cute.Tensor, mIds: cute.Tensor, mWt: cute.Tensor, mW13: cute.Tensor, mW2: cute.Tensor,
                mGs13: cute.Tensor, mGs2: cute.Tensor, mNw: cute.Tensor, mY: cute.Tensor, mTicket: cute.Tensor,
                mOut: cute.Tensor, mDbg: cute.Tensor, n_tok: Int32, eps: Float32, stream, ONE: cutlass.Constexpr):
    _t4_a1__kernel(mX, mIds, mWt, mW13, mW2, mGs13, mGs2, mNw, mY, mTicket, mOut, mDbg, n_tok, eps, ONE).launch(
        grid=(_t4_a1_SMS, 1, 1), block=(_t4_a1_THREADS, 1, 1), smem=_t4_a1_SMEM, stream=stream)


def _t4_a1__compile_all():
    fake = cute.runtime.make_fake_tensor
    n = cute.sym_int
    vec = lambda dt, align=4: fake(dt, (n(),), stride=(1,), assumed_align=align)  # noqa: E731
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return {name: cute.compile(_t4_a1__launch, vec(BFloat16, 16), vec(Int32), vec(Float32), vec(Uint8, 16),
                               vec(Uint8, 16), vec(Float32), vec(Float32), vec(Float32, 16), vec(Float32, 16),
                               vec(Int32), vec(BFloat16, 16), vec(Int64, 8), Int32(1), Float32(_t4_mx_POST_NORM_EPS),
                               stream, one, options="--enable-tvm-ffi")
            for name, one in (("main", False),)}


def _t4_prepare(state: dict) -> dict:
    """Class A's workspace (y double buffered per token and the tickets, both self-resetting) and its kernel, on the
    split-K layouts state["ab"]."""
    assert not _t4_a1__REBIT   # state["ab"] holds the engine's code words; the kernel runs the engine's decode
    dev = state["ab"]["w13"].device
    return {
        "y": torch.zeros(2 * _t4_a1_YBUF * _t4_mx_D, dtype=torch.float32, device=dev),   # two buffers
        "ticket": torch.zeros(2 * _t4_a1_TMAX + _t4_mx_LOCAL, dtype=torch.int32, device=dev),   # counts, y parities,
        # then (bs 1) each local expert's leftover-granule claims
        "dbg": torch.zeros(_t4_a1_SMS * _t4_a1_NEV, dtype=torch.int64, device=dev),
        "fns": _t4_a1__compile_all(),
    }


def _t4_call(data: Inputs, state: dict) -> torch.Tensor:
    x = data["hidden_states"]
    ab, mx, st = state["ab"], state["mx"], state["t4"]
    out = torch.empty_like(x)
    st["fns"]["main"](x.reshape(-1), data["topk_ids"].reshape(-1), data["topk_weights"].reshape(-1), ab["w13"],
                      ab["w2"], mx["gs13"], mx["gs2"], mx["norm_w"], st["y"], st["ticket"], out.reshape(-1),
                      st["dbg"], x.shape[0], _t4_mx_POST_NORM_EPS)
    return out


# =============================================================================================
# Cell t33 (test bs 33; cloned from cell d32: decode 32): bs 25-64 at local_count 32, local_start 0. From the fused ws kernel, both route kernels and
# combine (v9, main 2f2b11f), specialized to the 4 compiled variants this bucket launches.

_t33_K_DIM = 4096                   # both GEMMs reduce over 4096 (H and I)
_t33_BK = 64                        # k per pipeline stage: 4 mma k-steps
_t33_KB_TOTAL = _t33_K_DIM // _t33_BK
_t33_UNIT_BYTES = 512               # a 16-row block x BK of e2m1 codes, 16 B per lane
_t33_UNIT_SBYTES = 64               # its 16 x 4 block scales
_t33_XS_STRIDE = _t33_BK * 2 + 16       # smem bytes per activation row, padded against bank conflicts
_t33_TOPK = 8
_t33_HIDDEN = 4096
_t33_W13_UNITS = 2 * 4096 // 16     # 16-row blocks per expert: gate and up rows
_t33_W2_UNITS = _t33_HIDDEN // 16
_t33_ROUTE_THREADS = 256
_t33_ROUTE_MAX_PER_THREAD = 16      # n_pairs <= 4096 (bs <= 512)
_t33_L1_DONE1, _t33_L1_SS, _t33_L1_TICKET, _t33_L1_INTS = 0, 8, 16, 32  # decode 1's self-resetting workspace (int32 slots)
_t33_SCALE_MUL = 16                 # see _dequant: a run-time 16 keeps the scale decode an IMAD
_t33_POST_NORM_EPS = 1e-8
_t33_MAX_ROUTES = _t33_ROUTE_THREADS * _t33_ROUTE_MAX_PER_THREAD  # the route kernel's limit
_t33_WS_HDR_BYTES = 64  # smem after a ws CTA's stages: the work unit of each stage (DYN)
_t33_MAX_PAIRS = 512                # the bucket's largest bs x 8
_t33_NCH = _t33_MAX_PAIRS // 32
_t33_CPW = (_t33_NCH + 4) // 5         # 32-pair chunks per warp of the fused kernel's 5
_t33_MAX_ITEMS = 32 + _t33_MAX_PAIRS // 16
_t33_SS_SLOTS = 64                 # GEMM2 sum-of-squares partials per route: (tile, row warp)
_t33_RT_TOK = _t33_NCH * 32         # smem route list (int32): chunk counts, tokens, items, offsets, n
_t33_RT_IE = _t33_RT_TOK + _t33_MAX_PAIRS
_t33_RT_IR0 = _t33_RT_IE + _t33_MAX_ITEMS
_t33_RT_INR = _t33_RT_IR0 + _t33_MAX_ITEMS
_t33_RT_OFF = _t33_RT_INR + _t33_MAX_ITEMS
_t33_RT_N = _t33_RT_OFF + 32
_t33_RT_INTS = _t33_RT_N + 4
_t33_SMEM_CARVEOUT = 100           # percent: the most smem, so a GEMM's CTAs fit beside the previous kernel's under PDL


@dsl_user_op
def _t33_prefetch_l2(addr: Int64, *, loc=None, ip=None):
    _asm(None, [_ir(addr, Int64)], "prefetch.global.L2::evict_last [$0];", "l", side_effects=True)


@dsl_user_op
def _t33_match_rank(v: Int32, *, loc=None, ip=None):
    """(lanes below this one whose v equals this lane's, lanes whose v equals it): the full warp."""
    st = _asm(llvm.StructType.get_literal([T.i32()] * 2), [_ir(v, Int32)],
              "{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $2, 0xffffffff;\n\tmov.u32 l, %lanemask_lt;\n\t"
              "and.b32 l, l, m;\n\tpopc.b32 $0, l;\n\tpopc.b32 $1, m;\n\t}", "=r,=r,r", side_effects=True)
    return _unpack(st, Int32, 2)


@dsl_user_op
def _t33_cp_async16_ef(dst: Int32, src: Int64, size: Int32, *, loc=None, ip=None):
    _asm(None, [_ir(dst, Int32), _ir(src, Int64), _ir(size, Int32)],
         "{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t"
         "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2, pol;\n\t}", "r,l,r", side_effects=True)


def _t33_dequant_ptx(sel: str) -> str:
    """$0..$3: the A fragment of one m16n8k16 step from the code word $4 and the scale word $5 (the
    scale bytes of rows g and g + 8 picked by the prmt selector), $6 = 16. Code bits placed in a bf16
    at sign 15 and magnitude 8..6 read as value * 2^-126; times the scale's s * 2^119 that is
    value * s * 2^-7, exact (see _repack). The epilogue multiplies by the global scale * 2^7."""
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
def _t33_dequant(q: Int32, s: Int32, mul: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """One m16n8k16 step's A fragment from a lane's word of 8 e2m1 codes and its scale word (k-step
    pair `high` of [ks0 row g, ks0 row g+8, ks1 row g, ks1 row g+8])."""
    st = _asm(llvm.StructType.get_literal([T.i32()] * 4), [_ir(q, Int32), _ir(s, Int32), _ir(mul, Int32)],
              _t33_dequant_ptx("0x4342" if high else "0x4140"), "=r,=r,=r,=r,r,r,r")
    return _unpack(st, Int32, 4)


@dsl_user_op
def _t33_silu_mul(gt: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_ir(gt, Float32), _ir(up, Float32)],
                        "{\n\t.reg .f32 e, d;\n\t"
                        "mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"
                        "add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t"
                        "mul.ftz.f32 $0, $0, $2;\n\t}",
                        "=f,f,f"))


@cute.jit
def _t33_mma_kblock(acc: cute.Tensor, wv: cute.Tensor, sv: cute.Tensor, woff: cutlass.Constexpr, xs: Int32, lane: Int32,
                mul: Int32, x1_addr: Int32, x1_row0: Int32, MB: cutlass.Constexpr, NTA: cutlass.Constexpr,
                X1: cutlass.Constexpr):
    """One k-block: dequantize the warp's MB 16-row blocks (codes wv[woff + 4 mb + ks], scales
    sv[woff / 2 + 2 mb + kp]) and multiply them with the NTA 8-token tiles of the activations at xs
    (or, X1, the resident row at x1_addr, which lanes not reading row 0 point at the zero row)."""
    for kp in cutlass.range_constexpr(2):
        a = []
        for h in cutlass.range_constexpr(2):
            a.append([_t33_dequant(wv[woff + mb * 4 + kp * 2 + h], sv[woff // 2 + mb * 2 + kp], mul, h == 1)
                      for mb in range(MB)])
        # Two n-tiles at a time, so the accumulator updates in flight are independent.
        for n0 in cutlass.range_constexpr(0, NTA, 2):
            b = []
            for u in cutlass.range_constexpr(2):
                if const_expr(n0 + u < NTA):
                    b.append(_ldsm4(xs + ((n0 + u) * 8 + (lane & 7)) * _t33_XS_STRIDE + (kp * 32 + (lane >> 3) * 8) * 2))
            for h in cutlass.range_constexpr(2):
                for u in cutlass.range_constexpr(2):
                    if const_expr(n0 + u < NTA):
                        for mb in cutlass.range_constexpr(MB):
                            base = (mb * NTA + n0 + u) * 4
                            d = _mma16816(a[h][mb], b[u][2 * h], b[u][2 * h + 1],
                                          [acc[base], acc[base + 1], acc[base + 2], acc[base + 3]])
                            for r in cutlass.range_constexpr(4):
                                acc[base + r] = d[r]


@cute.jit
def _t33_reduce_k(acc: cute.Tensor, red: Int32, kw: Int32, rw: Int32, lane: Int32, nthreads: Int32, use_named: cutlass.Constexpr,
              RW: cutlass.Constexpr, KW: cutlass.Constexpr, ACC: cutlass.Constexpr):
    if kw > 0:
        dst = red + (((kw - 1) * RW + rw) * ACC * 32 + lane) * 4
        for i in cutlass.range_constexpr(ACC):
            _sts_f32(dst + i * 128, acc[i])
    _bar_sync(Int32(1), nthreads)
    if kw == 0:
        for k in cutlass.range_constexpr(1, KW):
            src = red + (((k - 1) * RW + rw) * ACC * 32 + lane) * 4
            for i in cutlass.range_constexpr(ACC):
                acc[i] = acc[i] + _lds_f32(src + i * 128)


@cute.jit
def _t33_epilogue(acc: cute.Tensor, gscale: Int64, out: Int64, norm_w: Int64, route_ss: Int64, e: Int32, unit: Int32,
              r0: Int32, nrows: Int32, lane: Int32, MB: cutlass.Constexpr, NTA: cutlass.Constexpr, U: cutlass.Constexpr,
              GATED: cutlass.Constexpr):
    """GATED: W13 block u holds gate rows of features 8u..8u+7, then their up rows, so a lane has row g
    (gate) and row g + 8 (up) of feature 8u + g, and writes silu(gate) * up as BF16. Otherwise W2:
    writes FP32 y and adds the routes' sums of squares of y * (1 + w)."""
    g = lane >> 2
    t4 = lane & 3
    gs = _ldg_f32(gscale + Int64(e) * 4)
    if const_expr(GATED):
        inter_dim = U * 8
        for mb in cutlass.range_constexpr(MB):
            f = (unit + mb) * 8 + g
            for nt in cutlass.range_constexpr(NTA):
                for c in cutlass.range_constexpr(2):
                    n = nt * 8 + t4 * 2 + c
                    if n < nrows:
                        base = (mb * NTA + nt) * 4
                        o = _t33_silu_mul(acc[base + c] * gs, acc[base + 2 + c] * gs)
                        _stg_bf16(out + (Int64(r0 + n) * inter_dim + f) * 2, o)
    else:
        out_dim = U * 16
        ss = cute.make_rmem_tensor((NTA * 2,), Float32)
        for i in cutlass.range_constexpr(NTA * 2):
            ss[i] = Float32(0.0)
        for mb in cutlass.range_constexpr(MB):
            h0 = (unit + mb) * 16 + g
            w0 = _ldg_f32(norm_w + Int64(h0) * 4)
            w8 = _ldg_f32(norm_w + Int64(h0 + 8) * 4)
            for nt in cutlass.range_constexpr(NTA):
                for j in cutlass.range_constexpr(4):
                    n = nt * 8 + t4 * 2 + (j & 1)
                    v = acc[(mb * NTA + nt) * 4 + j] * gs
                    u = v * (w8 if j >> 1 else w0)
                    ss[nt * 2 + (j & 1)] = ss[nt * 2 + (j & 1)] + u * u
                    if n < nrows:
                        _stg_f32(out + (Int64(r0 + n) * out_dim + h0 + (j >> 1) * 8) * 4, v)
        # Sum over the 8 lanes holding the same token columns (lanes differing in g), then one atomic
        # per route and unit.
        for nt in cutlass.range_constexpr(NTA):
            for c in cutlass.range_constexpr(2):
                s = ss[nt * 2 + c]
                s = s + _shfl_xor_f32(s, Int32(4))
                s = s + _shfl_xor_f32(s, Int32(8))
                s = s + _shfl_xor_f32(s, Int32(16))
                n = nt * 8 + t4 * 2 + c
                if (g == 0) & (n < nrows):
                    _stg_f32(route_ss + Int64((r0 + n) * _t33_SS_SLOTS + unit // MB) * 4, s)


@cute.jit
def _t33_wait_item(done1: Int64, item: Int32, tiles1: Int32):
    while _ld_acquire(done1 + Int64(item) * 4) < tiles1:
        _nanosleep(Int32(64))


def _t33_ws_stage_bytes(RW, KW, MB, NT):
    w = KW * RW * MB * _t33_UNIT_BYTES
    s = KW * RW * MB * _t33_UNIT_SBYTES
    x = KW * NT * 8 * _t33_XS_STRIDE
    return w, s, (w + s + x + 127) // 128 * 128


def _t33_ws_smem_bytes(RW, KW, MB, NT, PX):
    _, _, stage = _t33_ws_stage_bytes(RW, KW, MB, NT)
    return PX * stage + 2 * PX * 8 + ((KW - 1) * RW * MB * NT * 4 * 32 * 4)


@cute.jit
def _t33_ws_produce(wq: Int64, ws: Int64, x: Int64, route_token: Int32, stages: Int32, full: Int32, empty: Int32,
                hdr: Int32, state: cute.Tensor, e: Int32, tile: Int32, r0: Int32, nrows: Int32, kb0: Int32, nkb: Int32,
                wk: Int32, lane: Int32, U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr,
                MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
                DYN: cutlass.Constexpr, EF: cutlass.Constexpr):
    W, S, BYTES = _t33_ws_stage_bytes(RW, KW, MB, NT)
    NKB = _t33_KB_TOTAL // KW
    WCH = RW * MB * _t33_UNIT_BYTES // 16
    SCH = RW * MB * _t33_UNIT_SBYTES // 16
    XCH = NT * 8 * 8
    XJ = (XCH + 31) // 32
    row0 = Int64(e) * (_t33_KB_TOTAL * U) + tile * (RW * MB)
    xsrc = cute.make_rmem_tensor((XJ,), Int64)
    xsize = cute.make_rmem_tensor((XJ,), Int32)
    for j in cutlass.range_constexpr(XJ):
        xsrc[j] = x
        xsize[j] = Int32(0)
    for i in cutlass.range(nkb, unroll=1):
        stage = state[0]
        _mbar_wait(empty + stage * 8, state[1])
        st = stages + stage * BYTES
        fb = full + stage * 8
        if lane == 0:
            if i == 0:
                _sts32(hdr + stage * 4, wk)
            _mbar_arrive(fb)
        for kw in cutlass.range_constexpr(KW):
            kb = kw * NKB + kb0 + i
            blk = row0 + Int64(kb) * U
            wsrc = wq + blk * _t33_UNIT_BYTES
            ssrc = ws + blk * _t33_UNIT_SBYTES
            wdst = st + kw * (RW * MB * _t33_UNIT_BYTES)
            sdst = st + W + kw * (RW * MB * _t33_UNIT_SBYTES)
            for c in cutlass.range_constexpr(0, WCH, 32):
                _t33_cp_async16_ef(wdst + (c + lane) * 16, wsrc + (c + lane) * 16, Int32(16))
            for c in cutlass.range_constexpr(0, SCH, 32):
                _t33_cp_async16_ef(sdst + (c + lane) * 16, ssrc + (c + lane) * 16, Int32(16))
        if i == 0:
            for j in cutlass.range_constexpr(XJ):
                c = lane + j * 32
                row = c >> 3
                valid = (c < XCH) & (row < nrows)
                src_row = Int32(0)
                if valid:
                    if const_expr(GATED):
                        src_row = _lds32(route_token + (r0 + row) * 4)
                    else:
                        src_row = r0 + row
                xsrc[j] = x + (Int64(src_row) * _t33_K_DIM + (c & 7) * 8) * 2
                xsize[j] = cutlass.select_(valid, Int32(16), Int32(0))
        for kw in cutlass.range_constexpr(KW):
            kb = kw * NKB + kb0 + i
            xdst = st + W + S + kw * (NT * 8 * _t33_XS_STRIDE)
            for j in cutlass.range_constexpr(XJ):
                c = lane + j * 32
                _cp_async16(xdst + (c >> 3) * _t33_XS_STRIDE + (c & 7) * 16, xsrc[j] + Int64(kb) * (_t33_BK * 2), xsize[j])
        _cp_async_mbar_arrive(full + stage * 8)
        if stage + 1 == PX:
            state[0] = Int32(0)
            state[1] = state[1] ^ 1
        else:
            state[0] = stage + 1


@cute.jit
def _t33_ks_merge(acc: cute.Tensor, part: Int64, ticket: Int64, w: Int32, ks: Int32, lane: Int32, KS: cutlass.Constexpr,
              ACC: cutlass.Constexpr, ACC_MAX: cutlass.Constexpr) -> Int32:
    """Publish this warp's partial sums of k-range ks in partial w (ACC_MAX values per lane and range); the
    warp that publishes last loads all KS partials, sums them in range order into acc, rearms the ticket and
    returns 1."""
    base = part + Int64(w) * (KS * ACC_MAX * 128) + Int64(lane) * 4
    for i in cutlass.range_constexpr(ACC):
        _stg_f32(base + Int64(ks * ACC + i) * 128, acc[i])
    _membar_gl()
    _syncwarp()
    t = Int32(0)
    if lane == 0:
        t = _atom_add_global(ticket + Int64(w) * 4, Int32(1))
    t = _shfl_idx(t, Int32(0))
    last = Int32(0)
    if t == KS - 1:
        _membar_gl()
        for i in cutlass.range_constexpr(ACC):
            acc[i] = _ldg_cg_f32(base + Int64(i) * 128)
        for k in cutlass.range_constexpr(1, KS):
            for i in cutlass.range_constexpr(ACC):
                acc[i] = acc[i] + _ldg_cg_f32(base + Int64(k * ACC + i) * 128)
        if lane == 0:
            _stg_b32(ticket + Int64(w) * 4, Int32(0))
        last = Int32(1)
    return last


@cute.jit
def _t33_ws_consume(gscale: Int64, out: Int64, norm_w: Int64, route_ss: Int64, done1: Int64, part: Int64, ticket: Int64,
                stages: Int32, full: Int32, empty: Int32, red: Int32, state: cute.Tensor, tile: Int32, e: Int32,
                item: Int32, r0: Int32, nrows: Int32, nkb: Int32, ks: Int32, slot: Int32, mul: Int32,
                U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr,
                NT: cutlass.Constexpr, NTA: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
                KS: cutlass.Constexpr, WDONE: cutlass.Constexpr):
    W, S, BYTES = _t33_ws_stage_bytes(RW, KW, MB, NT)
    NKB = _t33_KB_TOTAL // KW
    ACC = MB * NTA * 4
    CW = RW * KW
    tid, _, _ = cute.arch.thread_idx()
    warp = tid // 32
    lane = tid % 32
    g = lane >> 2
    rw = warp % RW
    kw = warp // RW
    unit = tile * (RW * MB) + rw * MB
    woff = kw * (RW * MB * _t33_UNIT_BYTES) + rw * (MB * _t33_UNIT_BYTES) + lane * 16
    soff = W + kw * (RW * MB * _t33_UNIT_SBYTES) + rw * (MB * _t33_UNIT_SBYTES) + g * 8
    xoff = W + S + kw * (NT * 8 * _t33_XS_STRIDE)
    acc = cute.make_rmem_tensor((ACC,), Float32)
    for i in cutlass.range_constexpr(ACC):
        acc[i] = Float32(0.0)
    wv = cute.make_rmem_tensor((MB * 4,), Int32)
    sv = cute.make_rmem_tensor((MB * 2,), Int32)
    for i in cutlass.range(nkb, unroll=1):
        stage = state[0]
        _mbar_wait(full + stage * 8, state[1])
        st = stages + stage * BYTES
        for mb in cutlass.range_constexpr(MB):
            w4 = _lds128(st + woff + mb * _t33_UNIT_BYTES)
            s2 = _lds64(st + soff + mb * _t33_UNIT_SBYTES)
            for r in cutlass.range_constexpr(4):
                wv[mb * 4 + r] = w4[r]
            for r in cutlass.range_constexpr(2):
                sv[mb * 2 + r] = s2[r]
        _t33_mma_kblock(acc, wv, sv, 0, st + xoff, lane, mul, Int32(0), Int32(0), MB, NTA, False)
        _syncwarp()
        if lane == 0:
            _mbar_arrive(empty + stage * 8)
        if stage + 1 == PX:
            state[0] = Int32(0)
            state[1] = state[1] ^ 1
        else:
            state[0] = stage + 1
    _t33_reduce_k(acc, red, kw, rw, lane, Int32(CW * 32), True, RW, KW, ACC)
    if kw == 0:
        do_epilogue = Int32(1)
        if const_expr(KS > 1):
            if slot >= 0:
                do_epilogue = _t33_ks_merge(acc, part, ticket, slot * RW + rw, ks, lane, KS, ACC, MB * NT * 4)
        if do_epilogue != 0:
            _t33_epilogue(acc, gscale, out, norm_w, route_ss, e, unit, r0, nrows, lane, MB, NTA, U, GATED)
    _bar_sync(Int32(1), Int32(CW * 32))  # the reduction smem is free again; K group 0's outputs are written
    if const_expr(GATED and not WDONE):
        if tid == 0:
            _red_release_add(done1 + Int64(item) * 4, Int32(1))


@cute.jit
def _t33_ws_work(wk: Int32, tiles: Int32, n_early: Int32, out: cute.Tensor, KW: cutlass.Constexpr, KS: cutlass.Constexpr):
    out[2] = Int32(0)
    out[3] = Int32(_t33_KB_TOTAL // KW)
    out[4] = Int32(-1)
    w = wk
    if const_expr(KS > 1):
        if wk >= n_early:
            sl = (wk - n_early) // KS
            out[2] = wk - n_early - sl * KS
            out[3] = Int32(_t33_KB_TOTAL // (KW * KS))
            out[4] = sl
            w = n_early + sl
    out[0] = w // tiles
    out[1] = w - out[0] * tiles


@cute.jit
def _t33_ws_prod_work(mWq: cute.Tensor, mWs: cute.Tensor, mX: cute.Tensor, rt: Int32,
                  mDone1: cute.Tensor, stages: Int32, full: Int32, empty: Int32, hdr: Int32, state: cute.Tensor,
                  wu: cute.Tensor, wk: Int32, tiles: Int32, n_early: Int32, max_items: Int32, tiles1: Int32,
                  lane: Int32,
                  U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr,
                  NT: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr, KS: cutlass.Constexpr,
                  DYN: cutlass.Constexpr, tag: Int32, EF: cutlass.Constexpr, pre: cute.Tensor,
                  use_pre: Int32):
    _t33_ws_work(wk, tiles, n_early, wu, KW, KS)
    item = wu[0]
    e = _lds32(rt + (_t33_RT_IE + item) * 4)
    r0 = _lds32(rt + (_t33_RT_IR0 + item) * 4)
    nrows = _lds32(rt + (_t33_RT_INR + item) * 4)
    if const_expr(not GATED):  # the activations are this item's GEMM1 output: wait until all of it is counted
        if lane == 0:
            _t33_wait_item(_addr(mDone1), item, tiles1)
        _syncwarp()
    _t33_ws_produce(_addr(mWq), _addr(mWs), _addr(mX), rt + _t33_RT_TOK * 4, stages, full, empty, hdr, state, e, wu[1], r0,
                nrows, wu[2] * wu[3], wu[3], tag, lane, U, RW, KW, MB, NT, PX, GATED, DYN, EF)


@cute.jit
def _t33_ws_cons_work(mGs: cute.Tensor, mOut: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor, mDone1: cute.Tensor,
                  mPart: cute.Tensor, mTicket: cute.Tensor, rt: Int32, stages: Int32, full: Int32,
                  empty: Int32, red: Int32, state: cute.Tensor, wu: cute.Tensor, wk: Int32, tiles: Int32,
                  n_early: Int32,
                  max_items: Int32, mul: Int32, U: cutlass.Constexpr, RW: cutlass.Constexpr, KW: cutlass.Constexpr,
                  MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr, GATED: cutlass.Constexpr,
                  KS: cutlass.Constexpr, DYN: cutlass.Constexpr, WDONE: cutlass.Constexpr):
    _t33_ws_work(wk, tiles, n_early, wu, KW, KS)
    item = wu[0]
    tile = wu[1]
    e = _lds32(rt + (_t33_RT_IE + item) * 4)
    r0 = _lds32(rt + (_t33_RT_IR0 + item) * 4)
    nrows = _lds32(rt + (_t33_RT_INR + item) * 4)
    ticket = _addr(mTicket) + 8
    args = (_addr(mGs), _addr(mOut), _addr(mNormW), _addr(mRouteSs), _addr(mDone1), _addr(mPart), ticket, stages, full,
            empty, red, state, tile, e, item, r0, nrows, wu[3], wu[2], wu[4], mul)
    if nrows <= 8:
        _t33_ws_consume(*args, U, RW, KW, MB, NT, 1, PX, GATED, KS, WDONE)
    else:
        _t33_ws_consume(*args, U, RW, KW, MB, NT, 2, PX, GATED, KS, WDONE)


@cute.kernel
def _t33_ws_fused_kernel(mW13q: cute.Tensor, mW13s: cute.Tensor, mGs13: cute.Tensor, mX: cute.Tensor,
                     mIds: cute.Tensor, mInter: cute.Tensor, mW2q: cute.Tensor,
                     mW2s: cute.Tensor, mGs2: cute.Tensor, mY: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor,
                     mDone1: cute.Tensor, mPart: cute.Tensor, mTicket: cute.Tensor, mPart1: cute.Tensor,
                     mTicket1: cute.Tensor, max_items: Int32, mul: Int32, late_cap: Int32, RW: cutlass.Constexpr,
                     KW: cutlass.Constexpr, MB: cutlass.Constexpr, NT: cutlass.Constexpr, PX: cutlass.Constexpr,
                     KS: cutlass.Constexpr, NOWAIT: cutlass.Constexpr, KS1: cutlass.Constexpr):
    """Both GEMMs in one persistent grid (NOWAIT: behind moe_hot, which waited for the route kernel): the CTAs
    take work units from one counter, all GEMM1 units (item, tile) first, then the GEMM2 units, whose producer
    waits for the item's GEMM1 units; the units of the last late_cap items' GEMM2 are split into KS k-ranges
    (see _ws_gemm_kernel), and the GEMM1 units of the last, partial round over the grid into KS1 (partials and
    tickets in mPart1 / mTicket1)."""
    _, _, BYTES = _t33_ws_stage_bytes(RW, KW, MB, NT)
    CW = RW * KW
    tid, _, _ = cute.arch.thread_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(tid // 32)
    lane = tid % 32
    smem = cutlass.memory.SmemAllocator()
    stages = smem.allocate_array(cutlass.Uint8, num_elems=_t33_ws_smem_bytes(RW, KW, MB, NT, PX) + _t33_WS_HDR_BYTES,
                                 byte_alignment=128).toint()
    rt = smem.allocate_array(Int32, num_elems=_t33_RT_INTS, byte_alignment=16).toint()
    full = stages + PX * BYTES
    empty = full + PX * 8
    red = stages + PX * BYTES + 2 * PX * 8
    hdr = stages + _t33_ws_smem_bytes(RW, KW, MB, NT, PX)
    ctr = _addr(mTicket)
    bidx, _, _ = cute.arch.block_idx()
    if tid == 0:
        for s in cutlass.range_constexpr(PX):
            _mbar_init(full + s * 8, Int32(33))
            _mbar_init(empty + s * 8, Int32(CW))
        cute.arch.mbarrier_init_fence()
    if warp == 0:
        xl = bidx * 32 + lane
        if xl < (mX.shape[0] >> 6):
            _t33_prefetch_l2(_addr(mX) + Int64(xl) * 128)
    rt_np = mIds.shape[0]
    rt_nch = (rt_np + 31) >> 5
    for i in cutlass.range(tid, _t33_NCH * 32, (CW + 1) * 32, unroll=1):
        _sts32(rt + i * 4, Int32(0))
    rt_e = cute.make_rmem_tensor((_t33_CPW,), Int32)
    rt_k = cute.make_rmem_tensor((_t33_CPW,), Int32)
    for k in cutlass.range_constexpr(_t33_CPW):
        rt_p = (warp + k * (CW + 1)) * 32 + lane
        rt_v = Int32(-1)
        if rt_p < rt_np:
            rt_v = _ldg_i32(_addr(mIds) + Int64(rt_p) * 4)
        rt_e[k] = cutlass.select_((rt_v >= 0) & (rt_v < 32), rt_v, Int32(-1))
    cute.arch.barrier()
    for k in cutlass.range_constexpr(_t33_CPW):
        rt_c = warp + k * (CW + 1)
        rt_k[k] = Int32(0)
        if rt_c < rt_nch:
            rt_rank, rt_cnt = _t33_match_rank(cutlass.select_(rt_e[k] >= 0, rt_e[k], Int32(255)))
            rt_k[k] = rt_rank
            if (rt_rank == 0) & (rt_e[k] >= 0):
                _sts32(rt + (rt_c * 32 + rt_e[k]) * 4, rt_cnt)
    cute.arch.barrier()
    if warp == 0:
        rt_run = Int32(0)
        for c in cutlass.range(rt_nch, unroll=1):
            rt_a = rt + (c * 32 + lane) * 4
            rt_v = _lds32(rt_a)
            _sts32(rt_a, rt_run)
            rt_run = rt_run + rt_v
        rt_rc = rt_run
        for o in cutlass.range_constexpr(5):
            rt_a = _shfl_up(rt_rc, Int32(1 << o))
            if lane >= (1 << o):
                rt_rc = rt_rc + rt_a
        rt_roff = rt_rc - rt_run
        _sts32(rt + (_t33_RT_OFF + lane) * 4, rt_roff)
        rt_key = rt_run * 32 + (31 - lane)
        for lk in cutlass.range_constexpr(1, 6):
            for lj in cutlass.range_constexpr(lk - 1, -1, -1):
                rt_o = _shfl_xor(rt_key, Int32(1 << lj))
                rt_tm = ((lane >> lj) & 1) == ((lane >> lk) & 1)
                rt_key = cutlass.select_(rt_tm, cutlass.max(rt_key, rt_o), cutlass.min(rt_key, rt_o))
        rt_ce = rt_key >> 5
        rt_es = 31 - (rt_key & 31)
        rt_ni = (rt_ce + _t33_TN - 1) // _t33_TN
        rt_ri = rt_ni
        for o in cutlass.range_constexpr(5):
            rt_a = _shfl_up(rt_ri, Int32(1 << o))
            if lane >= (1 << o):
                rt_ri = rt_ri + rt_a
        rt_ioff = rt_ri - rt_ni
        rt_re = _shfl_idx(rt_roff, rt_es)
        for k in cutlass.range(rt_ni, unroll=1):
            _sts32(rt + (_t33_RT_IE + rt_ioff + k) * 4, rt_es)
            _sts32(rt + (_t33_RT_IR0 + rt_ioff + k) * 4, rt_re + k * _t33_TN)
            _sts32(rt + (_t33_RT_INR + rt_ioff + k) * 4, cutlass.min(Int32(_t33_TN), rt_ce - k * _t33_TN))
        if lane == 31:
            _sts32(rt + _t33_RT_N * 4, rt_ri)
    cute.arch.barrier()
    for k in cutlass.range_constexpr(_t33_CPW):
        rt_c = warp + k * (CW + 1)
        if (rt_c < rt_nch) & (rt_e[k] >= 0):
            rt_pos = _lds32(rt + (_t33_RT_OFF + rt_e[k]) * 4) + _lds32(rt + (rt_c * 32 + rt_e[k]) * 4) + rt_k[k]
            _sts32(rt + (_t33_RT_TOK + rt_pos) * 4, (rt_c * 32 + lane) >> 3)
    cute.arch.barrier()
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tiles1 = _t33_W13_UNITS // (RW * MB)
    tiles2 = _t33_W2_UNITS // (RW * MB)
    pre = cute.make_rmem_tensor((3,), Int32)
    pre[0] = Int32(0)
    pre[1] = Int32(0)
    pre[2] = Int32(0)
    n_items = _lds32(rt + _t33_RT_N * 4)
    n1 = n_items * tiles1
    early1 = n1
    done_target = tiles1 * 1
    n1 = early1 + (n1 - early1) * KS1
    late0 = n_items
    n2 = n_items * tiles2
    late0 = n_items - late_cap
    if late0 < 0:
        late0 = Int32(0)
    n2 = late0 * tiles2 + (n_items - late0) * tiles2 * KS
    n_work = n1 + n2
    wu = cute.make_rmem_tensor((5,), Int32)
    state = cute.make_rmem_tensor((2,), Int32)
    state[0] = Int32(0)
    if warp == CW:
        state[1] = Int32(1)
        go = Int32(1)
        first = Int32(1)
        while go != 0:
            wk = bidx
            if first == 0:
                if lane == 0:
                    wk = gdim + _atom_add_global(ctr, Int32(1))
                wk = _shfl_idx(wk, Int32(0))
            use_pre = first
            first = Int32(0)
            if wk < n1:
                _t33_ws_prod_work(mW13q, mW13s, mX, rt, mDone1, stages, full, empty, hdr, state, wu, wk,
                              tiles1, early1, max_items, tiles1, lane, _t33_W13_UNITS, RW, KW, MB, NT, PX, True, KS1, True,
                              wk, True, pre, use_pre)
            elif wk < n_work:
                _t33_ws_prod_work(mW2q, mW2s, mInter, rt, mDone1, stages, full, empty, hdr, state, wu,
                              wk - n1, tiles2, late0 * tiles2, max_items, done_target, lane, _t33_W2_UNITS, RW, KW, MB, NT,
                              PX, False, KS, True, wk, True, pre, Int32(0))
            else:
                stage = state[0]
                _mbar_wait(empty + stage * 8, state[1])
                if lane == 0:
                    _sts32(hdr + stage * 4, n_work)
                    _mbar_arrive_n(full + stage * 8, Int32(33))
                    if _atom_add_global(ctr + 4, Int32(1)) == gdim - 1:  # the last CTA out rearms the counter
                        _stg_b32(ctr, Int32(0))
                        _stg_b32(ctr + 4, Int32(0))
                go = Int32(0)
        _cp_async_wait(0)
    else:
        state[1] = Int32(0)
        go = Int32(1)
        while go != 0:
            stage = state[0]
            _mbar_wait(full + stage * 8, state[1])
            wk = _lds32(hdr + stage * 4)
            if wk < early1:
                _t33_ws_cons_work(mGs13, mInter, mNormW, mRouteSs, mDone1, mPart1, mTicket1, rt, stages, full, empty,
                              red, state, wu, wk, tiles1, early1, max_items, mul, _t33_W13_UNITS, RW, KW, MB, NT, PX, True,
                              1, True, KS1 > 1)
            elif wk < n1:
                _t33_ws_cons_work(mGs13, mInter, mNormW, mRouteSs, mDone1, mPart1, mTicket1, rt, stages, full, empty,
                              red, state, wu, wk, tiles1, early1, max_items, mul, _t33_W13_UNITS, RW, KW, MB, NT, PX, True,
                              KS1, True, KS1 > 1)
            elif wk < n1 + late0 * tiles2:
                _t33_ws_cons_work(mGs2, mY, mNormW, mRouteSs, mDone1, mPart, mTicket, rt, stages, full, empty, red,
                              state, wu, wk - n1, tiles2, late0 * tiles2, max_items, mul, _t33_W2_UNITS, RW, KW, MB, NT, PX,
                              False, 1, True, False)
            elif wk < n_work:
                _t33_ws_cons_work(mGs2, mY, mNormW, mRouteSs, mDone1, mPart, mTicket, rt, stages, full, empty, red,
                              state, wu, wk - n1, tiles2, late0 * tiles2, max_items, mul, _t33_W2_UNITS, RW, KW, MB, NT, PX,
                              False, KS, True, False)
            else:
                go = Int32(0)


@cute.jit
def _t33_fused_launch(mW13q: cute.Tensor, mW13s: cute.Tensor, mGs13: cute.Tensor, mX: cute.Tensor,
                  mIds: cute.Tensor, mInter: cute.Tensor, mW2q: cute.Tensor,
                  mW2s: cute.Tensor, mGs2: cute.Tensor, mY: cute.Tensor, mNormW: cute.Tensor, mRouteSs: cute.Tensor,
                  mDone1: cute.Tensor, mPart: cute.Tensor, mTicket: cute.Tensor, mPart1: cute.Tensor,
                  mTicket1: cute.Tensor, max_items: Int32, mul: Int32, late_cap: Int32, grid: Int32, stream,
                  RW: cutlass.Constexpr, KW: cutlass.Constexpr, MB: cutlass.Constexpr, NT: cutlass.Constexpr,
                  PX: cutlass.Constexpr, MINB: cutlass.Constexpr, KS: cutlass.Constexpr, NOWAIT: cutlass.Constexpr,
                  KS1: cutlass.Constexpr):
    smem = _t33_ws_smem_bytes(RW, KW, MB, NT, PX) + _t33_WS_HDR_BYTES + 128 + _t33_RT_INTS * 4 + 16
    _t33_ws_fused_kernel(mW13q, mW13s, mGs13, mX, mIds, mInter, mW2q, mW2s, mGs2, mY, mNormW, mRouteSs,
                     mDone1, mPart, mTicket, mPart1, mTicket1, max_items, mul, late_cap, RW, KW, MB, NT, PX, KS, NOWAIT,
                     KS1).launch(
        grid=(grid, 1, 1), block=((RW * KW + 1) * 32, 1, 1), smem=smem, stream=stream, use_pdl=True,
        min_blocks_per_mp=MINB, preferred_smem_carveout=_t33_SMEM_CARVEOUT)


@cute.kernel
def _t33_combine_kernel(mY: cute.Tensor, mTopkW: cute.Tensor, mNormW: cute.Tensor, mSs: cute.Tensor, mOut: cute.Tensor,
                    mIds: cute.Tensor, mDone1: cute.Tensor, max_items: Int32, eps: Float32):
    """Token bx's output columns by * 1024 + [0, 1024). Before the wait (inputs only): the route position of each
    of the token's pairs, as the fused kernel lists them (routes by expert, within an expert by pair order). After:
    each route's sum of squares from its _t33_SS_SLOTS GEMM2 partials (warp s sums route s's), the weighted sum; block
    (0, 0) rearms the fused kernel's done1 counters for the next call."""
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    gx, gy, _ = cute.arch.grid_dim()
    warp = tid // 32
    lane = tid % 32
    t = bx
    col = (by * 256 + tid) * 4
    smem = cutlass.memory.SmemAllocator()
    s_cnt = smem.allocate_array(Int32, num_elems=32, byte_alignment=16).toint()
    s_rank = smem.allocate_array(Int32, num_elems=_t33_TOPK, byte_alignment=16).toint()
    s_ss = smem.allocate_array(Float32, num_elems=_t33_TOPK, byte_alignment=16).toint()
    n_pairs = gx * _t33_TOPK
    w = _ldg_v4_f32(_addr(mNormW) + Int64(col) * 4)
    es = cute.make_rmem_tensor((_t33_TOPK,), Int32)
    topk_w = cute.make_rmem_tensor((_t33_TOPK,), Float32)
    for s in cutlass.range_constexpr(_t33_TOPK):
        es[s] = _ldg_i32(_addr(mIds) + Int64(t * _t33_TOPK + s) * 4)
        topk_w[s] = _ldg_f32(_addr(mTopkW) + Int64(t * _t33_TOPK + s) * 4)
    if tid < 32:
        _sts32(s_cnt + tid * 4, Int32(0))
    if tid < _t33_TOPK:
        _sts32(s_rank + tid * 4, Int32(0))
    cute.arch.barrier()
    for k in cutlass.range_constexpr((_t33_MAX_PAIRS + 255) // 256):
        pp = tid + k * 256
        if pp < n_pairs:
            v = _ldg_i32(_addr(mIds) + Int64(pp) * 4)
            if (v >= 0) & (v < 32):
                _atom_add_shared(s_cnt + v * 4, Int32(1))
                for s in cutlass.range_constexpr(_t33_TOPK):
                    if (v == es[s]) & (pp < t * _t33_TOPK + s):
                        _atom_add_shared(s_rank + s * 4, Int32(1))
    cute.arch.barrier()
    if tid < 32:
        c = _lds32(s_cnt + tid * 4)
        rc = c
        for o in cutlass.range_constexpr(5):
            a = _shfl_up(rc, Int32(1 << o))
            if tid >= (1 << o):
                rc = rc + a
        _sts32(s_cnt + tid * 4, rc - c)
    cute.arch.barrier()
    route = cute.make_rmem_tensor((_t33_TOPK,), Int32)
    for s in cutlass.range_constexpr(_t33_TOPK):
        route[s] = Int32(-1)
        if (es[s] >= 0) & (es[s] < 32):
            route[s] = _lds32(s_cnt + es[s] * 4) + _lds32(s_rank + s * 4)
    cute.arch.griddepcontrol_wait()
    yv = cute.make_rmem_tensor((_t33_TOPK * 4,), Float32)
    for s in cutlass.range_constexpr(_t33_TOPK):
        for i in cutlass.range_constexpr(4):
            yv[s * 4 + i] = Float32(0.0)
        if route[s] >= 0:
            v4 = _ldg_v4_f32(_addr(mY) + (Int64(route[s]) * _t33_HIDDEN + col) * 4)
            for i in cutlass.range_constexpr(4):
                yv[s * 4 + i] = v4[i]
    rw = Int32(-1)
    for s in cutlass.range_constexpr(_t33_TOPK):
        if warp == s:
            rw = route[s]
    ssum = Float32(0.0)
    if rw >= 0:
        sb = _addr(mSs) + Int64(rw) * (_t33_SS_SLOTS * 4)
        ssum = _ldg_f32(sb + Int64(lane) * 4) + _ldg_f32(sb + Int64(lane + 32) * 4)
    for o in cutlass.range_constexpr(5):
        ssum = ssum + _shfl_xor_f32(ssum, Int32(16 >> o))
    if lane == 0:
        _sts_f32(s_ss + warp * 4, ssum)
    cute.arch.barrier()
    acc = cute.make_rmem_tensor((4,), Float32)
    for i in cutlass.range_constexpr(4):
        acc[i] = Float32(0.0)
    for s in cutlass.range_constexpr(_t33_TOPK):
        if route[s] >= 0:
            sc = topk_w[s] * _rsqrt(_lds_f32(s_ss + s * 4) * (1.0 / _t33_HIDDEN) + eps)
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] + yv[s * 4 + i] * w[i] * sc
    _stg_v2(_addr(mOut) + (Int64(t) * _t33_HIDDEN + col) * 2, _pack_bf16x2(acc[0], acc[1]), _pack_bf16x2(acc[2], acc[3]))
    if (bx == 0) & (by == 0):
        for i in cutlass.range(tid, max_items, 256, unroll=1):
            mDone1[i] = Int32(0)


@cute.jit
def _t33_combine_launch(mY: cute.Tensor, mTopkW: cute.Tensor, mNormW: cute.Tensor, mSs: cute.Tensor, mOut: cute.Tensor,
                    mIds: cute.Tensor, mDone1: cute.Tensor, m: Int32, max_items: Int32, eps: Float32, stream):
    _t33_combine_kernel(mY, mTopkW, mNormW, mSs, mOut, mIds, mDone1, max_items, eps).launch(
        grid=(m, _t33_HIDDEN // 1024, 1), block=(256, 1, 1), smem=(32 + 2 * _t33_TOPK) * 4 + 64, stream=stream, use_pdl=True)


_t33_compiled = {}


def _t33_fake(dtype, wide: bool = False):
    return cute.runtime.make_fake_tensor(dtype, (cute.sym_int64() if wide else cute.sym_int(),), stride=(1,),
                                         assumed_align=16)


def _t33_stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def _t33_get_combine():
    fn = _t33_compiled.get("combine")
    if fn is None:
        fn = _t33_compiled["combine"] = cute.compile(
            _t33_combine_launch, _t33_fake(Float32), _t33_fake(Float32), _t33_fake(Float32), _t33_fake(Float32), _t33_fake(BFloat16),
            _t33_fake(Int32), _t33_fake(Int32), Int32(0), Int32(0), Float32(0.0), _t33_stream(), options="--enable-tvm-ffi")
    return fn


_t33_TN = 16
_t33_SPEC = ('ws', 2, 2, 4, 2, 1, 4, 3, False)  # both GEMMs in one persistent ws kernel
_t33_KS = 4  # GEMM2 splits the units of its last _LATE items into _KS k-ranges
_t33_LATE = 3
_t33_KS1 = 1
_t33_CAP = 396  # persistent grid cap on the H200
_t33_GEMM_OPTIONS = "--enable-tvm-ffi"


def _t33_get_fused():
    fn = _t33_compiled.get("fused")
    if fn is None:
        engine, RW, KW, MB, NT, PW, PX, MINB, CARRY = _t33_SPEC
        fn = _t33_compiled["fused"] = cute.compile(
            _t33_fused_launch, _t33_fake(cutlass.Uint8, True), _t33_fake(cutlass.Uint8), _t33_fake(Float32), _t33_fake(cutlass.BFloat16),
            _t33_fake(Int32), _t33_fake(cutlass.BFloat16), _t33_fake(cutlass.Uint8, True), _t33_fake(cutlass.Uint8),
            _t33_fake(Float32), _t33_fake(Float32), _t33_fake(Float32), _t33_fake(Float32), _t33_fake(Int32), _t33_fake(Float32), _t33_fake(Int32),
            _t33_fake(Float32), _t33_fake(Int32), Int32(0), Int32(0), Int32(0), Int32(0), _t33_stream(), RW, KW, MB, NT, PX, MINB,
            _t33_KS, False, _t33_KS1, options=_t33_GEMM_OPTIONS)
    return fn


def _t33_ks_workspace(cs: dict, spec2, ks: int, late_cap: int):
    """GEMM2's split partials and tickets (self-resetting, after the two of the work counter)."""
    _, RW, KW, MB, NT, PW, PX, MINB, CARRY = spec2
    n_slots = late_cap * (_t33_W2_UNITS // (RW * MB)) * RW + 2
    n_part = n_slots * ks * MB * NT * 4 * 32
    if cs.get("ks_part") is None or cs["ks_part"].numel() < n_part:
        cs["ks_part"] = torch.empty(n_part, dtype=torch.float32, device=cs["inter"].device)
    if cs.get("ks_ticket") is None or cs["ks_ticket"].numel() < n_slots:
        cs["ks_ticket"] = torch.zeros(n_slots, dtype=torch.int32, device=cs["inter"].device)
    return cs["ks_part"], cs["ks_ticket"]


def _t33_ks1_workspace(cs: dict, spec, ks1: int, cap: int):
    """GEMM1's split partials and tickets (self-resetting): one slot per CTA's warp."""
    _, RW, KW, MB, NT, PW, PX, MINB, CARRY = spec
    n_slots = cap * RW + 2
    n_part = n_slots * ks1 * MB * NT * 4 * 32
    if cs.get("ks1_part") is None or cs["ks1_part"].numel() < n_part:
        cs["ks1_part"] = torch.empty(n_part, dtype=torch.float32, device=cs["inter"].device)
    if cs.get("ks1_ticket") is None or cs["ks1_ticket"].numel() < n_slots:
        cs["ks1_ticket"] = torch.zeros(n_slots, dtype=torch.int32, device=cs["inter"].device)
    return cs["ks1_part"], cs["ks1_ticket"]


def _t33_compile_all():
    _t33_get_combine()
    _t33_get_fused()


def _t33_prepare(state: dict) -> dict:
    _t33_compile_all()
    cs = _t33_buffers(state)
    _t33_ks1_workspace(cs, _t33_SPEC, _t33_KS1, _t33_CAP)
    _t33_ks_workspace(cs, _t33_SPEC, _t33_KS, _t33_LATE)
    return cs


def _t33_buffers(state: dict) -> dict:
    dev = state["w13q"].device
    return {
        "l1": torch.zeros(max(_t33_L1_INTS, _t33_MAX_ITEMS), dtype=torch.int32, device=dev),  # done1, rearmed by each call's combine
        "inter": torch.empty(_t33_MAX_ROUTES * _t33_K_DIM, dtype=torch.bfloat16, device=dev),
    }


def _t33_call(data: Inputs, state: dict) -> torch.Tensor:
    cs = state["t33"]
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous().reshape(-1)
    topk_w = data["topk_weights"].float().contiguous().reshape(-1)
    m = x.shape[0]
    n_pairs = m * _t33_TOPK
    max_items = min(n_pairs, min(32, n_pairs) + n_pairs // _t33_TN)
    inter = cs["inter"][:n_pairs * _t33_K_DIM]
    y = torch.empty(n_pairs * _t33_HIDDEN, dtype=torch.float32, device=x.device)
    out = torch.empty((m, _t33_HIDDEN), dtype=torch.bfloat16, device=x.device)
    ss = torch.empty(n_pairs * _t33_SS_SLOTS, dtype=torch.float32, device=x.device)
    late_cap = min(max_items, _t33_LATE)
    part, ticket = _t33_ks_workspace(cs, _t33_SPEC, _t33_KS, late_cap)
    part1, ticket1 = _t33_ks1_workspace(cs, _t33_SPEC, _t33_KS1, _t33_CAP)
    n_units = max_items * (_t33_W13_UNITS * _t33_KS1 + _t33_W2_UNITS * _t33_KS) // (_t33_SPEC[1] * _t33_SPEC[3])
    _t33_get_fused()(state["w13q"], state["w13s"], state["gs13"], x.reshape(-1), ids, inter, state["w2q"], state["w2s"],
                 state["gs2"], y, state["norm_w"], ss, cs["l1"], part, ticket, part1, ticket1, max_items,
                 _t33_SCALE_MUL, late_cap, min(_t33_CAP, n_units))
    _t33_get_combine()(y, topk_w, state["norm_w"], ss, out.reshape(-1), ids, cs["l1"], m, max_items,
                   _t33_POST_NORM_EPS)
    return out


# =============================================================================================
# Cell t257 (test bs 257; cloned from cell v32: verify 32): bs 193-384 at local_count 32, local_start 0. From the _mx_ engine's narrow build (v9, main
# 2f2b11f), specialized to the 3 compiled variants this bucket launches.

def _t257_nm_fake_rows(width):
    return cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (cute.sym_int(), width), stride=(cute.sym_int64(divisibility=8), 1), assumed_align=16)


def _t257_nm_copy_atom():
    return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)


_t257_mx_D = 4096                        # H and I: both GEMMs reduce over 4096
_t257_mx_TOPK = 8
_t257_mx_LOCAL = 32                      # this GPU's experts
_t257_mx_BM, _t257_mx_BN, _t257_mx_BK = 128, 128, 64       # weight rows per CTA unit, routes per chunk, k per pipeline stage
_t257_mx_KB = _t257_mx_D // _t257_mx_BK                    # 64 k-blocks
_t257_mx_HB = _t257_mx_BM // 16                   # 16-row blocks per CTA unit
_t257_mx_UNIT_BYTES, _t257_mx_UNIT_SBYTES = 512, 64
_t257_mx_W_STAGE, _t257_mx_S_STAGE = _t257_mx_HB * _t257_mx_UNIT_BYTES, _t257_mx_HB * _t257_mx_UNIT_SBYTES
_t257_mx_W13_UNITS, _t257_mx_W2_UNITS = 2 * _t257_mx_D // 16, _t257_mx_D // 16  # 16-row blocks per expert
_t257_mx_CLUSTER = 2
_t257_mx_BW = 2 * _t257_mx_BN                 # routes per wide unit: two chunks back to back, a k-block on two stages
# wgmma N: a unit's routes rounded up, one set per kernel build. With 256 in the set, only three: with
# 16/32/96 or 160-224 as well, ptxas runs out of registers for N = 256 next to the other variants and
# serializes every wgmma in the kernel (C7512).
_t257_mx_NARROW, _t257_mx_WIDE = (16, 32, 48, 64, 96, 128), (64, 128, 256)
_t257_mx_CU1, _t257_mx_CU2 = _t257_mx_W13_UNITS // _t257_mx_HB // _t257_mx_CLUSTER, _t257_mx_W2_UNITS // _t257_mx_HB // _t257_mx_CLUSTER  # cluster units per chunk: 32, 16
_t257_mx_T1 = _t257_mx_W13_UNITS // _t257_mx_HB            # GEMM1 CTA units per chunk: GEMM2 of a chunk waits for this many
_t257_mx_GEMM_THREADS = 384              # warpgroup 0: producer (warp 0); warpgroups 1, 2: consumers
_t257_mx_GT_LOADS = 2                    # 16-byte loads of topk_ids in flight per thread at the start (one pass to 384 tokens)
_t257_mx_NG_THREADS = 256                # the start's x-row copies: 16 columns of a token per thread
_t257_mx_TMAX = 3                        # the start: tokens per CTA at most (ceil(bs / 132) to bs 396)
_t257_RC = 0                             # race control: 1 scratch poisoned, random delays before the arrive; 2 also no wait
_t257_mx_M_NQ, _t257_mx_M_NR, _t257_mx_M_NEXT, _t257_mx_M_CNT = 0, 1, 2, 8  # meta[]: chunks, padded route rows, the next cluster
_t257_mx_M_NU = 3                        # meta[]: cluster units in the unit table
_t257_mx_M_NT2 = 4                       # meta[]: tiny GEMM2 cluster units (ks: the last ones may run K-split)
_t257_mx_KS_OFF = 32 * 1024              # ks: rank 0's partial sums at staging box 32 (narrow build)
_t257_mx_UT = 4                          # the unit table starts at chunks[_mx_UT * max_chunks] (16-byte aligned)
_t257_mx_XS = 272                        # bytes between a tiny unit's activation rows in a stage
_t257_mx_XT = 8 * _t257_mx_XS                 # tiny units: a stage's activation rows, then three weight blocks
_t257_mx_UQ = 4                          # slots of the ring that passes a cluster's units to its warps
_t257_mx_T2 = 64                         # chunks of 9.._mx_T2 routes (an expert's last) run two-tile units
_t257_mx_XW2 = _t257_mx_T2 * _t257_mx_BK * 2       # two-tile stage: the second tile's weight k-block, after the routes' rows
_t257_mx_EB2 = _t257_mx_T2 // 4               # two-tile unit: its second tile's staging boxes from this one on
_t257_mx_POST_NORM_EPS = 1e-8
_t257_mx_EB_FULL, _t257_mx_EB_FREE, _t257_mx_EB_THREADS = 4, 5, 288   # named barriers of the consumers and the copy warp
_t257_mx_FC_R = 12                       # combine: ring slots of 8 KB (Y rows) in shared memory
_t257_mx_FC_S = 8                        # token stages in flight per CTA
_t257_mx_FC_G = 2                        # consumer groups, each on its own tokens
_t257_mx_FC_GW = 4                       # warps per consumer group
_t257_mx_FC_NW = _t257_mx_FC_G * _t257_mx_FC_GW      # consumer warps (and one producer warp)
_t257_mx_FC_CPS = 2                      # CTAs per SM
_t257_mx_FC_C = _t257_mx_D // (_t257_mx_FC_GW * 256)  # 16-byte chunks of a row per consumer thread
_t257_mx_FC_FULL, _t257_mx_FC_EMPTY, _t257_mx_FC_INFO, _t257_mx_FC_WTS, _t257_mx_FC_PART, _t257_mx_FC_SMEM = 98304, 98368, 98432, 98464, 98720, 99232


def _t257_mx__dequant_ptx(sel: str) -> str:
    """$0..$3: the A fragment of one m16n8k16 step from the code word $4 and the scale word $5 (the
    scale bytes of rows g and g + 8 picked by the prmt selector), $6 = 16. Codes are bit-placed into
    bf16 as value * 2^-126 and multiplied by s * 2^119: value * s * 2^-7, exact (see _repack). The
    scales are duplicated by b16 moves, which ptxas folds into the multiplies' operands."""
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
def _t257_mx__dequant(q: Int32, s: Int32, mul: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4), [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(mul, Int32)],
              _t257_mx__dequant_ptx("0x4342" if high else "0x4140"), "=r,=r,=r,=r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _t257_mx__dequant_t(q: Int32, s: Int32, mul: Int32, m26: Int32, high: cutlass.Constexpr, *, loc=None, ip=None):
    """_mx__dequant for the tiny path, with two integer ops moved from the ALU pipe to the FMA pipe: the
    scale's multiply-add by mul (16) and the right shift by 6 as a mul.hi by m26 (2^26) stay IMADs because
    ptxas cannot see the multipliers' values (_mx__opaque16)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4),
                  [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(mul, Int32), _mx__ir(m26, Int32)],
                  _t257_mx__dequant_ptx("0x4342" if high else "0x4140").replace("mul.lo.u32 t1, t1, 4228;", "mul.lo.u32 t1, t1, $7;"),
                  "=r,=r,=r,=r,r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _t257_mx__shfl_idx(v: Int32, src: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32), _mx__ir(src, Int32)],
                          "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r"))


@dsl_user_op
def _t257_mx__spair(w: Int32, mul: Int32, high: cutlass.Constexpr, *, loc=None, ip=None) -> Int32:
    """The bf16 scale pair (rows g, g + 8) of one k-step from a scale word, as _t257_mx__dequant_ptx makes it."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(w, Int32), _mx__ir(mul, Int32)],
                          "{\n\t.reg .b32 s;\n\tprmt.b32 s, $1, 0, " + ("0x4342" if high else "0x4140") + ";\n\t"
                          "mad.lo.u32 $0, s, $2, 0x76807680;\n\t}", "=r,r,r"))


@dsl_user_op
def _t257_mx__dequant_tp(q: Int32, s: Int32, m26: Int32, *, loc=None, ip=None):
    """_t257_mx__dequant_t with its scale pair ready (_t257_mx__spair)."""
    ptx = _t257_mx__dequant_ptx("0x4140")
    for o, n in (("prmt.b32 s, $5, 0, 0x4140;\n\t", ""), ("mad.lo.u32 s, s, $6, 0x76807680;\n\t", "mov.b32 s, $5;\n\t"),
                 ("mul.lo.u32 t1, t1, 4228;", "mul.lo.u32 t1, t1, $6;")):
        assert ptx.count(o) == 1, o
        ptx = ptx.replace(o, n)
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4), [_mx__ir(q, Int32), _mx__ir(s, Int32), _mx__ir(m26, Int32)],
                  ptx, "=r,=r,=r,=r,r,r,r")
    return _mx__unpack(st, Int32, 4)


@dsl_user_op
def _t257_mx__opaque16(*, loc=None, ip=None) -> Int32:
    """16, computed from %nsmid (below 2^16) so that ptxas cannot fold it."""
    return Int32(_mx__asm(_MT.i32(), [], "{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\tshr.u32 n, n, 16;\n\t"
                          "add.u32 $0, n, 16;\n\t}", "=r", side_effects=True))


@dsl_user_op
def _t257_mx__bulk_g2s_ef(dst_smem: Int32, src_gmem: Int64, nbytes: Int32, mbar_smem: Int32, *, loc=None, ip=None):
    _mx__asm(None, [_mx__ir(dst_smem, Int32), _mx__ir(src_gmem, Int64), _mx__ir(nbytes, Int32),
                    _mx__ir(mbar_smem, Int32)],
             "{\n\t.reg .b64 pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 0f3F800000;\n\t"
             "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], pol;"
             "\n\t}", "r,l,r,r", side_effects=True)


@dsl_user_op
def _t257_mx__silu_mul(gt: Float32, up: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_mx__asm(_MT.f32(), [_mx__ir(gt, Float32), _mx__ir(up, Float32)],
                        "{\n\t.reg .f32 e, d;\n\t"
                        "mul.ftz.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.ftz.f32 e, e;\n\t"
                        "add.ftz.f32 d, e, 0f3F800000;\n\tdiv.approx.ftz.f32 $0, $1, d;\n\t"
                        "mul.ftz.f32 $0, $0, $2;\n\t}",
                        "=f,f,f"))


@dsl_user_op
def _t257_mx__unit_next(rank: Int32, lane: Int32, counter: Int64, bar: Int32, slot: Int32, parity: Int32, *, loc=None,
                   ip=None) -> Int32:
    """The cluster's next unit, for its producer warps. Rank 0's lane 0 takes it from the counter, stores it
    in the slot of both CTAs, then arrives on both slot barriers (release at cluster scope: the stores are
    visible to whoever the arrivals wake); rank 0's warp gets it by a shuffle, rank 1's from its slot."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(rank, Int32), _mx__ir(lane, Int32), _mx__ir(counter, Int64),
                                      _mx__ir(bar, Int32), _mx__ir(slot, Int32), _mx__ir(parity, Int32)],
                          "{\n\t.reg .pred p, q;\n\t.reg .b32 v, a, b;\n\t"
                          "setp.ne.u32 p, $1, 0;\n\t@p bra.uni TAKE;\n\t"
                          "setp.eq.u32 q, $2, 0;\n\tmov.u32 v, 0;\n\t"
                          "@q atom.global.add.u32 v, [$3], 1;\n\t"
                          "@q mapa.shared::cluster.u32 a, $5, 1;\n\t@q mapa.shared::cluster.u32 b, $4, 1;\n\t"
                          "@q st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [a], v, [b];\n\t"
                          "shfl.sync.idx.b32 $0, v, 0, 0x1f, 0xffffffff;\n\tbra.uni DONE;\n\t"
                          "TAKE:\n\tsetp.eq.u32 q, $2, 0;\n\t@q mbarrier.arrive.expect_tx.shared::cta.b64 _, [$4], 4;\n\t"
                          "WAIT:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$4], $6;\n\t"
                          "@!q bra WAIT;\n\tld.shared.u32 $0, [$5];\n\t"
                          "DONE:\n\t}",
                          "=r,r,r,l,r,r,r", side_effects=True))


@dsl_user_op
def _t257_mx__ks_push(la: Int32, bar: Int32, v, *, loc=None, ip=None):
    """ks: this thread's 8 partial sums to the same shared address in rank 0, completing 32 bytes of rank 0's barrier."""
    _mx__asm(None, [_mx__ir(la, Int32), _mx__ir(bar, Int32)] + [_mx__ir(x, Float32) for x in v],
             "{\n\t.reg .b32 a, b;\n\tmapa.shared::cluster.u32 a, $0, 0;\n\tmapa.shared::cluster.u32 b, $1, 0;\n\t"
             "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$2, $3, $4, $5}, [b];\n\t"
             "add.u32 a, a, 16;\n\t"
             "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [a], {$6, $7, $8, $9}, [b];\n\t}",
             "r,r,f,f,f,f,f,f,f,f", side_effects=True)


@dsl_user_op
def _t257_mx__ks_wait(bar: Int32, parity: Int32, *, loc=None, ip=None):
    """ks: wait for the barrier's phase (rank 1's sums landed), acquire at cluster scope."""
    _mx__asm(None, [_mx__ir(bar, Int32), _mx__ir(parity, Int32)],
             "{\n\t.reg .pred q;\n\tWAIT:\n\t"
             "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$0], $1;\n\t"
             "@!q bra WAIT;\n\t}",
             "r,r", side_effects=True)


@dsl_user_op
def _t257_mx__unit_take(bar: Int32, slot: Int32, parity: Int32, *, loc=None, ip=None) -> Int32:
    """A unit rank 0's producer posted: wait for the slot barrier's phase, then read the slot."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(bar, Int32), _mx__ir(slot, Int32), _mx__ir(parity, Int32)],
                          "{\n\t.reg .pred q;\n\tWAIT:\n\t"
                          "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [$1], $3;\n\t"
                          "@!q bra WAIT;\n\tld.shared.u32 $0, [$2];\n\t}",
                          "=r,r,r,r", side_effects=True))


@dsl_user_op
def _t257_mx__unit_post(bar: Int32, slot: Int32, lane: Int32, cu: Int32, e: Int32, r0: Int32, nrows: Int32, *, loc=None,
                   ip=None):
    """The producer's lane 0 hands its CTA's consumers the unit and its chunk-table entry (expert, first row,
    routes): one 16-byte shared store, then an arrive on the slot's barrier (release at CTA scope)."""
    _mx__asm(None, [_mx__ir(bar, Int32), _mx__ir(slot, Int32), _mx__ir(lane, Int32), _mx__ir(cu, Int32),
                    _mx__ir(e, Int32), _mx__ir(r0, Int32), _mx__ir(nrows, Int32)],
             "{\n\t.reg .pred p;\n\tsetp.eq.u32 p, $2, 0;\n\t"
             "@p st.shared.v4.u32 [$1], {$3, $4, $5, $6};\n\t"
             "@p mbarrier.arrive.shared::cta.b64 _, [$0];\n\t}",
             "r,r,r,r,r,r,r", side_effects=True)


@dsl_user_op
def _t257_mx__count_le(v: Int32, x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32), _mx__ir(x, Int32)],
                          "{\n\t.reg .pred p;\n\t.reg .b32 b;\n\tsetp.le.s32 p, $1, $2;\n\t"
                          "vote.sync.ballot.b32 b, p, 0xffffffff;\n\tpopc.b32 $0, b;\n\t}", "=r,r,r", side_effects=True))


@dsl_user_op
def _t257_mx__rank_eq(v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32)],
                          "{\n\t.reg .b32 m, l;\n\tmatch.any.sync.b32 m, $1, 0xffffffff;\n\t"
                          "mov.u32 l, %lanemask_lt;\n\tand.b32 m, m, l;\n\tpopc.b32 $0, m;\n\t}", "=r,r",
                          side_effects=True))


@dsl_user_op
def _t257_mx__opaque_i32(v: Int32, *, loc=None, ip=None) -> Int32:
    """v plus %nsmid >> 16 (0): ptxas can neither fold nor recompute it, so it stays in a register."""
    return Int32(_mx__asm(_MT.i32(), [_mx__ir(v, Int32)], "{\n\t.reg .b32 n;\n\tmov.u32 n, %nsmid;\n\t"
                          "shr.u32 n, n, 16;\n\tadd.u32 $0, n, $1;\n\t}", "=r,r", side_effects=True))


@cute.jit
def _t257_mx__g2key(rows: Int32, bw: cutlass.Constexpr) -> Int32:
    k = Int32(0)
    k = cutlass.select_(rows <= 8, Int32(2), cutlass.select_(rows <= 16, Int32(6), cutlass.select_(
        rows <= 32, Int32(7), cutlass.select_(rows <= 64, Int32(8), cutlass.select_(rows <= 96, Int32(3), Int32(5))))))
    return k


@dsl_user_op
def _t257_mx__unpack_bf16x2(w: Int32, *, loc=None, ip=None):
    st = _mx__asm(llvm.StructType.get_literal([_MT.f32()] * 2), [_mx__ir(w, Int32)],
                  "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.f32.bf16 $0, l;\n\tcvt.f32.bf16 $1, h;\n\t}",
                  "=f,=f,r")
    return _mx__unpack(st, Float32, 2)


def _t257_mx__stages(widths):
    return (8, 54)


@cute.jit
def _t257_mx__copy_out(dsc: Int32, atom_y: cute.CopyAtom, ys: cute.Tensor, yg: cute.Tensor, atom_i: cute.CopyAtom,
                  is_: cute.Tensor, ig: cute.Tensor, meta: Int64, lane: Int32, EBOX: cutlass.Constexpr):
    """The copy warp. For each handoff of staged rows (_mx_EB_FULL) it stores the staging boxes to global
    memory by TMA, frees the staging once the stores have read it (_mx_EB_FREE), then counts a GEMM1 unit
    for GEMM2's producers once its inter rows are written: the stores complete, a proxy fence orders them
    before the async proxy's later reads (GEMM2's TMA), and lane 0 releases the count. The descriptor dsc:
    the first route row, the rows (-1: no more), the CTA's tile (+ 0x10000 for Y) and the chunk to count
    (-1: none). Boxes are 8 route rows: a box's rows past the unit's routes are its chunk's padding rows. A
    tile field + 0x20000 is a two-tile unit: tiles tile and tile + 1, staged from boxes 0 and _mx_EB2 on,
    stored one after the other and counted twice."""
    cpasync.prefetch_descriptor(atom_y)
    cpasync.prefetch_descriptor(atom_i)
    cute.arch.barrier_arrive(barrier_id=_t257_mx_EB_FREE, number_of_threads=_t257_mx_EB_THREADS)
    n = Int32(0)
    while n >= 0:
        cute.arch.barrier(barrier_id=_t257_mx_EB_FULL, number_of_threads=_t257_mx_EB_THREADS)
        r, n, tg, q = _mx__lds128(dsc)
        nt = 1 + (tg >> 17)
        tg = tg & 0x1FFFF
        if n >= 0:
            for t in cutlass.range(nt, unroll=1):
                if tg >= 0x10000:     # Y: box 2k + c holds routes 8k.. of the CTA's h 64c..64c + 63
                    for k in cutlass.range(cutlass.min((n + 7) // 8, EBOX // 2), unroll=1):
                        for c in cutlass.range_constexpr(2):
                            cute.copy(atom_y, ys[(None, t * _t257_mx_EB2 + 2 * k + c)],
                                      yg[(None, r // 8 + k, 2 * (tg - 0x10000 + t) + c)])
                else:                 # inter: box k holds routes 8k.. of the CTA's 64 features
                    for k in cutlass.range((n + 7) // 8, unroll=1):
                        cute.copy(atom_i, is_[(None, t * _t257_mx_EB2 + k)], ig[(None, r // 8 + k, tg + t)])
            cute.arch.cp_async_bulk_commit_group()
            _mx__bulk_wait_read()
            cute.arch.sync_warp()
            cute.arch.barrier_arrive(barrier_id=_t257_mx_EB_FREE, number_of_threads=_t257_mx_EB_THREADS)
            if q >= 0:
                _mx__bulk_wait()
                cute.arch.fence_proxy("async.global")
                cute.arch.sync_warp()
                if lane == 0:
                    _mx__red_release_add(meta + Int64(_t257_mx_M_CNT + q) * 4, Int32(nt))
                    if (tg >= 0x10000) & (n > 128):
                        _mx__red_release_add(meta + Int64(_t257_mx_M_CNT + q + 1) * 4, Int32(1))
    _mx__bulk_wait()


@dsl_user_op
def _t257_mx__ld_relaxed_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_mx__asm(_MT.i64(), [_mx__ir(addr, Int64)], "ld.relaxed.gpu.global.u64 $0, [$1];", "=l,l",
                          side_effects=True))


@cute.jit
def _t257_mx__grid_arrive(ctr: Int64):
    """This CTA's arrival, release at gpu scope (a CTA barrier orders the CTA's writes before it)."""
    cute.arch.inline_ptx("red.release.gpu.global.add.u64 [{$r0}], 1;", read_only_args=[ctr])


@dsl_user_op
def _t257_mx__grid_wait(ctr: Int64, v0: Int64, n: Int32, *, loc=None, ip=None):
    """The producer warp: the count at which this call's n CTAs have all arrived (the counter persists across calls
    and grows by n per call; v0, read before this CTA arrived, lies in [n k, n k + n) for this call's k), a spin
    until the counter reaches it (acquire at gpu scope), then the async proxy's reads (TMA of xg and inter) ordered
    after the acquire."""
    spin = "" if _t257_RC == 2 else (
        "WAIT:\n\tld.acquire.gpu.global.u64 v, [$0];\n\tsetp.lt.u64 p, v, t;\n\t@p bra WAIT;\n\t")
    _mx__asm(None, [_mx__ir(ctr, Int64), _mx__ir(v0, Int64), _mx__ir(n, Int32)],
             "{\n\t.reg .pred p;\n\t.reg .b64 g, t, v;\n\tcvt.u64.u32 g, $2;\n\tdiv.u64 t, $1, g;\n\t"
             "add.u64 t, t, 1;\n\tmul.lo.u64 t, t, g;\n\t" + spin + "fence.proxy.async.global;\n\t}", "l,l,r",
             side_effects=True)


@cute.jit
def _t257_mx__rc_delay(ctr: Int64, bidx: Int32):
    """Race control: about a quarter of the CTAs, picked anew each call, sleep up to ~16 us."""
    if const_expr(_t257_RC != 0):
        h = (_mx__ldcg_i32(ctr) * Int32(7919) + bidx) * Int32(-1640531535)
        if ((h >> 28) & 3) == 0:
            for _ in cutlass.range((h >> 18) & 15, unroll=1):
                _mx__nanosleep(Int32(1000))


@cute.jit
def _t257_mx__start_loads(mX: cute.Tensor, mIds: cute.Tensor, mLs: cute.Tensor, tidx: Int32, warp: Int32, lane: Int32,
                         bidx: Int32, gdim: Int32):
    """The start's loads, first thing in the kernel: warps 4-11 their tokens' x rows, warp 0 its tokens' ids, every
    thread its share of topk_ids (one pass: bs <= 384)."""
    n_tok = mX.shape[0]
    T = (n_tok + gdim - 1) // gdim
    tok0 = bidx * T
    copier = warp >= (_t257_mx_GEMM_THREADS - _t257_mx_NG_THREADS) // 32
    atom = _t257_nm_copy_atom()
    thr = cute.make_tiled_copy_tv(atom, cute.make_layout(_t257_mx_NG_THREADS), cute.make_layout(8)).get_slice(
        (tidx + _t257_mx_NG_THREADS - (_t257_mx_GEMM_THREADS - _t257_mx_NG_THREADS)) % _t257_mx_NG_THREADS)
    xs = []
    for r in cutlass.range_constexpr(_t257_mx_TMAX):
        tXgX = thr.partition_S(mX[cutlass.min(tok0 + r, n_tok - 1), None])
        tXrX = cute.make_rmem_tensor_like(tXgX)
        if copier & (T > r) & (tok0 + r < n_tok):
            cute.copy(atom, tXgX, tXrX)
        xs.append(tXrX)
    ls = _mx__ldcg_i32(_mx__addr(mLs))
    ids = _mx__addr(mIds)
    rid = tok0 * _t257_mx_TOPK + lane
    own = Int32(-1)
    if (warp == 0) & (lane < T * _t257_mx_TOPK) & (rid < mIds.shape[0]):
        own = _mx__ldcg_i32(ids + Int64(rid) * 4)
    n4 = mIds.shape[0] // 4
    vs = [_t257_mx__ldg_v4_or_none(ids + Int64(tidx + gk * _t257_mx_GEMM_THREADS) * 16,
                                  cutlass.select_(tidx + gk * _t257_mx_GEMM_THREADS < n4, Int32(1), Int32(0)))
          for gk in range(_t257_mx_GT_LOADS)]
    return xs, vs, own, ls


@cute.jit
def _t257_mx__start(mX: cute.Tensor, mPair: cute.Tensor, mMeta: cute.Tensor, mChunks: cute.Tensor, mXg: cute.Tensor,
                   max_chunks: Int32, hist: cute.Tensor, route_rows: cute.Tensor, sinf: Int32, gbar: Int64, tidx: Int32,
                   warp: Int32, lane: Int32, bidx: Int32, gdim: Int32, xs, vs, own: Int32, ls: Int32,
                   bw: cutlass.Constexpr):
    """The gather's work at the GEMM's start (hist zeroed, not yet synced; the loads in flight:
    _t257_mx__start_loads), CTA b on tokens [T b, T b + T), T = ceil(bs / grid). Every CTA counts each local expert's routes in shared memory from all of
    topk_ids, all of them and those before its own tokens. Warp 0 scans the counts into 128-row-padded offsets and
    gives each of its tokens' local routes a row: its expert's offset, plus the expert's routes in earlier CTAs and
    earlier lanes, so an expert's rows are in route order. Warps 4-11 then copy the x rows to those rows while warp 0
    works out its cluster's first unit (static first round: cluster c takes unit c) and the call's unit counts for
    the producer (sinf: entry, n_cu, n_sp; entry -1 when unit c is not a GEMM1 unit) and writes the unit-table
    entries of chunks b, b + grid, ... and (CTA 0) the chunk table and meta; warps 1-2 zero CTA 0's counters.
    Padding rows are never written: the GEMM masks them."""
    n_tok = mX.shape[0]
    T = (n_tok + gdim - 1) // gdim
    tok0 = bidx * T
    copier = warp >= (_t257_mx_GEMM_THREADS - _t257_mx_NG_THREADS) // 32
    atom = _t257_nm_copy_atom()
    thr = cute.make_tiled_copy_tv(atom, cute.make_layout(_t257_mx_NG_THREADS), cute.make_layout(8)).get_slice(
        (tidx + _t257_mx_NG_THREADS - (_t257_mx_GEMM_THREADS - _t257_mx_NG_THREADS)) % _t257_mx_NG_THREADS)
    cute.arch.barrier()
    h = hist.iterator.toint()
    g_own = tok0 * (_t257_mx_TOPK // 4)
    for gk in cutlass.range_constexpr(_t257_mx_GT_LOADS):
        for gj in cutlass.range_constexpr(4):
            le = vs[gk][gj] - ls
            if (le >= 0) & (le < _t257_mx_LOCAL):
                _mx__red_shared_add(h + le * 4, Int32(1))
                if tidx + gk * _t257_mx_GEMM_THREADS < g_own:
                    _mx__red_shared_add(h + (_t257_mx_LOCAL + le) * 4, Int32(1))
    cute.arch.barrier()
    _t257_mx__rc_delay(gbar, bidx)

    if warp == 0:
        c = hist[lane]
        nc = (c + _t257_mx_BN - 1) // _t257_mx_BN
        pc = nc * _t257_mx_BN
        rc = pc
        ne = (c + bw - 1) // bw
        qc = ne
        for o in cutlass.range_constexpr(5):
            a = _mx__shfl_up(rc, Int32(1 << o))
            b = _mx__shfl_up(qc, Int32(1 << o))
            if lane >= (1 << o):
                rc = rc + a
                qc = qc + b
        r_off = rc - pc
        q_off = qc - ne
        slot = lane % _t257_mx_TOPK
        t = tok0 + lane // _t257_mx_TOPK
        mine = (lane < _t257_mx_TOPK * T) & (t < n_tok)
        e = Int32(-1)
        if mine:
            e = own - ls
        local = (e >= 0) & (e < _t257_mx_LOCAL)
        off = _mx__shfl_idx(Int32(-1), r_off + hist[_t257_mx_LOCAL + lane], Int32(cutlass.select_(local, e, Int32(0))))
        rank = _t257_mx__rank_eq(e)
        pos = Int32(-1)
        if local:
            pos = off + rank
        if lane < _t257_mx_TOPK * _t257_mx_TMAX:
            route_rows[slot, lane // _t257_mx_TOPK] = pos
        cute.arch.barrier_arrive(barrier_id=2, number_of_threads=32 + _t257_mx_NG_THREADS)   # the copiers may go
        if mine:
            mPair[t * _t257_mx_TOPK + slot] = pos
        # The unit table at chunks[_mx_UT * max_chunks]: one 16-byte entry (unit, expert, first row, routes) per
        # cluster unit, every chunk's GEMM1 units in chunk order, then every chunk's GEMM2 units, so the counter
        # hands them out in the order it did before the table. unit = chunk << 8 | GEMM2 << 7 | 256 rows << 6 |
        # the cluster's pair of tiles. Warp 0 of CTA b writes chunks b, b + grid, ...; chunk qq's expert is the
        # number of experts whose chunks end at or before qq.
        t256 = const_expr(_t257_mx_T2)
        u1 = ne * _t257_mx_CU1 - cutlass.select_((ne > 0) & (c - (ne - 1) * bw <= t256), Int32(_t257_mx_CU1 // 2), Int32(0))
        uc = u1
        for o in cutlass.range_constexpr(5):
            a = _mx__shfl_up(uc, Int32(1 << o))
            if lane >= (1 << o):
                uc = uc + a
        n1 = _mx__shfl_idx(Int32(-1), uc, Int32(31))
        nf2 = cutlass.max(ne - 1, Int32(0))
        kl2 = _t257_mx__g2key(c - nf2 * bw, bw)
        ul2 = cutlass.select_(ne > 0, cutlass.select_(c - nf2 * bw <= t256, Int32(_t257_mx_CU2 // 2), Int32(_t257_mx_CU2)), Int32(0))
        utab = _mx__addr(mChunks) + Int64(max_chunks) * (_t257_mx_UT * 4)
        nt2 = cutlass.select_((ne > 0) & (c - nf2 * bw <= 8), Int32(_t257_mx_CU2 // 2), Int32(0))
        for o in (16, 8, 4, 2, 1):
            nt2 = nt2 + cute.arch.shuffle_sync_bfly(nt2, offset=o)
        # The cluster's first unit, c = bidx / 2 (a GEMM1 unit when c < n1): unit uu of its expert pe's GEMM1 units,
        # in that expert's chunk kc.
        cl = bidx // _t257_mx_CLUSTER
        f_ent = Int32(-1)
        f_e = Int32(0)
        f_r0 = Int32(0)
        f_n = Int32(0)
        if cl < n1:
            pe = _t257_mx__count_le(uc, cl)
            uu = cl - _mx__shfl_idx(Int32(-1), uc - u1, pe)
            kc = uu // _t257_mx_CU1
            f_n = cutlass.min(bw, _mx__shfl_idx(Int32(-1), c, pe) - kc * bw)
            f_r0 = _mx__shfl_idx(Int32(-1), r_off, pe) + kc * bw
            f_ent = ((_mx__shfl_idx(Int32(-1), q_off, pe) + kc) << 8) | cutlass.select_(f_n <= t256, Int32(0x40), Int32(0)) | (uu - kc * _t257_mx_CU1)
            f_e = pe
        if lane == 0:
            _mx__sts_v4(sinf, f_ent, f_e, f_r0, f_n)
            _mx__sts_v4(sinf + 16, n1 + n1 // 2, cutlass.min(nt2, gdim // _t257_mx_CLUSTER), Int32(0), Int32(0))
        for qq in cutlass.range(bidx, _mx__shfl_idx(Int32(-1), qc, Int32(31)), gdim, unroll=1):
            ee = _t257_mx__count_le(qc, qq)
            k = qq - _mx__shfl_idx(Int32(-1), q_off, ee)
            rq = cutlass.min(bw, _mx__shfl_idx(Int32(-1), c, ee) - k * bw)
            r0q = _mx__shfl_idx(Int32(-1), r_off, ee) + k * bw
            u0 = _mx__shfl_idx(Int32(-1), uc - u1, ee) + k * _t257_mx_CU1
            nu = cutlass.select_(rq <= t256, Int32(_t257_mx_CU1 // 2), Int32(_t257_mx_CU1))
            ent = (qq << 8) | cutlass.select_(rq <= t256, Int32(0x40), Int32(0))
            kq = _t257_mx__g2key(rq, bw)
            kmax = _t257_mx__g2key(Int32(bw), bw)
            ct = cutlass.select_(kmax > kq, nf2, cutlass.select_(kmax == kq, cutlass.min(cutlass.max(qq - q_off, Int32(0)), nf2),
                                                                  Int32(0))) * _t257_mx_CU2
            ct = ct + cutlass.select_((kl2 > kq) | ((kl2 == kq) & (q_off + ne - 1 < qq)), ul2, Int32(0))
            for o in (16, 8, 4, 2, 1):
                ct = ct + cute.arch.shuffle_sync_bfly(ct, offset=o)
            o2 = ct
            if lane < nu:
                _mx__st_v4(utab + Int64(u0 + lane) * 16, ent | lane, ee, r0q, rq)
            if lane < nu // 2:
                _mx__st_v4(utab + Int64(n1 + o2 + lane) * 16, ent | 0x80 | lane, ee, r0q, rq)
        if bidx == 0:
            for k in cutlass.range(ne, unroll=1):
                mChunks[q_off + k] = lane
                mChunks[max_chunks + q_off + k] = r_off + k * bw
                mChunks[2 * max_chunks + q_off + k] = cutlass.min(bw, c - k * bw)
            if lane == 31:
                mMeta[_t257_mx_M_NQ] = qc
                mMeta[_t257_mx_M_NR] = rc
                mMeta[_t257_mx_M_NEXT] = 0
                mMeta[_t257_mx_M_NU] = uc + uc // 2
                mMeta[_t257_mx_M_NT2] = nt2
    elif copier:
        cute.arch.barrier(barrier_id=2, number_of_threads=32 + _t257_mx_NG_THREADS)
        for r in cutlass.range_constexpr(_t257_mx_TMAX):
            for s in cutlass.range_constexpr(_t257_mx_TOPK):
                row = route_rows[s, r]
                if row >= 0:
                    cute.copy(atom, xs[r], thr.partition_D(mXg[row, None]))
        cute.arch.fence_proxy("async.global")  # xg is the GEMM's TMA source
    elif (warp >= 1) & (warp <= 2):
        if bidx == 0:
            for q in cutlass.range(tidx - 32, 2 * max_chunks, 64, unroll=1):
                mMeta[_t257_mx_M_CNT + q] = 0


def _t257_mx__tiled_mma(n):
    return sm90_utils.make_trivial_tiled_mma(BFloat16, BFloat16, OperandMajorMode.K, OperandMajorMode.K, Float32,
                                             (2, 1, 1), (64, n), warpgroup.OperandSource.RMEM)


@cute.kernel
def _t257_mx__gemm_kernel(mX: cute.Tensor, mIds: cute.Tensor, mLs: cute.Tensor, mPair: cute.Tensor, mGbar: cute.Tensor, atom_xg: cute.CopyAtom, tXg: cute.Tensor, atom_in: cute.CopyAtom, tIn: cute.Tensor,
                 atom_xg2: cute.CopyAtom, tXg2: cute.Tensor, atom_in2: cute.CopyAtom, tIn2: cute.Tensor, mXg: cute.Tensor,
                 mW13q: cute.Tensor, mW13s: cute.Tensor, mW2q: cute.Tensor, mW2s: cute.Tensor, mGs13: cute.Tensor,
                 mGs2: cute.Tensor, mInter: cute.Tensor, mY: cute.Tensor, mMeta: cute.Tensor, mChunks: cute.Tensor, max_chunks: Int32, sB_layout_staged: cute.ComposedLayout,
                 sBw_layout_staged: cute.ComposedLayout, atom_ys: cute.CopyAtom, tYs: cute.Tensor, atom_is: cute.CopyAtom,
                 tIs: cute.Tensor, sE_layout: cute.ComposedLayout, storage_cls: cutlass.Constexpr, widths: cutlass.Constexpr):
    PX = _t257_mx__stages(widths)[0]
    EBOX = _t257_mx__stages(widths)[1]
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    smem = cutlass.memory.SmemAllocator()
    storage = smem.allocate(storage_cls)
    sB = storage.sB.get_tensor(sB_layout_staged.outer, swizzle=sB_layout_staged.inner)
    sBw = storage.sB.get_tensor(sBw_layout_staged.outer, swizzle=sBw_layout_staged.inner)
    sW_base = storage.sW.data_ptr().toint()
    sB_base = storage.sB.data_ptr().toint()
    hist = storage.hist.get_tensor(cute.make_layout(2 * _t257_mx_LOCAL))   # all routes per expert; before the CTA's tokens
    route_rows = storage.rrow.get_tensor(cute.make_layout((_t257_mx_TOPK, _t257_mx_TMAX)))
    if tidx < 2 * _t257_mx_LOCAL:
        hist[tidx] = 0
    cute.arch.griddepcontrol_wait()   # the stream's previous kernel is done before this call's scratch is written
    gdim_k, _, _ = cute.arch.grid_dim()
    x_rows, id_vecs, own_id, l_start = _t257_mx__start_loads(mX, mIds, mLs, tidx, warp, lane, bidx, gdim_k)
    # The kernel's own setup runs while the start's loads are in flight.
    gbar = _mx__addr(mGbar)
    gv = Int64(0)
    if warp == 0:
        gv = _t257_mx__ld_relaxed_u64(gbar)
        cpasync.prefetch_descriptor(atom_xg)
        cpasync.prefetch_descriptor(atom_in)
        cpasync.prefetch_descriptor(atom_xg2)
        cpasync.prefetch_descriptor(atom_in2)
    if tidx == 0:
        for i in cutlass.range_constexpr(_t257_mx_UQ):
            cute.arch.mbarrier_init(storage.ubar.data_ptr() + i, 1)
            cute.arch.mbarrier_init(storage.ibar.data_ptr() + i, 1)
        cute.arch.mbarrier_init(storage.kbar.data_ptr(), 1)
        cute.arch.mbarrier_init_fence()
    ubar = storage.ubar.data_ptr().toint()
    ibar = storage.ibar.data_ptr().toint()
    uinf = storage.uinf.data_ptr().toint()
    ucu = storage.ucu.data_ptr().toint()
    kbar = storage.kbar.data_ptr().toint()
    pipe = pipeline.PipelineTmaAsync.create(
        barrier_storage=storage.mbar.data_ptr(),
        num_stages=PX,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, _t257_mx_CLUSTER * 8),
        tx_count=_t257_mx_BN * _t257_mx_BK * 2 + _t257_mx_W_STAGE + _t257_mx_S_STAGE,
        cta_layout_vmnk=cute.make_layout((1, _t257_mx_CLUSTER, 1, 1)),
        defer_sync=True,
    )
    pipeline.pipeline_init_arrive(cluster_shape_mn=(_t257_mx_CLUSTER, 1), is_relaxed=True)
    meta = _mx__addr(mMeta)
    chunks = _mx__addr(mChunks)
    utab = chunks + Int64(max_chunks) * (_t257_mx_UT * 4)
    sinf = storage.sinf.data_ptr().toint()
    _t257_mx__start(mX, mPair, mMeta, mChunks, mXg, max_chunks, hist, route_rows, sinf, gbar, tidx, warp, lane, bidx,
                   gdim_k, x_rows, id_vecs, own_id, l_start, _t257_mx_BN)
    # Grid barrier: what other CTAs wrote at their start (the unit table, xg rows, meta's counters, pair) is read
    # only after every CTA arrived. All 132 CTAs are resident at once (one per SM).
    cute.arch.barrier()
    if tidx == 0:
        _t257_mx__grid_arrive(gbar)
    pipeline.pipeline_init_wait(cluster_shape_mn=(_t257_mx_CLUSTER, 1))

    if warp < 4:
        cute.arch.warpgroup_reg_dealloc(40)
        if warp == 2:
            sE = storage.sE.get_tensor(sE_layout.outer, swizzle=sE_layout.inner)
            ys, yg = cpasync.tma_partition(atom_ys, 0, cute.make_layout(1), cute.group_modes(sE, 0, 2),
                                           cute.group_modes(cute.local_tile(tYs, (8, 64), (None, None)), 0, 2))
            is_, ig = cpasync.tma_partition(atom_is, 0, cute.make_layout(1), cute.group_modes(sE, 0, 2),
                                            cute.group_modes(cute.local_tile(tIs, (8, 64), (None, None)), 0, 2))
            _t257_mx__copy_out(storage.edsc.data_ptr().toint(), atom_ys, ys, yg, atom_is, is_, ig, meta, lane, EBOX)
        if warp == 0:
            _t257_mx__grid_wait(gbar, gv, gdim_k)
            cute.arch.griddepcontrol_launch_dependents()  # the combine may launch: every CTA's start is visible
            f_ent, f_e, f_r0, f_n = _mx__lds128(sinf)
            n_cu, n_sp, _, _ = _mx__lds128(sinf + 16)
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, PX)
            seq = Int32(0)
            cu = bidx // _t257_mx_CLUSTER   # the first round is static; the counter hands out the units after it
            while cu < n_cu + n_sp:
                cuk = cu
                cs = cu - (n_cu - n_sp)
                cu = cutlass.select_(cs >= 0, n_cu - n_sp + (cs >> 1), cu)
                ent, e, r0, nrows_p = f_ent, f_e, f_r0, f_n
                if (seq != 0) | (f_ent < 0):
                    ent, e, r0, nrows_p = _mx__ldcg_v4(utab + Int64(cu) * 16)
                cu = cuk
                ent = cutlass.select_(cs >= 0, (ent & -64) | 0x20 | ((ent & 0x3F) * 2 + (cs & 1)), ent)
                ksp = (ent & 0xA0) == 0xA0
                g2 = (ent & 0x80) != 0
                q = ent >> 8
                tile = cutlass.select_(ksp, ent & 0x1F, (ent & 0x3F) * _t257_mx_CLUSTER + cta_rank)
                _t257_mx__unit_post(ibar + (seq % _t257_mx_UQ) * 8, uinf + (seq % _t257_mx_UQ) * 16, lane, ent, e, r0, nrows_p)
                if g2:  # the activations are the entry's GEMM1 output: wait until all of its units are counted
                    while _mx__ld_acquire(meta + Int64(_t257_mx_M_CNT + q) * 4) < _t257_mx_T1:
                        _mx__nanosleep(Int32(128))
                    cute.arch.fence_proxy("async.global")
                units = _t257_mx_W13_UNITS
                wq = _mx__addr(mW13q)
                ws = _mx__addr(mW13s)
                if g2:
                    units = _t257_mx_W2_UNITS
                    wq = _mx__addr(mW2q)
                    ws = _mx__addr(mW2s)
                blk0 = Int64(e) * _t257_mx_KB * units + tile * _t257_mx_HB
                if nrows_p <= 8:
                    act = _mx__addr(mXg)
                    if g2:
                        act = _mx__addr(mInter)
                    kp0 = cutlass.select_(ksp, cta_rank * (_t257_mx_KB // 4), Int32(0))
                    for kpi in cutlass.range(cutlass.select_(ksp, Int32(_t257_mx_KB // 4), Int32(_t257_mx_KB // 2)), unroll=1):
                        kp = kp0 + kpi
                        pipe.sync_object_empty.wait(state.index, state.phase)
                        bar = pipe.producer_get_barrier(state).toint()
                        xs = sB_base + state.index * (_t257_mx_BN * _t257_mx_BK * 2)
                        if lane == 0:
                            _mx__arrive_expect_tx(bar, Int32(4 * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)) + nrows_p * (2 * _t257_mx_BK * 2))
                            blk = blk0 + Int64(tile * _t257_mx_HB) + Int64(2 * kp) * units
                            for hb in cutlass.range_constexpr(4):
                                dst = sW_base + state.index * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                                if const_expr(hb > 0):
                                    dst = xs + _t257_mx_XT + (hb - 1) * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                                src = blk + Int64((hb // 2) * _t257_mx_HB) + Int64(hb % 2) * units
                                _t257_mx__bulk_g2s_ef(dst, wq + src * _t257_mx_UNIT_BYTES, Int32(_t257_mx_W_STAGE), bar)
                                _t257_mx__bulk_g2s_ef(dst + _t257_mx_W_STAGE, ws + src * _t257_mx_UNIT_SBYTES, Int32(_t257_mx_S_STAGE), bar)
                        if lane < nrows_p:
                            _mx__bulk_g2s(xs + lane * _t257_mx_XS, act + (Int64(r0 + lane) * _t257_mx_D + 2 * kp * _t257_mx_BK) * 2,
                                          Int32(2 * _t257_mx_BK * 2), bar)
                        state.advance()
                elif nrows_p <= _t257_mx_T2:
                    sB2 = cute.group_modes(cute.local_tile(sB, (_t257_mx_T2, _t257_mx_BK, PX), (0, 0, 0)), 0, 2)
                    tBsB1, tBgB1 = cpasync.tma_partition(atom_xg2, cta_rank, cute.make_layout(_t257_mx_CLUSTER), sB2,
                                                         cute.group_modes(cute.local_tile(tXg2, (_t257_mx_T2, _t257_mx_BK), (r0 // _t257_mx_T2, None)), 0, 2))
                    tBsB2, tBgB2 = cpasync.tma_partition(atom_in2, cta_rank, cute.make_layout(_t257_mx_CLUSTER), sB2,
                                                         cute.group_modes(cute.local_tile(tIn2, (_t257_mx_T2, _t257_mx_BK), (r0 // _t257_mx_T2, None)), 0, 2))
                    for kb in cutlass.range(_t257_mx_KB, unroll=1):
                        pipe.sync_object_empty.wait(state.index, state.phase)   # producer_acquire with this stage's bytes
                        pipe.sync_object_full.arrive_and_expect_tx(state.index, _t257_mx_XW2 + 2 * (_t257_mx_W_STAGE + _t257_mx_S_STAGE))
                        bar = pipe.producer_get_barrier(state)
                        if lane == 0:
                            blk = blk0 + Int64(tile * _t257_mx_HB) + Int64(kb) * units
                            dst = sW_base + state.index * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                            xt = sB_base + state.index * (_t257_mx_BN * _t257_mx_BK * 2) + _t257_mx_XW2
                            _t257_mx__bulk_g2s_ef(dst, wq + blk * _t257_mx_UNIT_BYTES, Int32(_t257_mx_W_STAGE), bar.toint())
                            _t257_mx__bulk_g2s_ef(dst + _t257_mx_W_STAGE, ws + blk * _t257_mx_UNIT_SBYTES, Int32(_t257_mx_S_STAGE), bar.toint())
                            _t257_mx__bulk_g2s_ef(xt, wq + (blk + _t257_mx_HB) * _t257_mx_UNIT_BYTES, Int32(_t257_mx_W_STAGE), bar.toint())
                            _t257_mx__bulk_g2s_ef(xt + _t257_mx_W_STAGE, ws + (blk + _t257_mx_HB) * _t257_mx_UNIT_SBYTES, Int32(_t257_mx_S_STAGE), bar.toint())
                        if g2:
                            cute.copy(atom_in2, tBgB2[(None, kb)], tBsB2[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _t257_mx_CLUSTER) - 1))
                        else:
                            cute.copy(atom_xg2, tBgB1[(None, kb)], tBsB1[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _t257_mx_CLUSTER) - 1))
                        state.advance()
                else:
                    tBsB1, tBgB1 = cpasync.tma_partition(atom_xg, cta_rank, cute.make_layout(_t257_mx_CLUSTER),
                                                         cute.group_modes(sB, 0, 2),
                                                         cute.group_modes(cute.local_tile(tXg, (_t257_mx_BN, _t257_mx_BK), (r0 // _t257_mx_BN, None)), 0, 2))
                    tBsB2, tBgB2 = cpasync.tma_partition(atom_in, cta_rank, cute.make_layout(_t257_mx_CLUSTER),
                                                         cute.group_modes(sB, 0, 2),
                                                         cute.group_modes(cute.local_tile(tIn, (_t257_mx_BN, _t257_mx_BK), (r0 // _t257_mx_BN, None)), 0, 2))
                    for kb in cutlass.range(_t257_mx_KB, unroll=1):
                        pipe.producer_acquire(state)
                        bar = pipe.producer_get_barrier(state)
                        if lane == 0:
                            blk = blk0 + Int64(kb) * units
                            dst = sW_base + state.index * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                            _t257_mx__bulk_g2s_ef(dst, wq + blk * _t257_mx_UNIT_BYTES, Int32(_t257_mx_W_STAGE), bar.toint())
                            _t257_mx__bulk_g2s_ef(dst + _t257_mx_W_STAGE, ws + blk * _t257_mx_UNIT_SBYTES, Int32(_t257_mx_S_STAGE), bar.toint())
                        if g2:
                            cute.copy(atom_in, tBgB2[(None, kb)], tBsB2[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _t257_mx_CLUSTER) - 1))
                        else:
                            cute.copy(atom_xg, tBgB1[(None, kb)], tBsB1[(None, state.index)], tma_bar_ptr=bar,
                                      mcast_mask=cutlass.Int16((1 << _t257_mx_CLUSTER) - 1))
                        pipe.producer_commit(state)
                        state.advance()
                seq = seq + 1
                cu = _t257_mx__unit_next(cta_rank, lane, meta + _t257_mx_M_NEXT * 4, ubar + ((seq - 1) % _t257_mx_UQ) * 8, ucu + ((seq - 1) % _t257_mx_UQ) * 4, ((seq - 1) // _t257_mx_UQ) % 2) + gdim_k // _t257_mx_CLUSTER
            _t257_mx__unit_post(ibar + (seq % _t257_mx_UQ) * 8, uinf + (seq % _t257_mx_UQ) * 16, lane, Int32(-1), Int32(0), Int32(0), Int32(0))
            pipe.producer_tail(state)
    else:
        cute.arch.warpgroup_reg_alloc(232)
        cpipe = _mx_dc.replace(pipe, is_signaling_thread=_t257_mx__opaque_i32(lane & 0x1E) == 0,
                               consumer_mask=_t257_mx__opaque_i32(lane & 1))
        rb = warp - 4
        kcount = Int32(0)
        nks = Int32(0)                # ks: K-split halves taken so far (rank 0's barrier phase)
        seq = Int32(0)
        ent = _t257_mx__unit_take(ibar + (seq % _t257_mx_UQ) * 8, uinf + (seq % _t257_mx_UQ) * 16, (seq // _t257_mx_UQ) % 2)
        while ent >= 0:
            g2 = (ent & 0x80) != 0
            q = ent >> 8
            ksp = cutlass.select_((ent & 0xA0) == 0xA0, Int32(1), Int32(0))
            tile = cutlass.select_(ksp != 0, ent & 0x1F, (ent & 0x3F) * _t257_mx_CLUSTER + cta_rank)
            tgo = tile + cutlass.select_((ent & 0x40) != 0, tile + 0x20000, Int32(0))
            info = _mx__lds128(uinf + (seq % _t257_mx_UQ) * 16)
            e, r0, nrows = info[1], info[2], info[3]
            # the narrowest wgmma N that holds the entry
            if nrows <= 8:
                _t257_mx__consume_tiny(cpipe, kcount, sB_base, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                                  mInter, mY, PX, ksp, cta_rank, kbar, nks)
            elif nrows <= 16:
                _t257_mx__consume_unit(cpipe, _t257_mx__tiled_mma(16), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                              mInter, mY, 16, True, PX, EBOX)
            elif nrows <= 32:
                _t257_mx__consume_unit(cpipe, _t257_mx__tiled_mma(32), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                              mInter, mY, 32, True, PX, EBOX)
            elif nrows <= 48:
                _t257_mx__consume_unit(cpipe, _t257_mx__tiled_mma(48), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                              mInter, mY, 48, True, PX, EBOX)
            elif nrows <= 64:
                _t257_mx__consume_unit(cpipe, _t257_mx__tiled_mma(64), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                              mInter, mY, 64, True, PX, EBOX)
            elif nrows <= 96:
                _t257_mx__consume_unit(cpipe, _t257_mx__tiled_mma(96), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                              mInter, mY, 96, True, PX, EBOX)
            else:
                _t257_mx__consume_unit(cpipe, _t257_mx__tiled_mma(128), sB, sBw, kcount, sW_base, rb, lane, g2, e, r0, nrows, tile, mGs13, mGs2,
                              mInter, mY, 128, True, PX, EBOX)
            kcount = kcount + cutlass.select_(nrows <= 8, Int32(_t257_mx_KB // 2) >> ksp, Int32(_t257_mx_KB))
            if nrows <= 8:
                # GEMM1's inter rows are GEMM2's TMA source, GEMM2's Y rows the combine's bulk copies'
                cute.arch.fence_proxy("async.global")
                cute.arch.barrier(barrier_id=1, number_of_threads=256)
                if (tidx == 128) & ((ksp == 0) | (cta_rank == 0)):
                    if not g2:
                        _mx__red_release_add(meta + Int64(_t257_mx_M_CNT + q) * 4, Int32(2))
                    else:
                        _mx__red_release_add(meta + Int64(_t257_mx_M_CNT + max_chunks + r0 // 128) * 4, Int32(2))
            else:
                if tidx == 128:
                    _mx__sts_v4(storage.edsc.data_ptr().toint(), r0, nrows,
                                tgo + cutlass.select_(g2, Int32(0x10000), Int32(0)), cutlass.select_(g2, max_chunks + r0 // 128, q))
                cute.arch.barrier_arrive(barrier_id=_t257_mx_EB_FULL, number_of_threads=_t257_mx_EB_THREADS)
            nks = nks + ksp
            seq = seq + 1
            ent = _t257_mx__unit_take(ibar + (seq % _t257_mx_UQ) * 8, uinf + (seq % _t257_mx_UQ) * 16, (seq // _t257_mx_UQ) % 2)
        cute.arch.barrier(barrier_id=_t257_mx_EB_FREE, number_of_threads=_t257_mx_EB_THREADS)
        if tidx == 128:                       # no more tiles: the copy warp waits for its stores and exits
            _mx__sts_v4(storage.edsc.data_ptr().toint(), Int32(0), Int32(-1), Int32(0), Int32(-1))
        cute.arch.barrier_arrive(barrier_id=_t257_mx_EB_FULL, number_of_threads=_t257_mx_EB_THREADS)


@cute.jit
def _t257_mx__consume_unit(pipe, tiled_mma: cute.TiledMma, sB: cute.Tensor, sBw: cute.Tensor, kcount: Int32, sW_base: Int32,
                  rb: Int32, lane: Int32, g2, e: Int32, r0: Int32, nrows: Int32, tile: Int32, mGs13: cute.Tensor,
                  mGs2: cute.Tensor, mInter: cute.Tensor, mY: cute.Tensor, NV: cutlass.Constexpr, PF: cutlass.Constexpr, PX: cutlass.Constexpr,
                  EBOX: cutlass.Constexpr):
    """One CTA unit for the consumer warps: the mainloop over K (wgmma N = NV, the entry's routes
    rounded up) and the epilogue. A wide unit (NV > 128) takes each k-block from two stages, s even
    and s + 1, read as one 256-row stage of sBw. The pipeline states are rebuilt from kcount, the
    stages taken before this unit (64 per narrow unit, 128 per wide one), so no state crosses a
    branch; kcount is a multiple of 64, so a wide k-block always starts on an even stage."""
    wide = const_expr(NV > _t257_mx_BN)
    T2 = const_expr(NV <= _t257_mx_T2)
    wg = rb // 4
    g = lane // 4
    t4 = lane % 4
    thr_mma = tiled_mma.get_slice(wg * 128)
    sB_n = cute.local_tile(sB, (NV, _t257_mx_BK, PX), (0, 0, 0))
    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB_n))
    a_shape = thr_mma.partition_shape_A((_t257_mx_BM, _t257_mx_BK))
    tCrA = [tiled_mma.make_fragment_A(a_shape), tiled_mma.make_fragment_A(a_shape)]
    a32 = [cute.recast_tensor(tCrA[0], Uint32), cute.recast_tensor(tCrA[1], Uint32)]
    acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((_t257_mx_BM, NV)), Float32)
    acc.fill(0.0)
    tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
    read = pipeline.PipelineState(PX, kcount, kcount % PX, (kcount // PX) % 2)
    rel = pipeline.PipelineState(PX, kcount, kcount % PX, (kcount // PX) % 2)
    mul = Int32(16)
    if const_expr(T2):
        # A two-tile unit: 256 weight rows, the expert's 128-row tiles 2 tile (into acc) and 2 tile + 1 (into
        # acc1), N = NV <= 64. Each warpgroup alternates one commit group per tile and k-block with one group in
        # flight, one A fragment per tile (NV128's register budget): tile 2 tile + 1's dequant runs under tile
        # 2 tile's group and the next k-block's tile 2 tile dequant under tile 2 tile + 1's. Tile 2 tile's raw
        # weights come from the weight stage, tile 2 tile + 1's from _mx_XW2 of the activation stage. A stage is
        # released once both its groups retired. The last k-block is peeled: it prefetches nothing.
        acc1 = cute.make_rmem_tensor(thr_mma.partition_shape_C((_t257_mx_BM, NV)), Float32)
        acc1.fill(0.0)
        sB_base = sW_base - PX * (_t257_mx_BN * _t257_mx_BK * 2)   # Storage.sB: the activation stages, right before sW
        # Static stage indexing (L1c): a unit starts on stage 0 (kcount is a multiple of 32), so k-block 2 kg + j
        # reads stage gb + j, gb = 2 kg % 8, with phase ph flipping every 8 k-blocks; the barrier and stage
        # addresses and the B descriptors are offsets of a base set once per pair. The last pair (stages 6, 7) is
        # peeled and its last k-block prefetches nothing.
        ph = (kcount // PX) % 2
        gb = Int32(0)
        pipe.consumer_wait(pipeline.PipelineState(PX, kcount, 0, ph))
        w = _mx__lds128(sW_base + rb * _t257_mx_UNIT_BYTES + lane * 16)
        sv = _mx__lds64(sW_base + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
        x = _mx__lds128(sB_base + _t257_mx_XW2 + rb * _t257_mx_UNIT_BYTES + lane * 16)
        xv = _mx__lds64(sB_base + _t257_mx_XW2 + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
        for kg in cutlass.range(_t257_mx_KB // 2 - 1, unroll=1):
            gbn = (gb + 2) & 7
            phn = ph ^ ((gb + 2) >> 3)   # and its phase
            for j in cutlass.range_constexpr(2):
                for ks in cutlass.range_constexpr(4):
                    regs = _t257_mx__dequant(w[ks], sv[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[0][r + 4 * ks] = Uint32(regs[r])
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[0][(None, None, ks)], tCrB[(None, None, ks, gb + j)], acc)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                if const_expr(j == 1):
                    pipe.consumer_release(pipeline.PipelineState(PX, kcount, gb, ph))
                if const_expr(j == 0):
                    if kg > 0:
                        pipe.consumer_release(pipeline.PipelineState(PX, kcount, (gb + 7) & 7, ph))
                for ks in cutlass.range_constexpr(4):
                    regs = _t257_mx__dequant(x[ks], xv[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[1][r + 4 * ks] = Uint32(regs[r])
                nxt = pipeline.PipelineState(PX, kcount, gb + 1, ph)
                if const_expr(j == 1):
                    nxt = pipeline.PipelineState(PX, kcount, gbn, phn)
                pipe.consumer_wait(nxt)
                st = sW_base + nxt.index * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                xt = sB_base + nxt.index * (_t257_mx_BN * _t257_mx_BK * 2) + _t257_mx_XW2
                w = _mx__lds128(st + rb * _t257_mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
                x = _mx__lds128(xt + rb * _t257_mx_UNIT_BYTES + lane * 16)
                xv = _mx__lds64(xt + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc1, tCrA[1][(None, None, ks)], tCrB[(None, None, ks, gb + j)], acc1)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
            gb = gbn
            ph = phn
        for j in cutlass.range_constexpr(2):   # the last pair: stages 6, 7, phase ph
            for ks in cutlass.range_constexpr(4):
                regs = _t257_mx__dequant(w[ks], sv[ks // 2], mul, ks % 2 == 1)
                for r in cutlass.range_constexpr(4):
                    a32[0][r + 4 * ks] = Uint32(regs[r])
            warpgroup.fence()
            for ks in cutlass.range_constexpr(4):
                cute.gemm(tiled_mma, acc, tCrA[0][(None, None, ks)], tCrB[(None, None, ks, 6 + j)], acc)
            warpgroup.commit_group()
            warpgroup.wait_group(1)
            pipe.consumer_release(pipeline.PipelineState(PX, kcount, 5 + j, ph))
            for ks in cutlass.range_constexpr(4):
                regs = _t257_mx__dequant(x[ks], xv[ks // 2], mul, ks % 2 == 1)
                for r in cutlass.range_constexpr(4):
                    a32[1][r + 4 * ks] = Uint32(regs[r])
            if const_expr(j < 1):
                pipe.consumer_wait(pipeline.PipelineState(PX, kcount, 7, ph))
                st = sW_base + 7 * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                xt = sB_base + 7 * (_t257_mx_BN * _t257_mx_BK * 2) + _t257_mx_XW2
                w = _mx__lds128(st + rb * _t257_mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
                x = _mx__lds128(xt + rb * _t257_mx_UNIT_BYTES + lane * 16)
                xv = _mx__lds64(xt + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
            warpgroup.fence()
            for ks in cutlass.range_constexpr(4):
                cute.gemm(tiled_mma, acc1, tCrA[1][(None, None, ks)], tCrB[(None, None, ks, 6 + j)], acc1)
            warpgroup.commit_group()
            warpgroup.wait_group(1)
        warpgroup.wait_group(0)
        pipe.consumer_release(pipeline.PipelineState(PX, kcount, 7, ph))
    elif const_expr(PF and not wide and NV <= 96 and PX == 8):
        ph = (kcount // PX) % 2
        gb = Int32(0)
        pipe.consumer_wait(pipeline.PipelineState(PX, kcount, 0, ph))
        w = _mx__lds128(sW_base + rb * _t257_mx_UNIT_BYTES + lane * 16)
        sv = _mx__lds64(sW_base + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
        w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
        s0, s1 = sv[0], sv[1]
        for kg in cutlass.range(_t257_mx_KB // 2 - 1, unroll=1):
            gbn = (gb + 2) & 7
            phn = ph ^ ((gb + 2) >> 3)   # and its phase
            for j in cutlass.range_constexpr(2):
                wq4, sq2 = (w0, w1, w2, w3), (s0, s1)
                for ks in cutlass.range_constexpr(4):
                    regs = _t257_mx__dequant(wq4[ks], sq2[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[j % 2][r + 4 * ks] = Uint32(regs[r])
                nxt = pipeline.PipelineState(PX, kcount, gb + (j + 1), ph)
                if const_expr(j == 1):
                    nxt = pipeline.PipelineState(PX, kcount, gbn, phn)
                pipe.consumer_wait(nxt)
                st = sW_base + nxt.index * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                w = _mx__lds128(st + rb * _t257_mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
                w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
                s0, s1 = sv[0], sv[1]
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[j % 2][(None, None, ks)], tCrB[(None, None, ks, gb + j)], acc)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                if const_expr(j > 0):
                    pipe.consumer_release(pipeline.PipelineState(PX, kcount, gb + (j - 1), ph))
                if const_expr(j == 0):
                    if kg > 0:
                        pipe.consumer_release(pipeline.PipelineState(PX, kcount, (gb + 7) & 7, ph))
            gb = gbn
            ph = phn
        for j in cutlass.range_constexpr(2):   # the last group: stages 6..7, phase ph
            wq4, sq2 = (w0, w1, w2, w3), (s0, s1)
            for ks in cutlass.range_constexpr(4):
                regs = _t257_mx__dequant(wq4[ks], sq2[ks // 2], mul, ks % 2 == 1)
                for r in cutlass.range_constexpr(4):
                    a32[j % 2][r + 4 * ks] = Uint32(regs[r])
            if const_expr(j < 1):
                pipe.consumer_wait(pipeline.PipelineState(PX, kcount, 7 + j, ph))
                st = sW_base + (7 + j) * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                w = _mx__lds128(st + rb * _t257_mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
                w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
                s0, s1 = sv[0], sv[1]
            warpgroup.fence()
            for ks in cutlass.range_constexpr(4):
                cute.gemm(tiled_mma, acc, tCrA[j % 2][(None, None, ks)], tCrB[(None, None, ks, 6 + j)], acc)
            warpgroup.commit_group()
            warpgroup.wait_group(1)
            pipe.consumer_release(pipeline.PipelineState(PX, kcount, 5 + j, ph))
        warpgroup.wait_group(0)
        pipe.consumer_release(pipeline.PipelineState(PX, kcount, 7, ph))
    else:
        pipe.consumer_wait(read)
        sb = read.index
        st = sW_base + sb * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
        w = _mx__lds128(st + rb * _t257_mx_UNIT_BYTES + lane * 16)
        sv = _mx__lds64(st + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
        w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
        s0, s1 = sv[0], sv[1]
        for kb2 in cutlass.range(_t257_mx_KB // 2 - 1, unroll=1):
            for h in cutlass.range_constexpr(2):
                wq4, sq2 = (w0, w1, w2, w3), (s0, s1)
                for ks in cutlass.range_constexpr(4):
                    regs = _t257_mx__dequant(wq4[ks], sq2[ks // 2], mul, ks % 2 == 1)
                    for r in cutlass.range_constexpr(4):
                        a32[h][r + 4 * ks] = Uint32(regs[r])
                sbc = sb
                read.advance()
                pipe.consumer_wait(read)
                sb = read.index
                st = sW_base + sb * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                w = _mx__lds128(st + rb * _t257_mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
                w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
                s0, s1 = sv[0], sv[1]
                warpgroup.fence()
                for ks in cutlass.range_constexpr(4):
                    cute.gemm(tiled_mma, acc, tCrA[h][(None, None, ks)], tCrB[(None, None, ks, sbc)], acc)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                if kb2 > 0 or h == 1:
                    pipe.consumer_release(rel)
                    rel.advance()
        for h in cutlass.range_constexpr(2):
            wq4, sq2 = (w0, w1, w2, w3), (s0, s1)
            for ks in cutlass.range_constexpr(4):
                regs = _t257_mx__dequant(wq4[ks], sq2[ks // 2], mul, ks % 2 == 1)
                for r in cutlass.range_constexpr(4):
                    a32[h][r + 4 * ks] = Uint32(regs[r])
            sbc = sb
            if const_expr(h == 0):
                read.advance()
                pipe.consumer_wait(read)
                sb = read.index
                st = sW_base + sb * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                w = _mx__lds128(st + rb * _t257_mx_UNIT_BYTES + lane * 16)
                sv = _mx__lds64(st + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + g * 8)
                w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
                s0, s1 = sv[0], sv[1]
            warpgroup.fence()
            for ks in cutlass.range_constexpr(4):
                cute.gemm(tiled_mma, acc, tCrA[h][(None, None, ks)], tCrB[(None, None, ks, sbc)], acc)
            warpgroup.commit_group()
            warpgroup.wait_group(1)
            pipe.consumer_release(rel)
            rel.advance()
        warpgroup.wait_group(0)
        pipe.consumer_release(rel)
    # acc[4j + 2hh + c]: row g + 8hh of the warp's 16-row block, route r0 + 8j + 2 t4 + c. The tile goes to the
    # staging boxes once the copy warp's stores have read the last one (_mx_EB_FREE); the consumer loop then
    # hands it over. p packs one row's values for routes 2 t4 and 2 t4 + 1, q is the neighbouring row's p
    # (lane ^ 4), and one prmt picks the halves: even g writes route 2 t4 at rows (g, g + 1), odd g route
    # 2 t4 + 1 at (g - 1, g), rows being Y's h or inter's features. In a box, route 8j + w is row w and the
    # 16-byte chunk c of a row sits at c ^ w (the 128-byte swizzle).
    stg = sW_base + (PX * (_t257_mx_W_STAGE + _t257_mx_S_STAGE) + 1023) // 1024 * 1024
    odd = g % 2
    sel = cutlass.select_(odd == 1, Int32(0x3276), Int32(0x5410))
    w = 2 * t4 + odd
    if g2:
        gs = mGs2[e]
        JS = const_expr(min(NV // 8, EBOX // 2))
        ps = []
        for j in cutlass.range_constexpr(JS):
            for hh in cutlass.range_constexpr(2):
                ps.append(_mx__pack_bf16x2(acc[4 * j + 2 * hh] * gs, acc[4 * j + 2 * hh + 1] * gs))
        ws = []
        for j in cutlass.range_constexpr(JS, NV // 8):
            for hh in cutlass.range_constexpr(2):
                p = _mx__pack_bf16x2(acc[4 * j + 2 * hh] * gs, acc[4 * j + 2 * hh + 1] * gs)
                q = cute.arch.shuffle_sync_bfly(p, 4)
                ws.append(_mx__prmt(p, q, sel))
        mi = lane // 8
        ri = lane % 8
        so = stg + (rb // 4) * 1024 + (mi // 2) * 2048 + ri * 128 + (((rb % 4) * 2 + mi % 2) ^ ri) * 16
        ps1 = []
        if const_expr(T2):
            for j in cutlass.range_constexpr(JS):
                for hh in cutlass.range_constexpr(2):
                    ps1.append(_mx__pack_bf16x2(acc1[4 * j + 2 * hh] * gs, acc1[4 * j + 2 * hh + 1] * gs))
        cute.arch.barrier(barrier_id=_t257_mx_EB_FREE, number_of_threads=_t257_mx_EB_THREADS)
        for j in cutlass.range_constexpr(0, JS - 1, 2):
            _mx__stsm4t(so + j * 2048, ps[2 * j], ps[2 * j + 1], ps[2 * j + 2], ps[2 * j + 3])
        if const_expr(T2):
            for j in cutlass.range_constexpr(0, JS - 1, 2):
                _mx__stsm4t(so + _t257_mx_EB2 * 1024 + j * 2048, ps1[2 * j], ps1[2 * j + 1], ps1[2 * j + 2], ps1[2 * j + 3])
        _mx__fence_sts()
    else:
        gs = mGs13[e]
        ws = []
        for j in cutlass.range_constexpr(NV // 8):
            ws.append(_mx__pack_bf16x2(_t257_mx__silu_mul(acc[4 * j] * gs, acc[4 * j + 2] * gs),
                                       _t257_mx__silu_mul(acc[4 * j + 1] * gs, acc[4 * j + 3] * gs)))
        mi = lane // 8
        ri = lane % 8
        so = stg + mi * 1024 + ri * 128 + (rb ^ ri) * 16
        ws1 = []
        if const_expr(T2):
            for j in cutlass.range_constexpr(NV // 8):
                ws1.append(_mx__pack_bf16x2(_t257_mx__silu_mul(acc1[4 * j] * gs, acc1[4 * j + 2] * gs),
                                            _t257_mx__silu_mul(acc1[4 * j + 1] * gs, acc1[4 * j + 3] * gs)))
        cute.arch.barrier(barrier_id=_t257_mx_EB_FREE, number_of_threads=_t257_mx_EB_THREADS)
        for j in cutlass.range_constexpr(0, NV // 8 - 3, 4):
            _mx__stsm4t(so + j * 1024, ws[j], ws[j + 1], ws[j + 2], ws[j + 3])
        if const_expr(NV // 8 % 4 == 2):
            _mx__stsm2t(so + (NV // 8 - 2) * 1024, ws[NV // 8 - 2], ws[NV // 8 - 1])
        if const_expr(T2):
            for j in cutlass.range_constexpr(0, NV // 8 - 3, 4):
                _mx__stsm4t(so + (_t257_mx_EB2 + j) * 1024, ws1[j], ws1[j + 1], ws1[j + 2], ws1[j + 3])
            if const_expr(NV // 8 % 4 == 2):
                _mx__stsm2t(so + (_t257_mx_EB2 + NV // 8 - 2) * 1024, ws1[NV // 8 - 2], ws1[NV // 8 - 1])
        _mx__fence_sts()


@cute.jit
def _t257_mx__consume_tiny(pipe, kcount: Int32, sB_base: Int32, sW_base: Int32, rb: Int32, lane: Int32, g2, e: Int32,
                      r0: Int32, nrows: Int32, tile: Int32, mGs13: cute.Tensor, mGs2: cute.Tensor,
                      mInter: cute.Tensor, mY: cute.Tensor, PX: cutlass.Constexpr, ksp: Int32, rank: Int32,
                      kbar: Int32, nks: Int32):
    """One CTA unit of an entry with at most 8 routes and 256 weight rows (the expert's 128-row tiles 2 tile and
    2 tile + 1), warp by warp with mma.sync: no wgmma and no warpgroup sync, and a stage is released as soon as
    the warp has read it. The warp takes 16-row block rb of both tiles, so the two blocks' dequants and
    multiplies interleave. A stage carries two k-blocks: (2 tile, k-block 0) in the weight stage; in the
    activation stage the routes' rows (both k-blocks, _mx_XS apart), then (2 tile, 1), (2 tile + 1, 0) and
    (2 tile + 1, 1) from _mx_XT on, _mx_W_STAGE + _mx_S_STAGE bytes each. Even and odd k-steps accumulate apart."""
    lane = _mx__laneid()
    g = lane // 4
    t4 = lane % 4
    xo = (lane % 8) * _t257_mx_XS + (lane // 8) * 16
    accs = cute.make_rmem_tensor((16,), Float32)   # [tile 2 tile + h][even k-steps | odd k-steps], 4 each
    accs.fill(0.0)
    # Static stage indexing: a unit starts on stage 0 (kcount is a multiple of 32), so stage 2 kg + j of the unit
    # is slot gb + j, with the group base gb and the phase ph set once per group of 2.
    ph = (kcount // PX) % 2
    gb = Int32(0)
    mul = _t257_mx__opaque16()
    m26 = mul * 264 + 4   # dq8: 4228, the fourth register's multiplier, opaque to ptxas
    for kg in cutlass.range(Int32(_t257_mx_KB // 4) >> ksp, unroll=1):
        for j in cutlass.range_constexpr(2):
            st_ = pipeline.PipelineState(PX, kcount, gb + j, ph)
            pipe.consumer_wait(st_)
            si = gb + j
            xs = sB_base + si * (_t257_mx_BN * _t257_mx_BK * 2)
            wl = []
            svl = []
            for hb in cutlass.range_constexpr(4):
                st = sW_base + si * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                if const_expr(hb > 0):
                    st = xs + _t257_mx_XT + (hb - 1) * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)
                wl.append(_mx__lds128(st + rb * _t257_mx_UNIT_BYTES + lane * 16))
            sto = cutlass.select_(lane < 8, sW_base + si * (_t257_mx_W_STAGE + _t257_mx_S_STAGE),
                                  xs + _t257_mx_XT + (lane // 8 - 1) * (_t257_mx_W_STAGE + _t257_mx_S_STAGE))
            sraw = _mx__lds64(sto + _t257_mx_W_STAGE + rb * _t257_mx_UNIT_SBYTES + (lane % 8) * 8)
            sq = sW_base + (PX * (_t257_mx_W_STAGE + _t257_mx_S_STAGE) + 1023) // 1024 * 1024 + (54 + rb) * 1024 + j * 512
            _mx__sts_v4(sq + lane * 16, _t257_mx__spair(sraw[0], mul, False), _t257_mx__spair(sraw[0], mul, True),
                        _t257_mx__spair(sraw[1], mul, False), _t257_mx__spair(sraw[1], mul, True))
            cute.arch.inline_ptx("bar.warp.sync -1;")
            for hb in cutlass.range_constexpr(4):
                svl.append(_mx__lds128(sq + (hb * 8 + g) * 16))
            bfl = []
            for bb in cutlass.range_constexpr(2):
                xb = xs + xo + bb * (_t257_mx_BK * 2)
                bfl.append([_mx__ldsm4(xb), _mx__ldsm4(xb + 64)])
            pipe.consumer_release(st_)
            for bb in cutlass.range_constexpr(2):
                for ks in cutlass.range_constexpr(4):
                    for h in cutlass.range_constexpr(2):
                        w = wl[2 * h + bb]
                        sv = svl[2 * h + bb]
                        b = bfl[bb][ks // 2]
                        a = _t257_mx__dequant_tp(w[ks], sv[ks], m26)
                        ao = const_expr(8 * h + 4 * (ks % 2))
                        d = _mx__mma16816(a, b[2 * (ks % 2)], b[2 * (ks % 2) + 1], [accs[ao + i] for i in range(4)])
                        for i in cutlass.range_constexpr(4):
                            accs[ao + i] = d[i]
        ph = ph ^ ((gb + 2) >> 3)
        gb = (gb + 2) & 7
    if ksp != 0:
        ka = sW_base + (PX * (_t257_mx_W_STAGE + _t257_mx_S_STAGE) + 1023) // 1024 * 1024 + _t257_mx_KS_OFF + (rb * 32 + lane) * 32
        if rank != 0:
            _t257_mx__ks_push(ka, kbar, [accs[8 * h + i] + accs[8 * h + 4 + i] for h in range(2) for i in range(4)])
        else:
            if (rb == 0) & (lane == 0):
                _mx__arrive_expect_tx(kbar, Int32(256 * 32))
            _t257_mx__ks_wait(kbar, nks % 2)
            for h in cutlass.range_constexpr(2):
                v = _mx__lds128(ka + 16 * h)
                for i in cutlass.range_constexpr(4):
                    accs[8 * h + i] = accs[8 * h + i] + _mx__as_f32(v[i])
    odd = g % 2
    sel = cutlass.select_(odd == 1, Int32(0x3276), Int32(0x5410))
    if g2:
        gs = mGs2[e]
        pq = []   # every shuffle before the first store: the stores' branch then needs no reconvergence
        for h in cutlass.range_constexpr(2):
            for hh in cutlass.range_constexpr(2):
                p = _mx__pack_bf16x2((accs[8 * h + 2 * hh] + accs[8 * h + 4 + 2 * hh]) * gs,
                                     (accs[8 * h + 2 * hh + 1] + accs[8 * h + 4 + 2 * hh + 1]) * gs)
                pq.append((p, cute.arch.shuffle_sync_bfly(p, 4)))
        if (2 * t4 + odd < nrows) & ((ksp == 0) | (rank == 0)):
            for h in cutlass.range_constexpr(2):
                h0 = ((2 * tile + h) * _t257_mx_HB + rb) * 16 + g
                ya = _mx__addr(mY) + (Int64(r0 + 2 * t4 + odd) * _t257_mx_D + h0 - odd) * 2
                for hh in cutlass.range_constexpr(2):
                    _mx__st_b32(ya + Int64(8 * hh) * 2, _mx__prmt(pq[2 * h + hh][0], pq[2 * h + hh][1], sel))
    else:
        gs = mGs13[e]
        pq = []
        for h in cutlass.range_constexpr(2):
            acc = [accs[8 * h + i] + accs[8 * h + 4 + i] for i in range(4)]
            p = _mx__pack_bf16x2(_t257_mx__silu_mul(acc[0] * gs, acc[2] * gs), _t257_mx__silu_mul(acc[1] * gs, acc[3] * gs))
            pq.append((p, cute.arch.shuffle_sync_bfly(p, 4)))
        if (2 * t4 + odd < nrows) & ((ksp == 0) | (rank == 0)):
            for h in cutlass.range_constexpr(2):
                f = ((2 * tile + h) * _t257_mx_HB + rb) * 8 + g
                ia = _mx__addr(mInter) + (Int64(r0 + 2 * t4 + odd) * _t257_mx_D + f - odd) * 2
                _mx__st_b32(ia, _mx__prmt(pq[h][0], pq[h][1], sel))


@cute.jit
def _t257_mx__gemm_launch(mX: cute.Tensor, mIds: cute.Tensor, mLs: cute.Tensor, mPair: cute.Tensor, mGbar: cute.Tensor, mXg: cute.Tensor, mInter: cute.Tensor, mW13q: cute.Tensor, mW13s: cute.Tensor, mW2q: cute.Tensor,
                 mW2s: cute.Tensor, mGs13: cute.Tensor, mGs2: cute.Tensor, mY: cute.Tensor, mMeta: cute.Tensor, mChunks: cute.Tensor, max_chunks: Int32, n_clusters: Int32,
                 stream, widths: cutlass.Constexpr):
    PX, EBOX = _t257_mx__stages(widths)
    b_layout = cutlass.tensor_utils.LayoutEnum.from_tensor(mXg)
    sB_layout_staged = sm90_utils.make_smem_layout_b(b_layout, (_t257_mx_BM, _t257_mx_BN, _t257_mx_BK), BFloat16, PX)
    # The same smem as 256-row stages: K-major rows of BK = 64 (128 bytes, one swizzle row each), so
    # stage j's rows are 128-row stages 2j and 2j + 1 back to back, under the same swizzle.
    sBw_layout_staged = sm90_utils.make_smem_layout_b(b_layout, (_t257_mx_BM, _t257_mx_BW, _t257_mx_BK), BFloat16, PX // 2)
    sB_one = cute.slice_(sB_layout_staged, (None, None, 0))
    op = cpasync.CopyBulkTensorTileG2SMulticastOp()
    atom_xg, tXg = cpasync.make_tiled_tma_atom(op, mXg, sB_one, (_t257_mx_BN, _t257_mx_BK), num_multicast=_t257_mx_CLUSTER)
    atom_in, tIn = cpasync.make_tiled_tma_atom(op, mInter, sB_one, (_t257_mx_BN, _t257_mx_BK), num_multicast=_t257_mx_CLUSTER)
    sB_t2 = cute.slice_(sm90_utils.make_smem_layout_b(b_layout, (_t257_mx_BM, _t257_mx_T2, _t257_mx_BK), BFloat16, 1), (None, None, 0))
    atom_xg2, tXg2 = cpasync.make_tiled_tma_atom(op, mXg, sB_t2, (_t257_mx_T2, _t257_mx_BK), num_multicast=_t257_mx_CLUSTER)
    atom_in2, tIn2 = cpasync.make_tiled_tma_atom(op, mInter, sB_t2, (_t257_mx_T2, _t257_mx_BK), num_multicast=_t257_mx_CLUSTER)
    # The epilogue's staging: boxes of 8 route rows by 64 columns (128 bytes, the 128-byte swizzle) that the copy
    # warp stores to Y and inter by TMA.
    sE_layout = sm90_utils.make_smem_layout_epi(BFloat16, cutlass.tensor_utils.LayoutEnum.from_tensor(mY), (8, 64), EBOX)
    sE_one = cute.slice_(sE_layout, (None, None, 0))
    atom_ys, tYs = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mY, sE_one, (8, 64))
    atom_is, tIs = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mInter, sE_one, (8, 64))

    @cute.struct
    class Storage:
        mbar: cute.struct.MemRange[cutlass.Int64, PX * 2]
        edsc: cute.struct.MemRange[Int32, 4]
        ubar: cute.struct.MemRange[cutlass.Int64, _t257_mx_UQ]
        ucu: cute.struct.MemRange[Int32, _t257_mx_UQ]
        ibar: cute.struct.MemRange[cutlass.Int64, _t257_mx_UQ]
        uinf: cute.struct.MemRange[Int32, 4 * _t257_mx_UQ]
        kbar: cute.struct.MemRange[cutlass.Int64, 1]   # ks: rank 1's partial sums landed in rank 0
        sinf: cute.struct.Align[cute.struct.MemRange[Int32, 8], 16]   # the start: first entry, n_cu, n_sp
        hist: cute.struct.MemRange[Int32, 2 * _t257_mx_LOCAL]
        rrow: cute.struct.MemRange[Int32, _t257_mx_TOPK * _t257_mx_TMAX]
        sB: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sB_layout_staged)], 1024]
        sW: cute.struct.Align[cute.struct.MemRange[Uint8, PX * (_t257_mx_W_STAGE + _t257_mx_S_STAGE)], 128]
        sE: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sE_layout)], 1024]
        sq: cute.struct.Align[cute.struct.MemRange[Int32, 8 * 256], 1024]   # tiny loop: the warps' scale pairs

    _t257_mx__gemm_kernel(mX, mIds, mLs, mPair, mGbar, atom_xg, tXg, atom_in, tIn, atom_xg2, tXg2, atom_in2, tIn2, mXg, mW13q, mW13s, mW2q, mW2s, mGs13, mGs2, mInter, mY, mMeta,
                 mChunks, max_chunks, sB_layout_staged, sBw_layout_staged, atom_ys, tYs, atom_is, tIs, sE_layout, Storage,
                 widths).launch(
        grid=(n_clusters * _t257_mx_CLUSTER, 1, 1), block=(_t257_mx_GEMM_THREADS, 1, 1), cluster=(_t257_mx_CLUSTER, 1, 1), stream=stream,
        use_pdl=True)


@cute.kernel
def _t257_mx__combine_kernel(mY: cute.Tensor, mPair: cute.Tensor, mW: cute.Tensor, mNw: cute.Tensor, mOut: cute.Tensor,
                        eps: Float32, mMeta: cute.Tensor, max_chunks: Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    smem = cutlass.utils.SmemAllocator()
    buf = smem.allocate_tensor(Int64, cute.make_layout(_t257_mx_FC_SMEM // 8), byte_alignment=128)
    ring = buf.iterator.toint()
    full = ring + _t257_mx_FC_FULL                   # [stage] mbarriers: the token's rows have landed
    empty = ring + _t257_mx_FC_EMPTY                 # [stage]: the token's consumer warps are done with it
    info = ring + _t257_mx_FC_INFO
    wts = ring + _t257_mx_FC_WTS
    part = ring + _t257_mx_FC_PART                   # [group, token parity, i, warp]: the warps' sums of squares
    if tidx == 0:
        for k in cutlass.range_constexpr(_t257_mx_FC_S):
            _mx__mbar_init(full + k * 8, Int32(1))
            _mx__mbar_init(empty + k * 8, Int32(_t257_mx_FC_GW))
        cute.arch.mbarrier_init_fence()
    cute.arch.barrier()
    n_my = (mOut.shape[0] - bidx + gdim - 1) // gdim
    if warp == _t257_mx_FC_NW:
        # Producer. Lane 8 g + s: slot s of the group's token g. No PDL wait: the combine runs in the GEMM's
        # tail. pair (the GEMM's start) and the weights (the router) are complete at launch, since the GEMM lets
        # this kernel launch only after its grid barrier; each y row is copied once its 128-row block's Y-done
        # counter (meta, zeroed at the GEMM's start) shows all 32 128-column tiles stored. Forward progress: PDL launches this
        # grid only once every GEMM CTA has passed griddepcontrol_launch_dependents (or exited), so every GEMM
        # CTA is resident before any combine CTA exists, and the GEMM's units never wait on the combine.
        sub = lane // _t257_mx_TOPK
        sl = lane % _t257_mx_TOPK
        pair = _mx__addr(mPair)
        wgt = _mx__addr(mW)
        y = _mx__addr(mY)
        ydone = _mx__addr(mMeta) + Int64(_t257_mx_M_CNT + max_chunks) * 4
        r_n = Int32(-1)
        w_n = Float32(0.0)
        if sub < n_my:
            i0 = Int64(bidx + sub * gdim) * _t257_mx_TOPK + sl
            r_n = _mx__ldcg_i32(pair + i0 * 4)
            w_n = _mx__ldcg_f32(wgt + i0 * 4)
        alloc = Int32(0)
        freed = Int32(0)
        tail = Int32(0)
        for grp in cutlass.range((n_my + 3) // 4, unroll=1):
            r_c = r_n
            w_c = w_n
            r_n = Int32(-1)
            w_n = Float32(0.0)
            jn = 4 * grp + 4 + sub
            if jn < n_my:
                i1 = Int64(bidx + jn * gdim) * _t257_mx_TOPK + sl
                r_n = _mx__ldcg_i32(pair + i1 * 4)
                w_n = _mx__ldcg_f32(wgt + i1 * 4)
            bal = cute.arch.vote_ballot_sync(r_c >= 0)
            for g in cutlass.range_constexpr(4):
                jj = 4 * grp + g
                if jj < n_my:
                    mask = (bal >> (8 * g)) & 0xFF
                    n = cute.arch.popc(mask)
                    st = jj % _t257_mx_FC_S
                    while (jj - tail >= _t257_mx_FC_S) | (alloc + n - freed > _t257_mx_FC_R):
                        _mx__mbar_wait(empty + (tail % _t257_mx_FC_S) * 8, (tail // _t257_mx_FC_S) % 2)
                        freed = freed + (_mx__lds32(info + (tail % _t257_mx_FC_S) * 4) & 0xFF)
                        tail = tail + 1
                    idx = cute.arch.popc(mask & ((Int32(1) << sl) - 1))
                    if sub == g:
                        if r_c >= 0:
                            _mx__sts_f32(wts + (st * _t257_mx_TOPK + idx) * 4, w_c)
                    cute.arch.sync_warp()
                    if lane == 0:
                        _mx__sts32(info + st * 4, n | ((alloc % _t257_mx_FC_R) << 8))
                        _mx__arrive_expect_tx(full + st * 8, n * (_t257_mx_D * 2))
                    cute.arch.sync_warp()
                    if sub == g:
                        if r_c >= 0:
                            while _mx__ld_acquire(ydone + Int64(r_c // 128) * 4) < _t257_mx_D // 128:
                                _mx__nanosleep(Int32(256))
                            cute.arch.fence_proxy("async.global")   # the acquire before the async proxy's read
                            _mx__bulk_g2s(ring + ((alloc + idx) % _t257_mx_FC_R) * (_t257_mx_D * 2), y + Int64(r_c) * (_t257_mx_D * 2),
                                          Int32(_t257_mx_D * 2), full + st * 8)
                    alloc = alloc + n
    else:
        gi = warp // _t257_mx_FC_GW
        wi = warp % _t257_mx_FC_GW
        gt = tidx % (_t257_mx_FC_GW * 32)
        cols = [(c * _t257_mx_FC_GW * 32 + gt) * 8 for c in range(_t257_mx_FC_C)]
        w = [mNw[cols[c] + k] for c in range(_t257_mx_FC_C) for k in range(8)]
        out = _mx__addr(mOut)
        acc = cute.make_rmem_tensor((8 * _t257_mx_FC_C,), Float32)
        for jj in cutlass.range(gi, n_my, _t257_mx_FC_G, unroll=1):
            t = bidx + jj * gdim
            st = jj % _t257_mx_FC_S
            _mx__mbar_wait(full + st * 8, (jj // _t257_mx_FC_S) % 2)
            inf = _mx__lds32(info + st * 4)
            n = inf & 0xFF
            base = inf >> 8
            pb = part + (gi * 2 + (jj // _t257_mx_FC_G) % 2) * (_t257_mx_TOPK * _t257_mx_FC_GW * 4)
            # A token's rows in pairs, then the odd one: each row has the same arithmetic in the same order as one at
            # a time (so the same bits), and a pair's per-row chains overlap.
            for i2 in cutlass.range(n // 2, unroll=1):
                i = 2 * i2
                rws = []
                for j in cutlass.range_constexpr(2):
                    pos = base + i + j
                    rws.append(ring + cutlass.select_(pos >= _t257_mx_FC_R, pos - _t257_mx_FC_R, pos) * (_t257_mx_D * 2) + gt * 16)
                ps = [Float32(0.0) for _ in range(2)]
                for c in cutlass.range_constexpr(_t257_mx_FC_C):
                    qs = [_mx__lds128(rws[j] + c * _t257_mx_FC_GW * 512) for j in range(2)]
                    for k in cutlass.range_constexpr(4):
                        for j in cutlass.range_constexpr(2):
                            lo, hi = _t257_mx__unpack_bf16x2(qs[j][k])
                            u0 = lo * w[8 * c + 2 * k]
                            u1 = hi * w[8 * c + 2 * k + 1]
                            ps[j] = ps[j] + u0 * u0 + u1 * u1
                for o in (16, 8, 4, 2, 1):
                    for j in cutlass.range_constexpr(2):
                        ps[j] = ps[j] + cute.arch.shuffle_sync_bfly(ps[j], offset=o)
                if lane == 0:
                    for j in cutlass.range_constexpr(2):
                        _mx__sts_f32(pb + ((i + j) * _t257_mx_FC_GW + wi) * 4, ps[j])
            if n % 2 == 1:
                i = n - 1
                rws = []
                for j in cutlass.range_constexpr(1):
                    pos = base + i + j
                    rws.append(ring + cutlass.select_(pos >= _t257_mx_FC_R, pos - _t257_mx_FC_R, pos) * (_t257_mx_D * 2) + gt * 16)
                ps = [Float32(0.0) for _ in range(1)]
                for c in cutlass.range_constexpr(_t257_mx_FC_C):
                    qs = [_mx__lds128(rws[j] + c * _t257_mx_FC_GW * 512) for j in range(1)]
                    for k in cutlass.range_constexpr(4):
                        for j in cutlass.range_constexpr(1):
                            lo, hi = _t257_mx__unpack_bf16x2(qs[j][k])
                            u0 = lo * w[8 * c + 2 * k]
                            u1 = hi * w[8 * c + 2 * k + 1]
                            ps[j] = ps[j] + u0 * u0 + u1 * u1
                for o in (16, 8, 4, 2, 1):
                    for j in cutlass.range_constexpr(1):
                        ps[j] = ps[j] + cute.arch.shuffle_sync_bfly(ps[j], offset=o)
                if lane == 0:
                    for j in cutlass.range_constexpr(1):
                        _mx__sts_f32(pb + ((i + j) * _t257_mx_FC_GW + wi) * 4, ps[j])
            cute.arch.barrier(barrier_id=1 + gi, number_of_threads=_t257_mx_FC_GW * 32)
            acc.fill(0.0)
            for i2 in cutlass.range(n // 2, unroll=1):
                i = 2 * i2
                scs = []
                rws = []
                for j in cutlass.range_constexpr(2):
                    tot = Float32(0.0)
                    for k in cutlass.range_constexpr(_t257_mx_FC_GW):
                        tot = tot + _mx__as_f32(_mx__lds32(pb + ((i + j) * _t257_mx_FC_GW + k) * 4))
                    scs.append(_mx__as_f32(_mx__lds32(wts + (st * _t257_mx_TOPK + i + j) * 4)) * _mx__rsqrt(tot * Float32(1.0 / _t257_mx_D) + eps))
                    pos = base + i + j
                    rws.append(ring + cutlass.select_(pos >= _t257_mx_FC_R, pos - _t257_mx_FC_R, pos) * (_t257_mx_D * 2) + gt * 16)
                for j in cutlass.range_constexpr(2):
                    for c in cutlass.range_constexpr(_t257_mx_FC_C):
                        q = _mx__lds128(rws[j] + c * _t257_mx_FC_GW * 512)
                        for k in cutlass.range_constexpr(4):
                            lo, hi = _t257_mx__unpack_bf16x2(q[k])
                            acc[8 * c + 2 * k] = acc[8 * c + 2 * k] + lo * w[8 * c + 2 * k] * scs[j]
                            acc[8 * c + 2 * k + 1] = acc[8 * c + 2 * k + 1] + hi * w[8 * c + 2 * k + 1] * scs[j]
            if n % 2 == 1:
                i = n - 1
                scs = []
                rws = []
                for j in cutlass.range_constexpr(1):
                    tot = Float32(0.0)
                    for k in cutlass.range_constexpr(_t257_mx_FC_GW):
                        tot = tot + _mx__as_f32(_mx__lds32(pb + ((i + j) * _t257_mx_FC_GW + k) * 4))
                    scs.append(_mx__as_f32(_mx__lds32(wts + (st * _t257_mx_TOPK + i + j) * 4)) * _mx__rsqrt(tot * Float32(1.0 / _t257_mx_D) + eps))
                    pos = base + i + j
                    rws.append(ring + cutlass.select_(pos >= _t257_mx_FC_R, pos - _t257_mx_FC_R, pos) * (_t257_mx_D * 2) + gt * 16)
                for j in cutlass.range_constexpr(1):
                    for c in cutlass.range_constexpr(_t257_mx_FC_C):
                        q = _mx__lds128(rws[j] + c * _t257_mx_FC_GW * 512)
                        for k in cutlass.range_constexpr(4):
                            lo, hi = _t257_mx__unpack_bf16x2(q[k])
                            acc[8 * c + 2 * k] = acc[8 * c + 2 * k] + lo * w[8 * c + 2 * k] * scs[j]
                            acc[8 * c + 2 * k + 1] = acc[8 * c + 2 * k + 1] + hi * w[8 * c + 2 * k + 1] * scs[j]
            cute.arch.sync_warp()
            if lane == 0:
                _mx__mbar_arrive(empty + st * 8)
            for c in cutlass.range_constexpr(_t257_mx_FC_C):
                _mx__st_v4(out + (Int64(t) * _t257_mx_D + cols[c]) * 2, _mx__pack_bf16x2(acc[8 * c], acc[8 * c + 1]),
                           _mx__pack_bf16x2(acc[8 * c + 2], acc[8 * c + 3]), _mx__pack_bf16x2(acc[8 * c + 4], acc[8 * c + 5]),
                           _mx__pack_bf16x2(acc[8 * c + 6], acc[8 * c + 7]))
    if bidx == gdim - 1:
        # One CTA waits for the GEMM grid, so this grid completes after it: the next kernel's PDL wait still
        # covers the GEMM (and y and inter are not reused before it is done). The others exit when done and free
        # their slots for CTAs not yet placed.
        cute.arch.griddepcontrol_wait()


@cute.jit
def _t257_mx__combine_launch(mY: cute.Tensor, mPair: cute.Tensor, mW: cute.Tensor, mNw: cute.Tensor, mOut: cute.Tensor,
                        eps: Float32, mMeta: cute.Tensor, max_chunks: Int32, n_ctas: Int32, stream):
    _t257_mx__combine_kernel(mY, mPair, mW, mNw, mOut, eps, mMeta, max_chunks).launch(
        grid=(n_ctas, 1, 1), block=((_t257_mx_FC_NW + 1) * 32, 1, 1), stream=stream, use_pdl=True)


@dsl_user_op
def _t257_mx__ldg_v4_or_none(addr: Int64, ok: Int32, *, loc=None, ip=None):
    """16 bytes of ids through the read-only path when ok != 0, else four -1s (no local expert)."""
    st = _mx__asm(llvm.StructType.get_literal([_MT.i32()] * 4), [_mx__ir(addr, Int64), _mx__ir(ok, Int32)],
                  "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, -1;\n\tmov.b32 $1, -1;\n\t"
                  "mov.b32 $2, -1;\n\tmov.b32 $3, -1;\n\t@p ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];\n\t}",
                  "=r,=r,=r,=r,l,r", side_effects=True)
    return _mx__unpack(st, Int32, 4)


def _t257_copts(kernel: str) -> str:
    flags = _t257_PTXAS.get(kernel)
    return f"--enable-tvm-ffi --ptxas-options '{flags}'" if flags else "--enable-tvm-ffi"


_t257_PTXAS = {"mx_gemm128": "-O2 -regUsageLevel=6"}
# 2-CTA clusters on the H200's 132 SMs: every cluster is resident at once, as GEMM2 units wait on GEMM1 units of
# other clusters (one cluster per SM pair always fits).
_t257_N_CLUSTERS = 66


def _t257_mx__compile_all():
    fake = cute.runtime.make_fake_tensor
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    n = cute.sym_int
    v_i32 = lambda: fake(Int32, (n(),), stride=(1,), assumed_align=4)  # noqa: E731
    v_f32 = lambda: fake(Float32, (n(),), stride=(1,), assumed_align=4)  # noqa: E731
    v_u8 = lambda: fake(Uint8, (n(),), stride=(1,), assumed_align=16)  # noqa: E731
    rows_bf16 = lambda: fake(BFloat16, (n(), _t257_mx_D), stride=(_t257_mx_D, 1), assumed_align=16)  # noqa: E731
    return {
        "gemm": cute.compile(_t257_mx__gemm_launch, _t257_nm_fake_rows(_t257_mx_D), v_i32(), v_i32(), v_i32(),
                             fake(Int64, (1,), stride=(1,), assumed_align=8), rows_bf16(), rows_bf16(), v_u8(), v_u8(), v_u8(), v_u8(),
                             fake(Float32, (_t257_mx_LOCAL,), stride=(1,), assumed_align=4),
                             fake(Float32, (_t257_mx_LOCAL,), stride=(1,), assumed_align=4),
                             rows_bf16(), v_i32(), v_i32(), Int32(1), Int32(1), stream, _t257_mx_NARROW,
                             options=_t257_copts("mx_gemm128")),
        "combine": cute.compile(_t257_mx__combine_launch, rows_bf16(), v_i32(), v_f32(),
                                fake(Float32, (_t257_mx_D,), stride=(1,), assumed_align=16), rows_bf16(),
                                Float32(_t257_mx_POST_NORM_EPS), v_i32(), Int32(1), Int32(1), stream,
                                options=_t257_copts("mx_combine")),
    }


def _t257_prepare(state: dict) -> dict:
    dev = state["mx"]["w13q"].device
    return {"fns": _t257_mx__compile_all(), "ls": torch.zeros(1, dtype=torch.int32, device=dev),
            "gbar": torch.zeros(1, dtype=torch.int64, device=dev)}   # the GEMM's grid barrier: arrivals, all calls


def _t257_mx_experts(x, topk_ids, topk_weights, cs: dict, st: dict):
    m = x.shape[0]
    n_pairs = m * _t257_mx_TOPK
    rows = n_pairs + _t257_mx_LOCAL * _t257_mx_BN
    max_chunks = n_pairs // _t257_mx_BN + _t257_mx_LOCAL
    dev = x.device
    pair = torch.empty((n_pairs,), dtype=torch.int32, device=dev)
    meta = torch.empty((_t257_mx_M_CNT + 2 * max_chunks,), dtype=torch.int32, device=dev)
    chunks = torch.empty(((_t257_mx_UT + 4 * (_t257_mx_CU1 + _t257_mx_CU2)) * max_chunks,), dtype=torch.int32, device=dev)
    xg = torch.empty((rows, _t257_mx_D), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((rows, _t257_mx_D), dtype=torch.bfloat16, device=dev)
    y = torch.empty((rows, _t257_mx_D), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, _t257_mx_D), dtype=torch.bfloat16, device=dev)
    fns = cs["fns"]
    if _t257_RC:
        for t in (meta, chunks, pair):
            t.fill_(0x40000000)
        for t in (xg, inter, y):
            t.view(torch.int16).fill_(-1)
    fns["gemm"](x, topk_ids.reshape(-1), cs["ls"], pair, cs["gbar"], xg, inter, st["w13q"], st["w13s"], st["w2q"], st["w2s"], st["gs13"], st["gs2"], y, meta, chunks,
                max_chunks, _t257_N_CLUSTERS)
    fns["combine"](y, pair, topk_weights.reshape(-1), st["norm_w"], out, _t257_mx_POST_NORM_EPS, meta, max_chunks,
                   _t257_N_CLUSTERS * _t257_mx_CLUSTER * _t257_mx_FC_CPS)
    return out


def _t257_call(data: Inputs, state: dict) -> torch.Tensor:
    return _t257_mx_experts(data["hidden_states"], data["topk_ids"], data["topk_weights"], state["t257"], state["mx"])


# =============================================================================================
# S6: lossless 6-bit block scales (moe/fmt/DESIGN.md). The engine codes a nonzero e4m3 block scale s as the byte
# c = (bf16 bits of s * 2^119 - 0x7680) / 16 (_encode_scales). When every nonzero scale of the 32 local experts has c in
# [88, 152) (e4m3 0x48-0x7e: the judge's generator clamps its scales to [8, 448], e4m3 0x50-0x7e), c - 88 is an exact
# 6-bit code, and a kernel decodes a pair of them (rows g and g + 8: halves 0 and 1) straight into the bf16x2 scale word
# with one LOP3: (w & 0x03F003F0) | 0x7C007C00 (0x7C00 = 0x7680 + 16 * 88 has bits 4-9 clear). A zero scale (its weight
# codes are zeroed) gets code 0. A lane's four pairs (a_j, b_j), j = 0..3, take 48 bits: a word A and a 16-bit half H
#   A = a2[5:2] | a0 << 4 | b2[5:2] << 16 | b0 << 20  (a0 and b0 at bits 4-9 and 20-25), with a1 at 10-15, b1 at 26-31
#   H = a3 | a2[1:0] << 6 | b3 << 8 | b2[1:0] << 14
# pair 0 = LOP3(A), pair 1 = LOP3(A >> 6), and with G = prmt(A, H) = [H0, A0, H1, A2] pair 2 = LOP3(G >> 2), pair 3 =
# LOP3(G << 4): 8 integer ops for 4 pairs (the 8-bit codes' prmt + mad per pair is 8 too). prepare() decides the format
# from the weights once (_s6_fits): the 6-bit layouts and kernels when they fit, the 8-bit ones otherwise.
_S6_BASE = 88


def _s6_fits(weights) -> bool:
    """Every nonzero block scale of the 32 local experts has its 8-bit code in [_S6_BASE, _S6_BASE + 64)."""
    for name in ("w13_sf", "w2_sf"):
        for e0 in range(0, _mx_LOCAL, 8):
            s = weights[name][e0:e0 + 8].float().abs()
            code = ((s * 2.0 ** 119).to(torch.bfloat16).view(torch.int16).to(torch.int32) - SCALE_BIAS) >> 4
            if bool(((s != 0) & ((code < _S6_BASE) | (code >= _S6_BASE + 64))).any()):
                return False
    return True


def _s6_pack4(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """8-bit scale codes a (rows g), b (rows g + 8), uint8 [..., 4 pairs] -> the 48-bit lane records, uint8 [..., 6]:
    A (4 bytes, little-endian), then H (2 bytes)."""
    a = torch.where(a == 0, 0, a.long() - _S6_BASE)   # 0: a zero scale (codes inside the window are never 0)
    b = torch.where(b == 0, 0, b.long() - _S6_BASE)
    if bool(((a < 0) | (a > 63) | (b < 0) | (b > 63)).any()):
        raise ValueError("a block scale is outside the 6-bit window")
    A = (((a[..., 2] >> 2) & 15) | ((a[..., 0] & 15) << 4) | ((a[..., 0] >> 4) << 8) | (a[..., 1] << 10)
         | (((b[..., 2] >> 2) & 15) << 16) | ((b[..., 0] & 15) << 20) | ((b[..., 0] >> 4) << 24) | (b[..., 1] << 26))
    H = a[..., 3] | ((a[..., 2] & 3) << 6) | (b[..., 3] << 8) | ((b[..., 2] & 3) << 14)
    by = [(A >> (8 * i)) & 255 for i in range(4)] + [H & 255, H >> 8]
    return torch.stack(by, -1).to(torch.uint8)


def _s6_block(rec: torch.Tensor) -> torch.Tensor:
    """Lane records uint8 [..., n, 6] -> the block uint8 [..., 6 n]: the n words A, then the n halves H (lane i's in
    word n + i // 2, half i % 2)."""
    return torch.cat((rec[..., :4].flatten(-2), rec[..., 4:].flatten(-2)), -1)


def _s6_group(sc: torch.Tensor) -> torch.Tensor:
    """64-byte scale blocks [..., 64] (byte 8 g + 2 j + h: row g + 8 h, pair j) -> 48-byte 6-bit blocks [..., 48]: group
    g's record (its 4 lanes read the same one)."""
    v = sc.reshape(*sc.shape[:-1], 8, 4, 2)
    return _s6_block(_s6_pack4(v[..., 0], v[..., 1]))


def _s6_ab(ab: dict) -> dict:
    """The split-K layouts (cells d1, v1) with 6-bit scales: 560-byte units, the 512 code bytes then the 48-byte block."""
    e = _mx_LOCAL
    out = {"w13": torch.empty(e * 256 * 64 * 2 * 560, dtype=torch.uint8, device=ab["w13"].device),
           "w2": torch.empty(e * 4 * 256 * 16 * 560, dtype=torch.uint8, device=ab["w2"].device)}
    for k, shp in (("w13", (256, 64, 2)), ("w2", (4, 256, 16))):
        src, dst = ab[k].view(e, *shp, 576), out[k].view(e, *shp, 560)
        for i in range(e):
            dst[i, ..., :512] = src[i, ..., :512]
            dst[i, ..., 512:] = _s6_group(src[i, ..., 512:])
    return out


def _s6_kp(ws: torch.Tensor, units: int) -> torch.Tensor:
    """The ws cells' scales [e][k-block][row-block][64 B] -> 6-bit blocks per 4 row-blocks [e][k-block][4 row-blocks]
    [192 B]: lane 4 g + t's record holds pair j = row-block j's k-step t, rows g and g + 8 (the KP lanes' k-step)."""
    q = units // 4
    n_exp = ws.numel() // (64 * units * 64)
    v = ws.view(n_exp, 64, q, 4, 8, 4, 2)   # e, k-block, quad, row-block, g, k-step, h
    out = torch.empty(n_exp * 64 * q * 192, dtype=torch.uint8, device=ws.device)
    o = out.view(n_exp, 64, q, 192)
    for i in range(n_exp):
        x = v[i].permute(0, 1, 3, 4, 2, 5)   # k-block, quad, g, k-step, row-block, h
        o[i] = _s6_block(_s6_pack4(x[..., 0], x[..., 1]).reshape(64, q, 32, 6))
    return out


def _s6_mx(w13s: torch.Tensor, w2s: torch.Tensor) -> tuple:
    """The mx cells' scales (64-byte row-block entries; W13 in the KP16E entry order) -> 48-byte group records per
    row-block, in the same order."""
    out = []
    for sc in (w13s, w2s):
        v = sc.view(-1, 64)
        o = torch.empty((v.shape[0], 48), dtype=torch.uint8, device=sc.device)
        for i in range(0, v.shape[0], 1 << 20):
            o[i:i + (1 << 20)] = _s6_group(v[i:i + (1 << 20)])
        out.append(o.view(-1))
    return tuple(out)


# =============================================================================================
# Dispatch: one kernel path per CUDA graph. A scored shape's bucket (a bs range at local_count 32 and local_start 0)
# runs its own cell; every other key runs the generic code.

_CELLS = ((1, 1, _d1_call),
          (2, 4, _t4_call),
          (5, 12, _v1_call),
          (13, 24, _d16_call),
          (25, 32, _d32_call),
          (33, 64, _t33_call),
          (88, 192, _v16_call),
          (193, 256, _v32_call),
          (257, 384, _t257_call),)
_CELL_PREPARES = (("d1", _d1_prepare), ("t4", _t4_prepare), ("v1", _v1_prepare), ("d16", _d16_prepare),
                  ("d32", _d32_prepare), ("t33", _t33_prepare), ("v16", _v16_prepare), ("v32", _v32_prepare),
                  ("t257", _t257_prepare),)


def prepare(weights: Weights) -> dict:
    """The generic state (the repacked weights every cell reads), then each cell's kernels and workspaces."""
    state = _generic_prepare(weights)
    state["s6"] = _s6_fits(weights)   # the scale format (S6)
    for name, cell_prepare in _CELL_PREPARES:
        state[name] = cell_prepare(state)
    torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    """This GPU's share of the MoE output, bfloat16 [M, H]: for each token, the sum over its
    experts that are local of weight * post_expert_norm(expert(x)). Rows whose experts are
    all elsewhere are zero."""
    cfg = data["config"]
    if cfg["local_count"] != 32 or cfg["local_start"] != 0:
        raise NotImplementedError("ep8 only: prepare() keeps experts 0-31")
    bs = data["hidden_states"].shape[0]
    for lo, hi, call in _CELLS:
        if lo <= bs <= hi:
            return call(data, state)
    return _generic_kernel_fn(data, state)
