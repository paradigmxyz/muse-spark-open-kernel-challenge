# okc: problem=muse_attention_decode
"""Built by dev/tools/build_submission.py from dev/src modules: api, ptx, prep, attn_decode, attn_verify, combine, onestep, onelaunch, verify_onestep, cell_d1s, cell_d1f, cell_d16s, cell_d32s, cell_v1s, cell_v1f, cell_v16s, cell_v32s, cell_d16f, cell_d32f, cell_v16f, cell_v32f, cells, fallback, entry."""

# ==== module api (34602c071996) ====

# prefix: _api_
# exports: Config, Inputs
# v19's api.py, comments stripped; documented original: work/v19src/api.py

from typing import TypedDict

import torch


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config

# ==== module ptx (4676da9e07dc) ====

# prefix: _px_
# v19's ptx.py, comments stripped; documented original: work/v19src/ptx.py

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _px_asm(ret, args, code, cons, side_effects=False):
    return llvm.inline_asm(ret, args, code, cons, has_side_effects=side_effects, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT)


def _px_ir(v, ty):
    return ty(v).ir_value()


def _px_unpack(st, ty, n):
    return tuple(ty(llvm.extractvalue(ty.mlir_type, st, [i])) for i in range(n))


def _px_addr(t: cute.Tensor) -> Int64:
    return t.iterator.toint()


@dsl_user_op
def _px_ldg_stream16(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
              "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l")
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _px_ldg_stream8(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
              "ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];", "=r,=r,l")
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _px_ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _px_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _px_ldg_v4_f32(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64)],
              "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _px_ldg_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.cg.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _px_ld_acquire(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.acquire.gpu.global.s32 $0, [$1];", "=r,l", side_effects=True))


@cute.jit
def _px_red_release_add(addr: Int64, v: Int32):
    cute.arch.inline_ptx("red.release.gpu.global.add.s32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _px_red_add_f32(addr: Int64, v: Float32):
    cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


@dsl_user_op
def _px_atom_add_global(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(v, Int32)], "atom.global.add.u32 $0, [$1], $2;", "=r,l,r",
                      side_effects=True))


@dsl_user_op
def _px_atom_add_shared(addr: Int32, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32), _px_ir(v, Int32)], "atom.shared.add.u32 $0, [$1], $2;", "=r,r,r",
                      side_effects=True))


@cute.jit
def _px_stg_b32(addr: Int64, v: Int32):
    cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _px_stg_f32(addr: Int64, v: Float32):
    cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _px_stg_v2(addr: Int64, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


@cute.jit
def _px_stg_bf16(addr: Int64, v: Float32):
    cute.arch.inline_ptx("{{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, {$r1};\n\tst.global.b16 [{$r0}], h;\n\t}}",
                         read_only_args=[addr, v])


@dsl_user_op
def _px_lds32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32)], "ld.shared.u32 $0, [$1];", "=r,r", side_effects=True))


@dsl_user_op
def _px_lds_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int32)], "ld.shared.f32 $0, [$1];", "=f,r", side_effects=True))


@dsl_user_op
def _px_lds128(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int32)],
              "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _px_lds64(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int32)],
              "ld.shared.v2.u32 {$0, $1}, [$2];", "=r,=r,r", side_effects=True)
    return _px_unpack(st, Int32, 2)


@cute.jit
def _px_sts32(addr: Int32, v: Int32):
    cute.arch.inline_ptx("st.shared.u32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _px_sts_f32(addr: Int32, v: Float32):
    cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


@cute.jit
def _px_cp_async16(dst: Int32, src: Int64, size: Int32):
    cute.arch.inline_ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};", read_only_args=[dst, src, size])


def _px_cp_async_commit():
    cute.arch.inline_ptx("cp.async.commit_group;")


def _px_cp_async_wait(n: int):
    cute.arch.inline_ptx(f"cp.async.wait_group {n};")


@cute.jit
def _px_bar_sync(barrier_id: Int32, count: Int32):
    cute.arch.inline_ptx("bar.sync {$r0}, {$r1};", read_only_args=[barrier_id, count])


def _px_syncwarp():
    cute.arch.inline_ptx("bar.warp.sync -1;")


def _px_membar_gl():
    cute.arch.inline_ptx("membar.gl;")


@cute.jit
def _px_nanosleep(ns: Int32):
    cute.arch.inline_ptx("nanosleep.u32 {$r0};", read_only_args=[ns])


@dsl_user_op
def _px_ldsm4(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int32)],
              "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _px_mma16816(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4),
              [_px_ir(v, Int32) for v in a] + [_px_ir(b0, Int32), _px_ir(b1, Int32)] + [_px_ir(v, Float32) for v in c],
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
              "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _px_rsqrt(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rsqrt.approx.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _px_pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(lo, Float32), _px_ir(hi, Float32)], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _px_shfl_up(v: Int32, d: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Int32), _px_ir(d, Int32)], "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;",
                      "=r,r,r", side_effects=True))


@dsl_user_op
def _px_shfl_xor(v: Int32, m: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Int32), _px_ir(m, Int32)], "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                      "=r,r,r", side_effects=True))


@dsl_user_op
def _px_shfl_xor_f32(v: Float32, m: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32), _px_ir(m, Int32)], "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                        "=f,f,r", side_effects=True))


@dsl_user_op
def _px_shfl_idx(v: Int32, src: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Int32), _px_ir(src, Int32)], "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
                      "=r,r,r", side_effects=True))


@dsl_user_op
def _px_ballot(p: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32)],
                      "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tvote.sync.ballot.b32 $0, q, 0xffffffff;\n\t}",
                      "=r,r", side_effects=True))


@dsl_user_op
def _px_popc(v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Int32)], "popc.b32 $0, $1;", "=r,r"))


@cute.jit
def _px_mbar_init(addr: Int32, count: Int32):
    cute.arch.inline_ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};", read_only_args=[addr, count])


@cute.jit
def _px_mbar_arrive(addr: Int32):
    cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];", read_only_args=[addr])


@cute.jit
def _px_cp_async_mbar_arrive(addr: Int32):
    cute.arch.inline_ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];", read_only_args=[addr])


@cute.jit
def _px_mbar_arrive_n(addr: Int32, n: Int32):
    cute.arch.inline_ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}], {$r1};", read_only_args=[addr, n])


@cute.jit
def _px_mbar_wait(addr: Int32, parity: Int32):
    cute.arch.inline_ptx("{{\n\t.reg .pred q;\n\tWAIT1:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [{$r0}], {$r1};\n\t"
                         "@!q bra WAIT1;\n\t}}", read_only_args=[addr, parity])

# ==== module prep (e42d2c1bccb2) ====

# prefix: _pp_
# v19's prep.py, comments stripped; documented original: work/v19src/prep.py

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_pp_D = 64
_pp_VEC = 8
_pp_LANES = _pp_D // _pp_VEC
_pp_EPS = 1e-5
_pp_PLANTS = (None, "key_norope")


def _pp_blocks(HQ, HKV):
    heads = HQ + 2 * HKV
    n = next(n for n in range(1, heads + 1)
             if heads % n == 0 and heads // n * _pp_LANES <= 1024 and heads // n * _pp_LANES % 32 == 0)
    return n, heads // n * _pp_LANES


@dsl_user_op
def _pp_ldg16(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _pp_ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64)], "ld.global.nc.s64 $0, [$1];", "=l,l", side_effects=True))


@dsl_user_op
def _pp_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.nc.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _pp_f32_s64(v: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Int64)], "cvt.rn.f32.s64 $0, $1;", "=f,l"))


def _pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


_pp_mul = _pp_binop("mul")
_pp_add = _pp_binop("add")
_pp_sub = _pp_binop("sub")


@dsl_user_op
def _pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _pp_shfl_idx_f32(v: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32), _px_ir(src, Int32)],
                           "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", side_effects=True))


@dsl_user_op
def _pp_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(lo, Float32), _px_ir(hi, Float32)], "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _pp_sincos(a: Float32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(a, Float32)], """{
	.reg .pred %pp_slow, %pp_any, %pp_neg, %pp_flip, %pp_odd, %pp_s2, %pp_c2;
	.reg .b32 %pp_a, %pp_j, %pp_js, %pp_e, %pp_m, %pp_w, %pp_c, %pp_p4, %pp_p5, %pp_p6, %pp_sh, %pp_hi, %pp_lo;
	.reg .b32 %pp_q, %pp_t, %pp_y, %pp_s;
	.reg .f32 %pp_fj, %pp_r, %pp_rs, %pp_z, %pp_cp, %pp_t3, %pp_sp, %pp_a1, %pp_a2;
	.reg .b64 %pp_v;
	.reg .f64 %pp_d;
	mul.rn.f32 %pp_z, $2, 0f3F22F983;
	cvt.rni.s32.f32 %pp_j, %pp_z;
	cvt.rn.f32.s32 %pp_fj, %pp_j;
	fma.rn.f32 %pp_r, %pp_fj, 0fBFC90FDA, $2;
	fma.rn.f32 %pp_r, %pp_fj, 0fB3A22168, %pp_r;
	fma.rn.f32 %pp_r, %pp_fj, 0fA7C234C5, %pp_r;
	abs.f32 %pp_z, $2;
	setp.ge.f32 %pp_slow, %pp_z, 0f47CE4780;
	vote.sync.any.pred %pp_any, %pp_slow, 0xffffffff;
	@!%pp_any bra.uni pp_sincos_poly;
	mov.b32 %pp_a, $2;
	shr.u32 %pp_e, %pp_a, 23;
	shl.b32 %pp_m, %pp_a, 8;
	or.b32 %pp_m, %pp_m, 0x80000000;
	mov.b32 %pp_w, 0x3C439041;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, 0;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xDB629599;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xF534DDC0;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xFC2757D1;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0x4E441529;
	mad.lo.cc.u32 %pp_p4, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xA2F9836E;
	mad.lo.cc.u32 %pp_p5, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_p6, %pp_w, %pp_m, 0;
	and.b32 %pp_sh, %pp_e, 31;
	shf.l.wrap.b32 %pp_hi, %pp_p5, %pp_p6, %pp_sh;
	shf.l.wrap.b32 %pp_lo, %pp_p4, %pp_p5, %pp_sh;
	shr.u32 %pp_q, %pp_hi, 30;
	shf.l.wrap.b32 %pp_y, %pp_lo, %pp_hi, 2;
	shl.b32 %pp_lo, %pp_lo, 2;
	shr.u32 %pp_t, %pp_y, 31;
	add.s32 %pp_q, %pp_t, %pp_q;
	neg.s32 %pp_t, %pp_q;
	setp.lt.s32 %pp_neg, %pp_a, 0;
	selp.b32 %pp_js, %pp_t, %pp_q, %pp_neg;
	xor.b32 %pp_t, %pp_y, %pp_a;
	shr.s32 %pp_s, %pp_y, 31;
	xor.b32 %pp_y, %pp_s, %pp_y;
	xor.b32 %pp_lo, %pp_s, %pp_lo;
	mov.b64 %pp_v, {%pp_lo, %pp_y};
	cvt.rn.f64.s64 %pp_d, %pp_v;
	mul.rn.f64 %pp_d, %pp_d, 0d3BF921FB54442D19;
	cvt.rn.f32.f64 %pp_rs, %pp_d;
	neg.f32 %pp_z, %pp_rs;
	setp.lt.s32 %pp_flip, %pp_t, 0;
	selp.f32 %pp_rs, %pp_z, %pp_rs, %pp_flip;
	selp.f32 %pp_r, %pp_rs, %pp_r, %pp_slow;
	selp.b32 %pp_j, %pp_js, %pp_j, %pp_slow;
pp_sincos_poly:
	mul.rn.f32 %pp_z, %pp_r, %pp_r;
	fma.rn.f32 %pp_cp, %pp_z, 0f37CBAC00, 0fBAB607ED;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3D2AAABB;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0fBEFFFFFF;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3F800000;
	fma.rn.f32 %pp_t3, %pp_z, %pp_r, 0f00000000;
	fma.rn.f32 %pp_sp, %pp_z, 0fB94D4153, 0f3C0885E4;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_z, 0fBE2AAAA8;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_t3, %pp_r;
	and.b32 %pp_t, %pp_j, 1;
	setp.ne.b32 %pp_odd, %pp_t, 0;
	selp.f32 %pp_a1, %pp_cp, %pp_sp, %pp_odd;
	selp.f32 %pp_a2, %pp_sp, %pp_cp, %pp_odd;
	and.b32 %pp_t, %pp_j, 2;
	setp.eq.b32 %pp_s2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a1;
	selp.f32 $0, %pp_a1, %pp_z, %pp_s2;
	add.s32 %pp_t, %pp_j, 1;
	and.b32 %pp_t, %pp_t, 2;
	setp.eq.b32 %pp_c2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a2;
	selp.f32 $1, %pp_a2, %pp_z, %pp_c2;
	}""", "=f,=f,f")
    return _px_unpack(st, Float32, 2)


@cute.jit
def _pp_stg_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32):
    cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d])


@cute.kernel
def _pp_kernel(qkv: cute.Tensor, positions: cute.Tensor, cache_loc: cute.Tensor, k_scale: cute.Tensor,
               v_scale: cute.Tensor, k_cache: cute.Tensor, v_cache: cute.Tensor, qf: cute.Tensor, theta: Float32,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, ROPE: cutlass.Constexpr, PLANT: cutlass.Constexpr):
    tidx, _, _ = cute.arch.thread_idx()
    tok, hb, _ = cute.arch.block_idx()
    NHB, TPB = _pp_blocks(HQ, HKV)
    if cutlass.const_expr(NHB > 1):
        tidx = tidx + hb * TPB
    cute.arch.griddepcontrol_launch_dependents()
    width = (2 * HQ + 2 * HKV) * _pp_D
    lane = tidx % 32
    hd = tidx // _pp_LANES
    c = tidx % _pp_LANES
    tok64 = Int64(tok)

    w = _pp_ldg16(_px_addr(qkv) + (tok64 * width + Int64(tidx * _pp_VEC)) * 2)
    if cutlass.const_expr(ROPE):
        pos_i = _pp_ldg_i64(_px_addr(positions) + tok64 * 8)
    row = _pp_ldg_i64(_px_addr(cache_loc) + tok64 * 8) * (HKV * _pp_D)
    ks = _pp_ldg_f32(_px_addr(k_scale))
    vs = _pp_ldg_f32(_px_addr(v_scale))

    if cutlass.const_expr(ROPE):
        inv_freq = _pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _pp_D)))
        pos = _pp_f32_s64(pos_i)

    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _pp_bf16x2(w[i])
        x += [lo, hi]

    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(_pp_LANES >> (m + 1)))
    r = _px_rsqrt(_pp_add(ss * Float32(1.0 / _pp_D), Float32(_pp_EPS)))
    n = [_pp_mul(v, r) for v in x]

    y = n
    if cutlass.const_expr(ROPE):
        sn, cs = _pp_sincos(_pp_mul(pos, inv_freq))
        y = []
        for j in cutlass.range_constexpr(4):
            s = _pp_shfl_idx_f32(sn, c * 4 + j)
            co = _pp_shfl_idx_f32(cs, c * 4 + j)
            e, o = n[2 * j], n[2 * j + 1]
            y += [_pp_sub(_pp_mul(e, co), _pp_mul(o, s)), _pp_add(_pp_mul(e, s), _pp_mul(o, co))]
    keys = n if cutlass.const_expr(PLANT == "key_norope") else y

    if hd < HQ:
        _pp_stg_v4(_px_addr(qf) + (tok64 * (HQ * _pp_D) + Int64(tidx * _pp_VEC)) * 2,
                   _pp_f16x2(y[0], y[1]), _pp_f16x2(y[2], y[3]), _pp_f16x2(y[4], y[5]), _pp_f16x2(y[6], y[7]))
    else:
        if hd < HQ + HKV:
            rk = _pp_rcp(ks)
            q = [_pp_div(v, ks, rk) for v in keys]
            _px_stg_v2(_px_addr(k_cache) + row + Int64((hd - HQ) * _pp_D + c * _pp_VEC),
                       _pp_e4m3x4(q[0], q[1], q[2], q[3]), _pp_e4m3x4(q[4], q[5], q[6], q[7]))
        else:
            rv = _pp_rcp(vs)
            q = [_pp_div(v, vs, rv) for v in x]
            _px_stg_v2(_px_addr(v_cache) + row + Int64((hd - HQ - HKV) * _pp_D + c * _pp_VEC),
                       _pp_e4m3x4(q[0], q[1], q[2], q[3]), _pp_e4m3x4(q[4], q[5], q[6], q[7]))


@cute.jit
def _pp_launch(qkv: cute.Tensor, positions: cute.Tensor, cache_loc: cute.Tensor, k_scale: cute.Tensor,
               v_scale: cute.Tensor, k_cache: cute.Tensor, v_cache: cute.Tensor, qf: cute.Tensor, theta: Float32,
               stream, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, ROPE: cutlass.Constexpr,
               PLANT: cutlass.Constexpr):
    _pp_kernel(qkv, positions, cache_loc, k_scale, v_scale, k_cache, v_cache, qf, theta, HQ, HKV, ROPE,
               PLANT).launch(grid=(qkv.shape[0], _pp_blocks(HQ, HKV)[0], 1), block=(_pp_blocks(HQ, HKV)[1], 1, 1),
                             stream=stream)


_pp_COMPILED = {}


def _pp_get(HQ, HKV, ROPE, PLANT=None):
    key = (HQ, HKV, ROPE, PLANT)
    if key not in _pp_COMPILED:
        threads = _pp_blocks(HQ, HKV)[1]
        assert threads % 32 == 0 and threads <= 1024, key
        assert ROPE in (0, 1) and PLANT in _pp_PLANTS, key
        t, rows = cute.sym_int(), cute.sym_int()
        width = (2 * HQ + 2 * HKV) * _pp_D

        def fake(dtype, shape, stride):
            return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)

        _pp_COMPILED[key] = cute.compile(
            _pp_launch, fake(BFloat16, (t, width), (width, 1)), fake(Int64, (t,), (1,)), fake(Int64, (t,), (1,)),
            fake(Float32, (1,), (1,)), fake(Float32, (1,), (1,)), fake(Uint8, (rows, HKV * _pp_D), (HKV * _pp_D, 1)),
            fake(Uint8, (rows, HKV * _pp_D), (HKV * _pp_D, 1)),
            fake(Float16, (t, HQ, _pp_D), (HQ * _pp_D, _pp_D, 1)), Float32(0.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), HQ, HKV, ROPE, PLANT,
            options="--enable-tvm-ffi")
    return _pp_COMPILED[key]

# ==== module attn_decode (f883af9754df) ====

# prefix: _ad_
# v19's attn_decode.py, comments stripped; documented original: work/v19src/attn_decode.py

import cutlass
import cutlass.cute as cute
from cutlass import Float16, Float32, Int32, Int64, Uint8, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_ad_SM = 132
_ad_D = 64
_ad_G = 8
_ad_TK = 64
_ad_ROWB = 128
_ad_TILE = _ad_TK * _ad_ROWB
_ad_THREADS = 128
_ad_OCCUPANCY = {1: 3, 8: 2}
_ad_SMEM_PER_SM = 228 * 1024
_ad_SMEM_PER_CTA_FIXED = 2048
_ad_REGS_PER_SM = 65536
_ad_XROW = _ad_D * 4 + 16
_ad_ONES = 0x3C003C00
_ad_FILL = 16
_ad_NEG_INF = float("-inf")
_ad_compiled = {}
_ad_BAL_OCC = 3
_ad_BAL_STAGES = 3
_ad_BAL_SPREAD = 1.2
_ad_BAL_MIN_TILES = 2
_ad_XO = 2 * 18 * 32 * 4


def _ad_stages(L, WINDOW):
    return 2 if (L == 1 and WINDOW == 0) else 4


def _ad_smem_bytes(L, WINDOW, CHUNK):
    return _ad_stages(L, WINDOW) * 2 * _ad_TILE + (CHUNK + (_ad_TK if WINDOW > 0 else 0)) * 4 + 128


def _ad_balanced(L, WINDOW, P):
    return L == 1 and WINDOW == 0 and P == 1


def _ad_bal_smem_bytes():
    return _ad_BAL_STAGES * (2 * _ad_TILE + _ad_TK * 4 + 4) + _ad_XO + 256


def _ad_absorbs(L, WINDOW, SPLITS, CHUNK):
    return WINDOW > 0 and SPLITS * CHUNK < WINDOW + L - 1


def _ad_covers(L, WINDOW, SPLITS, CHUNK, span, P):
    if _ad_balanced(L, WINDOW, P):
        return True
    return SPLITS * CHUNK >= span or (_ad_absorbs(L, WINDOW, SPLITS, CHUNK) and span <= WINDOW + L - 1)


def _ad_launch_config(cfg, page_table_width):
    L, window, page = cfg["q_len"], cfg["window"], cfg["page_size"]
    batch, kv_ctas = cfg["batch"], cfg["num_kv_heads"] // 2
    if _ad_balanced(L, window, page):
        ctas = _ad_SM * _ad_BAL_OCC
        splits = min(ctas, max(2, -(-int(_ad_BAL_SPREAD * ctas) // batch) + 2))
        return splits, _ad_BAL_MIN_TILES * _ad_TK, (ctas, 1, 1)
    slots = _ad_SM * _ad_OCCUPANCY[L]
    if window:
        span = window + L - 1
        best = None
        for c in range(1, -(-span // _ad_TK) + 1):
            chunk = c * _ad_TK
            options = [(c, -(-span // chunk))]
            if span // chunk >= 1 and 0 < span % chunk < _ad_TK:
                options.append((c + 0.5, span // chunk))
            for cost, n_splits in options:
                if batch * kv_ctas * n_splits <= slots and (best is None or cost < best[0]):
                    best = (cost, n_splits, chunk)
        _, n_splits, chunk = best or (0, 1, -(-span // _ad_TK) * _ad_TK)
        return n_splits, chunk, (n_splits, batch, kv_ctas)
    span = page_table_width * page
    splits = max(1, slots // (batch * kv_ctas))
    chunk = -(-(-(-span // splits)) // _ad_TK) * _ad_TK
    n_splits = -(-span // chunk)
    return n_splits, chunk, (n_splits, batch, kv_ctas)


@dsl_user_op
def _ad_ldg_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.cg.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _ad_ldg_cg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.cg.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


@dsl_user_op
def _ad_ldg_cg_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.cg.v2.b32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _ad_sts32_if(addr: Int32, v: Int32, ok: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int32), _px_ir(ok, Int32)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t@p st.shared.b32 [$0], $1;\n\t}", "r,r,r",
            side_effects=True)


@dsl_user_op
def _ad_stg_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", side_effects=True)


@dsl_user_op
def _ad_stg_v4_b32(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)] + [_px_ir(v, Int32) for v in (a, b, c, d)],
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", side_effects=True)


@dsl_user_op
def _ad_sts_v4_f32(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f", side_effects=True)


@dsl_user_op
def _ad_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _ad_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _ad_opaque(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=r,r"))


@dsl_user_op
def _ad_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _ad_fmin(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "min.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _ad_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _ad_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _ad_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _ad_p_f16x2(s0: Float32, s1: Float32, sl2: Float32, neg_m: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (s0, s1, sl2, neg_m)],
                         "{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $4;\n\t"
                         "ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}",
                         "=r,f,f,f,f"))


@dsl_user_op
def _ad_e4m3x4_f16x2(x: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(x, Int32)],
                 "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.rn.f16x2.e4m3x2 $0, l;\n\t"
                 "cvt.rn.f16x2.e4m3x2 $1, h;\n\t}", "=r,=r,r")
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _ad_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _ad_mma_f16(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4),
                 [_px_ir(v, Int32) for v in a] + [_px_ir(b0, Int32), _px_ir(b1, Int32)] + [_px_ir(v, Float32) for v in c],
                 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
                 "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _px_unpack(st, Float32, 4)


@cute.jit
def _ad_cp_async4(dst: Int32, src: Int64, size: Int32):
    cute.arch.inline_ptx("cp.async.ca.shared.global [{$r0}], [{$r1}], 4, {$r2};", read_only_args=[dst, src, size])


@cute.jit
def _ad_issue(tile: Int32, ring: Int32, srows: Int32, kc: Int64, vc: Int64, pair: Int32, tid: Int32,
              HKV: cutlass.Constexpr, STAGES: cutlass.Constexpr):
    st = ring + (tile & (STAGES - 1)) * (2 * _ad_TILE)
    ch = tid & 7
    kk0 = tid >> 3
    dst0 = st + kk0 * _ad_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        row = _px_lds32(srows + (tile * _ad_TK + kk0 + 16 * i) * 4)
        size = _ad_sel_i32(Int32(row >= 0), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * (HKV * _ad_D) + pair * _ad_ROWB + ch * 16
        _px_cp_async16(dst0 + 16 * i * _ad_ROWB, kc + src, size)
        _px_cp_async16(dst0 + 16 * i * _ad_ROWB + _ad_TILE, vc + src, size)


@cute.jit
def _ad_mask(sc: cute.Tensor, key0: Int32, sub: Int32, seq: Int32, c1: Int32, L: cutlass.Constexpr,
             WINDOW: cutlass.Constexpr):
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            j = Int32(0)
            if const_expr(L > 1):
                j = 2 * (2 * sub + i) + r
            hi = cutlass.min(c1 - 1, seq + j)
            lo = Int32(0)
            if const_expr(WINDOW > 0 and L > 1):
                lo = seq + j - (WINDOW - 1)
            for nt in cutlass.range_constexpr(4):
                for c in cutlass.range_constexpr(2):
                    key = key0 + nt * 8 + c
                    idx = (i * 4 + nt) * 4 + 2 * r + c
                    sc[idx] = _ad_keep_or_ninf(Int32(key <= hi) & Int32(key >= lo), sc[idx])


@cute.jit
def _ad_rescale(o: cute.Tensor, ol: cute.Tensor, alpha: cute.Tensor, L: cutlass.Constexpr):
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            a_r = alpha[i * R + r]
            ol[i * R + r] = ol[i * R + r] * a_r
            for nt in cutlass.range_constexpr(8):
                for c in cutlass.range_constexpr(2):
                    idx = ((i * 8 + nt) * R + r) * 2 + c
                    o[idx] = o[idx] * a_r


@cute.jit
def _ad_block(ks: Int32, vs: Int32, key_off: Int32, kabs: Int32, qa: cute.Tensor, o: cute.Tensor, ol: cute.Tensor,
              mrun: cute.Tensor, sl2: Float32, lane: Int32, h: Int32, sub: Int32, seq: Int32, c1: Int32,
              L: cutlass.Constexpr, WINDOW: cutlass.Constexpr):
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    g = lane >> 2
    t = lane & 3

    sc = cute.make_rmem_tensor((MT * 4 * 4,), Float32)
    krow = ks + (key_off + (lane & 7)) * _ad_ROWB + (((h * 4 + (lane >> 3)) ^ (lane & 7)) << 4)
    for nt in cutlass.range_constexpr(4):
        kf = _px_ldsm4(krow + nt * 8 * _ad_ROWB)
        for m in cutlass.range_constexpr(4):
            b0, b1 = _ad_e4m3x4_f16x2(kf[m])
            for i in cutlass.range_constexpr(MT):
                base = (i * 4 + nt) * 4
                a = [qa[(i * 4 + m) * 4 + e] for e in range(4)]
                if const_expr(m == 0):
                    c = [Float32(0.0)] * 4
                else:
                    c = [sc[base + e] for e in range(4)]
                d = _ad_mma_f16(a, b0, b1, c)
                for e in cutlass.range_constexpr(2 * R):
                    sc[base + e] = d[e]

    t2 = 2 * t
    need = Int32(kabs + 32 > cutlass.min(c1, seq + 1))
    if const_expr(WINDOW > 0 and L > 1):
        need = need | Int32(kabs < seq + (L - 1) - (WINDOW - 1))
    for _ in cutlass.range(_ad_opaque(need), unroll=1):
        _ad_mask(sc, kabs + t2, sub, seq, c1, L, WINDOW)

    pr = cute.make_rmem_tensor((MT * 4 * R,), Int32)
    alpha = cute.make_rmem_tensor((MT * R,), Float32)
    amin = Float32(1.0)
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            mx = sc[(i * 4) * 4 + 2 * r]
            for nt in cutlass.range_constexpr(4):
                for c in cutlass.range_constexpr(2):
                    if const_expr(nt + c > 0):
                        mx = _ad_fmax(mx, sc[(i * 4 + nt) * 4 + 2 * r + c])
            mx = _ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(1)))
            mx = _ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(2)))
            m_old = mrun[i * R + r]
            m_new = _ad_fmax(m_old, mx * sl2)
            m_use = _ad_finite_or_zero(m_new)
            a_r = _ad_ex2(m_old - m_use)
            mrun[i * R + r] = m_new
            alpha[i * R + r] = a_r
            amin = _ad_fmin(amin, a_r)
            neg_m = Float32(0.0) - m_use
            for nt in cutlass.range_constexpr(4):
                base = (i * 4 + nt) * 4 + 2 * r
                pr[(i * 4 + nt) * R + r] = _ad_p_f16x2(sc[base], sc[base + 1], sl2, neg_m)
    if _ad_any_below_one(amin) != 0:
        _ad_rescale(o, ol, alpha, L)

    for kc in cutlass.range_constexpr(2):
        pa = []
        for i in cutlass.range_constexpr(MT):
            if const_expr(R == 2):
                pa.append([pr[(i * 4 + 2 * kc) * 2], pr[(i * 4 + 2 * kc) * 2 + 1],
                           pr[(i * 4 + 2 * kc + 1) * 2], pr[(i * 4 + 2 * kc + 1) * 2 + 1]])
                d = _ad_mma_f16(pa[i], Int32(_ad_ONES), Int32(_ad_ONES),
                                [ol[i * 2], ol[i * 2], ol[i * 2 + 1], ol[i * 2 + 1]])
                ol[i * 2] = d[0]
                ol[i * 2 + 1] = d[2]
            else:
                pa.append([pr[2 * kc], Int32(0), pr[2 * kc + 1], Int32(0)])
                d = _ad_mma_f16(pa[i], Int32(_ad_ONES), Int32(_ad_ONES), [ol[0], ol[0], Float32(0.0), Float32(0.0)])
                ol[0] = d[0]
        vrow = vs + (key_off + 16 * kc + t2) * _ad_ROWB + (g & 3) * 4
        for dg in cutlass.range_constexpr(2):
            chunk = h * 4 + dg * 2 + (g >> 2)
            w = []
            for q in cutlass.range_constexpr(4):
                dk = (q & 1) + 8 * (q >> 1)
                w.append(_px_lds32(vrow + dk * _ad_ROWB + ((chunk ^ (t2 + (q & 1))) << 4)))
            t0 = _ad_prmt(w[0], w[1], 0x5140)
            t1 = _ad_prmt(w[0], w[1], 0x7362)
            t3 = _ad_prmt(w[2], w[3], 0x5140)
            t4 = _ad_prmt(w[2], w[3], 0x7362)
            x = [_ad_prmt(t0, t3, 0x5410), _ad_prmt(t0, t3, 0x7632), _ad_prmt(t1, t4, 0x5410),
                 _ad_prmt(t1, t4, 0x7632)]
            for e in cutlass.range_constexpr(4):
                b0, b1 = _ad_e4m3x4_f16x2(x[e])
                nt = dg * 4 + e
                for i in cutlass.range_constexpr(MT):
                    if const_expr(R == 2):
                        c = [o[((i * 8 + nt) * 2) * 2], o[((i * 8 + nt) * 2) * 2 + 1],
                             o[((i * 8 + nt) * 2 + 1) * 2], o[((i * 8 + nt) * 2 + 1) * 2 + 1]]
                        d = _ad_mma_f16(pa[i], b0, b1, c)
                        o[((i * 8 + nt) * 2) * 2] = d[0]
                        o[((i * 8 + nt) * 2) * 2 + 1] = d[1]
                        o[((i * 8 + nt) * 2 + 1) * 2] = d[2]
                        o[((i * 8 + nt) * 2 + 1) * 2 + 1] = d[3]
                    else:
                        d = _ad_mma_f16(pa[i], b0, b1, [o[nt * 2], o[nt * 2 + 1], Float32(0.0), Float32(0.0)])
                        o[nt * 2] = d[0]
                        o[nt * 2 + 1] = d[1]


@cute.jit
def _ad_store_ml(mM: cute.Tensor, mL: cute.Tensor, row: Int32, m: Float32, l: Float32):
    _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, m)
    _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, l)


@cute.jit
def _ad_store(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor,
              row0: Int32, lane: Int32, sub: Int32, L: cutlass.Constexpr):
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    g = lane >> 2
    t = lane & 3
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            row = row0 + g
            if const_expr(L > 1):
                row = row0 + 16 * (2 * sub + i) + 8 * r + g
            dst = mO.iterator.toint() + Int64(row) * (_ad_D * 4) + t * 32
            for c in cutlass.range_constexpr(2):
                for q in cutlass.range_constexpr(2):
                    v = [o[((i * 8 + 4 * q + e) * R + r) * 2 + c] for e in range(4)]
                    _ad_stg_v4_f32(dst + (4 * c + 32 * q) * 4, v[0], v[1], v[2], v[3])
            if t == 0:
                _ad_store_ml(mM, mL, row, mrun[i * R + r], ol[i * R + r])


@cute.jit
def _ad_store_rows(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, o: cute.Tensor, mrun: cute.Tensor,
                   ol: cute.Tensor, row0: Int32, lane: Int32, sub: Int32, xs: Int32):
    g = lane >> 2
    t = lane & 3
    for i in cutlass.range_constexpr(2):
        for r in cutlass.range_constexpr(2):
            lr = 16 * i + 8 * r + g
            for c in cutlass.range_constexpr(2):
                for q in cutlass.range_constexpr(2):
                    v = [o[((i * 8 + 4 * q + e) * 2 + r) * 2 + c] for e in range(4)]
                    _ad_sts_v4_f32(xs + lr * _ad_XROW + (8 * t + 4 * c + 32 * q) * 4, v[0], v[1], v[2], v[3])
            if t == 0:
                _ad_store_ml(mM, mL, row0 + 32 * sub + lr, mrun[i * 2 + r], ol[i * 2 + r])
    _px_syncwarp()
    dst = mO.iterator.toint() + Int64(row0 + 32 * sub) * (_ad_D * 4)
    for j in cutlass.range_constexpr(16):
        lr = 2 * j + (lane >> 4)
        x = _px_lds128(xs + lr * _ad_XROW + (lane & 15) * 16)
        _ad_stg_v4_b32(dst + lr * (_ad_D * 4) + (lane & 15) * 16, x[0], x[1], x[2], x[3])


@cute.jit
def _ad_hand_over(o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor, xo: Int32):
    for k in cutlass.range_constexpr(16):
        _px_sts_f32(xo + k * 128, o[k])
    _px_sts_f32(xo + 16 * 128, mrun[0])
    _px_sts_f32(xo + 17 * 128, ol[0])


@cute.jit
def _ad_take_over(o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor, xo: Int32):
    m2 = _px_lds_f32(xo + 16 * 128)
    l2 = _px_lds_f32(xo + 17 * 128)
    m_all = _ad_fmax(mrun[0], m2)
    m_use = _ad_finite_or_zero(m_all)
    a1 = _ad_ex2(mrun[0] - m_use)
    a2 = _ad_ex2(m2 - m_use)
    for k in cutlass.range_constexpr(16):
        o[k] = o[k] * a1 + _px_lds_f32(xo + k * 128) * a2
    ol[0] = ol[0] * a1 + l2 * a2
    mrun[0] = m_all


@cute.jit
def _ad_split(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mKs: cute.Tensor,
              mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32, ring: Int32, srows: Int32,
              b: Int32, pair: Int32, split: Int32, tid: Int32, seq: Int32, c0: Int32, c1: Int32,
              L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr,
              HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, STAGES: cutlass.Constexpr):
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    M = L * _ad_G
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    h = warp & 1
    sub = warp >> 1
    kvh = pair * 2 + h
    ntiles = (c1 - c0 + _ad_TK - 1) // _ad_TK

    pt = mPT.iterator.toint() + Int64(b) * Int64(mPT.shape[1]) * 4
    nkeys = ntiles * _ad_TK
    for base in cutlass.range(0, nkeys, _ad_THREADS * _ad_FILL, unroll=1):
        rows = []
        for u in cutlass.range_constexpr(_ad_FILL):
            key = c0 + base + u * _ad_THREADS + tid
            ok = Int32(key < c1)
            if const_expr(P == 1):
                rows.append(_ad_ldg_cg_i32_or(pt + Int64(key) * 4, ok, Int32(-1)))
            else:
                page = _ad_ldg_cg_i32_or(pt + Int64(key // P) * 4, ok, Int32(-1))
                rows.append(_ad_sel_i32(ok, page * P + key % P, Int32(-1)))
        for u in cutlass.range_constexpr(_ad_FILL):
            i = base + u * _ad_THREADS + tid
            _ad_sts32_if(srows + i * 4, rows[u], Int32(i < nkeys))
    sl2 = scale_log2 * _px_ldg_cg_f32(mKs.iterator.toint())
    cute.arch.griddepcontrol_wait()

    qa = cute.make_rmem_tensor((MT * 16,), Int32)
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            j = Int32(0)
            if const_expr(L > 1):
                j = 2 * (2 * sub + i) + r
            src = mQ.iterator.toint() + ((Int64(b * L + j) * HQ + kvh * _ad_G + g) * _ad_D + 4 * t) * 2
            for m in cutlass.range_constexpr(4):
                x, y = _ad_ldg_cg_v2(src + 32 * m)
                qa[(i * 4 + m) * 4 + r] = x
                qa[(i * 4 + m) * 4 + 2 + r] = y
        if const_expr(R == 1):
            for m in cutlass.range_constexpr(4):
                qa[(i * 4 + m) * 4 + 1] = Int32(0)
                qa[(i * 4 + m) * 4 + 3] = Int32(0)

    o = cute.make_rmem_tensor((MT * 8 * R * 2,), Float32)
    ol = cute.make_rmem_tensor((MT * R,), Float32)
    mrun = cute.make_rmem_tensor((MT * R,), Float32)
    for k in cutlass.range_constexpr(MT * 8 * R * 2):
        o[k] = Float32(0.0)
    for k in cutlass.range_constexpr(MT * R):
        ol[k] = Float32(0.0)
        mrun[k] = Float32(_ad_NEG_INF)

    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    cute.arch.barrier()
    for s in cutlass.range_constexpr(STAGES - 1):
        if s < ntiles:
            _ad_issue(Int32(s), ring, srows, kc, vc, pair, tid, HKV, STAGES)
        _px_cp_async_commit()
    for it in cutlass.range(ntiles, unroll=1):
        _px_cp_async_wait(STAGES - 2)
        cute.arch.barrier()
        if it + (STAGES - 1) < ntiles:
            _ad_issue(it + (STAGES - 1), ring, srows, kc, vc, pair, tid, HKV, STAGES)
        _px_cp_async_commit()
        ks = ring + (it & (STAGES - 1)) * (2 * _ad_TILE)
        kt = c0 + it * _ad_TK
        if const_expr(L == 1):
            if kt + sub * 32 < c1:
                _ad_block(ks, ks + _ad_TILE, sub * 32, kt + sub * 32, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1, L,
                          WINDOW)
        else:
            _ad_block(ks, ks + _ad_TILE, Int32(0), kt, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1, L, WINDOW)
            if kt + 32 < c1:
                _ad_block(ks, ks + _ad_TILE, Int32(32), kt + 32, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1, L,
                          WINDOW)
    _px_cp_async_wait(0)
    cute.arch.barrier()

    row0 = ((b * HKV + kvh) * SPLITS + split) * M
    if const_expr(L == 1):
        xo = ring + h * (18 * 32 * 4) + lane * 4
        if sub == 1:
            _ad_hand_over(o, mrun, ol, xo)
        cute.arch.barrier()
        if sub == 0:
            _ad_take_over(o, mrun, ol, xo)
            _ad_store(mO, mM, mL, o, mrun, ol, row0, lane, sub, L)
    else:
        _ad_store_rows(mO, mM, mL, o, mrun, ol, row0, lane, sub, ring + warp * (32 * _ad_XROW))


@cute.jit
def _ad_empty(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, head0: Int32, split: Int32, tid: Int32,
              L: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    M = L * _ad_G
    zero = Float32(0.0)
    for hh in cutlass.range_constexpr(2):
        row0 = ((head0 + hh) * SPLITS + split) * M
        dst = mO.iterator.toint() + Int64(row0) * (_ad_D * 4)
        for k in cutlass.range_constexpr(M * _ad_D // 4 // _ad_THREADS):
            _ad_stg_v4_f32(dst + (k * _ad_THREADS + tid) * 16, zero, zero, zero, zero)
        if tid < M:
            _ad_store_ml(mM, mL, row0 + tid, Float32(_ad_NEG_INF), zero)


@cute.kernel
def _ad_kernel(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32,
               L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr,
               HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    STAGES = _ad_stages(L, WINDOW)
    tid, _, _ = cute.arch.thread_idx()
    split, b, pair = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    ring = smem.allocate_array(Uint8, num_elems=STAGES * 2 * _ad_TILE, byte_alignment=128).toint()
    srows = smem.allocate_array(Int32, num_elems=CHUNK + (_ad_TK if WINDOW > 0 else 0), byte_alignment=16).toint()
    n = _ad_ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)
    seq = n - L
    lo0 = Int32(0)
    if const_expr(WINDOW > 0):
        lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * CHUNK
    end = c0 + CHUNK
    if const_expr(_ad_absorbs(L, WINDOW, SPLITS, CHUNK)):
        end = end + _ad_sel_i32(Int32(split == SPLITS - 1), Int32(_ad_TK), Int32(0))
    if c0 < n:
        _ad_split(mQ, mK, mV, mPT, mKs, mO, mM, mL, scale_log2, ring, srows, b, pair, split, tid, seq, c0,
                  cutlass.min(n, end), L, WINDOW, P, HQ, HKV, SPLITS, STAGES)
    else:
        _ad_empty(mO, mM, mL, b * HKV + pair * 2, split, tid, L, SPLITS)


@cute.jit
def _ad_load_q1(qa: cute.Tensor, mQ: cute.Tensor, b: Int32, kvh: Int32, g: Int32, t: Int32, HQ: cutlass.Constexpr):
    src = mQ.iterator.toint() + ((Int64(b) * HQ + kvh * _ad_G + g) * _ad_D + 4 * t) * 2
    for m in cutlass.range_constexpr(4):
        x, y = _ad_ldg_cg_v2(src + 32 * m)
        qa[m * 4] = x
        qa[m * 4 + 2] = y
        qa[m * 4 + 1] = Int32(0)
        qa[m * 4 + 3] = Int32(0)


@cute.jit
def _ad_bal_pt(pts: Int32, ptv: Int32, pt0: Int64, width: Int32, b: Int32, key0: Int32, n: Int32, tid: Int32):
    if tid == 0:
        _px_sts32(ptv, n - key0)
    if tid < _ad_TK:
        _ad_cp_async4(pts + tid * 4, pt0 + (Int64(b) * Int64(width) + Int64(cutlass.min(key0 + tid, n - 1))) * 4,
                      _ad_sel_i32(Int32(key0 + tid < n), Int32(4), Int32(0)))


@cute.jit
def _ad_bal_rows(st: Int32, pts: Int32, valid: Int32, kc: Int64, vc: Int64, tid: Int32):
    ch = tid & 7
    kk0 = tid >> 3
    dst0 = st + kk0 * _ad_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        row = _px_lds32(pts + (kk0 + 16 * i) * 4)
        size = _ad_sel_i32(Int32(kk0 + 16 * i < valid), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * (2 * _ad_D) + ch * 16
        _px_cp_async16(dst0 + 16 * i * _ad_ROWB, kc + src, size)
        _px_cp_async16(dst0 + 16 * i * _ad_ROWB + _ad_TILE, vc + src, size)


@cute.kernel
def _ad_bal_kernel(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
                   mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32,
                   HQ: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    STAGES = _ad_BAL_STAGES
    tid, _, _ = cute.arch.thread_idx()
    c, _, _ = cute.arch.block_idx()
    ncta, _, _ = cute.arch.grid_dim()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    ring = smem.allocate_array(Uint8, num_elems=STAGES * 2 * _ad_TILE, byte_alignment=128).toint()
    ptr = smem.allocate_array(Int32, num_elems=STAGES * _ad_TK, byte_alignment=16).toint()
    ptv = smem.allocate_array(Int32, num_elems=STAGES, byte_alignment=16).toint()
    xs = smem.allocate_array(Uint8, num_elems=_ad_XO, byte_alignment=16).toint()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    h = warp & 1
    sub = warp >> 1

    nb = mLen.shape[0]
    lens = mLen.iterator.toint()
    total = Int32(0)
    longest = Int32(0)
    for base in cutlass.range(0, nb, 32, unroll=1):
        tl = _ad_ldg_cg_i32_or(lens + Int64(base + lane) * 4, Int32(base + lane < nb), Int32(0))
        tl = (tl + (_ad_TK - 1)) // _ad_TK
        s_ = tl
        m_ = tl
        for k in cutlass.range_constexpr(5):
            s_ = s_ + _px_shfl_xor(s_, Int32(1 << k))
            m_ = cutlass.max(m_, _px_shfl_xor(m_, Int32(1 << k)))
        total = total + s_
        longest = cutlass.max(longest, m_)
    w = cutlass.max((total + ncta - 1) // ncta, Int32(CHUNK // _ad_TK))
    w = cutlass.max(w, (longest + (SPLITS - 2)) // (SPLITS - 1))
    g0 = c * w
    g1 = cutlass.min(g0 + w, total)
    if g0 < g1:
        b = Int32(0)
        tb = Int32(0)
        cb = Int32(0)
        for base in cutlass.range(0, nb, 32, unroll=1):
            tl = _ad_ldg_cg_i32_or(lens + Int64(base + lane) * 4, Int32(base + lane < nb), Int32(0))
            tl = (tl + (_ad_TK - 1)) // _ad_TK
            inc = tl
            for k in cutlass.range_constexpr(5):
                up = _px_shfl_up(inc, Int32(1 << k))
                inc = inc + _ad_sel_i32(Int32(lane >= (1 << k)), up, Int32(0))
            done = _px_popc(_px_ballot(Int32(cb + inc <= g0) & Int32(base + lane < nb)))
            end_before = cb + _px_shfl_idx(inc, cutlass.max(done - 1, Int32(0)))
            tb = _ad_sel_i32(Int32(done > 0), end_before, tb)
            b = b + done
            cb = cb + _px_shfl_idx(inc, Int32(31))
        n = _ad_ldg_cg_i32(lens + Int64(b) * 4)
        sl2 = scale_log2 * _px_ldg_cg_f32(mKs.iterator.toint())
        width = mPT.shape[1]
        pt0 = mPT.iterator.toint()
        kc = mK.iterator.toint()
        vc = mV.iterator.toint()
        ntiles = g1 - g0

        bp = b
        tbp = tb
        np_ = n
        for s in cutlass.range_constexpr(STAGES - 1):
            if s < ntiles:
                if g0 + s >= tbp + (np_ + _ad_TK - 1) // _ad_TK:
                    tbp = tbp + (np_ + _ad_TK - 1) // _ad_TK
                    bp = bp + 1
                    np_ = _ad_ldg_cg_i32(lens + Int64(bp) * 4)
                _ad_bal_pt(ptr + s * (_ad_TK * 4), ptv + s * 4, pt0, width, bp, (g0 + s - tbp) * _ad_TK, np_, tid)
        _px_cp_async_commit()
        cute.arch.griddepcontrol_wait()
        _px_cp_async_wait(0)
        cute.arch.barrier()
        for s in cutlass.range_constexpr(STAGES - 1):
            if s < ntiles:
                _ad_bal_rows(ring + s * (2 * _ad_TILE), ptr + s * (_ad_TK * 4), _px_lds32(ptv + s * 4), kc, vc, tid)
            pe = s + STAGES - 1
            if pe < ntiles:
                if g0 + pe >= tbp + (np_ + _ad_TK - 1) // _ad_TK:
                    tbp = tbp + (np_ + _ad_TK - 1) // _ad_TK
                    bp = bp + 1
                    np_ = _ad_ldg_cg_i32(lens + Int64(bp) * 4)
                _ad_bal_pt(ptr + (pe % STAGES) * (_ad_TK * 4), ptv + (pe % STAGES) * 4, pt0, width, bp,
                           (g0 + pe - tbp) * _ad_TK, np_, tid)
            _px_cp_async_commit()

        kvh = h
        qa = cute.make_rmem_tensor((16,), Int32)
        _ad_load_q1(qa, mQ, b, kvh, g, t, HQ)
        o = cute.make_rmem_tensor((16,), Float32)
        ol = cute.make_rmem_tensor((1,), Float32)
        mrun = cute.make_rmem_tensor((1,), Float32)
        for k in cutlass.range_constexpr(16):
            o[k] = Float32(0.0)
        ol[0] = Float32(0.0)
        mrun[0] = Float32(_ad_NEG_INF)
        tn = (n + _ad_TK - 1) // _ad_TK
        xo = xs + h * (18 * 32 * 4) + lane * 4
        for it in cutlass.range(ntiles, unroll=1):
            _px_cp_async_wait(STAGES - 2)
            cute.arch.barrier()
            nxt = it + STAGES - 1
            if nxt < ntiles:
                _ad_bal_rows(ring + (nxt % STAGES) * (2 * _ad_TILE), ptr + (nxt % STAGES) * (_ad_TK * 4),
                             _px_lds32(ptv + (nxt % STAGES) * 4), kc, vc, tid)
            pe = nxt + STAGES - 1
            if pe < ntiles:
                if g0 + pe >= tbp + (np_ + _ad_TK - 1) // _ad_TK:
                    tbp = tbp + (np_ + _ad_TK - 1) // _ad_TK
                    bp = bp + 1
                    np_ = _ad_ldg_cg_i32(lens + Int64(bp) * 4)
                _ad_bal_pt(ptr + (pe % STAGES) * (_ad_TK * 4), ptv + (pe % STAGES) * 4, pt0, width, bp,
                           (g0 + pe - tbp) * _ad_TK, np_, tid)
            _px_cp_async_commit()
            ks = ring + (it % STAGES) * (2 * _ad_TILE)
            kt = (g0 + it - tb) * _ad_TK
            if kt + sub * 32 < n:
                _ad_block(ks, ks + _ad_TILE, sub * 32, kt + sub * 32, qa, o, ol, mrun, sl2, lane, h, sub, n - 1, n,
                          1, 0)
            if g0 + it + 1 == cutlass.min(g1, tb + tn):
                split = c - tb // w
                if sub == 1:
                    _ad_hand_over(o, mrun, ol, xo)
                cute.arch.barrier()
                if sub == 0:
                    _ad_take_over(o, mrun, ol, xo)
                    _ad_store(mO, mM, mL, o, mrun, ol, ((b * 2 + kvh) * SPLITS + split) * _ad_G, lane, sub, 1)
                if tb + tn <= g1:
                    last = (tb + tn - 1) // w - tb // w
                    zero = Float32(0.0)
                    for e in cutlass.range((SPLITS - 1 - last) * 2, unroll=1):
                        row0 = ((b * 2 + (e & 1)) * SPLITS + last + 1 + (e >> 1)) * _ad_G
                        _ad_stg_v4_f32(mO.iterator.toint() + Int64(row0) * (_ad_D * 4) + tid * 16, zero, zero, zero,
                                       zero)
                        if tid < _ad_G:
                            _ad_store_ml(mM, mL, row0 + tid, Float32(_ad_NEG_INF), zero)
                if g0 + it + 1 < g1:
                    tb = tb + tn
                    b = b + 1
                    n = _ad_ldg_cg_i32(lens + Int64(b) * 4)
                    tn = (n + _ad_TK - 1) // _ad_TK
                    _ad_load_q1(qa, mQ, b, kvh, g, t, HQ)
                    for k in cutlass.range_constexpr(16):
                        o[k] = Float32(0.0)
                    ol[0] = Float32(0.0)
                    mrun[0] = Float32(_ad_NEG_INF)
        _px_cp_async_wait(0)


@cute.jit
def _ad_bal_launch(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
                   mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32, stream,
                   HQ: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    _ad_bal_kernel(mQ, mK, mV, mPT, mLen, mKs, mO, mM, mL, scale_log2, HQ, SPLITS, CHUNK).launch(
        grid=(_ad_SM * _ad_BAL_OCC, 1, 1), block=(_ad_THREADS, 1, 1), smem=_ad_bal_smem_bytes(), stream=stream,
        use_pdl=True, min_blocks_per_mp=_ad_BAL_OCC, preferred_smem_carveout=100)


@cute.jit
def _ad_launch(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32, stream,
               L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr,
               HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    _ad_kernel(mQ, mK, mV, mPT, mLen, mKs, mO, mM, mL, scale_log2, L, WINDOW, P, HQ, HKV, SPLITS, CHUNK).launch(
        grid=(SPLITS, mLen.shape[0], HKV // 2), block=(_ad_THREADS, 1, 1), smem=_ad_smem_bytes(L, WINDOW, CHUNK),
        stream=stream, use_pdl=True, min_blocks_per_mp=_ad_OCCUPANCY[L], preferred_smem_carveout=100)


def _ad_fake(dtype, shape, stride):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


def _ad_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK):
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK)
    fn = _ad_compiled.get(key)
    if fn is None:
        assert L in (1, 8) and HQ == _ad_G * HKV and HKV % 2 == 0 and CHUNK % _ad_TK == 0, key
        assert not _ad_absorbs(L, WINDOW, SPLITS, CHUNK) or WINDOW + L - 1 - SPLITS * CHUNK <= _ad_TK, (
            key, "the last split's remainder overflows its rows")
        occ = _ad_OCCUPANCY[L]
        assert _ad_balanced(L, WINDOW, P) or occ * (_ad_smem_bytes(L, WINDOW, CHUNK) + _ad_SMEM_PER_CTA_FIXED) <= (
            _ad_SMEM_PER_SM), (key, "smem breaks the stated occupancy")
        M, D = L * _ad_G, _ad_D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        part = (batch, HKV, SPLITS, M, D)
        bal = _ad_balanced(L, WINDOW, P)
        if bal:
            assert HKV == 2 and SPLITS >= 2, key
            assert _ad_BAL_OCC * (_ad_bal_smem_bytes() + _ad_SMEM_PER_CTA_FIXED) <= _ad_SMEM_PER_SM, key
        fn = cute.compile(
            _ad_bal_launch if bal else _ad_launch,
            _ad_fake(Float16, (tokens, HQ, D), (HQ * D, D, 1)),
            _ad_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _ad_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _ad_fake(Int32, (batch, width), (width, 1)),
            _ad_fake(Int32, (batch,), (1,)),
            _ad_fake(Float32, (), ()),
            _ad_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _ad_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _ad_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            *((HQ, SPLITS, CHUNK) if bal else (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK)), options="--enable-tvm-ffi")
        _ad_compiled[key] = fn
    return fn

# ==== module attn_verify (7e2be89f4773) ====

# prefix: _av_
# v19's attn_verify.py, comments stripped; documented original: work/v19src/attn_verify.py

import collections

import torch

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import Float16, Float32, Int32, Int64, Uint8, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

_av_SM = 132
_av_D = 64
_av_G = 8
_av_L = 8
_av_M = _av_L * _av_G
_av_ROWB = 128
_av_VTR = 72
_av_TK = 64
_av_VTB = 2
_av_THREADS = 384
_av_Cfg = collections.namedtuple("_av_Cfg", "NS LA RB OCC PREG CREG LREG")
_av_FULL = _av_Cfg(NS=4, LA=3, RB=8, OCC=2, PREG=32, CREG=104, LREG=80)
_av_SLIDING = _av_Cfg(NS=8, LA=7, RB=16, OCC=1, PREG=40, CREG=232, LREG=168)
_av_FP8 = cutlass.Float8E4M3FN
_av_ONES = 0x38383838
_av_P_SCALE = 1.0 / 256
_av_NEG_INF = float("-inf")
_av_MAX_KEYS = 1 << 24
_av_REC = 12
_av_SEGW = 4
_av_DYN_PER = 7
_av_CLAIM_CAP = 1024
_av_CLAIMS = None
_av_VC = _av_FULL.OCC
_av_BTHREADS = 384 * _av_VC
_av_BPREG, _av_BCREG, _av_BLREG = 32, 104, 80
_av_compiled = {}

assert _av_TK in (64, 128)
for _av_c in (_av_FULL, _av_SLIDING):
    assert _av_c.PREG * 128 + _av_c.CREG * 256 == _av_c.LREG * _av_THREADS, ("setmaxnreg budget", _av_c)
    assert _av_c.LREG * _av_THREADS * _av_c.OCC <= 65536, ("registers break the occupancy", _av_c)
    assert _av_c.LA < _av_c.NS and _av_c.RB >= 2 * _av_c.LA, ("producer ring distances", _av_c)
    assert _av_c.RB & (_av_c.RB - 1) == 0, _av_c
assert (_av_BPREG * 128 + _av_BCREG * 256) * _av_VC == _av_BLREG * _av_BTHREADS <= 65536, "balanced setmaxnreg budget"
assert _av_VC == 2, "_av_schedule computes two virtual CTAs"
assert _av_FULL.RB >= _av_FULL.LA + 1 + _av_FULL.NS, "dynamic key ring distance"


def _av_cfg(window):
    return _av_SLIDING if window else _av_FULL


def _av_smem_bytes(C):
    return _av_VC * (2 * C.NS * _av_TK * _av_ROWB + 2 * _av_VTB * _av_VTR * _av_TK + 2 * _av_M * _av_D
                     + C.RB * _av_TK * 4 + 2 * C.NS * 8 + _av_REC * 4 + 8 * _av_SEGW * 4 + C.RB * 4) + 1024


def _av_launch_config(cfg, page_table_width):
    window = cfg["window"]
    batch, kv_ctas = cfg["batch"], cfg["num_kv_heads"] // 2
    ctas = _av_SM * _av_cfg(window).OCC // kv_ctas
    splits = max(1, ctas // batch)
    # The balanced family serves one kv-head pair; the full-layer wave form spills at one pair.
    if window or kv_ctas > 1:
        span = window + _av_L - 1 if window else page_table_width * cfg["page_size"]
        chunk = -(-(-(-span // splits)) // _av_TK) * _av_TK
        n_splits = -(-span // chunk)
        return n_splits, chunk, (n_splits, batch, kv_ctas)
    # A slot past the virtual CTAs is never written or filled, and the combine reads every slot.
    slots = min(ctas, (11 * splits + 9) // 10 + 1)
    return slots, -(-(-(-_av_MAX_KEYS // slots)) // _av_TK) * _av_TK, (ctas, 1, kv_ctas)


def _av_balanced(window, splits, chunk):
    return window == 0 and splits * chunk >= _av_MAX_KEYS


@dsl_user_op
def _av_ldg_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.cg.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _av_ldg_cg_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.cg.v2.b32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _av_ldg_cg_v4(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _av_sts64(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Int32), _px_ir(b, Int32)], "st.shared.v2.b32 [$0], {$1, $2};",
            "r,r,r", side_effects=True)


@dsl_user_op
def _av_stg_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", side_effects=True)


@dsl_user_op
def _av_cp_async4(dst: Int32, src: Int64, size: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32)],
            "cp.async.ca.shared.global [$0], [$1], 4, $2;", "r,l,r", side_effects=True)


def _av_cp_async_wait_all():
    cute.arch.inline_ptx("cp.async.wait_all;")


def _av_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _av_fence_mbar_init():
    cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")


@cute.jit
def _av_cp_async_mbar_arrive_inc(addr: Int32):
    cute.arch.inline_ptx("cp.async.mbarrier.arrive.shared::cta.b64 [{$r0}];", read_only_args=[addr])


@dsl_user_op
def _av_sts128(addr: Int32, v: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int32)], "st.shared.v4.b32 [$0], {$1, $1, $1, $1};", "r,r",
            side_effects=True)


@dsl_user_op
def _av_ldsm4t(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int32)],
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _av_stsm4(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Int32) for v in (a, b, c, d)],
            "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", side_effects=True)


@dsl_user_op
def _av_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _av_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _av_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _av_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _av_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _av_exp2_fma(s: Float32, c: Float32, bias: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (s, c, bias)],
                           "{\n\t.reg .f32 a;\n\tfma.rn.f32 a, $1, $2, $3;\n\tex2.approx.ftz.f32 $0, a;\n\t}",
                           "=f,f,f,f"))


@dsl_user_op
def _av_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _av_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _av_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _av_f16x4_e4m3x4(x: Int32, y: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32), _px_ir(y, Int32)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f16x2 lo, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f16x2 hi, $2;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,r,r"))


@dsl_user_op
def _av_tid(*, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [], "mov.u32 $0, %tid.x;", "=r", side_effects=True))


@cute.jit
def _av_entries(ring: Int32, pt_row: Int64, i: Int32, key0: Int32, n: Int32, tid: Int32, P: cutlass.Constexpr,
                WINDOW: cutlass.Constexpr):
    if tid < _av_TK:
        key = key0 + tid
        ok = Int32(key < n)
        idx = key
        if const_expr(P > 1):
            idx = key // P
        _av_cp_async4(ring + ((i & (_av_cfg(WINDOW).RB - 1)) * _av_TK + tid) * 4, pt_row + Int64(idx * ok) * 4,
                      ok * 4)


@cute.jit
def _av_gather(kbase: Int32, vbase: Int32, ring: Int32, kc: Int64, vc: Int64, i: Int32, key0: Int32, n: Int32,
               tid: Int32, pair: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr):
    ch = tid & 7
    kk0 = tid >> 3
    C = _av_cfg(WINDOW)
    off = (i % C.NS) * (_av_TK * _av_ROWB) + kk0 * _av_ROWB + ((ch ^ (kk0 & 7)) << 4)
    slot = ring + (i & (C.RB - 1)) * (_av_TK * 4)
    rows = [_px_lds32(slot + (kk0 + 16 * u) * 4) for u in range(_av_TK // 16)]
    for u in cutlass.range_constexpr(_av_TK // 16):
        kk = kk0 + 16 * u
        key = key0 + kk
        row = rows[u]
        if const_expr(P > 1):
            row = row * P + key % P
        ok = Int32(key < n)
        src = Int64(row * ok) * (HKV * _av_D) + pair * _av_ROWB + ch * 16
        _px_cp_async16(kbase + off + u * 16 * _av_ROWB, kc + src, ok * 16)
        _px_cp_async16(vbase + off + u * 16 * _av_ROWB, vc + src, ok * 16)


@cute.jit
def _av_static_bound(n: Int32, d: Int32) -> Int32:
    sb = n
    if d > 0:
        sb = ((n + _av_TK - 1) // _av_TK - d) * _av_TK
    return sb


@cute.jit
def _av_next(mLen: cute.Tensor, b: Int32, k: Int32, n: Int32, dpool: Int32, WINDOW: cutlass.Constexpr):
    k = k + _av_TK
    if const_expr(WINDOW == 0):
        if k >= n:
            b = b + 1
            k = Int32(0)
            n = _av_static_bound(_av_ldg_cg_i32(mLen.iterator.toint() + Int64(cutlass.min(b, mLen.shape[0] - 1)) * 4),
                                 dpool)
    return b, k, n


@cute.jit
def _av_vt_swizzle(n: Int32) -> Int32:
    sw = n & 7
    if const_expr(_av_TK == 64):
        sw = (n >> 1) & 3
    return sw


@cute.jit
def _av_transpose(vst: Int32, vt: Int32, h: Int32, warp: Int32, lane: Int32):
    m = lane >> 3
    n = 16 * warp + (lane & 7) + 8 * (m & 1)
    sw = _av_vt_swizzle(n)
    src = vst + lane * _av_ROWB + (((h * 4 + warp) ^ (lane & 7)) << 4)
    r = [_av_ldsm4t(src + kq * 32 * _av_ROWB) for kq in range(_av_TK // 32)]
    for kq in cutlass.range_constexpr(_av_TK // 32):
        a = _av_prmt(r[kq][0], r[kq][1], 0x6420)
        b = _av_prmt(r[kq][0], r[kq][1], 0x7531)
        c = _av_prmt(r[kq][2], r[kq][3], 0x6420)
        d = _av_prmt(r[kq][2], r[kq][3], 0x7531)
        _av_stsm4(vt + n * _av_TK + (((2 * kq + (m >> 1)) ^ sw) << 4), a, b, c, d)


@cute.jit
def _av_claim(mClaim: cute.Tensor, dk: Int32, j: Int32, live: Int32, pend: Int32, dyn: Int32, key0: Int32,
              ncl: Int32, bl: Int32, tid: Int32, bar: Int32):
    slot = dk + (j & (_av_FULL.RB - 1)) * 4
    if tid == 0:
        key = Int32(-1)
        if live != 0:
            ctr = mClaim.iterator.toint() + Int64(bl) * 4
            k = pend
            if k < 0:
                k = _px_atom_add_global(ctr, Int32(1))
            pend = Int32(-1)
            if k < dyn:
                key = key0 + k * _av_TK
                pend = _px_atom_add_global(ctr, Int32(1))
            if k == dyn + ncl - 1:
                _px_stg_b32(ctr, Int32(0))
        _px_sts32(slot, key)
    _px_bar_sync(bar, Int32(128))
    return _px_lds32(slot), pend


@cute.jit
def _av_producer(mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor, mClaim: cute.Tensor,
                 ring: Int32, kbase: Int32, vbase: Int32, full: Int32, empty: Int32, dk: Int32, tid: Int32, pair: Int32,
                 b0: Int32, k0: Int32, n0: Int32, ntiles: Int32, dyn: Int32, key0d: Int32, ncl: Int32, bl: Int32,
                 nl: Int32, dpool: Int32, bar: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr,
                 WINDOW: cutlass.Constexpr):
    C = _av_cfg(WINDOW)
    pt = mPT.iterator.toint()
    width = Int64(mPT.shape[1]) * 4
    be, ke, ne = b0, k0, n0
    for u in cutlass.range_constexpr(C.LA):
        if u < ntiles:
            _av_entries(ring, pt + Int64(be) * width, Int32(u), ke, ne, tid, P, WINDOW)
            be, ke, ne = _av_next(mLen, be, ke, ne, dpool, WINDOW)
    cute.arch.griddepcontrol_wait()
    ptl = pt + Int64(bl) * width
    live = dyn
    pend = Int32(-1)
    for u in cutlass.range_constexpr(C.LA):
        if dyn != 0:
            if u >= ntiles:
                key, pend = _av_claim(mClaim, dk, Int32(u), live, pend, dyn, key0d, ncl, bl, tid, bar)
                live = Int32(key >= 0)
                if key >= 0:
                    _av_entries(ring, ptl, Int32(u), key, nl, tid, P, WINDOW)
    _av_cp_async_wait_all()
    _px_bar_sync(Int32(1), Int32(128 * _av_VC))
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    bg, kg, ng = b0, k0, n0
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _av_entries(ring, pt + Int64(be) * width, i + C.LA, ke, ne, tid, P, WINDOW)
            be, ke, ne = _av_next(mLen, be, ke, ne, dpool, WINDOW)
        elif dyn != 0:
            key, pend = _av_claim(mClaim, dk, i + C.LA, live, pend, dyn, key0d, ncl, bl, tid, bar)
            live = Int32(key >= 0)
            if key >= 0:
                _av_entries(ring, ptl, i + C.LA, key, nl, tid, P, WINDOW)
        if i >= C.LA:
            _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _av_gather(kbase, vbase, ring, kc, vc, i, kg, ng, tid, pair, HKV, P, WINDOW)
        _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)
        bg, kg, ng = _av_next(mLen, bg, kg, ng, dpool, WINDOW)
    if dyn != 0:
        i = ntiles
        key = _px_lds32(dk + (i & (C.RB - 1)) * 4)
        while key >= 0:
            nxt, pend = _av_claim(mClaim, dk, i + C.LA, live, pend, dyn, key0d, ncl, bl, tid, bar)
            live = Int32(nxt >= 0)
            if nxt >= 0:
                _av_entries(ring, ptl, i + C.LA, nxt, nl, tid, P, WINDOW)
            if i >= C.LA:
                _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
            if i >= C.NS:
                _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
            _av_gather(kbase, vbase, ring, kc, vc, i, key, nl, tid, pair, HKV, P, WINDOW)
            if tid == 0:
                _av_cp_async_mbar_arrive_inc(full + (i % C.NS) * 8)
                _px_mbar_arrive(full + (i % C.NS) * 8)
            else:
                _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)
            i = i + 1
            key = _px_lds32(dk + (i & (C.RB - 1)) * 4)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _px_mbar_arrive(full + (i % C.NS) * 8)


@cute.jit
def _av_mask(acc: cute.Tensor, kt: Int32, t: Int32, w: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr):
    for v1 in cutlass.range_constexpr(2):
        j = 2 * w + v1
        hi = seq + j
        lo = Int32(0)
        if const_expr(WINDOW > 0):
            hi = cutlass.min(c1 - 1, hi)
            lo = seq + j - (WINDOW - 1)
        for c in cutlass.range_constexpr(_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                key = kt + 2 * t + v0 + 8 * c
                i = v0 + 2 * v1 + 4 * c
                acc[i] = _av_keep_or_ninf(Int32(key <= hi) & Int32(key >= lo), acc[i])


@cute.jit
def _av_softmax(acc: cute.Tensor, mrun: cute.Tensor, alpha: cute.Tensor, c: Float32):
    for v1 in cutlass.range_constexpr(2):
        part = [acc[2 * v1 + v0 + 4 * k] for v0 in range(2) for k in range(2)]
        for cc in cutlass.range_constexpr(2, _av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                q = v0 * 2 + (cc & 1)
                part[q] = _av_fmax(part[q], acc[2 * v1 + v0 + 4 * cc])
        mx = _av_fmax(_av_fmax(part[0], part[1]), _av_fmax(part[2], part[3]))
        mx = _av_fmax(mx, _px_shfl_xor_f32(mx, Int32(1)))
        mx = _av_fmax(mx, _px_shfl_xor_f32(mx, Int32(2)))
        m_old = mrun[v1]
        m_new = _av_fmax(m_old, mx * c)
        m_use = _av_finite_or_zero(m_new)
        alpha[v1] = _av_ex2(m_old - m_use)
        mrun[v1] = m_new
        bias = Float32(8.0) - m_use
        for cc in cutlass.range_constexpr(_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                i = 2 * v1 + v0 + 4 * cc
                acc[i] = _av_exp2_fma(acc[i], c, bias)


@cute.jit
def _av_p_to_a(acc: cute.Tensor, tOrP: cute.Tensor):
    p32 = cute.recast_tensor(tOrP, Int32)
    for kb in cutlass.range_constexpr(_av_TK // 32):
        for v1 in cutlass.range_constexpr(2):
            for hh in cutlass.range_constexpr(2):
                i = 16 * kb + 2 * v1 + 8 * hh
                p32[4 * kb + v1 + 2 * hh] = _av_e4m3x4(acc[i], acc[i + 1], acc[i + 4], acc[i + 5])


@cute.jit
def _av_rescale(acc_O: cute.Tensor, alpha: cute.Tensor):
    for c in cutlass.range_constexpr(_av_VTR // 8):
        for v1 in cutlass.range_constexpr(2):
            for v0 in cutlass.range_constexpr(2):
                i = v0 + 2 * v1 + 4 * c
                acc_O[i] = acc_O[i] * alpha[v1]


@cute.jit
def _av_qk(tiled_mma_qk: cute.TiledMma, acc_S: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, h: Int32,
           s: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_qk.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in cutlass.range_constexpr(2):
        cute.gemm(atom, acc_S, tSrQ[None, None, kq, h], tSrK[None, None, 2 * h + kq, s], acc_S)
        atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _av_pv(tiled_mma_pv: cute.TiledMma, acc_O: cute.Tensor, tOrP: cute.Tensor, tOrVt: cute.Tensor, buf: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_pv.op)
    atom.set(warpgroup.Field.ACCUMULATE, True)
    for k in cutlass.range_constexpr(_av_TK // 32):
        cute.gemm(atom, acc_O, tOrP[None, None, k], tOrVt[None, None, k, buf], acc_O)
    warpgroup.commit_group()


@cute.jit
def _av_need_mask(kt: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr) -> Int32:
    need = Int32(kt + _av_TK > seq + 1)
    if const_expr(WINDOW > 0):
        need = Int32(kt + _av_TK > cutlass.min(c1, seq + 1)) | Int32(kt < seq + (_av_L - 1) - (WINDOW - 1))
    return need


@cute.jit
def _av_tiles(tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, acc_S: cute.Tensor, acc_O: cute.Tensor,
              tOrP: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, tOrVt: cute.Tensor, mrun: cute.Tensor,
              alpha: cute.Tensor, c: Float32, vbase: Int32, vt_head: Int32, full: Int32, empty: Int32, bar: Int32,
              h: Int32, w: Int32, lane: Int32, t: Int32, gi0: Int32, ntiles: Int32, kt0: Int32, seq: Int32,
              kend: Int32, dyn: Int32, dk: Int32, WINDOW: cutlass.Constexpr):
    C = _av_cfg(WINDOW)
    s0 = gi0 % C.NS
    _px_mbar_wait(full + s0 * 8, (gi0 // C.NS) & 1)
    _av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s0)
    _av_transpose(vbase + s0 * (_av_TK * _av_ROWB), vt_head + (gi0 & 1) * (_av_VTR * _av_TK), h, w, lane)
    _av_fence_proxy_async()
    warpgroup.wait_group(0)
    if lane == 0:
        _px_mbar_arrive(empty + s0 * 8)
    if _av_need_mask(kt0, seq, kend, WINDOW) != 0:
        _av_mask(acc_S, kt0, t, w, seq, kend, WINDOW)
    _av_softmax(acc_S, mrun, alpha, c)
    _px_bar_sync(bar, Int32(128))
    _av_p_to_a(acc_S, tOrP)
    kt = kt0
    for g in cutlass.range(gi0 + 1, gi0 + ntiles, unroll=1):
        kt = kt + _av_TK
        s = g % C.NS
        _px_mbar_wait(full + s * 8, (g // C.NS) & 1)
        _av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
        _av_transpose(vbase + s * (_av_TK * _av_ROWB), vt_head + (g & 1) * (_av_VTR * _av_TK), h, w, lane)
        _av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _av_VTB * h + ((g - 1) & 1))
        warpgroup.wait_group(1)
        if lane == 0:
            _px_mbar_arrive(empty + s * 8)
        if _av_need_mask(kt, seq, kend, WINDOW) != 0:
            _av_mask(acc_S, kt, t, w, seq, kend, WINDOW)
        _av_softmax(acc_S, mrun, alpha, c)
        warpgroup.wait_group(0)
        _av_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))
        if _av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
            _av_rescale(acc_O, alpha)
        _av_p_to_a(acc_S, tOrP)
    gl = gi0 + ntiles - 1
    if dyn != 0:
        g = gi0 + ntiles
        _px_mbar_wait(full + (g % C.NS) * 8, (g // C.NS) & 1)
        kt = _px_lds32(dk + (g & (C.RB - 1)) * 4)
        while kt >= 0:
            s = g % C.NS
            _av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
            _av_transpose(vbase + s * (_av_TK * _av_ROWB), vt_head + (g & 1) * (_av_VTR * _av_TK), h, w, lane)
            _av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _av_VTB * h + ((g - 1) & 1))
            warpgroup.wait_group(1)
            if lane == 0:
                _px_mbar_arrive(empty + s * 8)
            if _av_need_mask(kt, seq, kend, WINDOW) != 0:
                _av_mask(acc_S, kt, t, w, seq, kend, WINDOW)
            _av_softmax(acc_S, mrun, alpha, c)
            warpgroup.wait_group(0)
            _av_fence_proxy_async()
            _px_bar_sync(bar, Int32(128))
            if _av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
                _av_rescale(acc_O, alpha)
            _av_p_to_a(acc_S, tOrP)
            g = g + 1
            _px_mbar_wait(full + (g % C.NS) * 8, (g // C.NS) & 1)
            kt = _px_lds32(dk + (g & (C.RB - 1)) * 4)
        gl = g - 1
    _av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _av_VTB * h + (gl & 1))
    warpgroup.wait_group(0)


@cute.jit
def _av_store(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, acc_O: cute.Tensor, mrun: cute.Tensor, b: Int32,
              kvh: Int32, slot: Int32, w: Int32, g: Int32, t: Int32, HKV: cutlass.Constexpr,
              SPLITS: cutlass.Constexpr):
    row0 = ((b * HKV + kvh) * SPLITS + slot) * _av_M + 16 * w + g
    sc = Float32(_av_P_SCALE)
    for v1 in cutlass.range_constexpr(2):
        row = row0 + 8 * v1
        dst = mO.iterator.toint() + Int64(row) * (_av_D * 4) + t * 16
        for cp in cutlass.range_constexpr(4):
            e = 2 * v1 + 8 * cp
            _av_stg_v4_f32(dst + cp * 64, acc_O[e] * sc, acc_O[e + 4] * sc, acc_O[e + 1] * sc, acc_O[e + 5] * sc)
        if t == 0:
            _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, mrun[v1])
            _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, acc_O[2 * v1 + 32] * sc)


@cute.jit
def _av_fill_empty(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, b: Int32, pair: Int32, slot: Int32, tid: Int32,
                   HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    zero = Float32(0.0)
    row0 = ((b * HKV + pair * 2) * SPLITS + slot) * _av_M
    for hh in cutlass.range_constexpr(2):
        dst = mO.iterator.toint() + Int64(row0 + hh * SPLITS * _av_M) * (_av_D * 4)
        for k in cutlass.range_constexpr(-(-_av_M * _av_D // 4 // _av_BTHREADS)):
            i = k * _av_BTHREADS + tid
            if i < _av_M * _av_D // 4:
                _av_stg_v4_f32(dst + i * 16, zero, zero, zero, zero)
    if tid < 2 * _av_M:
        row = row0 + (tid >> 6) * (SPLITS * _av_M) + (tid & (_av_M - 1))
        _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, Float32(_av_NEG_INF))
        _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, zero)


@cute.jit
def _av_consumer(mQ: cute.Tensor, mLen: cute.Tensor, mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor,
                 mL: cute.Tensor, scale_log2: Float32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
                 sK: cute.Tensor, sVt: cute.Tensor, sQ: cute.Tensor, vbase: Int32, vtbase: Int32, full: Int32,
                 empty: Int32, rec: Int32, seg: Int32, dk: Int32, tid: Int32, h: Int32, v: Int32, pair: Int32,
                 WINDOW: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    tw = tid - 128 * (h + 1)
    kvh = pair * 2 + h
    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_av_M, _av_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_av_M, _av_TK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_av_M, _av_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    alpha = cute.make_rmem_tensor((2,), Float32)
    c = scale_log2 * _px_ldg_cg_f32(mKs.iterator.toint())
    cute.arch.griddepcontrol_wait()
    bar = Int32(2) + 2 * v + h
    qbase = sQ.iterator.toint() + h * (_av_M * _av_D)
    vt_head = vtbase + h * (_av_VTB * _av_VTR * _av_TK)
    _px_sts32(seg, _px_lds32(rec))
    _px_sts32(seg + 4, Int32(0))
    _px_sts32(seg + 8, _px_lds32(rec + 4))
    _px_sts32(seg + 12, _px_lds32(rec + 20))
    while _px_lds32(seg + 4) < _px_lds32(rec + 16):
        b = _px_lds32(seg)
        gi = _px_lds32(seg + 4)
        kt = _px_lds32(seg + 8)
        n = _px_lds32(rec + 8)
        kend = _px_lds32(rec + 12)
        nt = _px_lds32(rec + 16)
        if const_expr(WINDOW == 0):
            n = _av_ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)
            kend = n
            sb = _av_static_bound(n, _px_lds32(rec + 44))
            nt = cutlass.min(nt - gi, (sb + _av_TK - 1) // _av_TK - kt // _av_TK)
        _px_sts32(seg + 4, gi + nt)
        twq = _av_tid() & 127
        for u in cutlass.range_constexpr(_av_M * _av_D // 8 // 128):
            i = u * 128 + twq
            r = i >> 3
            cq = i & 7
            src = mQ.iterator.toint() + ((Int64(b * _av_L + (r >> 3)) * HQ + kvh * _av_G + (r & 7)) * _av_D
                                         + 8 * cq) * 2
            x0, x1, x2, x3 = _av_ldg_cg_v4(src)
            _av_sts64(qbase + r * _av_D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8,
                      _av_f16x4_e4m3x4(x0, x1), _av_f16x4_e4m3x4(x2, x3))
        _av_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))
        for i in cutlass.range_constexpr(cute.size(acc_O)):
            acc_O[i] = Float32(0.0)
        for v1 in cutlass.range_constexpr(2):
            mrun[v1] = Float32(_av_NEG_INF)
        twt = _av_tid() & 127
        dyn = _px_lds32(rec + 24) * Int32(gi + nt >= _px_lds32(rec + 16))
        _av_tiles(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase, vt_head,
                  full, empty, bar, h, twt >> 5, twt & 31, twt & 3, gi, nt, kt, n - _av_L, kend, dyn, dk, WINDOW)
        b = _px_lds32(seg)
        tws = _av_tid() & 127
        _av_store(mO, mM, mL, acc_O, mrun, b, kvh, _px_lds32(seg + 12), tws >> 5, (tws >> 2) & 7, tws & 3, HKV,
                  SPLITS)
        _px_sts32(seg, b + 1)
        _px_sts32(seg + 8, Int32(0))
        _px_sts32(seg + 12, Int32(0))


@cute.jit
def _av_schedule(mLen: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, cta0: Int32, tid: Int32,
                 pair: Int32, CTAS: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    B = mLen.shape[0]
    base = mLen.iterator.toint()
    lane = tid & 31
    rounds = (B + 31) // 32
    ln0 = _av_ldg_cg_i32(base + Int64(cutlass.min(lane, B - 1)) * 4)
    total, tmax, tmin = Int32(0), Int32(0), Int32(1 << 30)
    for r in cutlass.range(rounds, unroll=1):
        i = r * 32 + lane
        ln = ln0
        if r > 0:
            ln = _av_ldg_cg_i32(base + Int64(cutlass.min(i, B - 1)) * 4)
        tl = (ln + _av_TK - 1) // _av_TK * Int32(i < B)
        tm = tl
        tn = tl + Int32(1 << 30) * Int32(i >= B)
        for d in cutlass.range_constexpr(5):
            tl = tl + _px_shfl_xor(tl, Int32(1 << d))
            tm = cutlass.max(tm, _px_shfl_xor(tm, Int32(1 << d)))
            tn = cutlass.min(tn, _px_shfl_xor(tn, Int32(1 << d)))
        total = total + tl
        tmax = cutlass.max(tmax, tm)
        tmin = cutlass.min(tmin, tn)
    den = max(SPLITS - 1, 1)
    W0 = cutlass.max((total + CTAS - 1) // CTAS, (tmax + den - 1) // den)
    D = Int32(_av_DYN_PER * CTAS) // B
    D = D * Int32(B <= _av_CLAIM_CAP) * Int32(tmin - D >= W0)
    W = cutlass.max((total - B * D + CTAS - 1) // CTAS, (tmax - D + den - 1) // den)
    stot = total - B * D
    g0a = cta0 * W
    g0b = g0a + W
    nta = cutlass.max(cutlass.min(g0a + W, stot) - g0a, Int32(0))
    ntb = cutlass.max(cutlass.min(g0b + W, stot) - g0b, Int32(0))
    ea = g0a + nta - 1
    eb = g0b + ntb - 1
    b0a, f0a, na, b0b, f0b, nb, run = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    bla, dla, kla, cla, nla = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    blb, dlb, klb, clb, nlb = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    for r in cutlass.range(rounds, unroll=1):
        i = r * 32 + lane
        ln = ln0
        if r > 0:
            ln = _av_ldg_cg_i32(base + Int64(cutlass.min(i, B - 1)) * 4)
        tl = (ln + _av_TK - 1) // _av_TK * Int32(i < B)
        dl = D * Int32(i < B)
        st = tl - dl
        incl = st
        for d in cutlass.range_constexpr(5):
            incl = incl + _px_shfl_up(incl, Int32(1 << d)) * Int32(lane >= (1 << d))
        incl = incl + run
        excl = incl - st
        if tid < 32:
            ncl = incl // W - excl // W + Int32(incl == stot) * Int32(stot % W != 0)
            ha = _px_ballot(Int32(i < B) & Int32(excl <= g0a) & Int32(g0a < incl))
            if ha != 0:
                src = _px_popc((ha & (Int32(0) - ha)) - 1)
                b0a = r * 32 + src
                f0a = _px_shfl_idx(excl, src)
                na = _px_shfl_idx(ln, src)
            hb = _px_ballot(Int32(i < B) & Int32(excl <= g0b) & Int32(g0b < incl))
            if hb != 0:
                src = _px_popc((hb & (Int32(0) - hb)) - 1)
                b0b = r * 32 + src
                f0b = _px_shfl_idx(excl, src)
                nb = _px_shfl_idx(ln, src)
            la = _px_ballot(Int32(i < B) & Int32(nta > 0) & Int32(excl <= ea) & Int32(ea < incl))
            if la != 0:
                src = _px_popc((la & (Int32(0) - la)) - 1)
                bla = r * 32 + src
                dla = _px_shfl_idx(dl, src)
                kla = _px_shfl_idx(st, src) * _av_TK
                cla = _px_shfl_idx(ncl, src)
                nla = _px_shfl_idx(ln, src)
            lb = _px_ballot(Int32(i < B) & Int32(ntb > 0) & Int32(excl <= eb) & Int32(eb < incl))
            if lb != 0:
                src = _px_popc((lb & (Int32(0) - lb)) - 1)
                blb = r * 32 + src
                dlb = _px_shfl_idx(dl, src)
                klb = _px_shfl_idx(st, src) * _av_TK
                clb = _px_shfl_idx(ncl, src)
                nlb = _px_shfl_idx(ln, src)
        plast = (incl - 1) // W - excl // W
        for v in cutlass.range_constexpr(_av_VC):
            sl = (cta0 + v - (i * SPLITS) % CTAS + CTAS) % CTAS
            fill = _px_ballot(Int32(i < B) & Int32(sl < SPLITS) & Int32(sl > plast))
            while fill != 0:
                src = _px_popc((fill & (Int32(0) - fill)) - 1)
                _av_fill_empty(mO, mM, mL, r * 32 + src, pair, _px_shfl_idx(sl, src), tid, HKV, SPLITS)
                fill = fill & (fill - 1)
        run = _px_shfl_idx(incl, Int32(31))
    return ((b0a, g0a - f0a, nta, cta0 - f0a // W, na, dla, kla, cla, bla, nla, D),
            (b0b, g0b - f0b, ntb, cta0 + 1 - f0b // W, nb, dlb, klb, clb, blb, nlb, D))


@cute.jit
def _av_empty(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, head0: Int32, split: Int32, tid: Int32,
              SPLITS: cutlass.Constexpr):
    zero = Float32(0.0)
    for hh in cutlass.range_constexpr(2):
        row0 = ((head0 + hh) * SPLITS + split) * _av_M
        dst = mO.iterator.toint() + Int64(row0) * (_av_D * 4)
        for k in cutlass.range_constexpr(-(-_av_M * _av_D // 4 // _av_THREADS)):
            i = k * _av_THREADS + tid
            if i < _av_M * _av_D // 4:
                _av_stg_v4_f32(dst + i * 16, zero, zero, zero, zero)
        if tid < _av_M:
            _px_stg_f32(mM.iterator.toint() + Int64(row0 + tid) * 4, Float32(_av_NEG_INF))
            _px_stg_f32(mL.iterator.toint() + Int64(row0 + tid) * 4, zero)


@cute.kernel
def _av_kernel(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mClaim: cute.Tensor,
               scale_log2: Float32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
               sK_layout: cute.ComposedLayout, sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout,
               WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    assert WINDOW == 0, "the balanced family serves full layers"
    C = _av_cfg(WINDOW)
    KS = C.NS * _av_TK * _av_ROWB
    VTS = 2 * _av_VTB * _av_VTR * _av_TK
    QS = 2 * _av_M * _av_D
    BS = 2 * C.NS * 8
    tid, _, _ = cute.arch.thread_idx()
    cta, _, pair = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=_av_VC * KS, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=_av_VC * KS, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=_av_VC * VTS, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=_av_VC * QS, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=_av_VC * C.RB * _av_TK, byte_alignment=16).toint()
    bars = smem.allocate_array(cutlass.Int64, num_elems=_av_VC * 2 * C.NS, byte_alignment=8).toint()
    rec = smem.allocate_array(Int32, num_elems=_av_VC * _av_REC, byte_alignment=16).toint()
    segs = smem.allocate_array(Int32, num_elems=_av_VC * 8 * _av_SEGW, byte_alignment=16).toint()
    dks = smem.allocate_array(Int32, num_elems=_av_VC * C.RB, byte_alignment=16).toint()
    shares = _av_schedule(mLen, mO, mM, mL, cta * _av_VC, tid, pair, _av_SM * C.OCC // (HKV // 2), HKV, SPLITS)
    ntiles = Int32(0)
    for v in cutlass.range_constexpr(_av_VC):
        b, t0, nt, slot, n, dl, kl, cl, bl, nl, dpool = shares[v]
        ntiles = ntiles + nt
        if tid == 0:
            r = rec + v * (_av_REC * 4)
            _px_sts32(r, b)
            _px_sts32(r + 4, t0 * _av_TK)
            _px_sts32(r + 8, n)
            _px_sts32(r + 12, _av_static_bound(n, dpool))
            _px_sts32(r + 16, nt)
            _px_sts32(r + 20, slot)
            _px_sts32(r + 24, dl)
            _px_sts32(r + 28, kl)
            _px_sts32(r + 32, cl)
            _px_sts32(r + 36, bl)
            _px_sts32(r + 40, nl)
            _px_sts32(r + 44, dpool)
    if ntiles > 0:
        if tid == 0:
            for s in cutlass.range_constexpr(_av_VC * C.NS):
                _px_mbar_init(bars + (s // C.NS) * BS + (s % C.NS) * 8, Int32(128))
                _px_mbar_init(bars + (s // C.NS) * BS + (C.NS + s % C.NS) * 8, Int32(8))
            _av_fence_mbar_init()
        vtbase = vt_ptr.toint()
        if tid < 128:
            per = 8 * _av_TK // 16
            nb = 2 * _av_VTB * _av_VC
            for k in cutlass.range_constexpr(-(-nb * per // 128)):
                i = k * 128 + tid
                if i < nb * per:
                    _av_sts128(vtbase + (i // per) * (_av_VTR * _av_TK) + 64 * _av_TK + (i % per) * 16,
                               Int32(_av_ONES))
            _av_fence_proxy_async()
        cute.arch.sync_threads()
        wg = cute.arch.make_warp_uniform(tid // 128)
        if wg < _av_VC:
            cute.arch.setmaxregister_decrease(_av_BPREG)
            r = rec + wg * (_av_REC * 4)
            _av_producer(mK, mV, mPT, mLen, mClaim, ring + wg * (C.RB * _av_TK * 4), k_ptr.toint() + wg * KS,
                         v_ptr.toint() + wg * KS, bars + wg * BS, bars + wg * BS + C.NS * 8, dks + wg * (C.RB * 4),
                         tid - 128 * wg, pair, _px_lds32(r), _px_lds32(r + 4), _px_lds32(r + 12), _px_lds32(r + 16),
                         _px_lds32(r + 24), _px_lds32(r + 28), _px_lds32(r + 32), _px_lds32(r + 36),
                         _px_lds32(r + 40), _px_lds32(r + 44), Int32(6) + wg, HKV, P, WINDOW)
        else:
            cute.arch.setmaxregister_increase(_av_BCREG)
            v = (wg - _av_VC) >> 1
            sK = cute.make_tensor(cute.recast_ptr(k_ptr + cute.assume(v * KS, divby=1024), sK_layout.inner,
                                                  dtype=_av_FP8), sK_layout.outer)
            sVt = cute.make_tensor(cute.recast_ptr(vt_ptr + cute.assume(v * VTS, divby=1024), sVt_layout.inner,
                                                   dtype=_av_FP8), sVt_layout.outer)
            sQ = cute.make_tensor(cute.recast_ptr(q_ptr + cute.assume(v * QS, divby=1024), sQ_layout.inner,
                                                  dtype=_av_FP8), sQ_layout.outer)
            seg = segs + (cute.arch.make_warp_uniform(tid // 32) - 4 * _av_VC) * (_av_SEGW * 4)
            _av_consumer(mQ, mLen, mKs, mO, mM, mL, scale_log2, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ,
                         v_ptr.toint() + v * KS, vtbase + v * VTS, bars + v * BS, bars + v * BS + C.NS * 8,
                         rec + v * (_av_REC * 4), seg, dks + v * (C.RB * 4), tid - 128 * (_av_VC - 1 + 2 * v),
                         (wg - _av_VC) & 1, v, pair, WINDOW, HQ, HKV, SPLITS)


@cute.jit
def _av_launch(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mClaim: cute.Tensor,
               scale_log2: Float32, stream, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr,
               HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    C = _av_cfg(WINDOW)
    K = cute.nvgpu.OperandMajorMode.K
    rmem = warpgroup.OperandSource.RMEM
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_av_FP8, _av_FP8, K, K, Float32, (1, 1, 1), (_av_M, _av_TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(_av_FP8, _av_FP8, K, K, Float32, (1, 1, 1), (_av_M, _av_VTR),
                                                     a_source=rmem)
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _av_FP8),
                                   (_av_TK, _av_ROWB, C.NS), (0, 1, 2))
    vt_kind = kinds.K_SW64 if const_expr(_av_TK == 64) else kinds.K_SW128
    sVt_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(vt_kind, _av_FP8),
                                    (_av_VTR, _av_TK, 2 * _av_VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _av_FP8), (_av_M, _av_D, 2),
                                   (0, 1, 2))
    _av_kernel(mQ, mK, mV, mPT, mLen, mKs, mO, mM, mL, mClaim, scale_log2, tiled_mma_qk, tiled_mma_pv, sK_layout,
               sVt_layout, sQ_layout, WINDOW, P, HQ, HKV, SPLITS, CHUNK).launch(
        grid=(_av_SM * C.OCC // (HKV // 2) // _av_VC, 1, HKV // 2), block=(_av_BTHREADS, 1, 1),
        smem=_av_smem_bytes(C), stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)


def _av_w_smem_bytes(C):
    return (2 * C.NS * _av_TK * _av_ROWB + 2 * _av_VTB * _av_VTR * _av_TK + 2 * _av_M * _av_D + C.RB * _av_TK * 4
            + 2 * C.NS * 8 + 1024)


@cute.jit
def _av_w_entries(ring: Int32, pt_row: Int64, tile: Int32, c0: Int32, c1: Int32, tid: Int32, P: cutlass.Constexpr,
                WINDOW: cutlass.Constexpr):
    if tid < _av_TK:
        key = c0 + tile * _av_TK + tid
        ok = Int32(key < c1)
        idx = key
        if const_expr(P > 1):
            idx = key // P
        _av_cp_async4(ring + ((tile & (_av_cfg(WINDOW).RB - 1)) * _av_TK + tid) * 4, pt_row + Int64(idx * ok) * 4,
                      ok * 4)


@cute.jit
def _av_w_gather(kbase: Int32, vbase: Int32, ring: Int32, kc: Int64, vc: Int64, tile: Int32, c0: Int32, c1: Int32,
               tid: Int32, pair: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr):
    ch = tid & 7
    kk0 = tid >> 3
    C = _av_cfg(WINDOW)
    off = (tile % C.NS) * (_av_TK * _av_ROWB) + kk0 * _av_ROWB + ((ch ^ (kk0 & 7)) << 4)
    slot = ring + (tile & (C.RB - 1)) * (_av_TK * 4)
    rows = [_px_lds32(slot + (kk0 + 16 * u) * 4) for u in range(_av_TK // 16)]
    for u in cutlass.range_constexpr(_av_TK // 16):
        kk = kk0 + 16 * u
        key = c0 + tile * _av_TK + kk
        row = rows[u]
        if const_expr(P > 1):
            row = row * P + key % P
        ok = Int32(key < c1)
        src = Int64(row * ok) * (HKV * _av_D) + pair * _av_ROWB + ch * 16
        _px_cp_async16(kbase + off + u * 16 * _av_ROWB, kc + src, ok * 16)
        _px_cp_async16(vbase + off + u * 16 * _av_ROWB, vc + src, ok * 16)


@cute.jit
def _av_w_producer(mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, ring: Int32, kbase: Int32, vbase: Int32,
                 full: Int32, empty: Int32, tid: Int32, b: Int32, pair: Int32, c0: Int32, c1: Int32, ntiles: Int32,
                 HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr):
    C = _av_cfg(WINDOW)
    pt_row = mPT.iterator.toint() + Int64(b) * Int64(mPT.shape[1]) * 4
    for u in cutlass.range_constexpr(C.LA):
        if u < ntiles:
            _av_w_entries(ring, pt_row, Int32(u), c0, c1, tid, P, WINDOW)
    cute.arch.griddepcontrol_wait()
    _av_cp_async_wait_all()
    _px_bar_sync(Int32(1), Int32(128))
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _av_w_entries(ring, pt_row, i + C.LA, c0, c1, tid, P, WINDOW)
        if i >= C.LA:
            _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _av_w_gather(kbase, vbase, ring, kc, vc, i, c0, c1, tid, pair, HKV, P, WINDOW)
        _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)


@cute.jit
def _av_w_mask(acc: cute.Tensor, kt: Int32, t: Int32, w: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr):
    for v1 in cutlass.range_constexpr(2):
        j = 2 * w + v1
        hi = cutlass.min(c1 - 1, seq + j)
        lo = Int32(0)
        if const_expr(WINDOW > 0):
            lo = seq + j - (WINDOW - 1)
        for c in cutlass.range_constexpr(_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                key = kt + 2 * t + v0 + 8 * c
                i = v0 + 2 * v1 + 4 * c
                acc[i] = _av_keep_or_ninf(Int32(key <= hi) & Int32(key >= lo), acc[i])


@cute.jit
def _av_w_need_mask(kt: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr) -> Int32:
    need = Int32(kt + _av_TK > cutlass.min(c1, seq + 1))
    if const_expr(WINDOW > 0):
        need = need | Int32(kt < seq + (_av_L - 1) - (WINDOW - 1))
    return need


@cute.jit
def _av_w_consumer(mQ: cute.Tensor, mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor,
                 scale_log2: Float32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK: cute.Tensor,
                 sVt: cute.Tensor, sQ: cute.Tensor, vbase: Int32, vtbase: Int32, full: Int32, empty: Int32, tid: Int32, h: Int32,
                 b: Int32, pair: Int32, split: Int32, seq: Int32, c0: Int32, c1: Int32, ntiles: Int32,
                 WINDOW: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr,
                 SPLITS: cutlass.Constexpr):
    tw = tid - 128 * (h + 1)
    w = tw >> 5
    lane = tw & 31
    g = lane >> 2
    t = lane & 3
    kvh = pair * 2 + h
    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_av_M, _av_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_av_M, _av_TK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_av_M, _av_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    alpha = cute.make_rmem_tensor((2,), Float32)
    c = scale_log2 * _px_ldg_cg_f32(mKs.iterator.toint())
    cute.arch.griddepcontrol_wait()

    bar = Int32(2) + h
    qbase = sQ.iterator.toint() + h * (_av_M * _av_D)
    for u in cutlass.range_constexpr(_av_M * _av_D // 8 // 128):
        i = u * 128 + tw
        r = i >> 3
        cq = i & 7
        src = mQ.iterator.toint() + ((Int64(b * _av_L + (r >> 3)) * HQ + kvh * _av_G + (r & 7)) * _av_D + 8 * cq) * 2
        x0, x1, x2, x3 = _av_ldg_cg_v4(src)
        _av_sts64(qbase + r * _av_D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8,
                  _av_f16x4_e4m3x4(x0, x1), _av_f16x4_e4m3x4(x2, x3))
    _av_fence_proxy_async()
    _px_bar_sync(bar, Int32(128))
    for i in cutlass.range_constexpr(cute.size(acc_O)):
        acc_O[i] = Float32(0.0)
    for v1 in cutlass.range_constexpr(2):
        mrun[v1] = Float32(_av_NEG_INF)

    vt_head = vtbase + h * (_av_VTB * _av_VTR * _av_TK)
    _px_mbar_wait(full, Int32(0))
    _av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, Int32(0))
    _av_transpose(vbase, vt_head, h, w, lane)
    _av_fence_proxy_async()
    warpgroup.wait_group(0)
    if lane == 0:
        _px_mbar_arrive(empty)
    if _av_w_need_mask(c0, seq, c1, WINDOW) != 0:
        _av_w_mask(acc_S, c0, t, w, seq, c1, WINDOW)
    _av_softmax(acc_S, mrun, alpha, c)
    _px_bar_sync(bar, Int32(128))
    _av_p_to_a(acc_S, tOrP)
    for it in cutlass.range(1, ntiles, unroll=1):
        s = it % _av_cfg(WINDOW).NS
        _px_mbar_wait(full + s * 8, (it // _av_cfg(WINDOW).NS) & 1)
        _av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
        _av_transpose(vbase + s * (_av_TK * _av_ROWB), vt_head + (it & 1) * (_av_VTR * _av_TK), h, w, lane)
        _av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _av_VTB * h + ((it - 1) & 1))
        warpgroup.wait_group(1)
        if lane == 0:
            _px_mbar_arrive(empty + s * 8)
        kt = c0 + it * _av_TK
        if _av_w_need_mask(kt, seq, c1, WINDOW) != 0:
            _av_w_mask(acc_S, kt, t, w, seq, c1, WINDOW)
        _av_softmax(acc_S, mrun, alpha, c)
        warpgroup.wait_group(0)
        _av_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))
        if _av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
            _av_rescale(acc_O, alpha)
        _av_p_to_a(acc_S, tOrP)
    _av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _av_VTB * h + ((ntiles - 1) & 1))
    warpgroup.wait_group(0)

    row0 = ((b * HKV + kvh) * SPLITS + split) * _av_M + 16 * w + g
    sc = Float32(_av_P_SCALE)
    for v1 in cutlass.range_constexpr(2):
        row = row0 + 8 * v1
        dst = mO.iterator.toint() + Int64(row) * (_av_D * 4) + t * 16
        for cp in cutlass.range_constexpr(4):
            e = 2 * v1 + 8 * cp
            _av_stg_v4_f32(dst + cp * 64, acc_O[e] * sc, acc_O[e + 4] * sc, acc_O[e + 1] * sc, acc_O[e + 5] * sc)
        if t == 0:
            _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, mrun[v1])
            _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, acc_O[2 * v1 + 32] * sc)


@cute.kernel
def _av_w_kernel(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32,
               tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK_layout: cute.ComposedLayout,
               sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout, WINDOW: cutlass.Constexpr,
               P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    C = _av_cfg(WINDOW)
    tid, _, _ = cute.arch.thread_idx()
    split, b, pair = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _av_TK * _av_ROWB, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _av_TK * _av_ROWB, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=2 * _av_VTB * _av_VTR * _av_TK, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=2 * _av_M * _av_D, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=C.RB * _av_TK, byte_alignment=16).toint()
    bars = smem.allocate_array(cutlass.Int64, num_elems=2 * C.NS, byte_alignment=8).toint()
    n = _av_ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)
    seq = n - _av_L
    lo0 = Int32(0)
    if const_expr(WINDOW > 0):
        lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * CHUNK
    if c0 < n:
        c1 = cutlass.min(n, c0 + CHUNK)
        ntiles = (c1 - c0 + _av_TK - 1) // _av_TK
        full = bars
        empty = bars + C.NS * 8
        vtbase = vt_ptr.toint()
        if tid == 0:
            for s in cutlass.range_constexpr(C.NS):
                _px_mbar_init(full + s * 8, Int32(128))
                _px_mbar_init(empty + s * 8, Int32(8))
            _av_fence_mbar_init()
        if tid < 128:
            per = 8 * _av_TK // 16
            for k in cutlass.range_constexpr(-(-2 * _av_VTB * per // 128)):
                i = k * 128 + tid
                if i < 2 * _av_VTB * per:
                    _av_sts128(vtbase + (i // per) * (_av_VTR * _av_TK) + 64 * _av_TK + (i % per) * 16,
                               Int32(_av_ONES))
            _av_fence_proxy_async()
        cute.arch.sync_threads()
        sK = cute.make_tensor(cute.recast_ptr(k_ptr, sK_layout.inner, dtype=_av_FP8), sK_layout.outer)
        sVt = cute.make_tensor(cute.recast_ptr(vt_ptr, sVt_layout.inner, dtype=_av_FP8), sVt_layout.outer)
        sQ = cute.make_tensor(cute.recast_ptr(q_ptr, sQ_layout.inner, dtype=_av_FP8), sQ_layout.outer)
        wg = cute.arch.make_warp_uniform(tid // 128)
        if wg == 0:
            cute.arch.setmaxregister_decrease(C.PREG)
            _av_w_producer(mK, mV, mPT, ring, k_ptr.toint(), v_ptr.toint(), full, empty, tid, b, pair, c0, c1, ntiles,
                         HKV, P, WINDOW)
        else:
            cute.arch.setmaxregister_increase(C.CREG)
            _av_w_consumer(mQ, mKs, mO, mM, mL, scale_log2, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ, v_ptr.toint(),
                         vtbase, full, empty, tid, wg - 1, b, pair, split, seq, c0, c1, ntiles, WINDOW, HQ, HKV,
                         SPLITS)
    else:
        _av_empty(mO, mM, mL, b * HKV + pair * 2, split, tid, SPLITS)


@cute.jit
def _av_w_launch(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32, stream,
               WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr,
               SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    C = _av_cfg(WINDOW)
    K = cute.nvgpu.OperandMajorMode.K
    rmem = warpgroup.OperandSource.RMEM
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_av_FP8, _av_FP8, K, K, Float32, (1, 1, 1), (_av_M, _av_TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(_av_FP8, _av_FP8, K, K, Float32, (1, 1, 1), (_av_M, _av_VTR),
                                                     a_source=rmem)
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _av_FP8),
                                   (_av_TK, _av_ROWB, C.NS), (0, 1, 2))
    vt_kind = kinds.K_SW64 if const_expr(_av_TK == 64) else kinds.K_SW128
    sVt_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(vt_kind, _av_FP8),
                                    (_av_VTR, _av_TK, 2 * _av_VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _av_FP8), (_av_M, _av_D, 2),
                                   (0, 1, 2))
    _av_w_kernel(mQ, mK, mV, mPT, mLen, mKs, mO, mM, mL, scale_log2, tiled_mma_qk, tiled_mma_pv, sK_layout, sVt_layout,
               sQ_layout, WINDOW, P, HQ, HKV, SPLITS, CHUNK).launch(
        grid=(SPLITS, mLen.shape[0], HKV // 2), block=(_av_THREADS, 1, 1), smem=_av_w_smem_bytes(C), stream=stream,
        use_pdl=True, min_blocks_per_mp=C.OCC, preferred_smem_carveout=100)


def _av_fake(dtype, shape, stride):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


def _av_claims():
    global _av_CLAIMS
    if _av_CLAIMS is None:
        _av_CLAIMS = torch.zeros(_av_CLAIM_CAP, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _av_CLAIMS


def _av_get(WINDOW, P, HQ, HKV, SPLITS, CHUNK):
    key = (WINDOW, P, HQ, HKV, SPLITS, CHUNK)
    fn = _av_compiled.get(key)
    if fn is None:
        assert HQ == _av_G * HKV and HKV % 2 == 0 and CHUNK % _av_TK == 0, key
        C = _av_cfg(WINDOW)
        wave = not _av_balanced(WINDOW, SPLITS, CHUNK)
        smem = (_av_w_smem_bytes if wave else _av_smem_bytes)(C)
        assert (C.OCC if wave else 1) * (smem + 2048) <= 228 * 1024, (key, "smem breaks the stated occupancy")
        assert wave or _av_SM * C.OCC // (HKV // 2) % _av_VC == 0, (key, "virtual CTAs per pair")
        assert wave or SPLITS <= _av_SM * C.OCC // (HKV // 2), (key, "slots past the virtual CTAs stay unwritten")
        assert wave or HKV == 2, (key, "the balanced family's claim counters serve one kv-head pair")
        M, D = _av_M, _av_D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        part = (batch, HKV, SPLITS, M, D)
        args = [_av_fake(Float16, (tokens, HQ, D), (HQ * D, D, 1)),
                _av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
                _av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
                _av_fake(Int32, (batch, width), (width, 1)),
                _av_fake(Int32, (batch,), (1,)),
                _av_fake(Float32, (), ()),
                _av_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
                _av_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
                _av_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1))]
        if not wave:
            args.append(_av_fake(Int32, (_av_CLAIM_CAP,), (1,)))
        fn = cute.compile(_av_w_launch if wave else _av_launch, *args, Float32(0.0),
                          cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), WINDOW, P, HQ, HKV, SPLITS,
                          CHUNK, options="--enable-tvm-ffi --ptxas-options '-O1'")
        if not wave:
            fn = (lambda f: lambda *a: f(*a[:9], _av_claims(), a[9]))(fn)
        _av_compiled[key] = fn
    return fn


if torch.cuda.is_available():
    _av_claims()

# ==== module combine (de39762115ba) ====

# prefix: _cb_
# v19's combine.py, comments stripped; documented original: work/v19src/combine.py

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_cb_D = 64
_cb_EPS = 1e-5
_cb_NEG_INF = float("-inf")
_cb_ONE_WARP_CTAS = 16


@dsl_user_op
def _cb_ldcg_v4(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _cb_ldcg_v4_if(addr: Int64, take: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64), _px_ir(take, Int32)],
                 "{\n\t.reg .pred q;\n\tsetp.ne.b32 q, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@q ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}",
                 "=f,=f,=f,=f,l,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _cb_ldg_early_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.L1::no_allocate.v2.b32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) if i + 1 < len(vals) else vals[i] for i in range(0, len(vals), 2)]
    return vals[0]


def _cb_config(SPLITS):
    per_thread = 4 if SPLITS <= 16 else 9
    SL = 1
    while SL < 32 and SL * per_thread < SPLITS:
        SL *= 2
    K = (SPLITS + SL - 1) // SL
    return SL, 1 if SL <= 4 else SL // 4, min(2, K) if SPLITS >= 64 else K


@cute.kernel
def _cb_kernel(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    G = HQ // HKV
    M = L * G
    W = (2 * HQ + 2 * HKV) * _cb_D
    RPC = 4 * NW // SL
    K = (SPLITS + SL - 1) // SL
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grp = tidx >> 3
    dg = tidx & 7
    slot = grp % SL
    row = bidx * RPC + grp // SL
    hq = row % HQ
    t = row // HQ
    b = t // L
    r = (t % L) * G + hq % G
    kvh = hq // G

    gate = _px_addr(qkv) + (Int64(t) * W + (HQ + 2 * HKV) * _cb_D + hq * _cb_D + 4 * dg) * 2
    g01 = _cb_ldg_early_v2(gate)
    g23 = _cb_ldg_early_v2(gate + 64)
    vs = _px_ldg_f32(_px_addr(v_scale))
    cute.arch.griddepcontrol_wait()

    ml0 = ((b * HKV + kvh) * SPLITS + slot) * M + r
    m_base = _px_addr(part_m) + Int64(ml0) * 4
    l_base = _px_addr(part_l) + Int64(ml0) * 4
    o_base = _px_addr(part_o) + (Int64(ml0) * _cb_D + 4 * dg) * 4
    neg_inf = Float32(_cb_NEG_INF)
    ms, ls, os, steps = [], [], [], []
    for k in cutlass.range_constexpr(K):
        full = const_expr((k + 1) * SL <= SPLITS)
        in_range = slot + k * SL < SPLITS
        step = Int32(k * SL * M) if full else Int32(cutlass.select_(in_range, Int32(k * SL * M), Int32(0)))
        steps.append(step)
        mk = _px_ldg_cg_f32(m_base + step * 4)
        ms.append(mk if full else Float32(cutlass.select_(in_range, mk, neg_inf)))
        ls.append(_px_ldg_cg_f32(l_base + step * 4))
        if const_expr(k < E):
            os.append(list(_cb_ldcg_v4(o_base + step * (_cb_D * 4))) + list(_cb_ldcg_v4(o_base + step * (_cb_D * 4) + 128)))
    for k in cutlass.range_constexpr(E, K):
        take = Int32(cutlass.select_(ms[k] > neg_inf, Int32(1), Int32(0)))
        os.append(list(_cb_ldcg_v4_if(o_base + steps[k] * (_cb_D * 4), take))
                  + list(_cb_ldcg_v4_if(o_base + steps[k] * (_cb_D * 4) + 128, take)))

    mx = _cb_max_tree(ms)
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    warp = tidx >> 5
    lane = tidx & 31
    if const_expr(SL > 4):
        smem = cutlass.memory.SmemAllocator()
        red_m = smem.allocate_array(Float32, num_elems=NW, byte_alignment=16).toint()
        red_o = smem.allocate_array(Float32, num_elems=NW * 72, byte_alignment=16).toint()
        if lane == 0:
            _px_sts_f32(red_m + warp * 4, mx)
        cute.arch.barrier()
        for w in cutlass.range_constexpr(NW):
            mx = cute.arch.fmax(mx, _px_lds_f32(red_m + w * 4))

    acc = [Float32(0.0)] * 8
    lsum = Float32(0.0)
    zero = Float32(0.0)
    for k in cutlass.range_constexpr(K):
        live = ms[k] > neg_inf
        w = _cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + w * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + w * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
    if const_expr(SL > 4):
        if lane < 8:
            for i in cutlass.range_constexpr(8):
                _px_sts_f32(red_o + (warp * 72 + dg * 9 + i) * 4, acc[i])
            _px_sts_f32(red_o + (warp * 72 + dg * 9 + 8) * 4, lsum)
        cute.arch.barrier()
        for i in cutlass.range_constexpr(8):
            acc[i] = _px_lds_f32(red_o + (dg * 9 + i) * 4)
        lsum = _px_lds_f32(red_o + (dg * 9 + 8) * 4)
        for w in cutlass.range_constexpr(1, NW):
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + _px_lds_f32(red_o + (w * 72 + dg * 9 + i) * 4)
            lsum = lsum + _px_lds_f32(red_o + (w * 72 + dg * 9 + 8) * 4)

    inv = vs * _cb_rcp(lsum)
    o = [_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _cb_D, _cb_EPS))
    g = list(_cb_bf16x2_f32(g01[0])) + list(_cb_bf16x2_f32(g01[1])) + list(_cb_bf16x2_f32(g23[0])) \
        + list(_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _cb_sigmoid(g[i]) for i in range(8)]
    stores = slot == 0 if const_expr(SL <= 4) else tidx < 8
    if stores:
        dst = _px_addr(out) + (Int64(row) * _cb_D + 4 * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


@cute.jit
def _cb_launch(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, stream, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    rpc = 4 * NW // SL
    smem = (NW + NW * 72) * 4 + 32 if const_expr(SL > 4) else 0
    bound = dict(min_blocks_per_mp=_cb_ONE_WARP_CTAS, preferred_smem_carveout=100) if const_expr(NW == 1) else {}
    _cb_kernel(part_o, part_m, part_l, qkv, v_scale, out, SPLITS, L, HQ, HKV, SL, NW, E).launch(
        grid=(out.shape[0] * (L * HQ // rpc), 1, 1), block=(32 * NW, 1, 1), smem=smem, stream=stream, use_pdl=True,
        **bound)


_cb_compiled = {}


def _cb_get(SPLITS, L, HQ, HKV, cfg=None):
    SL, NW, E = cfg or _cb_config(SPLITS)
    assert SL & (SL - 1) == 0 and (SL <= 4 or SL == 4 * NW) and (4 * NW // SL) <= HQ and HQ % (4 * NW // SL) == 0, \
        (SL, NW, HQ)
    key = (SPLITS, L, HQ, HKV, SL, NW, E)
    if key not in _cb_compiled:
        G = HQ // HKV
        B = cute.sym_int()
        po = cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G, _cb_D),
                                           stride=(HKV * SPLITS * L * G * _cb_D, SPLITS * L * G * _cb_D,
                                                   L * G * _cb_D, _cb_D, 1), assumed_align=16)
        ml = [cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G),
                                            stride=(HKV * SPLITS * L * G, SPLITS * L * G, L * G, 1), assumed_align=16)
              for _ in range(2)]
        width = (2 * HQ + 2 * HKV) * _cb_D
        qkv = cute.runtime.make_fake_tensor(BFloat16, (cute.sym_int(), width), stride=(width, 1), assumed_align=16)
        vs = cute.runtime.make_fake_tensor(Float32, (), stride=(), assumed_align=4)
        out = cute.runtime.make_fake_tensor(BFloat16, (B, L, HQ * _cb_D), stride=(L * HQ * _cb_D, HQ * _cb_D, 1),
                                            assumed_align=16)
        _cb_compiled[key] = cute.compile(_cb_launch, po, ml[0], ml[1], qkv, vs, out,
                                         cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                                         SPLITS, L, HQ, HKV, SL, NW, E, options="--enable-tvm-ffi")
    return _cb_compiled[key]

# ==== module onestep (26eea2441b2c) ====

# prefix: _os_
# v19's onestep.py without the cluster-capacity query, comments stripped; documented original: work/v19src/onestep.py

import math
import sys

import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

_os_SM = 132
_os_D = 64
_os_G = 8
_os_TK = 64
_os_ROWB = 128
_os_TILE = _os_TK * _os_ROWB
_os_THREADS = 128
_os_EPS = 1e-5
_os_NEG_INF = float("-inf")
_os_NEW = -2
_os_LAST = "last"
_os_HOST = "host"
_os_LAST_MAX_BYTES = 36 * 1024
_os_SPIN_LIMIT = 1 << 22
_os_SMEM_PER_SM = 228 * 1024
_os_SMEM_PER_CTA_FIXED = 2048
_os_REGS_PER_SM = 65536
_os_XO_BYTES = 2 * 18 * 32 * 4
_os_RED_FLOATS = 4 + 4 * 72
_os_SLOTS_PER_INSTANCE = 64
_os_NUM_COUNTERS = 4096
_os_PREFETCH = 0
_os_PLANTS = (None, "wrap", "early", "nowait", "relaxed", "trace")
_os_TRACE_POINTS = ("start", "n", "prep", "tile0", "tiles", "stored", "arrived", "merged")


@dsl_user_op
def _os_ldg_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _os_ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.nc.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _os_ldg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.nc.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


@dsl_user_op
def _os_ldcg_f32_or(addr: Int64, ok: Int32, other: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Float32)],
                           "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                           "@p ld.global.cg.f32 $0, [$1];\n\t}", "=f,l,r,f", side_effects=True))


@dsl_user_op
def _os_cp_async16_if(dst: Int32, src: Int64, size: Int32, ok: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32), _px_ir(ok, Int32)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16, $2;\n\t}",
            "r,l,r,r", side_effects=True)


@cute.jit
def _os_sts64(addr: Int32, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


@cute.jit
def _os_prefetch_l2(addr: Int64, nbytes: Int32):
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[addr, nbytes])


def _os_atom_inc_fn(sem):
    @dsl_user_op
    def f(addr: Int64, bound: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(bound, Int32)],
                             f"atom.{sem}.gpu.global.inc.u32 $0, [$1], $2;", "=r,l,r", side_effects=True))
    return f


def _os_atom_add_fn(sem):
    @dsl_user_op
    def f(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(v, Int32)],
                             f"atom.{sem}.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r", side_effects=True))
    return f


def _os_red_add_fn(sem):
    @dsl_user_op
    def f(addr: Int64, v: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int64), _px_ir(v, Int32)], f"red.{sem}.gpu.global.add.u32 [$0], $1;", "l,r",
                side_effects=True)
    return f


def _os_spin_fn(sem):
    @dsl_user_op
    def f(addr: Int64, old: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int64), _px_ir(old, Int32)],
                "{\n\t.reg .pred p;\n\t.reg .b32 v, x, i;\n\tmov.b32 i, 0;\n"
                f"OL_SPIN:\n\tld.{sem}.gpu.global.b32 v, [$0];\n\txor.b32 x, v, $1;\n\t"
                "and.b32 x, x, 0x80000000;\n\tsetp.ne.b32 p, x, 0;\n\t@p bra.uni OL_DONE;\n\tadd.s32 i, i, 1;\n\t"
                f"setp.lt.s32 p, i, {_os_SPIN_LIMIT};\n\t@p bra.uni OL_SPIN;\n\ttrap;\nOL_DONE:\n\t}}", "l,r",
                side_effects=True)
    return f


_os_atom_inc_acq_rel = _os_atom_inc_fn("acq_rel")
_os_atom_inc_relaxed = _os_atom_inc_fn("relaxed")
_os_atom_add_release = _os_atom_add_fn("release")
_os_atom_add_relaxed = _os_atom_add_fn("relaxed")
_os_red_add_release = _os_red_add_fn("release")
_os_red_add_relaxed = _os_red_add_fn("relaxed")
_os_spin_acquire = _os_spin_fn("acquire")
_os_spin_relaxed = _os_spin_fn("relaxed")


@dsl_user_op
def _os_stamp(dep: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i64()] * 2), [_px_ir(dep, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0x7fffffff;\n\tmov.u64 $0, 0;\n\tmov.u64 $1, 0;\n\t"
                 "@p mov.u64 $0, %globaltimer;\n\t@p mov.u64 $1, %clock64;\n\t}", "=l,=l,r", side_effects=True)
    return _px_unpack(st, Int64, 2)


@dsl_user_op
def _os_f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)], "mov.b32 $0, $1;", "=r,f"))


@dsl_user_op
def _os_stg_u64(addr: Int64, v: Int64, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64), _px_ir(v, Int64)], "st.global.u64 [$0], $1;", "l,l", side_effects=True)


@dsl_user_op
def _os_sel_f32(p: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(p, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, $3, q;\n\t}", "=f,r,f,f"))


@dsl_user_op
def _os_flip_add(n: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(n, Int32)],
                         "{\n\t.reg .b32 c;\n\tmov.b32 c, 0x80000001;\n\tsub.s32 $0, c, $1;\n\t}", "=r,r"))


@cute.jit
def _os_query(qa: cute.Tensor, w, sn: Float32, cs: Float32, t: Int32, idx: cutlass.Constexpr, r: cutlass.Constexpr,
              ROPE: cutlass.Constexpr):
    x = []
    for i in cutlass.range_constexpr(8):
        lo, hi = _pp_bf16x2(w[i])
        x += [lo, hi]
    half = [(x[4 * m] * x[4 * m] + x[4 * m + 1] * x[4 * m + 1]) + (x[4 * m + 2] * x[4 * m + 2]
                                                                  + x[4 * m + 3] * x[4 * m + 3]) for m in range(4)]
    grp = [half[m] + _px_shfl_xor_f32(half[m], Int32(1)) for m in range(4)]
    s2 = (grp[0] + grp[2]) + (grp[1] + grp[3])
    ss = s2 + _px_shfl_xor_f32(s2, Int32(2))
    rr = _px_rsqrt(_pp_add(ss * Float32(1.0 / _os_D), Float32(_os_EPS)))
    n = [_pp_mul(v, rr) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for m in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(2):
                src = 8 * m + 2 * t + e
                s = _pp_shfl_idx_f32(sn, src)
                co = _pp_shfl_idx_f32(cs, src)
                ev, od = n[4 * m + 2 * e], n[4 * m + 2 * e + 1]
                y += [_pp_sub(_pp_mul(ev, co), _pp_mul(od, s)), _pp_add(_pp_mul(ev, s), _pp_mul(od, co))]
    for m in cutlass.range_constexpr(4):
        qa[(idx * 4 + m) * 4 + r] = _pp_f16x2(y[4 * m], y[4 * m + 1])
        qa[(idx * 4 + m) * 4 + 2 + r] = _pp_f16x2(y[4 * m + 2], y[4 * m + 3])


@cute.jit
def _os_new_row(w, sn: Float32, cs: Float32, ks: Float32, vs: Float32, krow: Int64, vrow: Int64, slot: Int32,
                kk: Int32, lane: Int32, ROPE: cutlass.Constexpr):
    c = lane & 7
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    r = _px_rsqrt(_pp_add(ss * Float32(1.0 / _os_D), Float32(_os_EPS)))
    n = [_pp_mul(v, r) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for j in cutlass.range_constexpr(4):
            s = _pp_shfl_idx_f32(sn, c * 4 + j)
            co = _pp_shfl_idx_f32(cs, c * 4 + j)
            e, o = n[2 * j], n[2 * j + 1]
            y += [_pp_sub(_pp_mul(e, co), _pp_mul(o, s)), _pp_add(_pp_mul(e, s), _pp_mul(o, co))]
    keys = y
    if lane < 16:
        rk = _pp_rcp(ks)
        q = [_pp_div(v, ks, rk) for v in keys]
        w0, w1 = _pp_e4m3x4(q[0], q[1], q[2], q[3]), _pp_e4m3x4(q[4], q[5], q[6], q[7])
        _px_stg_v2(krow + Int64(lane * 8), w0, w1)
        _os_sts64(slot + ((((lane >> 1) ^ (kk & 7)) << 4) + (lane & 1) * 8), w0, w1)
    else:
        rv = _pp_rcp(vs)
        q = [_pp_div(v, vs, rv) for v in x]
        w0, w1 = _pp_e4m3x4(q[0], q[1], q[2], q[3]), _pp_e4m3x4(q[4], q[5], q[6], q[7])
        lv = lane - 16
        _px_stg_v2(vrow + Int64(lv * 8), w0, w1)
        _os_sts64(slot + _os_TILE + ((((lv >> 1) ^ (kk & 7)) << 4) + (lv & 1) * 8), w0, w1)


@cute.jit
def _os_issue_tile(tile: cutlass.Constexpr, ring: Int32, mbar: Int32, kc: Int64, vc: Int64, rows, tid: Int32):
    st = ring + tile * (2 * _os_TILE)
    ch = tid & 7
    kk0 = tid >> 3
    dst0 = st + kk0 * _os_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        row = rows[i]
        size = _ad_sel_i32(Int32(row >= 0), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * _os_ROWB + ch * 16
        ok = Int32(row != _os_NEW)
        _os_cp_async16_if(dst0 + 16 * i * _os_ROWB, kc + src, size, ok)
        _os_cp_async16_if(dst0 + 16 * i * _os_ROWB + _os_TILE, vc + src, size, ok)
    _px_cp_async_mbar_arrive(mbar + tile * 8)


@cute.jit
def _os_issue_keys(tt: cutlass.Constexpr, ring: Int32, mbar: Int32, kc: Int64, vc: Int64, pts, c0: Int32, kq: Int32,
                   lim: Int32, limn: Int32, tid: Int32, P: cutlass.Constexpr):
    rows = []
    for i in cutlass.range_constexpr(4):
        key = c0 + (tt * _os_TK + 16 * i) + kq
        v = pts[tt * 4 + i]
        if const_expr(P > 1):
            v = v * P + key % P
        rows.append(_ad_sel_i32(Int32(key < lim), v, _ad_sel_i32(Int32(key < limn), Int32(_os_NEW), Int32(-1))))
    _os_issue_tile(tt, ring, mbar, kc, vc, rows, tid)


@cute.jit
def _os_merge(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mOut: cute.Tensor, g01, g23, vs: Float32,
              b: Int32, row0: Int32, ns: Int32, red: Int32, tid: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr,
              HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, SL: cutlass.Constexpr):
    G = HQ // HKV
    M = L * G
    K = (SPLITS + SL - 1) // SL
    WPR = SL // 4
    grp = tid >> 3
    dg = tid & 7
    slot = grp % SL
    row = row0 + grp // SL
    hq = row % HQ
    j = row // HQ
    r = j * G + hq % G
    kvh = hq // G
    ml0 = ((b * HKV + kvh) * SPLITS + slot) * M + r
    m_base = _px_addr(mM) + Int64(ml0) * 4
    l_base = _px_addr(mL) + Int64(ml0) * 4
    o_base = _px_addr(mO) + (Int64(ml0) * _os_D + 4 * dg) * 4
    neg_inf = Float32(_os_NEG_INF)
    zero = Float32(0.0)
    ms, ls, os = [], [], []
    for k in cutlass.range_constexpr(K):
        live = Int32(slot + k * SL < ns)
        step = Int64(k * SL * M)
        ms.append(_os_ldcg_f32_or(m_base + step * 4, live, neg_inf))
        ls.append(_os_ldcg_f32_or(l_base + step * 4, live, zero))
        os.append(list(_cb_ldcg_v4_if(o_base + step * (_os_D * 4), live))
                  + list(_cb_ldcg_v4_if(o_base + step * (_os_D * 4) + 128, live)))

    warp = tid >> 5
    lane = tid & 31
    mx = _cb_max_tree(ms)
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    w0 = warp
    if const_expr(SL > 4):
        w0 = (warp // WPR) * WPR
        if lane == 0:
            _px_sts_f32(red + warp * 4, mx)
        cute.arch.barrier()
        for w in cutlass.range_constexpr(WPR):
            mx = cute.arch.fmax(mx, _px_lds_f32(red + (w0 + w) * 4))

    acc = [zero] * 8
    lsum = zero
    for k in cutlass.range_constexpr(K):
        live = ms[k] > neg_inf
        wk = _cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + wk * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + wk * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
    if const_expr(SL > 4):
        ro = red + 16
        if lane < 8:
            for i in cutlass.range_constexpr(8):
                _px_sts_f32(ro + (warp * 72 + dg * 9 + i) * 4, acc[i])
            _px_sts_f32(ro + (warp * 72 + dg * 9 + 8) * 4, lsum)
        cute.arch.barrier()
        for i in cutlass.range_constexpr(8):
            acc[i] = _px_lds_f32(ro + (w0 * 72 + dg * 9 + i) * 4)
        lsum = _px_lds_f32(ro + (w0 * 72 + dg * 9 + 8) * 4)
        for w in cutlass.range_constexpr(1, WPR):
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + _px_lds_f32(ro + ((w0 + w) * 72 + dg * 9 + i) * 4)
            lsum = lsum + _px_lds_f32(ro + ((w0 + w) * 72 + dg * 9 + 8) * 4)

    inv = vs * _cb_rcp(lsum)
    o = [_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _os_D, _os_EPS))
    g = list(_cb_bf16x2_f32(g01[0])) + list(_cb_bf16x2_f32(g01[1])) + list(_cb_bf16x2_f32(g23[0])) \
        + list(_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _cb_sigmoid(g[i]) for i in range(8)]
    stores = slot == 0
    if const_expr(SL > 4):
        stores = (tid % (32 * WPR)) < 8
    if stores:
        dst = _px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _os_D + 4 * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


def _os_hosts(L, HQ, SPLITS):
    rows = L * HQ
    nh = 1
    while nh * 2 <= min(SPLITS, rows) and rows % (nh * 2) == 0:
        nh *= 2
    rpc = rows // nh
    assert rpc <= 16 and 16 % rpc == 0, (L, HQ, SPLITS)
    return nh, 16 // rpc


def _os_merge_kind(L, HQ, SPLITS):
    last_bytes = SPLITS * L * HQ * (_os_D * 4 + 8)
    return _os_LAST if last_bytes <= _os_LAST_MAX_BYTES and L * HQ == 16 else _os_HOST


@cute.jit
def _os_attend_mma(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, ring: Int32, mbar: Int32, xo: Int32,
                   qa: cute.Tensor, sl2: Float32, b: Int32, split: Int32, tid: Int32, seq: Int32, c0: Int32, c1: Int32,
                   ntiles: Int32, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, HKV: cutlass.Constexpr,
                   SPLITS: cutlass.Constexpr):
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    M = L * _os_G
    warp = tid >> 5
    lane = tid & 31
    h = warp & 1
    sub = warp >> 1
    o = cute.make_rmem_tensor((MT * 8 * R * 2,), Float32)
    ol = cute.make_rmem_tensor((MT * R,), Float32)
    mrun = cute.make_rmem_tensor((MT * R,), Float32)
    for k in cutlass.range_constexpr(MT * 8 * R * 2):
        o[k] = Float32(0.0)
    for k in cutlass.range_constexpr(MT * R):
        ol[k] = Float32(0.0)
        mrun[k] = Float32(_os_NEG_INF)
    for it in cutlass.range(ntiles, unroll=1):
        _px_mbar_wait(mbar + it * 8, Int32(0))
        kst = ring + it * (2 * _os_TILE)
        kt = c0 + it * _os_TK
        if const_expr(L == 1):
            if kt + sub * 32 < c1:
                _ad_block(kst, kst + _os_TILE, sub * 32, kt + sub * 32, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1,
                          L, WINDOW)
        else:
            _ad_block(kst, kst + _os_TILE, Int32(0), kt, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1, L, WINDOW)
            if kt + 32 < c1:
                _ad_block(kst, kst + _os_TILE, Int32(32), kt + 32, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1, L,
                          WINDOW)

    prow = ((b * HKV + h) * SPLITS + split) * M
    if const_expr(L == 1):
        xh = xo + h * (_os_XO_BYTES // 2) + lane * 4
        if sub == 1:
            _ad_hand_over(o, mrun, ol, xh)
        cute.arch.barrier()
        if ntiles > 0:
            if sub == 0:
                _ad_take_over(o, mrun, ol, xh)
                _ad_store(mO, mM, mL, o, mrun, ol, prow, lane, sub, L)
    else:
        if ntiles > 0:
            _ad_store(mO, mM, mL, o, mrun, ol, prow, lane, sub, L)


_os_BODIES = {"mma": _os_attend_mma}


@cute.kernel
def _os_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               BODY: cutlass.Constexpr, EARLY: cutlass.Constexpr):
    NT = (CHUNK + _os_TK - 1) // _os_TK
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    M = L * _os_G
    W = (2 * HQ + 2 * HKV) * _os_D
    ROPE = WINDOW > 0
    LAST = MERGE == _os_LAST
    NH, SL = _os_hosts(L, HQ, SPLITS)
    if const_expr(LAST):
        SL = 1
    tid, _, _ = cute.arch.thread_idx()
    split, b, _ = cute.arch.block_idx()
    nsplit, nb, _ = cute.arch.grid_dim()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    h = warp & 1
    sub = warp >> 1
    width = mPT.shape[1]
    qkv = _px_addr(mQKV)

    smem = cutlass.memory.SmemAllocator()
    ring = smem.allocate_array(Uint8, num_elems=NT * 2 * _os_TILE, byte_alignment=128).toint()
    mbar = smem.allocate_array(Int64, num_elems=NT, byte_alignment=8).toint()
    srows = smem.allocate_array(Int32, num_elems=NT * _os_TK, byte_alignment=16).toint()
    red = smem.allocate_array(Float32, num_elems=_os_RED_FLOATS, byte_alignment=16).toint()
    flag = smem.allocate_array(Int32, num_elems=4, byte_alignment=16).toint()
    xo = ring
    if const_expr(L == 1):
        xo = smem.allocate_array(Float32, num_elems=_os_XO_BYTES // 4, byte_alignment=16).toint()

    TRACE = PLANT == "trace"
    ts = []
    if const_expr(TRACE):
        ts.append(_os_stamp(tid))
    n = _os_ldg_i32(_px_addr(mLen) + Int64(b) * 4)
    qw = []
    qpos = []
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            j = 0 if const_expr(L == 1) else 2 * (2 * sub + i) + r
            src = qkv + ((Int64(b * L + j) * W + (h * _os_G + g) * _os_D + 4 * t) * 2)
            words = []
            for m in cutlass.range_constexpr(4):
                a, c = _os_ldg_v2(src + 32 * m)
                words += [a, c]
            qw.append(words)
            if const_expr(ROPE):
                qpos.append(_pp_ldg_i64(_px_addr(mPos) + Int64(b * L + j) * 8))
    NR = 1 if const_expr(L == 1) else 2
    nw, nloc = [], []
    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        nw.append(_pp_ldg16(qkv + (Int64(b * L + j) * W + HQ * _os_D + lane * 8) * 2))
        nloc.append(_pp_ldg_i64(_px_addr(mLoc) + Int64(b * L + j) * 8))
    ks = _pp_ldg_f32(_px_addr(mKs))
    vs = _pp_ldg_f32(_px_addr(mVs))
    row0 = Int32(0)
    is_host = Int32(1)
    if const_expr(not LAST):
        row0 = cutlass.min(split, Int32(NH - 1)) * (L * HQ // NH)
        is_host = Int32(split < NH)
    mrow = row0 + (tid >> 3) // SL
    gate = qkv + (Int64(b * L + mrow // HQ) * W + (HQ + 2 * HKV) * _os_D + (mrow % HQ) * _os_D + 4 * (tid & 7)) * 2
    g01 = _os_ldg_v2(gate)
    g23 = _os_ldg_v2(gate + 64)
    pt_base = _px_addr(mPT) + Int64(b) * Int64(width) * 4
    kq = tid >> 3
    NPT = (NT * _os_TK + _os_THREADS - 1) // _os_THREADS
    slice_ = []
    if const_expr(not ROPE):
        for u in cutlass.range_constexpr(NPT):
            kin = u * _os_THREADS + tid
            key = split * CHUNK + kin
            ok = Int32(key < width * P) & Int32(kin < CHUNK)
            slice_.append(_os_ldg_i32_or(pt_base + Int64(key // P) * 4, ok, Int32(-1)))
    if const_expr(ROPE and PREFETCH):
        if tid == 0:
            share = ((width * 4 + nsplit - 1) // nsplit + 15) // 16 * 16
            first = cutlass.min(split * share, width * 4)
            last = cutlass.min(first + share, width * 4)
            a0 = (Int64(b) * Int64(width) * 4 + Int64(first)) // 16 * 16
            a1 = (Int64(b) * Int64(width) * 4 + Int64(last)) // 16 * 16
            if a1 > a0:
                _os_prefetch_l2(_px_addr(mPT) + a0, Int32(a1 - a0))
    if tid == 0:
        for i in cutlass.range_constexpr(NT):
            _px_mbar_init(mbar + i * 8, Int32(_os_THREADS))
        cute.arch.mbarrier_init_fence()
    if const_expr(ROPE):
        cute.arch.barrier()

    if const_expr(TRACE):
        ts.append(_os_stamp(n))
    seq = n - L
    lo0 = Int32(0)
    if const_expr(ROPE):
        lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * CHUNK
    c1 = cutlass.min(n, c0 + CHUNK)
    ns = (n - lo0 + CHUNK - 1) // CHUNK
    ntiles = (cutlass.max(c1 - c0, Int32(0)) + _os_TK - 1) // _os_TK

    pts = []
    if const_expr(not ROPE):
        for u in cutlass.range_constexpr(NPT):
            kin = u * _os_THREADS + tid
            _ad_sts32_if(srows + kin * 4, slice_[u], Int32(kin < NT * _os_TK))
        cute.arch.barrier()
        for tt in cutlass.range_constexpr(NT):
            for i in cutlass.range_constexpr(4):
                pts.append(_px_lds32(srows + (tt * _os_TK + 16 * i + kq) * 4))
    else:
        for tt in cutlass.range_constexpr(NT):
            for i in cutlass.range_constexpr(4):
                key = c0 + (tt * _os_TK + 16 * i) + kq
                pts.append(_os_ldg_i32_or(pt_base + Int64(key // P) * 4, Int32(key < c1), Int32(-1)))

    kc = _px_addr(mK)
    vc = _px_addr(mV)
    lim = cutlass.min(seq, c1)
    limn = cutlass.min(n, c1)
    for tt in cutlass.range_constexpr(min(EARLY, NT)):
        if tt < ntiles:
            _os_issue_keys(tt, ring, mbar, kc, vc, pts, c0, kq, lim, limn, tid, P)

    qa = cute.make_rmem_tensor((MT * 16,), Int32)
    sn = [Float32(0.0)] * (MT * R)
    cs = [Float32(0.0)] * (MT * R)
    if const_expr(ROPE):
        inv_freq = _pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _os_D)))
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            if const_expr(ROPE):
                sn[i * R + r], cs[i * R + r] = _pp_sincos(_pp_mul(_pp_f32_s64(qpos[i * R + r]), inv_freq))
            _os_query(qa, qw[i * R + r], sn[i * R + r], cs[i * R + r], t, i, r, ROPE)
    if const_expr(R == 1):
        for m in cutlass.range_constexpr(4):
            qa[m * 4 + 1] = Int32(0)
            qa[m * 4 + 3] = Int32(0)

    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        p = seq + j
        if const_expr(L == 1):
            take = Int32(warp == 0) & Int32(p >= c0) & Int32(p < c1)
        else:
            take = Int32(p >= c0) & Int32(p < c1)
        sn_u = sn[0]
        cs_u = cs[0]
        if const_expr(L > 1):
            sn_u = _os_sel_f32(Int32(warp & 1), sn[2 + u], sn[u])
            cs_u = _os_sel_f32(Int32(warp & 1), cs[2 + u], cs[u])
        if take != 0:
            kk = p - c0
            slot = ring + (kk >> 6) * (2 * _os_TILE) + (kk & 63) * _os_ROWB
            row = nloc[u] * (HKV * _os_D)
            _os_new_row(nw[u], sn_u, cs_u, ks, vs, _px_addr(mK) + row, _px_addr(mV) + row, slot, kk & 7, lane, ROPE)

    for tt in cutlass.range_constexpr(min(EARLY, NT), NT):
        if tt < ntiles:
            _os_issue_keys(tt, ring, mbar, kc, vc, pts, c0, kq, lim, limn, tid, P)
    sl2 = scale_log2 * ks
    cute.arch.barrier()
    if const_expr(TRACE):
        ts.append(_os_stamp(_px_lds32(flag)))

    if const_expr(TRACE):
        if ntiles > 0:
            _px_mbar_wait(mbar, Int32(0))
        ts.append(_os_stamp(_px_lds32(ring)))
    _os_BODIES[BODY](mO, mM, mL, ring, mbar, xo, qa, sl2, b, split, tid, seq, c0, c1, ntiles, L, WINDOW, HKV, SPLITS)
    if const_expr(TRACE):
        ts.append(_os_stamp(_px_lds32(flag)))

    if const_expr(PLANT != "early"):
        cute.arch.barrier()
    if const_expr(TRACE):
        ts.append(_os_stamp(_px_lds32(flag)))
    ctr = _px_addr(mCtr)
    ctr_b = ctr + Int64(b) * 4
    if const_expr(LAST):
        if tid == 0:
            bound = Int32(SPLITS) if const_expr(PLANT == "wrap") else Int32(SPLITS - 1)
            if const_expr(PLANT == "relaxed"):
                old = _os_atom_inc_relaxed(ctr_b, bound)
            else:
                old = _os_atom_inc_acq_rel(ctr_b, bound)
            _px_sts32(flag, Int32(old == SPLITS - 1))
        cute.arch.barrier()
        if const_expr(TRACE):
            ts.append(_os_stamp(_px_lds32(flag)))
        if _px_lds32(flag) != 0:
            _os_merge(mO, mM, mL, mOut, g01, g23, vs, b, row0, ns, red, tid, L, HQ, HKV, SPLITS, SL)
    else:
        if tid == 0:
            add = _ad_sel_i32(Int32(split == 0), _os_flip_add(nsplit), Int32(1))
            if is_host != 0:
                if const_expr(PLANT == "relaxed"):
                    old = _os_atom_add_relaxed(ctr_b, add)
                    _os_spin_relaxed(ctr_b, old)
                else:
                    old = _os_atom_add_release(ctr_b, add)
                    if const_expr(PLANT != "nowait"):
                        _os_spin_acquire(ctr_b, old)
            else:
                if const_expr(PLANT == "relaxed"):
                    _os_red_add_relaxed(ctr_b, add)
                else:
                    _os_red_add_release(ctr_b, add)
        cute.arch.barrier()
        if const_expr(TRACE):
            ts.append(_os_stamp(_px_lds32(flag)))
        if is_host != 0:
            _os_merge(mO, mM, mL, mOut, g01, g23, vs, b, row0, ns, red, tid, L, HQ, HKV, SPLITS, SL)
    if const_expr(TRACE):
        ts.append(_os_stamp(_px_lds32(flag)))
        if tid == 0:
            npt = len(_os_TRACE_POINTS)
            at = ctr + Int64(_os_SLOTS_PER_INSTANCE * 4) + Int64(b * nsplit + split) * (16 * npt)
            for k in cutlass.range_constexpr(npt):
                _os_stg_u64(at + 8 * k, ts[k][0])
                _os_stg_u64(at + 8 * (npt + k), ts[k][1])


def _os_smem_bytes(L, CHUNK):
    nt = (CHUNK + _os_TK - 1) // _os_TK
    return (nt * 2 * _os_TILE + nt * 8 + nt * _os_TK * 4 + _os_RED_FLOATS * 4 + 16
            + (_os_XO_BYTES if L == 1 else 0) + 512)


@cute.jit
def _os_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, stream, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               OCC: cutlass.Constexpr, BODY: cutlass.Constexpr, EARLY: cutlass.Constexpr):
    _os_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mO, mM, mL, mCtr, mOut, scale_log2, theta, L, WINDOW,
               P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, BODY, EARLY).launch(
        grid=(SPLITS, mLen.shape[0], 1), block=(_os_THREADS, 1, 1), smem=_os_smem_bytes(L, CHUNK), stream=stream,
        min_blocks_per_mp=OCC, preferred_smem_carveout=100)


_os_compiled = {}
_os_slots = {}
_os_COUNTERS = None


def _os_counters():
    global _os_COUNTERS
    if _os_COUNTERS is None:
        _os_COUNTERS = torch.zeros(_os_NUM_COUNTERS, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _os_COUNTERS


def _os_slot(key):
    if key not in _os_slots:
        _os_slots[key] = len(_os_slots) * _os_SLOTS_PER_INSTANCE
        assert _os_slots[key] + _os_SLOTS_PER_INSTANCE <= _os_NUM_COUNTERS
    return _os_slots[key]


def _os_fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _os_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE=None, PREFETCH=1, PLANT=None, OCC=1, BODY="mma", EARLY=8):
    MERGE = MERGE or _os_merge_kind(L, HQ, SPLITS)
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, OCC, BODY, EARLY)
    if key not in _os_compiled:
        assert L in (1, 8) and HKV == 2 and HQ == _os_G * HKV and WINDOW in (0, 2048) and P >= 1, key
        assert MERGE in (_os_LAST, _os_HOST) and PLANT in _os_PLANTS and PREFETCH in (0, 1), key
        assert BODY in _os_BODIES and OCC >= 1, key
        assert MERGE == _os_HOST or L * HQ == 16, "the last arriver merges one 16-row pass"
        if MERGE == _os_HOST:
            _os_hosts(L, HQ, SPLITS)
        smem = _os_smem_bytes(L, CHUNK)
        assert SPLITS <= _os_SM * OCC, (key, "the grid must fit in one wave")
        assert OCC * (smem + _os_SMEM_PER_CTA_FIXED) <= _os_SMEM_PER_SM, (key, smem)
        M, D = L * _os_G, _os_D
        tokens, rows, batch, width, nctr = (cute.sym_int() for _ in range(5))
        W = (2 * HQ + 2 * HKV) * D
        part = (batch, HKV, SPLITS, M, D)
        _os_compiled[key] = cute.compile(
            _os_launch,
            _os_fake(BFloat16, (tokens, W), (W, 1)),
            _os_fake(Int64, (tokens,), (1,)),
            _os_fake(Int64, (tokens,), (1,)),
            _os_fake(Int32, (batch,), (1,)),
            _os_fake(Int32, (batch, width), (width, 1)),
            _os_fake(Float32, (1,), (1,)),
            _os_fake(Float32, (1,), (1,)),
            _os_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _os_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _os_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _os_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _os_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _os_fake(Int32, (nctr,), (1,), align=4),
            _os_fake(BFloat16, (batch, L, HQ * D), (L * HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, OCC, BODY, EARLY, options="--enable-tvm-ffi")
        _os_slot(key)
    return _os_compiled[key], key


_os_LOG2E = math.log2(math.e)
_os_HEADS = (16, 2, 64)


def _os_step(data, inst, part_o, part_m, part_l, out, ctr=None):
    fn, key = inst
    cfg = data["config"]
    hq, hkv, d = _os_HEADS
    tokens = cfg["batch"] * cfg["q_len"]
    if ctr is None:
        assert key[9] != "trace", "a trace launch writes its stamps past its counter slots: pass its own ctr"
        base = _os_slot(key)
        ctr = _os_counters()[base:base + _os_SLOTS_PER_INSTANCE]
    fn(data["qkv"].contiguous().view(tokens, -1), data["positions"], data["cache_loc"], data["cache_seqlens"], data["page_table"],
       data["k_scale"].view(1), data["v_scale"].view(1), data["k_cache"].view(torch.uint8).view(-1, hkv * d),
       data["v_cache"].view(torch.uint8).view(-1, hkv * d), part_o, part_m, part_l, ctr, out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _os_LOG2E, float(cfg["rope_theta"]))
    return out


def _os_buffers(data, splits):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = _os_HEADS
    dev = data["qkv"].device
    part_o = torch.empty((batch, hkv, splits, length * hq // hkv, d), dtype=torch.float32, device=dev)
    part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    return part_o, part_m, part_l, out


def _os_covers(data, key):
    L, window, page, _, _, splits, chunk = key[:7]
    occ = key[10]
    cfg = data["config"]
    span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == _os_HEADS and cfg["page_size"] == page
            and cfg["q_len"] == L and cfg["window"] == window and bool(cfg["rope_theta"]) == bool(window)
            and splits * chunk >= span and cfg["batch"] * splits <= _os_SM * occ
            and cfg["batch"] <= _os_SLOTS_PER_INSTANCE)


def _os_plan_for(L, window, splits, chunk, occ, body="mma", early=8, merge=None):
    inst = _os_get(L, window, 1, *_os_HEADS[:2], splits, chunk, MERGE=merge, PREFETCH=_os_PREFETCH, OCC=occ, BODY=body,
                   EARLY=early)

    def plan(data):
        if not _os_covers(data, inst[1]):
            return _fb_attention(data)
        return _os_step(data, inst, *_os_buffers(data, splits))

    return plan


_os_COCC = 3
_os_PLANTS_C = (None, "nowait")


@cute.kernel
def _os_ckernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
                mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
                scale_log2: Float32, theta: Float32, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
                HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
                NRW: cutlass.Constexpr, PLANT: cutlass.Constexpr):
    NT = (CHUNK + _os_TK - 1) // _os_TK
    RPC = HQ // SPLITS
    W = (2 * HQ + 2 * HKV) * _os_D
    tid, _, _ = cute.arch.thread_idx()
    split, b, _ = cute.arch.block_idx()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    h = warp & 1
    sub = warp >> 1
    width = mPT.shape[1]
    qkv = _px_addr(mQKV)

    smem = cutlass.memory.SmemAllocator()
    ring = smem.allocate_array(Uint8, num_elems=NT * 2 * _os_TILE, byte_alignment=128).toint()
    mbar = smem.allocate_array(Int64, num_elems=NT, byte_alignment=8).toint()
    qsm = smem.allocate_array(Int32, num_elems=2 * 32 * 8, byte_alignment=16).toint()
    xs = smem.allocate_array(Float32, num_elems=SPLITS * RPC * _ol_CROW, byte_alignment=16).toint()
    cmb = smem.allocate_array(Int64, num_elems=1, byte_alignment=8).toint()
    xo = ring + h * _os_TILE + 32 * _os_ROWB + lane * 4

    n = _ol_ldg_i32(_px_addr(mLen) + Int64(b) * 4)
    qown = Int32(warp < 2)
    nown = Int32(warp == NRW)
    pown = qown | nown
    src = qkv + ((Int64(b) * W + (h * _os_G + g) * _os_D + 4 * t) * 2)
    qw = []
    for m in cutlass.range_constexpr(4):
        a, c = _ol_ldg_v2_if(src + 32 * m, qown)
        qw += [a, c]
    qpos = _ol_ldg_i64_if(_px_addr(mPos) + Int64(b) * 8, pown)
    nw = _ol_ldg_v4_if(qkv + (Int64(b) * W + HQ * _os_D + lane * 8) * 2, nown)
    nloc = _ol_ldg_i64_if(_px_addr(mLoc) + Int64(b) * 8, nown)
    ks = _pp_ldg_f32(_px_addr(mKs))
    vs = _pp_ldg_f32(_px_addr(mVs))
    row0 = split * RPC
    mrow = row0 + cutlass.min(warp, Int32(RPC - 1))
    gate = qkv + (Int64(b) * W + (HQ + 2 * HKV) * _os_D + mrow * _os_D + 4 * (lane & 7)) * 2
    gown = Int32(warp < RPC)
    g01 = _ol_ldg_v2_if(gate, gown)
    g23 = _ol_ldg_v2_if(gate + 64, gown)
    if tid == 0:
        for i in cutlass.range_constexpr(NT):
            _px_mbar_init(mbar + i * 8, Int32(_os_THREADS))
        _px_mbar_init(cmb, Int32(1))
        cute.arch.mbarrier_init_fence()
    _ol_cluster_arrive_relaxed()
    cute.arch.barrier()

    seq = n - 1
    lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * CHUNK
    c1 = cutlass.min(n, c0 + CHUNK)
    ns = (n - lo0 + CHUNK - 1) // CHUNK
    ntiles = (cutlass.max(c1 - c0, Int32(0)) + _os_TK - 1) // _os_TK
    if tid == 0:
        _ol_mbar_expect_tx(cmb, ns * RPC * _ol_CBYTES)

    pt_base = _px_addr(mPT) + Int64(b) * Int64(width) * 4
    kq = tid >> 3
    pts = []
    for tt in cutlass.range_constexpr(NT):
        for i in cutlass.range_constexpr(4):
            key = c0 + (tt * _os_TK + 16 * i) + kq
            pts.append(_ol_ldg_i32_or(pt_base + Int64(key // P) * 4, Int32(key < c1), Int32(-1)))
    kc = _px_addr(mK)
    vc = _px_addr(mV)
    lim = cutlass.min(seq, c1)
    limn = cutlass.min(n, c1)
    for tt in cutlass.range_constexpr(NT):
        if tt < ntiles:
            rows = []
            for i in cutlass.range_constexpr(4):
                key = c0 + (tt * _os_TK + 16 * i) + kq
                v = pts[tt * 4 + i]
                if const_expr(P > 1):
                    v = v * P + key % P
                rows.append(_ad_sel_i32(Int32(key < lim), v,
                                        _ad_sel_i32(Int32(key < limn), Int32(_os_NEW), Int32(-1))))
            _ol_issue_tile_rt(Int32(tt), ring, mbar, kc, vc, rows, tid)

    qa = cute.make_rmem_tensor((16,), Int32)
    inv_freq = _pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _os_D)))
    sn, cs = _pp_sincos(_pp_mul(_pp_f32_s64(qpos), inv_freq))
    if qown != 0:
        _ol_query(qa, qw, sn, cs, t, 0, 0, True)
        _ad_sts_v4_f32(qsm + (h * 32 + lane) * 32, _ol_bits_f32(qa[0]), _ol_bits_f32(qa[2]), _ol_bits_f32(qa[4]),
                       _ol_bits_f32(qa[6]))
        _ad_sts_v4_f32(qsm + (h * 32 + lane) * 32 + 16, _ol_bits_f32(qa[8]), _ol_bits_f32(qa[10]),
                       _ol_bits_f32(qa[12]), _ol_bits_f32(qa[14]))
    for m in cutlass.range_constexpr(4):
        qa[m * 4 + 1] = Int32(0)
        qa[m * 4 + 3] = Int32(0)
    if nown & Int32(seq >= c0) & Int32(seq < c1):
        kk = seq - c0
        row = nloc * (HKV * _os_D)
        _ol_new_row(nw, sn, cs, ks, vs, kc + row, vc + row, ring + (kk >> 6) * (2 * _os_TILE) + (kk & 63) * _os_ROWB,
                    kk & 7, lane, True, _os_TILE)
    sl2 = scale_log2 * ks
    cute.arch.barrier()
    if qown == 0:
        for m in cutlass.range_constexpr(2):
            x = _px_lds128(qsm + (h * 32 + lane) * 32 + 16 * m)
            for e in cutlass.range_constexpr(4):
                qa[(2 * m + e // 2) * 4 + 2 * (e % 2)] = x[e]

    o = cute.make_rmem_tensor((16,), Float32)
    ol = cute.make_rmem_tensor((1,), Float32)
    mrun = cute.make_rmem_tensor((1,), Float32)
    for k in cutlass.range_constexpr(16):
        o[k] = Float32(0.0)
    ol[0] = Float32(0.0)
    mrun[0] = Float32(_os_NEG_INF)
    for it in cutlass.range(ntiles, unroll=1):
        _px_mbar_wait(mbar + it * 8, Int32(0))
        kst = ring + it * (2 * _os_TILE)
        kt = c0 + it * _os_TK + sub * 32
        if kt < c1:
            _ad_block(kst, kst + _os_TILE, sub * 32, kt, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1, 1, WINDOW)

    if sub != 0:
        cute.arch.barrier(barrier_id=1, number_of_threads=64)
        _ad_hand_over(o, mrun, ol, xo)
    cute.arch.barrier()
    _ol_cluster_wait()
    if ntiles > 0:
        if sub == 0:
            _ad_take_over(o, mrun, ol, xo)
            _ol_put_cluster(o, mrun, ol, xs, cmb, split, h, lane, RPC)

    if warp < RPC:
        if const_expr(PLANT != "nowait"):
            _ol_mbar_wait_cluster(cmb, Int32(0))
        _ol_merge_cluster(xs, mOut, g01, g23, vs, b, row0 + warp, warp, ns, lane, 1, HQ, SPLITS, RPC)
        if const_expr(PLANT == "nowait"):
            _ol_mbar_wait_cluster(cmb, Int32(0))


def _os_csmem_bytes(SPLITS, CHUNK, HQ):
    nt = (CHUNK + _os_TK - 1) // _os_TK
    return nt * 2 * _os_TILE + nt * 8 + 2 * 32 * 8 * 4 + HQ * _ol_CROW * 4 + 8 + 512


@cute.jit
def _os_claunch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
                mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
                scale_log2: Float32, theta: Float32, stream, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
                HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
                NRW: cutlass.Constexpr, PLANT: cutlass.Constexpr):
    _os_ckernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mOut, scale_log2, theta, WINDOW, P, HQ, HKV, SPLITS,
                CHUNK, NRW, PLANT).launch(
        grid=(SPLITS, mLen.shape[0], 1), block=(_os_THREADS, 1, 1), smem=_os_csmem_bytes(SPLITS, CHUNK, HQ),
        stream=stream, cluster=[SPLITS, 1, 1], min_blocks_per_mp=_os_COCC, preferred_smem_carveout=100)


_os_ccompiled = {}


def _os_cget(WINDOW, P, HQ, HKV, SPLITS, CHUNK, NRW=2, PLANT=None):
    key = (WINDOW, P, HQ, HKV, SPLITS, CHUNK, NRW, PLANT)
    if key not in _os_ccompiled:
        assert WINDOW > 0 and P >= 1 and HKV == 2 and HQ == _os_G * HKV and PLANT in _os_PLANTS_C, key
        assert SPLITS in (4, 8) and HQ % SPLITS == 0 and 0 <= NRW < 4 and CHUNK % _os_TK == 0, key
        assert SPLITS * CHUNK >= WINDOW, key
        assert _os_COCC * (_os_csmem_bytes(SPLITS, CHUNK, HQ) + 1024) <= _os_SMEM_PER_SM, key
        D = _os_D
        tokens, rows, batch, width = (cute.sym_int() for _ in range(4))
        W = (2 * HQ + 2 * HKV) * D
        _os_ccompiled[key] = cute.compile(
            _os_claunch,
            _os_fake(BFloat16, (tokens, W), (W, 1)),
            _os_fake(Int64, (tokens,), (1,)),
            _os_fake(Int64, (tokens,), (1,)),
            _os_fake(Int32, (batch,), (1,)),
            _os_fake(Int32, (batch, width), (width, 1)),
            _os_fake(Float32, (1,), (1,)),
            _os_fake(Float32, (1,), (1,)),
            _os_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _os_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _os_fake(BFloat16, (batch, 1, HQ * D), (HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            WINDOW, P, HQ, HKV, SPLITS, CHUNK, NRW, PLANT, options="--enable-tvm-ffi")
    return _os_ccompiled[key], key


def _os_cstep(data, fn):
    cfg = data["config"]
    hq, hkv, d = _os_HEADS
    batch = cfg["batch"]
    out = torch.empty((batch, 1, hq * d), dtype=torch.bfloat16, device=data["qkv"].device)
    fn(data["qkv"].contiguous().view(batch, -1), data["positions"], data["cache_loc"], data["cache_seqlens"],
       data["page_table"], data["k_scale"].view(1), data["v_scale"].view(1),
       data["k_cache"].view(torch.uint8).view(-1, hkv * d), data["v_cache"].view(torch.uint8).view(-1, hkv * d), out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _os_LOG2E, float(cfg["rope_theta"]))
    return out


if torch.cuda.is_available():
    _os_counters()

# ==== module onelaunch (33277b7bbc12) ====

# prefix: _ol_
# v19's onelaunch.py without its batch-1 table, comments stripped; documented original: work/v19src/onelaunch.py

import math

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

_ol_SM = 132
_ol_D = 64
_ol_G = 8
_ol_TK = 64
_ol_ROWB = 128
_ol_TILE = _ol_TK * _ol_ROWB
_ol_THREADS = 128
_ol_FP8 = cutlass.Float8E4M3FN
_ol_ONES16 = 0x3C003C00
_ol_EPS = 1e-5
_ol_NEG_INF = float("-inf")
_ol_NEW = -2
_ol_LAST = "last"
_ol_HOST = "host"
_ol_CLUSTER = "cluster"
_ol_LAST_MAX_BYTES = 36 * 1024
_ol_SPIN_LIMIT = 1 << 22
_ol_OCCUPANCY = 1
_ol_SMEM_PER_SM = 228 * 1024
_ol_SMEM_PER_CTA_FIXED = 2048
_ol_REGS_PER_SM = 65536
_ol_RED_FLOATS_ROWS = 4 + 4 * 96
_ol_RED_FLOATS = 4 + 4 * 72
_ol_SLOTS_PER_INSTANCE = 64
_ol_NUM_COUNTERS = 4096
_ol_PLANTS = (None, "wrap", "early", "nowait", "relaxed", "trace", "tracenc")
_ol_TRACE_POINTS = ("start", "n", "prep", "tile0", "tiles", "stored", "arrived", "merged")


@dsl_user_op
def _ol_ldg_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _ol_ldg_v2_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];\n\t}", "=r,=r,l,r", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _ol_ldg_v4_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}", "=r,=r,=r,=r,l,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _ol_ldg_i64_if(addr: Int64, ok: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b64 $0, 0;\n\t"
                         "@p ld.global.nc.s64 $0, [$1];\n\t}", "=l,l,r", side_effects=True))


@dsl_user_op
def _ol_ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.nc.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _ol_ldg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.nc.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


@dsl_user_op
def _ol_ldcg_f32_or(addr: Int64, ok: Int32, other: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Float32)],
                           "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                           "@p ld.global.cg.f32 $0, [$1];\n\t}", "=f,l,r,f", side_effects=True))


@dsl_user_op
def _ol_cp_async16_if(dst: Int32, src: Int64, size: Int32, ok: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32), _px_ir(ok, Int32)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16, $2;\n\t}",
            "r,l,r,r", side_effects=True)


@cute.jit
def _ol_sts64(addr: Int32, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


@cute.jit
def _ol_prefetch_l2(addr: Int64, nbytes: Int32):
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[addr, nbytes])


def _ol_atom_inc_fn(sem):
    @dsl_user_op
    def f(addr: Int64, bound: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(bound, Int32)],
                             f"atom.{sem}.gpu.global.inc.u32 $0, [$1], $2;", "=r,l,r", side_effects=True))
    return f


def _ol_atom_add_fn(sem):
    @dsl_user_op
    def f(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(v, Int32)],
                             f"atom.{sem}.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r", side_effects=True))
    return f


def _ol_red_add_fn(sem):
    @dsl_user_op
    def f(addr: Int64, v: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int64), _px_ir(v, Int32)], f"red.{sem}.gpu.global.add.u32 [$0], $1;", "l,r",
                side_effects=True)
    return f


def _ol_spin_fn(sem):
    @dsl_user_op
    def f(addr: Int64, old: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int64), _px_ir(old, Int32)],
                "{\n\t.reg .pred p;\n\t.reg .b32 v, x, i;\n\tmov.b32 i, 0;\n"
                f"OL_SPIN:\n\tld.{sem}.gpu.global.b32 v, [$0];\n\txor.b32 x, v, $1;\n\t"
                "and.b32 x, x, 0x80000000;\n\tsetp.ne.b32 p, x, 0;\n\t@p bra.uni OL_DONE;\n\tadd.s32 i, i, 1;\n\t"
                f"setp.lt.s32 p, i, {_ol_SPIN_LIMIT};\n\t@p bra.uni OL_SPIN;\n\ttrap;\nOL_DONE:\n\t}}", "l,r",
                side_effects=True)
    return f


_ol_atom_inc_acq_rel = _ol_atom_inc_fn("acq_rel")
_ol_atom_inc_relaxed = _ol_atom_inc_fn("relaxed")
_ol_atom_add_release = _ol_atom_add_fn("release")
_ol_atom_add_relaxed = _ol_atom_add_fn("relaxed")
_ol_red_add_release = _ol_red_add_fn("release")
_ol_red_add_relaxed = _ol_red_add_fn("relaxed")
_ol_spin_acquire = _ol_spin_fn("acquire")
_ol_spin_relaxed = _ol_spin_fn("relaxed")


@dsl_user_op
def _ol_stamp(dep: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i64()] * 2), [_px_ir(dep, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0x7fffffff;\n\tmov.u64 $0, 0;\n\tmov.u64 $1, 0;\n\t"
                 "@p mov.u64 $0, %globaltimer;\n\t@p mov.u64 $1, %clock64;\n\t}", "=l,=l,r", side_effects=True)
    return _px_unpack(st, Int64, 2)


@dsl_user_op
def _ol_mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32), _px_ir(rank, Int32)], "mapa.shared::cluster.u32 $0, $1, $2;",
                         "=r,r,r"))


@dsl_user_op
def _ol_sta_v4(addr: Int32, mbar: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$2, $3, $4, $5}, [$1];",
            "r,r,f,f,f,f", side_effects=True)


@dsl_user_op
def _ol_sta_v2(addr: Int32, mbar: Int32, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$2, $3}, [$1];", "r,r,f,f",
            side_effects=True)


@dsl_user_op
def _ol_mbar_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(nbytes, Int32)],
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r", side_effects=True)


def _ol_mbar_wait_cluster_fn(sem):
    @dsl_user_op
    def f(addr: Int32, parity: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int32), _px_ir(parity, Int32)],
                "{\n\t.reg .pred q;\nOL_CW:\n\t"
                f"mbarrier.try_wait.parity.{sem}.cluster.shared::cta.b64 q, [$0], $1;\n\t"
                "@!q bra.uni OL_CW;\n\t}", "r,r", side_effects=True)
    return f


_ol_mbar_wait_cluster = _ol_mbar_wait_cluster_fn("acquire")
_ol_mbar_wait_cluster_relaxed = _ol_mbar_wait_cluster_fn("relaxed")


@dsl_user_op
def _ol_cluster_arrive_relaxed(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", side_effects=True)


@dsl_user_op
def _ol_cluster_wait(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.wait.aligned;", "", side_effects=True)


@dsl_user_op
def _ol_sts_u64(addr: Int32, v: Int64, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int64)], "st.shared.u64 [$0], $1;", "r,l", side_effects=True)


@dsl_user_op
def _ol_lds_u64(addr: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int32)], "ld.shared.u64 $0, [$1];", "=l,r", side_effects=True))


@cute.jit
def _ol_trace_put(tsm: Int32, k: cutlass.Constexpr, st, tid: Int32):
    if tid == 0:
        _ol_sts_u64(tsm + 8 * k, st[0])
        _ol_sts_u64(tsm + 8 * (len(_ol_TRACE_POINTS) + k), st[1])


@dsl_user_op
def _ol_f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)], "mov.b32 $0, $1;", "=r,f"))


@dsl_user_op
def _ol_bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=f,r"))


@dsl_user_op
def _ol_stg_u64(addr: Int64, v: Int64, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64), _px_ir(v, Int64)], "st.global.u64 [$0], $1;", "l,l", side_effects=True)


@dsl_user_op
def _ol_sel_f32(p: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(p, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, $3, q;\n\t}", "=f,r,f,f"))


@dsl_user_op
def _ol_flip_add(n: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(n, Int32)],
                         "{\n\t.reg .b32 c;\n\tmov.b32 c, 0x80000001;\n\tsub.s32 $0, c, $1;\n\t}", "=r,r"))


def _ol_query_y(w, sn: Float32, cs: Float32, t: Int32, ROPE: cutlass.Constexpr):
    x = []
    for i in range(8):
        lo, hi = _pp_bf16x2(w[i])
        x += [lo, hi]
    half = [(x[4 * m] * x[4 * m] + x[4 * m + 1] * x[4 * m + 1]) + (x[4 * m + 2] * x[4 * m + 2]
                                                                  + x[4 * m + 3] * x[4 * m + 3]) for m in range(4)]
    grp = [half[m] + _px_shfl_xor_f32(half[m], Int32(1)) for m in range(4)]
    s2 = (grp[0] + grp[2]) + (grp[1] + grp[3])
    ss = s2 + _px_shfl_xor_f32(s2, Int32(2))
    rr = _px_rsqrt(_pp_add(ss * Float32(1.0 / _ol_D), Float32(_ol_EPS)))
    n = [_pp_mul(v, rr) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for m in range(4):
            for e in range(2):
                src = 8 * m + 2 * t + e
                s = _pp_shfl_idx_f32(sn, src)
                co = _pp_shfl_idx_f32(cs, src)
                ev, od = n[4 * m + 2 * e], n[4 * m + 2 * e + 1]
                y += [_pp_sub(_pp_mul(ev, co), _pp_mul(od, s)), _pp_add(_pp_mul(ev, s), _pp_mul(od, co))]
    return y


@cute.jit
def _ol_query(qa: cute.Tensor, w, sn: Float32, cs: Float32, t: Int32, idx: cutlass.Constexpr, r: cutlass.Constexpr,
              ROPE: cutlass.Constexpr):
    y = _ol_query_y(w, sn, cs, t, ROPE)
    for m in cutlass.range_constexpr(4):
        qa[(idx * 4 + m) * 4 + r] = _pp_f16x2(y[4 * m], y[4 * m + 1])
        qa[(idx * 4 + m) * 4 + 2 + r] = _pp_f16x2(y[4 * m + 2], y[4 * m + 3])


@cute.jit
def _ol_new_row(w, sn: Float32, cs: Float32, ks: Float32, vs: Float32, krow: Int64, vrow: Int64, slot: Int32,
                kk: Int32, lane: Int32, ROPE: cutlass.Constexpr, VOFF: cutlass.Constexpr = _ol_TILE):
    c = lane & 7
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    r = _px_rsqrt(_pp_add(ss * Float32(1.0 / _ol_D), Float32(_ol_EPS)))
    n = [_pp_mul(v, r) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for j in cutlass.range_constexpr(4):
            s = _pp_shfl_idx_f32(sn, c * 4 + j)
            co = _pp_shfl_idx_f32(cs, c * 4 + j)
            e, o = n[2 * j], n[2 * j + 1]
            y += [_pp_sub(_pp_mul(e, co), _pp_mul(o, s)), _pp_add(_pp_mul(e, s), _pp_mul(o, co))]
    keys = y
    if lane < 16:
        rk = _pp_rcp(ks)
        q = [_pp_div(v, ks, rk) for v in keys]
        w0, w1 = _pp_e4m3x4(q[0], q[1], q[2], q[3]), _pp_e4m3x4(q[4], q[5], q[6], q[7])
        _px_stg_v2(krow + Int64(lane * 8), w0, w1)
        _ol_sts64(slot + ((((lane >> 1) ^ (kk & 7)) << 4) + (lane & 1) * 8), w0, w1)
    else:
        rv = _pp_rcp(vs)
        q = [_pp_div(v, vs, rv) for v in x]
        w0, w1 = _pp_e4m3x4(q[0], q[1], q[2], q[3]), _pp_e4m3x4(q[4], q[5], q[6], q[7])
        lv = lane - 16
        _px_stg_v2(vrow + Int64(lv * 8), w0, w1)
        _ol_sts64(slot + VOFF + ((((lv >> 1) ^ (kk & 7)) << 4) + (lv & 1) * 8), w0, w1)


@cute.jit
def _ol_issue_tile(tile: cutlass.Constexpr, ring: Int32, mbar: Int32, kc: Int64, vc: Int64, rows, tid: Int32):
    st = ring + tile * (2 * _ol_TILE)
    ch = tid & 7
    kk0 = tid >> 3
    dst0 = st + kk0 * _ol_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        row = rows[i]
        size = _ad_sel_i32(Int32(row >= 0), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * _ol_ROWB + ch * 16
        ok = Int32(row != _ol_NEW)
        _ol_cp_async16_if(dst0 + 16 * i * _ol_ROWB, kc + src, size, ok)
        _ol_cp_async16_if(dst0 + 16 * i * _ol_ROWB + _ol_TILE, vc + src, size, ok)
    _px_cp_async_mbar_arrive(mbar + tile * 8)


@cute.jit
def _ol_issue_tile_rt(tile: Int32, ring: Int32, mbar: Int32, kc: Int64, vc: Int64, rows, t: Int32,
                      SST: cutlass.Constexpr = 2 * _ol_TILE, VOFF: cutlass.Constexpr = _ol_TILE):
    st = ring + tile * SST
    ch = t & 7
    kk0 = t >> 3
    dst0 = st + kk0 * _ol_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        row = rows[i]
        size = _ad_sel_i32(Int32(row >= 0), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * _ol_ROWB + ch * 16
        ok = Int32(row != _ol_NEW)
        _ol_cp_async16_if(dst0 + 16 * i * _ol_ROWB, kc + src, size, ok)
        _ol_cp_async16_if(dst0 + 16 * i * _ol_ROWB + VOFF, vc + src, size, ok)
    _px_cp_async_mbar_arrive(mbar + tile * 8)


@cute.jit
def _ol_tile_rows(srows: Int32, tt: Int32, c0: Int32, lim: Int32, limn: Int32, kq: Int32, P: cutlass.Constexpr):
    rows = []
    for i in cutlass.range_constexpr(4):
        key = c0 + (tt * _ol_TK + 16 * i) + kq
        v = _px_lds32(srows + (tt * _ol_TK + 16 * i + kq) * 4)
        if const_expr(P > 1):
            v = v * P + key % P
        rows.append(_ad_sel_i32(Int32(key < lim), v, _ad_sel_i32(Int32(key < limn), Int32(_ol_NEW), Int32(-1))))
    return rows


@cute.jit
def _ol_copy_row(src: Int32, dst: Int32, lane: Int32, VOFF: cutlass.Constexpr = _ol_TILE):
    off = (lane & 15) * 8
    a, c = _px_lds64(src + (lane >> 4) * 128 + off)
    _ol_sts64(dst + (lane >> 4) * VOFF + off, a, c)


@cute.jit
def _ol_wg_issue_next(stg: Int32, nt: Int32, ntiles: Int32, grp: Int32, w4: Int32, seq: Int32, c0: Int32,
                      nrow: Int32, ring: Int32, lane: Int32, mbar: Int32, kc: Int64, vc: Int64, srows: Int32,
                      lim: Int32, limn: Int32, kq: Int32, t128: Int32, P: cutlass.Constexpr, SST: cutlass.Constexpr,
                      VOFF: cutlass.Constexpr):
    if (nt < ntiles) & (grp == 0):
        if ((seq - c0) >> 6 == nt) & (w4 == 0):
            _ol_copy_row(nrow, ring + stg * SST + ((seq - c0) & 63) * _ol_ROWB, lane, VOFF)
            _ol_fence_proxy_async()
        _ol_issue_tile_rt(stg, ring, mbar, kc, vc, _ol_tile_rows(srows, nt, c0, lim, limn, kq, P), t128, SST, VOFF)


_ol_XO_SLOT = 18 * 32 * 4


@cute.jit
def _ol_take_over_n(o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor, xh: Int32, NS: cutlass.Constexpr):
    ms = [_px_lds_f32(xh + s * _ol_XO_SLOT + 16 * 128) for s in range(NS)]
    m_all = mrun[0]
    for s in cutlass.range_constexpr(NS):
        m_all = _ad_fmax(m_all, ms[s])
    m_use = _ad_finite_or_zero(m_all)
    a0 = _ad_ex2(mrun[0] - m_use)
    a = [_ad_ex2(ms[s] - m_use) for s in range(NS)]
    for k in cutlass.range_constexpr(16):
        acc = o[k] * a0
        for s in cutlass.range_constexpr(NS):
            acc = acc + _px_lds_f32(xh + s * _ol_XO_SLOT + k * 128) * a[s]
        o[k] = acc
    lacc = ol[0] * a0
    for s in cutlass.range_constexpr(NS):
        lacc = lacc + _px_lds_f32(xh + s * _ol_XO_SLOT + 17 * 128) * a[s]
    ol[0] = lacc
    mrun[0] = m_all


@cute.jit
def _ol_bar(NAMED: cutlass.Constexpr):
    if const_expr(NAMED):
        cute.arch.barrier(barrier_id=1, number_of_threads=_ol_THREADS)
    else:
        cute.arch.barrier()


@cute.jit
def _ol_merge(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mOut: cute.Tensor, g01, g23, vs: Float32,
              b: Int32, row0: Int32, ns: Int32, red: Int32, tid: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr,
              HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, SL: cutlass.Constexpr,
              NAMED: cutlass.Constexpr = False):
    G = HQ // HKV
    M = L * G
    K = (SPLITS + SL - 1) // SL
    WPR = SL // 4
    grp = tid >> 3
    dg = tid & 7
    slot = grp % SL
    row = row0 + grp // SL
    hq = row % HQ
    j = row // HQ
    r = j * G + hq % G
    kvh = hq // G
    ml0 = ((b * HKV + kvh) * SPLITS + slot) * M + r
    m_base = _px_addr(mM) + Int64(ml0) * 4
    l_base = _px_addr(mL) + Int64(ml0) * 4
    o_base = _px_addr(mO) + (Int64(ml0) * _ol_D + 4 * dg) * 4
    neg_inf = Float32(_ol_NEG_INF)
    zero = Float32(0.0)
    ms, ls, os = [], [], []
    for k in cutlass.range_constexpr(K):
        live = Int32(slot + k * SL < ns)
        step = Int64(k * SL * M)
        ms.append(_ol_ldcg_f32_or(m_base + step * 4, live, neg_inf))
        ls.append(_ol_ldcg_f32_or(l_base + step * 4, live, zero))
        os.append(list(_cb_ldcg_v4_if(o_base + step * (_ol_D * 4), live))
                  + list(_cb_ldcg_v4_if(o_base + step * (_ol_D * 4) + 128, live)))

    g = list(_cb_bf16x2_f32(g01[0])) + list(_cb_bf16x2_f32(g01[1])) + list(_cb_bf16x2_f32(g23[0])) \
        + list(_cb_bf16x2_f32(g23[1]))
    if const_expr(SL > 4):
        _ol_merge_rows(mOut, ms, ls, os, [_cb_sigmoid(x) for x in g], vs, b, row, red, tid, dg, L, HQ, K, WPR,
                       NAMED)
    else:
        mx = _cb_max_tree(ms)
        for off in (8, 16):
            if const_expr(off < 8 * SL):
                mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        acc = [zero] * 8
        lsum = zero
        for k in cutlass.range_constexpr(K):
            live = ms[k] > neg_inf
            wk = _cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
            lsum = lsum + wk * Float32(cutlass.select_(live, ls[k], zero))
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + wk * Float32(cutlass.select_(live, os[k][i], zero))
        for off in (8, 16):
            if const_expr(off < 8 * SL):
                lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
        inv = vs * _cb_rcp(lsum)
        o = [_cb_round_bf16(acc[i] * inv) for i in range(8)]
        ss = o[0] * o[0]
        for i in cutlass.range_constexpr(1, 8):
            ss = cute.math.fma(o[i], o[i], ss)
        for off in (4, 2, 1):
            ss = ss + _px_shfl_xor_f32(ss, Int32(off))
        rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _ol_D, _ol_EPS))
        y = [(o[i] * rstd) * _cb_sigmoid(g[i]) for i in range(8)]
        if slot == 0:
            dst = _px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _ol_D + 4 * dg) * 2
            _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
            _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


def _ol_mla_combine(m, l, a, m2, l2, a2):
    mn = cute.arch.fmax(m, m2)
    mu = _ad_finite_or_zero(mn)
    s = _cb_ex2(m - mu)
    s2 = _cb_ex2(m2 - mu)
    return mn, l * s + l2 * s2, [a[i] * s + a2[i] * s2 for i in range(len(a))]


@cute.jit
def _ol_merge_rows(mOut: cute.Tensor, ms, ls, os, sg, vs: Float32, b: Int32, row: Int32, red: Int32, tid: Int32,
                   dg: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr, K: cutlass.Constexpr,
                   WPR: cutlass.Constexpr, NAMED: cutlass.Constexpr):
    neg_inf = Float32(_ol_NEG_INF)
    zero = Float32(0.0)
    warp = tid >> 5
    lane = tid & 31
    m = _cb_max_tree(ms)
    mu = _ad_finite_or_zero(m)
    acc = [zero] * 8
    lsum = zero
    for k in cutlass.range_constexpr(K):
        live = ms[k] > neg_inf
        wk = _cb_ex2(cute.arch.fmax(ms[k] - mu, neg_inf))
        lsum = lsum + wk * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + wk * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        m, lsum, acc = _ol_mla_combine(m, lsum, acc, _px_shfl_xor_f32(m, Int32(off)),
                                       _px_shfl_xor_f32(lsum, Int32(off)),
                                       [_px_shfl_xor_f32(acc[i], Int32(off)) for i in range(8)])
    ro = red + 16 + (warp * 96 + dg * 12) * 4
    if lane < 8:
        _ad_sts_v4_f32(ro, m, lsum, acc[0], acc[1])
        _ad_sts_v4_f32(ro + 16, acc[2], acc[3], acc[4], acc[5])
        _ad_sts_v4_f32(ro + 32, acc[6], acc[7], zero, zero)
    _ol_bar(NAMED)
    w0 = (warp // WPR) * WPR
    if warp == w0:
        for w in cutlass.range_constexpr(1, WPR):
            src = red + 16 + ((w0 + w) * 96 + dg * 12) * 4
            v = [_ol_bits_f32(x) for j in range(3) for x in _px_lds128(src + 16 * j)]
            m, lsum, acc = _ol_mla_combine(m, lsum, acc, v[0], v[1], v[2:10])
        inv = vs * _cb_rcp(lsum)
        o = [_cb_round_bf16(acc[i] * inv) for i in range(8)]
        ss = o[0] * o[0]
        for i in cutlass.range_constexpr(1, 8):
            ss = cute.math.fma(o[i], o[i], ss)
        for off in (4, 2, 1):
            ss = ss + _px_shfl_xor_f32(ss, Int32(off))
        rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _ol_D, _ol_EPS))
        y = [(o[i] * rstd) * sg[i] for i in range(8)]
        if lane < 8:
            dst = _px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _ol_D + 4 * dg) * 2
            _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
            _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


_ol_CROW = 68
_ol_CBYTES = (_ol_D + 2) * 4


@cute.jit
def _ol_put_cluster(o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor, xs: Int32, cmb: Int32, split: Int32,
                    h: Int32, lane: Int32, RPC: cutlass.Constexpr):
    g = lane >> 2
    t = lane & 3
    row = h * _ol_G + g
    slot = xs + ((split * RPC + row % RPC) * _ol_CROW) * 4
    rank = row // RPC
    dst = _ol_mapa(slot + t * 32, rank)
    rmb = _ol_mapa(cmb, rank)
    for c in cutlass.range_constexpr(2):
        for q in cutlass.range_constexpr(2):
            v = [o[(4 * q + e) * 2 + c] for e in range(4)]
            _ol_sta_v4(dst + (4 * c + 32 * q) * 4, rmb, v[0], v[1], v[2], v[3])
    if t == 0:
        _ol_sta_v2(_ol_mapa(slot + 64 * 4, rank), rmb, mrun[0], ol[0])


@cute.jit
def _ol_merge_cluster(xs: Int32, mOut: cute.Tensor, g01, g23, vs: Float32, b: Int32, row: Int32, rloc: Int32,
                      ns: Int32, lane: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr,
                      SPLITS: cutlass.Constexpr, RPC: cutlass.Constexpr, PERM: cutlass.Constexpr = False):
    q = lane >> 3
    dg = lane & 7
    neg_inf = Float32(_ol_NEG_INF)
    zero = Float32(0.0)
    ms, ls, os = [], [], []
    for k in cutlass.range_constexpr(SPLITS // 4):
        s = q + 4 * k
        live = s < ns
        base = xs + ((s * RPC + rloc) * _ol_CROW) * 4
        ms.append(cutlass.select_(live, _px_lds_f32(base + 64 * 4), neg_inf))
        ls.append(cutlass.select_(live, _px_lds_f32(base + 65 * 4), zero))
        w = list(_px_lds128(base + 16 * dg)) + list(_px_lds128(base + 128 + 16 * dg))
        os.append([cutlass.select_(live, _ol_bits_f32(x), zero) for x in w])
    mx = _cb_max_tree(ms)
    for off in (8, 16):
        mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    acc = [zero] * 8
    lsum = zero
    for k in cutlass.range_constexpr(SPLITS // 4):
        live = ms[k] > neg_inf
        wk = _cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + wk * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + wk * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
    inv = vs * _cb_rcp(lsum)
    o = [_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _ol_D, _ol_EPS))
    gv = list(_cb_bf16x2_f32(g01[0])) + list(_cb_bf16x2_f32(g01[1])) + list(_cb_bf16x2_f32(g23[0])) \
        + list(_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _cb_sigmoid(gv[i]) for i in range(8)]
    if q == 0:
        dst = _px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _ol_D + (8 if const_expr(PERM) else 4) * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + (8 if const_expr(PERM) else 64), _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


_ol_WG_SLOT = 20 * 32 * 4


@dsl_user_op
def _ol_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _ol_movmatrix(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;", "=r,r"))


@dsl_user_op
def _ol_p2_f16x2(s0: Float32, s1: Float32, sl2: Float32, nm0: Float32, nm1: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (s0, s1, sl2, nm0, nm1)],
                         "{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $5;\n\t"
                         "ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}",
                         "=r,f,f,f,f,f"))


def _ol_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _ol_wg_qk(tiled_mma, acc, tCrK, tCrQ, hh, s):
    atom = cute.make_mma_atom(tiled_mma.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in range(2):
        cute.gemm(atom, acc, tCrK[None, None, 2 * hh + kq, s], tCrQ[None, None, 2 * hh + kq], acc)
        atom.set(warpgroup.Field.ACCUMULATE, True)


def _ol_wg_v_frags(vst, hh, w4, lane):
    g = lane >> 2
    t = lane & 3
    ch = 4 * hh + (g >> 1)
    rv = []
    for dk in (0, 1, 8, 9):
        key = 16 * w4 + 2 * t + dk
        rv.append(_px_lds64(vst + key * _ol_ROWB + ((ch ^ (key & 7)) << 4) + 8 * (g & 1)))
    a = [[None] * 4 for _ in range(4)]
    for q in range(2):
        for half in range(2):
            f0, f1 = _ad_e4m3x4_f16x2(_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x5140))
            f2, f3 = _ad_e4m3x4_f16x2(_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x7362))
            a[0][2 * q + half] = f0
            a[1][2 * q + half] = f1
            a[2][2 * q + half] = f2
            a[3][2 * q + half] = f3
    return a


@cute.jit
def _ol_wg_tile(tiled_mma: cute.TiledMma, acc: cute.Tensor, tCrK: cute.Tensor, tCrQ: cute.Tensor, stg: Int32,
                hh: Int32, vst: Int32, kt: Int32, c1: Int32, o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor,
                sl2: Float32, w4: Int32, lane: Int32):
    g = lane >> 2
    warpgroup.fence()
    _ol_wg_qk(tiled_mma, acc, tCrK, tCrQ, hh, stg)
    warpgroup.commit_group()
    a = _ol_wg_v_frags(vst, hh, w4, lane)
    warpgroup.wait_group(0)
    k0 = kt + 16 * w4 + g
    for v1 in cutlass.range_constexpr(2):
        ok = Int32(k0 + 8 * v1 < c1)
        for v0 in cutlass.range_constexpr(2):
            acc[2 * v1 + v0] = _ad_keep_or_ninf(ok, acc[2 * v1 + v0])
    nm = []
    alpha = []
    for c in cutlass.range_constexpr(2):
        mx = _ad_fmax(acc[c], acc[2 + c])
        for off in (4, 8, 16):
            mx = _ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        m_old = wm[c]
        m_new = _ad_fmax(m_old, mx * sl2)
        m_use = _ad_finite_or_zero(m_new)
        alpha.append(_ad_ex2(m_old - m_use))
        wm[c] = m_new
        nm.append(Float32(0.0) - m_use)
    pk0 = _ol_p2_f16x2(acc[0], acc[1], sl2, nm[0], nm[1])
    pk1 = _ol_p2_f16x2(acc[2], acc[3], sl2, nm[0], nm[1])
    if _ad_any_below_one(_ad_fmin(alpha[0], alpha[1])) != 0:
        for e in cutlass.range_constexpr(16):
            o[e] = o[e] * alpha[e & 1]
        for c in cutlass.range_constexpr(2):
            wl[c] = wl[c] * alpha[c]
    b0 = _ol_movmatrix(pk0)
    b1 = _ol_movmatrix(pk1)
    for i in cutlass.range_constexpr(4):
        d = _ad_mma_f16(a[i], b0, b1, [o[4 * i + e] for e in range(4)])
        for e in cutlass.range_constexpr(4):
            o[4 * i + e] = d[e]
    d = _ad_mma_f16([Int32(_ol_ONES16)] * 4, b0, b1, [wl[0], wl[1], wl[0], wl[1]])
    wl[0] = d[0]
    wl[1] = d[1]


@cute.jit
def _ol_wg_pair(tiled_mma: cute.TiledMma, acc0: cute.Tensor, acc1: cute.Tensor, tCrK: cute.Tensor,
                tCrQ: cute.Tensor, stg: Int32, hh: Int32, vst: Int32, kt: Int32, c1: Int32, o: cute.Tensor,
                wl: cute.Tensor, wm: cute.Tensor, sl2: Float32, w4: Int32, lane: Int32, FIRST: cutlass.Constexpr):
    g = lane >> 2
    warpgroup.fence()
    _ol_wg_qk(tiled_mma, acc0, tCrK, tCrQ, hh, stg)
    _ol_wg_qk(tiled_mma, acc1, tCrK, tCrQ, hh, stg + 1)
    warpgroup.commit_group()
    a0 = _ol_wg_v_frags(vst, hh, w4, lane)
    a1 = _ol_wg_v_frags(vst + _ol_TILE, hh, w4, lane)
    warpgroup.wait_group(0)
    sv = [acc0[e] for e in range(4)] + [acc1[e] for e in range(4)]
    k0 = kt + 16 * w4 + g
    for s in cutlass.range_constexpr(2):
        for v1 in cutlass.range_constexpr(2):
            ok = Int32(k0 + 64 * s + 8 * v1 < c1)
            for v0 in cutlass.range_constexpr(2):
                sv[4 * s + 2 * v1 + v0] = _ad_keep_or_ninf(ok, sv[4 * s + 2 * v1 + v0])
    nm = []
    alpha = []
    for c in cutlass.range_constexpr(2):
        mx = _ad_fmax(_ad_fmax(sv[c], sv[2 + c]), _ad_fmax(sv[4 + c], sv[6 + c]))
        for off in (4, 8, 16):
            mx = _ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        if const_expr(FIRST):
            wm[c] = mx * sl2
            nm.append(Float32(0.0) - _ad_finite_or_zero(mx * sl2))
        else:
            m_old = wm[c]
            m_new = _ad_fmax(m_old, mx * sl2)
            m_use = _ad_finite_or_zero(m_new)
            alpha.append(_ad_ex2(m_old - m_use))
            wm[c] = m_new
            nm.append(Float32(0.0) - m_use)
    zero = Float32(0.0)
    d = [[zero] * 4 for _ in range(4)]
    dl = [zero] * 4
    if const_expr(not FIRST):
        if _ad_any_below_one(_ad_fmin(alpha[0], alpha[1])) != 0:
            for e in cutlass.range_constexpr(16):
                o[e] = o[e] * alpha[e & 1]
            for c in cutlass.range_constexpr(2):
                wl[c] = wl[c] * alpha[c]
        d = [[o[4 * i + e] for e in range(4)] for i in range(4)]
        dl = [wl[0], wl[1], wl[0], wl[1]]
    aa = [a0, a1]
    for s in cutlass.range_constexpr(2):
        b0 = _ol_movmatrix(_ol_p2_f16x2(sv[4 * s], sv[4 * s + 1], sl2, nm[0], nm[1]))
        b1 = _ol_movmatrix(_ol_p2_f16x2(sv[4 * s + 2], sv[4 * s + 3], sl2, nm[0], nm[1]))
        a = aa[s]
        for i in cutlass.range_constexpr(4):
            d[i] = _ad_mma_f16(a[i], b0, b1, d[i])
        dl = _ad_mma_f16([Int32(_ol_ONES16)] * 4, b0, b1, dl)
    for i in cutlass.range_constexpr(4):
        for e in cutlass.range_constexpr(4):
            o[4 * i + e] = d[i][e]
    wl[0] = dl[0]
    wl[1] = dl[1]


@cute.jit
def _ol_wg_hand_over(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xo: Int32):
    for j in cutlass.range_constexpr(4):
        _ad_sts_v4_f32(xo + 16 * j, o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3])
    _ad_sts_v4_f32(xo + 64, wm[0], wm[1], wl[0], wl[1])


@cute.jit
def _ol_wg_take_over(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xh: Int32):
    w = [[_ol_bits_f32(x) for j in range(5) for x in _px_lds128(xh + s * _ol_WG_SLOT + 16 * j)] for s in range(3)]
    for c in cutlass.range_constexpr(2):
        ms = [w[s][16 + c] for s in range(3)]
        m_all = _ad_fmax(_ad_fmax(wm[c], ms[0]), _ad_fmax(ms[1], ms[2]))
        m_use = _ad_finite_or_zero(m_all)
        a0 = _ad_ex2(wm[c] - m_use)
        a = [_ad_ex2(ms[s] - m_use) for s in range(3)]
        for i in cutlass.range_constexpr(8):
            e = 2 * i + c
            acc = o[e] * a0
            for s in cutlass.range_constexpr(3):
                acc = acc + w[s][e] * a[s]
            o[e] = acc
        lacc = wl[c] * a0
        for s in cutlass.range_constexpr(3):
            lacc = lacc + w[s][18 + c] * a[s]
        wl[c] = lacc
        wm[c] = m_all


@cute.jit
def _ol_wg_store(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, o: cute.Tensor, wl: cute.Tensor,
                 wm: cute.Tensor, prow: Int32, lane: Int32):
    g = lane >> 2
    t = lane & 3
    for c in cutlass.range_constexpr(2):
        row = prow + 2 * t + c
        dst = _px_addr(mO) + (Int64(row) * _ol_D + 8 * g) * 4
        _ad_stg_v4_f32(dst, o[c], o[4 + c], o[8 + c], o[12 + c])
        _ad_stg_v4_f32(dst + 16, o[2 + c], o[6 + c], o[10 + c], o[14 + c])
        if g == 0:
            _ad_store_ml(mM, mL, row, wm[c], wl[c])


@cute.jit
def _ol_wg_put_cluster(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xs: Int32, cmb: Int32, split: Int32,
                       hh: Int32, lane: Int32, RPC: cutlass.Constexpr):
    g = lane >> 2
    t = lane & 3
    for c in cutlass.range_constexpr(2):
        row = hh * _ol_G + 2 * t + c
        slot = xs + ((split * RPC + row % RPC) * _ol_CROW) * 4
        rank = row // RPC
        dst = _ol_mapa(slot + 16 * g, rank)
        rmb = _ol_mapa(cmb, rank)
        _ol_sta_v4(dst, rmb, o[c], o[4 + c], o[8 + c], o[12 + c])
        _ol_sta_v4(dst + 128, rmb, o[2 + c], o[6 + c], o[10 + c], o[14 + c])
        if g == 0:
            _ol_sta_v2(_ol_mapa(slot + 64 * 4, rank), rmb, wm[c], wl[c])


def _ol_hosts(L, HQ, SPLITS):
    rows = L * HQ
    nh = 1
    while nh * 2 <= min(SPLITS, rows) and rows % (nh * 2) == 0:
        nh *= 2
    rpc = rows // nh
    assert rpc <= 16 and 16 % rpc == 0, (L, HQ, SPLITS)
    return nh, 16 // rpc


def _ol_merge_kind(L, HQ, SPLITS):
    last_bytes = SPLITS * L * HQ * (_ol_D * 4 + 8)
    return _ol_LAST if last_bytes <= _ol_LAST_MAX_BYTES and L * HQ == 16 else _ol_HOST


@cute.kernel
def _ol_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, tiled_mma: cute.TiledMma, sK_layout: cute.ComposedLayout,
               sQ_layout: cute.ComposedLayout, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               NWG: cutlass.Constexpr, NS: cutlass.Constexpr, NRW: cutlass.Constexpr,
               WG1: cutlass.Constexpr):
    RING = NS > 0
    NT = (CHUNK + _ol_TK - 1) // _ol_TK
    NSTG = NS if const_expr(RING) else NT
    NTH = _ol_THREADS * NWG
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    M = L * _ol_G
    W = (2 * HQ + 2 * HKV) * _ol_D
    ROPE = WINDOW > 0
    LAST = MERGE == _ol_LAST
    CLU = MERGE == _ol_CLUSTER
    RPC = (L * HQ) // SPLITS if const_expr(CLU) else 1
    NH, SL = _ol_hosts(L, HQ, SPLITS)
    if const_expr(LAST):
        SL = 1
    tid, _, _ = cute.arch.thread_idx()
    split, b, _ = cute.arch.block_idx()
    nsplit, nb, _ = cute.arch.grid_dim()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    t128 = tid
    grp = Int32(0)
    if const_expr(NWG > 1):
        t128 = tid & (_ol_THREADS - 1)
        grp = warp >> 2
    h = warp & 1
    sub = (warp >> 1) & 1
    width = mPT.shape[1]
    qkv = _px_addr(mQKV)

    smem = cutlass.memory.SmemAllocator()
    ring_p = smem.allocate_array(Uint8, num_elems=NSTG * 2 * _ol_TILE, byte_alignment=1024 if WG1 else 128)
    ring = ring_p.toint()
    SST = _ol_TILE if const_expr(WG1) else 2 * _ol_TILE
    VOFF = NSTG * _ol_TILE if const_expr(WG1) else _ol_TILE
    mbar = smem.allocate_array(Int64, num_elems=NSTG, byte_alignment=8).toint()
    srows = smem.allocate_array(Int32, num_elems=NT * _ol_TK, byte_alignment=16).toint()
    red = smem.allocate_array(Float32, num_elems=_ol_red_floats(MERGE, SL), byte_alignment=16).toint()
    flag = smem.allocate_array(Int32, num_elems=4, byte_alignment=16).toint()
    xo = ring
    NXS = 2 * NWG - 1
    if const_expr(WG1):
        xo = smem.allocate_array(Float32, num_elems=2 * 3 * _ol_WG_SLOT // 4, byte_alignment=16).toint()
    elif const_expr(L == 1):
        xo = smem.allocate_array(Float32, num_elems=2 * NXS * _ol_XO_SLOT // 4, byte_alignment=16).toint()
    qsm = flag
    q_p = ring_p
    if const_expr(WG1):
        q_p = smem.allocate_array(Uint8, num_elems=_ol_G * _ol_ROWB, byte_alignment=1024)
        qsm = q_p.toint()
    elif const_expr(L == 1):
        qsm = smem.allocate_array(Int32, num_elems=2 * 32 * 8, byte_alignment=16).toint()
    nrow = flag
    if const_expr(RING):
        nrow = smem.allocate_array(Uint8, num_elems=2 * _ol_ROWB, byte_alignment=16).toint()
    xs = flag
    cmb = flag
    if const_expr(CLU):
        xs = smem.allocate_array(Float32, num_elems=SPLITS * RPC * _ol_CROW, byte_alignment=16).toint()
        cmb = smem.allocate_array(Int64, num_elems=1, byte_alignment=8).toint()

    TRACE = PLANT in ("trace", "tracenc")
    NOCOMP = PLANT == "tracenc"
    ts = []
    tsm = flag
    if const_expr(TRACE):
        tsm = smem.allocate_array(Int64, num_elems=2 * len(_ol_TRACE_POINTS), byte_alignment=16).toint()
        _ol_trace_put(tsm, len(ts), _ol_stamp(tid), tid)
        ts.append(0)
    n = _ol_ldg_i32(_px_addr(mLen) + Int64(b) * 4)
    qown = Int32(1)
    pown = Int32(1)
    if const_expr(L == 1):
        qown = Int32(warp < 2)
        pown = qown | Int32(warp == NRW)
    qw = []
    qpos = []
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            j = 0 if const_expr(L == 1) else 2 * (2 * sub + i) + r
            src = qkv + ((Int64(b * L + j) * W + (h * _ol_G + g) * _ol_D + 4 * t) * 2)
            words = []
            for m in cutlass.range_constexpr(4):
                a, c = _ol_ldg_v2_if(src + 32 * m, qown)
                words += [a, c]
            qw.append(words)
            if const_expr(ROPE):
                qpos.append(_ol_ldg_i64_if(_px_addr(mPos) + Int64(b * L + j) * 8, pown))
    NR = 1 if const_expr(L == 1) else 2
    nown = Int32(1)
    if const_expr(L == 1):
        nown = Int32(warp == NRW)
    nw, nloc = [], []
    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        nw.append(_ol_ldg_v4_if(qkv + (Int64(b * L + j) * W + HQ * _ol_D + lane * 8) * 2, nown))
        nloc.append(_ol_ldg_i64_if(_px_addr(mLoc) + Int64(b * L + j) * 8, nown))
    ks = _pp_ldg_f32(_px_addr(mKs))
    vs = _pp_ldg_f32(_px_addr(mVs))
    row0 = Int32(0)
    is_host = Int32(1)
    if const_expr(CLU):
        row0 = split * RPC
        mrow = row0 + cutlass.min(warp, Int32(RPC - 1))
    else:
        if const_expr(not LAST):
            row0 = cutlass.min(split, Int32(NH - 1)) * (L * HQ // NH)
            is_host = Int32(split < NH)
        mrow = row0 + (t128 >> 3) // SL
    PERM = CLU and WG1 > 0
    gate = qkv + (Int64(b * L + mrow // HQ) * W + (HQ + 2 * HKV) * _ol_D + (mrow % HQ) * _ol_D
                  + (8 if const_expr(PERM) else 4) * (t128 & 7)) * 2
    gown = is_host & Int32(tid < _ol_THREADS)
    if const_expr(CLU):
        gown = Int32(warp < RPC)
    g01 = _ol_ldg_v2_if(gate, gown)
    g23 = _ol_ldg_v2_if(gate + (8 if const_expr(PERM) else 64), gown)
    pt_base = _px_addr(mPT) + Int64(b) * Int64(width) * 4
    kq = t128 >> 3
    NPT = (NT * _ol_TK + NTH - 1) // NTH
    chunk = Int32(CHUNK)
    if const_expr(RING):
        chunk = ((width * P + SPLITS - 1) // SPLITS + _ol_TK - 1) // _ol_TK * _ol_TK
    slice_ = []
    if const_expr(not ROPE):
        for u in cutlass.range_constexpr(NPT):
            kin = u * NTH + tid
            key = split * chunk + kin
            ok = Int32(key < width * P) & Int32(kin < chunk)
            slice_.append(_ol_ldg_i32_or(pt_base + Int64(key // P) * 4, ok, Int32(-1)))
    if const_expr(ROPE and PREFETCH):
        if tid == 0:
            share = ((width * 4 + nsplit - 1) // nsplit + 15) // 16 * 16
            first = cutlass.min(split * share, width * 4)
            last = cutlass.min(first + share, width * 4)
            a0 = (Int64(b) * Int64(width) * 4 + Int64(first)) // 16 * 16
            a1 = (Int64(b) * Int64(width) * 4 + Int64(last)) // 16 * 16
            if a1 > a0:
                _ol_prefetch_l2(_px_addr(mPT) + a0, Int32(a1 - a0))
    if tid == 0:
        for i in cutlass.range_constexpr(NSTG):
            _px_mbar_init(mbar + i * 8, Int32(_ol_THREADS))
        if const_expr(CLU):
            _px_mbar_init(cmb, Int32(1))
        cute.arch.mbarrier_init_fence()
    if const_expr(CLU):
        _ol_cluster_arrive_relaxed()
    if const_expr(ROPE):
        cute.arch.barrier()

    if const_expr(TRACE):
        _ol_trace_put(tsm, len(ts), _ol_stamp(n), tid)
        ts.append(0)
    seq = n - L
    lo0 = Int32(0)
    if const_expr(ROPE):
        lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * chunk
    c1 = cutlass.min(n, c0 + chunk)
    ns = (n - lo0 + chunk - 1) // chunk
    ntiles = (cutlass.max(c1 - c0, Int32(0)) + _ol_TK - 1) // _ol_TK
    if const_expr(CLU):
        if tid == 0:
            _ol_mbar_expect_tx(cmb, ns * RPC * _ol_CBYTES)

    NIG = 1 if const_expr(WG1 and RING) else NWG
    NK0 = (NSTG + NIG - 1) // NIG
    ig = cutlass.min(grp, Int32(NIG - 1))
    issuer = Int32(grp < NIG)
    pts = []
    if const_expr(not ROPE):
        for u in cutlass.range_constexpr(NPT):
            kin = u * NTH + tid
            _ad_sts32_if(srows + kin * 4, slice_[u], Int32(kin < NT * _ol_TK))
        cute.arch.barrier()
        for k in cutlass.range_constexpr(NK0):
            tt = cutlass.min(ig + k * NIG, Int32(NT - 1))
            for i in cutlass.range_constexpr(4):
                pts.append(_px_lds32(srows + (tt * _ol_TK + 16 * i + kq) * 4))
    else:
        for k in cutlass.range_constexpr(NK0):
            tt = ig + k * NIG
            for i in cutlass.range_constexpr(4):
                key = c0 + (tt * _ol_TK + 16 * i) + kq
                pts.append(_ol_ldg_i32_or(pt_base + Int64(key // P) * 4, Int32(key < c1), Int32(-1)))

    kc = _px_addr(mK)
    vc = _px_addr(mV)
    lim = cutlass.min(seq, c1)
    limn = cutlass.min(n, c1)
    for k in cutlass.range_constexpr(NK0):
        tt = ig + k * NIG
        if (tt < ntiles) & (issuer != 0):
            rows = []
            for i in cutlass.range_constexpr(4):
                key = c0 + (tt * _ol_TK + 16 * i) + kq
                v = pts[k * 4 + i]
                if const_expr(P > 1):
                    v = v * P + key % P
                rows.append(_ad_sel_i32(Int32(key < lim), v,
                                        _ad_sel_i32(Int32(key < limn), Int32(_ol_NEW), Int32(-1))))
            _ol_issue_tile_rt(tt, ring, mbar, kc, vc, rows, t128, SST, VOFF)

    qa = cute.make_rmem_tensor((MT * 16,), Int32)
    sn = [Float32(0.0)] * (MT * R)
    cs = [Float32(0.0)] * (MT * R)
    if const_expr(ROPE):
        inv_freq = _pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _ol_D)))
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            if const_expr(ROPE):
                sn[i * R + r], cs[i * R + r] = _pp_sincos(_pp_mul(_pp_f32_s64(qpos[i * R + r]), inv_freq))
    if const_expr(WG1):
        if qown != 0:
            y = _ol_query_y(qw[0], sn[0], cs[0], t, ROPE)
            for m in cutlass.range_constexpr(4):
                _px_sts32(qsm + g * _ol_ROWB + (((4 * h + m) ^ g) << 4) + 4 * t,
                          _ol_e4m3x4(y[4 * m], y[4 * m + 1], y[4 * m + 2], y[4 * m + 3]))
            _ol_fence_proxy_async()
    elif qown != 0:
        for i in cutlass.range_constexpr(MT):
            for r in cutlass.range_constexpr(R):
                _ol_query(qa, qw[i * R + r], sn[i * R + r], cs[i * R + r], t, i, r, ROPE)
        if const_expr(L == 1):
            _ad_sts_v4_f32(qsm + (h * 32 + lane) * 32, _ol_bits_f32(qa[0]), _ol_bits_f32(qa[2]),
                           _ol_bits_f32(qa[4]), _ol_bits_f32(qa[6]))
            _ad_sts_v4_f32(qsm + (h * 32 + lane) * 32 + 16, _ol_bits_f32(qa[8]), _ol_bits_f32(qa[10]),
                           _ol_bits_f32(qa[12]), _ol_bits_f32(qa[14]))
    if const_expr(R == 1):
        for m in cutlass.range_constexpr(4):
            qa[m * 4 + 1] = Int32(0)
            qa[m * 4 + 3] = Int32(0)

    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        p = seq + j
        if const_expr(L == 1):
            take = Int32(warp == NRW) & Int32(p >= c0) & Int32(p < c1)
        else:
            take = Int32(p >= c0) & Int32(p < c1)
        sn_u = sn[0]
        cs_u = cs[0]
        if const_expr(L > 1):
            sn_u = _ol_sel_f32(Int32(warp & 1), sn[2 + u], sn[u])
            cs_u = _ol_sel_f32(Int32(warp & 1), cs[2 + u], cs[u])
        if take != 0:
            kk = p - c0
            slot = ring + (kk >> 6) * SST + (kk & 63) * _ol_ROWB
            row = nloc[u] * (HKV * _ol_D)
            if const_expr(RING):
                if (kk >> 6) >= NS:
                    _ol_new_row(nw[u], sn_u, cs_u, ks, vs, _px_addr(mK) + row, _px_addr(mV) + row, nrow, kk & 7,
                                lane, ROPE, _ol_ROWB)
                else:
                    _ol_new_row(nw[u], sn_u, cs_u, ks, vs, _px_addr(mK) + row, _px_addr(mV) + row, slot, kk & 7,
                                lane, ROPE, VOFF)
            else:
                _ol_new_row(nw[u], sn_u, cs_u, ks, vs, _px_addr(mK) + row, _px_addr(mV) + row, slot, kk & 7, lane,
                            ROPE, VOFF)
            if const_expr(WG1):
                _ol_fence_proxy_async()

    sl2 = scale_log2 * ks
    cute.arch.barrier()
    if const_expr(L == 1 and not WG1):
        if qown == 0:
            for m in cutlass.range_constexpr(2):
                x = _px_lds128(qsm + (h * 32 + lane) * 32 + 16 * m)
                for e in cutlass.range_constexpr(4):
                    qa[(2 * m + e // 2) * 4 + 2 * (e % 2)] = x[e]
    if const_expr(TRACE):
        _ol_trace_put(tsm, len(ts), _ol_stamp(_px_lds32(flag)), tid)
        ts.append(0)

    o = cute.make_rmem_tensor((MT * 8 * R * 2,), Float32)
    ol = cute.make_rmem_tensor((MT * R,), Float32)
    mrun = cute.make_rmem_tensor((MT * R,), Float32)
    for k in cutlass.range_constexpr(MT * 8 * R * 2):
        o[k] = Float32(0.0)
    for k in cutlass.range_constexpr(MT * R):
        ol[k] = Float32(0.0)
        mrun[k] = Float32(_ol_NEG_INF)
    if const_expr(TRACE):
        if ntiles > 0:
            _px_mbar_wait(mbar, Int32(0))
        _ol_trace_put(tsm, len(ts), _ol_stamp(_px_lds32(ring)), tid)
        ts.append(0)
    wo = cute.make_rmem_tensor((16,), Float32)
    wl = cute.make_rmem_tensor((2,), Float32)
    wm = cute.make_rmem_tensor((2,), Float32)
    w4 = warp & 3
    if const_expr(WG1):
        for k in cutlass.range_constexpr(16):
            wo[k] = Float32(0.0)
        for c in cutlass.range_constexpr(2):
            wl[c] = Float32(0.0)
            wm[c] = Float32(_ol_NEG_INF)
        sK = cute.make_tensor(cute.recast_ptr(ring_p, sK_layout.inner, dtype=_ol_FP8), sK_layout.outer)
        sQ = cute.make_tensor(cute.recast_ptr(q_p, sQ_layout.inner, dtype=_ol_FP8), sQ_layout.outer)
        thr = tiled_mma.get_slice(t128)
        tCrK = thr.make_fragment_A(thr.partition_A(sK))
        tCrQ = thr.make_fragment_B(thr.partition_B(sQ))
        acc = cute.make_rmem_tensor(thr.partition_shape_C((_ol_TK, _ol_G)), Float32)
        stg = Int32(0)
        par = Int32(0)
        it0 = Int32(0)
        if const_expr(WG1 == 2):
            acc1 = cute.make_rmem_tensor(thr.partition_shape_C((_ol_TK, _ol_G)), Float32)
            npr = ntiles >> 1
            if npr > 0:
                _px_mbar_wait(mbar, Int32(0))
                _px_mbar_wait(mbar + 8, Int32(0))
                if const_expr(not NOCOMP):
                    _ol_wg_pair(tiled_mma, acc, acc1, tCrK, tCrQ, Int32(0), grp, ring + VOFF, c0, c1, wo, wl, wm,
                                sl2, w4, lane, True)
                if const_expr(RING):
                    if ntiles > NS:
                        cute.arch.barrier()
                        for e in cutlass.range_constexpr(2):
                            _ol_wg_issue_next(Int32(e), Int32(e + NS), ntiles, grp, w4, seq, c0, nrow, ring, lane,
                                              mbar, kc, vc, srows, lim, limn, kq, t128, P, SST, VOFF)
                stg = Int32(2 % NSTG)
                par = Int32(2 // NSTG)
            for ip in cutlass.range(cutlass.max(npr - 1, Int32(0)), unroll=1):
                it = 2 * ip + 2
                _px_mbar_wait(mbar + stg * 8, par)
                _px_mbar_wait(mbar + (stg + 1) * 8, par)
                if const_expr(not NOCOMP):
                    _ol_wg_pair(tiled_mma, acc, acc1, tCrK, tCrQ, stg, grp, ring + VOFF + stg * SST, c0 + it * _ol_TK,
                                c1, wo, wl, wm, sl2, w4, lane, False)
                if const_expr(RING):
                    if ntiles > NS:
                        cute.arch.barrier()
                        for e in cutlass.range_constexpr(2):
                            _ol_wg_issue_next(stg + e, it + e + NS, ntiles, grp, w4, seq, c0, nrow, ring, lane,
                                              mbar, kc, vc, srows, lim, limn, kq, t128, P, SST, VOFF)
                stg = stg + 2
                if stg >= NSTG:
                    stg = stg - NSTG
                    par = par ^ 1
            it0 = 2 * npr
        for j in cutlass.range(ntiles - it0, unroll=1):
            it = it0 + j
            _px_mbar_wait(mbar + stg * 8, par)
            if const_expr(not NOCOMP):
                _ol_wg_tile(tiled_mma, acc, tCrK, tCrQ, stg, grp, ring + VOFF + stg * SST, c0 + it * _ol_TK, c1, wo,
                            wl, wm, sl2, w4, lane)
            if const_expr(RING):
                if ntiles > NS:
                    cute.arch.barrier()
                    _ol_wg_issue_next(stg, it + NS, ntiles, grp, w4, seq, c0, nrow, ring, lane, mbar, kc, vc, srows,
                                      lim, limn, kq, t128, P, SST, VOFF)
            stg = stg + 1
            if stg >= NSTG:
                stg = stg - NSTG
                par = par ^ 1
    else:
        stg = grp
        par = Int32(0)
        for kk in cutlass.range((ntiles - grp + NWG - 1) // NWG, unroll=1):
            it = grp + kk * NWG
            _px_mbar_wait(mbar + stg * 8, par)
            kst = ring + stg * (2 * _ol_TILE)
            kt = c0 + it * _ol_TK
            if const_expr(NOCOMP):
                pass
            elif const_expr(L == 1):
                if kt + sub * 32 < c1:
                    _ad_block(kst, kst + _ol_TILE, sub * 32, kt + sub * 32, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1,
                              L, WINDOW)
            else:
                _ad_block(kst, kst + _ol_TILE, Int32(0), kt, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1, L, WINDOW)
                if kt + 32 < c1:
                    _ad_block(kst, kst + _ol_TILE, Int32(32), kt + 32, qa, o, ol, mrun, sl2, lane, h, sub, seq, c1, L,
                              WINDOW)
            if const_expr(RING):
                if ntiles > NS:
                    if const_expr(NWG > 1):
                        cute.arch.barrier(barrier_id=2 + grp, number_of_threads=_ol_THREADS)
                    else:
                        cute.arch.barrier()
                    nt = it + NS
                    if nt < ntiles:
                        if ((seq - c0) >> 6 == nt) & ((warp & 3) == 0):
                            _ol_copy_row(nrow, ring + stg * (2 * _ol_TILE) + ((seq - c0) & 63) * _ol_ROWB, lane)
                        _ol_issue_tile_rt(stg, ring, mbar, kc, vc, _ol_tile_rows(srows, nt, c0, lim, limn, kq, P), t128)
            stg = stg + NWG
            if stg >= NSTG:
                stg = stg - NSTG
                par = par ^ 1

    if const_expr(TRACE):
        _ol_trace_put(tsm, len(ts), _ol_stamp(_ol_f32_bits(wm[0] if WG1 else mrun[0])), tid)
        ts.append(0)

    prow = ((b * HKV + h) * SPLITS + split) * M
    if const_expr(WG1):
        xh = xo + grp * (3 * _ol_WG_SLOT) + lane * 80
        if w4 != 0:
            _ol_wg_hand_over(wo, wl, wm, xh + (w4 - 1) * _ol_WG_SLOT)
            cute.arch.barrier_arrive(barrier_id=2 + grp, number_of_threads=_ol_THREADS)
        else:
            cute.arch.barrier(barrier_id=2 + grp, number_of_threads=_ol_THREADS)
        if const_expr(CLU):
            _ol_cluster_wait()
            if ntiles > 0:
                if w4 == 0:
                    _ol_wg_take_over(wo, wl, wm, xh)
                    _ol_wg_put_cluster(wo, wl, wm, xs, cmb, split, grp, lane, RPC)
        else:
            if ntiles > 0:
                if w4 == 0:
                    _ol_wg_take_over(wo, wl, wm, xh)
                    _ol_wg_store(mO, mM, mL, wo, wl, wm, ((b * HKV + grp) * SPLITS + split) * M, lane)
    elif const_expr(L == 1):
        xh = xo + h * (NXS * _ol_XO_SLOT) + lane * 4
        hs = grp * 2 + sub
        if hs != 0:
            _ad_hand_over(o, mrun, ol, xh + (hs - 1) * _ol_XO_SLOT)
        cute.arch.barrier()
        if const_expr(CLU):
            _ol_cluster_wait()
            if ntiles > 0:
                if hs == 0:
                    _ol_take_over_n(o, mrun, ol, xh, NXS)
                    _ol_put_cluster(o, mrun, ol, xs, cmb, split, h, lane, RPC)
        else:
            if ntiles > 0:
                if hs == 0:
                    _ol_take_over_n(o, mrun, ol, xh, NXS)
                    _ad_store(mO, mM, mL, o, mrun, ol, prow, lane, sub, L)
    else:
        if ntiles > 0:
            _ad_store(mO, mM, mL, o, mrun, ol, prow, lane, sub, L)

    if const_expr(PLANT != "early" and not CLU):
        cute.arch.barrier()
    if const_expr(TRACE):
        _ol_trace_put(tsm, len(ts), _ol_stamp(_px_lds32(flag)), tid)
        ts.append(0)
    ctr = _px_addr(mCtr)
    if const_expr(CLU):
        if warp < RPC:
            if const_expr(PLANT == "relaxed"):
                _ol_mbar_wait_cluster_relaxed(cmb, Int32(0))
            elif const_expr(PLANT != "nowait"):
                _ol_mbar_wait_cluster(cmb, Int32(0))
        if const_expr(TRACE):
            _ol_trace_put(tsm, len(ts), _ol_stamp(_px_lds32(flag)), tid)
            ts.append(0)
        if warp < RPC:
            _ol_merge_cluster(xs, mOut, g01, g23, vs, b, row0 + warp, warp, ns, lane, L, HQ, SPLITS, RPC, PERM)
            if const_expr(PLANT == "nowait"):
                _ol_mbar_wait_cluster(cmb, Int32(0))
    elif const_expr(LAST):
        if tid == 0:
            bound = Int32(SPLITS) if const_expr(PLANT == "wrap") else Int32(SPLITS - 1)
            if const_expr(PLANT == "relaxed"):
                old = _ol_atom_inc_relaxed(ctr + Int64(b) * 4, bound)
            else:
                old = _ol_atom_inc_acq_rel(ctr + Int64(b) * 4, bound)
            _px_sts32(flag, Int32(old == SPLITS - 1))
        cute.arch.barrier()
        if const_expr(TRACE):
            _ol_trace_put(tsm, len(ts), _ol_stamp(_px_lds32(flag)), tid)
            ts.append(0)
        if (_px_lds32(flag) != 0) & (tid < _ol_THREADS):
            _ol_merge(mO, mM, mL, mOut, g01, g23, vs, b, row0, ns, red, tid, L, HQ, HKV, SPLITS, SL, NWG > 1)
    else:
        if tid == 0:
            add = _ad_sel_i32(Int32(split == 0) & Int32(b == 0), _ol_flip_add(nsplit * nb), Int32(1))
            if is_host != 0:
                if const_expr(PLANT == "relaxed"):
                    old = _ol_atom_add_relaxed(ctr, add)
                    _ol_spin_relaxed(ctr, old)
                else:
                    old = _ol_atom_add_release(ctr, add)
                    if const_expr(PLANT != "nowait"):
                        _ol_spin_acquire(ctr, old)
            else:
                if const_expr(PLANT == "relaxed"):
                    _ol_red_add_relaxed(ctr, add)
                else:
                    _ol_red_add_release(ctr, add)
        cute.arch.barrier()
        if const_expr(TRACE):
            _ol_trace_put(tsm, len(ts), _ol_stamp(_px_lds32(flag)), tid)
            ts.append(0)
        if (is_host != 0) & (tid < _ol_THREADS):
            _ol_merge(mO, mM, mL, mOut, g01, g23, vs, b, row0, ns, red, tid, L, HQ, HKV, SPLITS, SL, NWG > 1)
    if const_expr(TRACE):
        _ol_trace_put(tsm, len(ts), _ol_stamp(_px_lds32(flag)), tid)
        ts.append(0)
        if tid == 0:
            npt = len(_ol_TRACE_POINTS)
            at = ctr + Int64(_ol_SLOTS_PER_INSTANCE * 4) + Int64(b * nsplit + split) * (16 * npt)
            for k in cutlass.range_constexpr(npt):
                _ol_stg_u64(at + 8 * k, _ol_lds_u64(tsm + 8 * k))
                _ol_stg_u64(at + 8 * (npt + k), _ol_lds_u64(tsm + 8 * (npt + k)))


def _ol_red_floats(MERGE, SL):
    return _ol_RED_FLOATS_ROWS if MERGE == _ol_HOST and SL > 4 else _ol_RED_FLOATS


def _ol_smem_bytes(L, CHUNK, NWG=1, MERGE=None, SPLITS=1, NS=0, WG1=0):
    nt = (CHUNK + _ol_TK - 1) // _ol_TK
    stages = NS or nt
    xo = 2 * 3 * _ol_WG_SLOT + 2 * 1024 if WG1 else 2 * (2 * NWG - 1) * _ol_XO_SLOT + 2 * 32 * 8 * 4
    sl = _ol_hosts(L, 2 * _ol_G, SPLITS)[1] if MERGE == _ol_HOST else 0
    return (stages * 2 * _ol_TILE + stages * 8 + nt * _ol_TK * 4 + 2 * _ol_ROWB + _ol_red_floats(MERGE, sl) * 4 + 16
            + (xo if L == 1 else 0) + 16 * len(_ol_TRACE_POINTS)
            + (L * 16 * _ol_CROW * 4 + 8 if MERGE == _ol_CLUSTER else 0) + 512 + (1024 if WG1 else 0))


@cute.jit
def _ol_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, stream, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               NWG: cutlass.Constexpr, NS: cutlass.Constexpr, NRW: cutlass.Constexpr,
               WG1: cutlass.Constexpr):
    cluster = {"cluster": [SPLITS, 1, 1]} if const_expr(MERGE == _ol_CLUSTER) else {}
    K = cute.nvgpu.OperandMajorMode.K
    tiled_mma = sm90_utils.make_trivial_tiled_mma(_ol_FP8, _ol_FP8, K, K, Float32, (1, 1, 1), (_ol_TK, _ol_G))
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _ol_FP8),
                                   (_ol_TK, _ol_ROWB, NS or (CHUNK + _ol_TK - 1) // _ol_TK), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _ol_FP8), (_ol_G, _ol_ROWB), (0, 1))
    _ol_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mO, mM, mL, mCtr, mOut, scale_log2, theta, tiled_mma,
               sK_layout, sQ_layout, L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW,
               WG1).launch(
        grid=(SPLITS, mLen.shape[0], 1), block=(_ol_THREADS * NWG, 1, 1),
        smem=_ol_smem_bytes(L, CHUNK, NWG, MERGE, SPLITS, NS, WG1), stream=stream, **cluster,
        min_blocks_per_mp=_ol_OCCUPANCY, preferred_smem_carveout=100)


_ol_compiled = {}
_ol_slots = {}
_ol_COUNTERS = None


def _ol_counters():
    global _ol_COUNTERS
    if _ol_COUNTERS is None:
        _ol_COUNTERS = torch.zeros(_ol_NUM_COUNTERS, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _ol_COUNTERS


def _ol_slot(key):
    if key not in _ol_slots:
        _ol_slots[key] = len(_ol_slots) * _ol_SLOTS_PER_INSTANCE
        assert _ol_slots[key] + _ol_SLOTS_PER_INSTANCE <= _ol_NUM_COUNTERS
    return _ol_slots[key]


def _ol_fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _ol_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE=None, PREFETCH=1, PLANT=None, NWG=1, NS=0, NRW=0, WG1=0):
    MERGE = MERGE or _ol_merge_kind(L, HQ, SPLITS)
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW, WG1)
    if key not in _ol_compiled:
        assert L in (1, 8) and HKV == 2 and HQ == _ol_G * HKV and WINDOW in (0, 2048) and P >= 1, key
        assert MERGE in (_ol_LAST, _ol_HOST, _ol_CLUSTER) and PLANT in _ol_PLANTS and PREFETCH in (0, 1), key
        assert 0 <= NRW < 4 and (L == 1 or NRW == 0), key
        assert WG1 == 0 or (L == 1 and NWG == 2 and MERGE in (_ol_HOST, _ol_CLUSTER)), key
        assert WG1 in (0, 1, 2) and (WG1 != 2 or NS % 2 == 0), key
        assert MERGE == _ol_HOST or L * HQ == 16, "the last arriver and the cluster merge one 16-row pass"
        assert MERGE != _ol_CLUSTER or (L == 1 and SPLITS in (4, 8, 16)), key
        if MERGE == _ol_HOST:
            _ol_hosts(L, HQ, SPLITS)
        assert NWG in (1, 2, 4) and (NWG == 1 or L == 1), key
        assert NS == 0 or (WINDOW == 0 and L == 1 and NS % NWG == 0 and 2 * NWG <= NS < (CHUNK + 63) // 64), key
        smem = _ol_smem_bytes(L, CHUNK, NWG, MERGE, SPLITS, NS, WG1)
        assert SPLITS <= _ol_SM * _ol_OCCUPANCY, (key, "the grid must fit in one wave")
        assert _ol_OCCUPANCY * (smem + _ol_SMEM_PER_CTA_FIXED) <= _ol_SMEM_PER_SM, (key, smem)
        assert _ol_OCCUPANCY * _ol_THREADS * NWG * 128 <= _ol_REGS_PER_SM
        M, D = L * _ol_G, _ol_D
        tokens, rows, batch, width, nctr = (cute.sym_int() for _ in range(5))
        W = (2 * HQ + 2 * HKV) * D
        part = (batch, HKV, SPLITS, M, D)
        _ol_compiled[key] = cute.compile(
            _ol_launch,
            _ol_fake(BFloat16, (tokens, W), (W, 1)),
            _ol_fake(Int64, (tokens,), (1,)),
            _ol_fake(Int64, (tokens,), (1,)),
            _ol_fake(Int32, (batch,), (1,)),
            _ol_fake(Int32, (batch, width), (width, 1)),
            _ol_fake(Float32, (1,), (1,)),
            _ol_fake(Float32, (1,), (1,)),
            _ol_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _ol_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _ol_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _ol_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _ol_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _ol_fake(Int32, (nctr,), (1,), align=4),
            _ol_fake(BFloat16, (batch, L, HQ * D), (L * HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW, WG1,
            options="--enable-tvm-ffi")
        _ol_slot(key)
    return _ol_compiled[key], key


_ol_LOG2E = math.log2(math.e)
_ol_HEADS = (16, 2, 64)


def _ol_step(data, inst, part_o, part_m, part_l, out, ctr=None):
    fn, key = inst
    cfg = data["config"]
    hq, hkv, d = _ol_HEADS
    tokens = cfg["batch"] * cfg["q_len"]
    if ctr is None:
        assert key[9] not in ("trace", "tracenc"), "a trace launch writes stamps past its counters: pass its own ctr"
        base = _ol_slot(key)
        ctr = _ol_counters()[base:base + _ol_SLOTS_PER_INSTANCE]
    fn(data["qkv"].contiguous().view(tokens, -1), data["positions"], data["cache_loc"], data["cache_seqlens"], data["page_table"],
       data["k_scale"].view(1), data["v_scale"].view(1), data["k_cache"].view(torch.uint8).view(-1, hkv * d),
       data["v_cache"].view(torch.uint8).view(-1, hkv * d), part_o, part_m, part_l, ctr, out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _ol_LOG2E, float(cfg["rope_theta"]))
    return out


def _ol_buffers(data, splits):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = _ol_HEADS
    dev = data["qkv"].device
    part_o = torch.empty((batch, hkv, splits, length * hq // hkv, d), dtype=torch.float32, device=dev)
    part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    return part_o, part_m, part_l, out


def _ol_covers(data, key):
    L, window, page, _, _, splits, chunk = key[:7]
    cfg = data["config"]
    span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == _ol_HEADS and cfg["page_size"] == page
            and cfg["q_len"] == L and cfg["window"] == window and bool(cfg["rope_theta"]) == bool(window)
            and splits * chunk >= span and cfg["batch"] * splits <= _ol_SM * _ol_OCCUPANCY
            and cfg["batch"] <= _ol_SLOTS_PER_INSTANCE)


if torch.cuda.is_available():
    _ol_counters()

# ==== module verify_onestep (899b2588afe2) ====

# prefix: _vo_
# v19's verify_onestep.py with the H200 capacity table in place of its query, comments stripped; documented original: work/v19src/verify_onestep.py

import math
import sys

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

_vo_CFG = {1: _av_SLIDING, 2: _av_Cfg(NS=8, LA=7, RB=16, OCC=1, PREG=32, CREG=112, LREG=96)}
_vo_C = _vo_CFG[1]
_vo_NP2_SPLITS = 3
_vo_ROWS = _av_L * 16
_vo_MAX_SPLITS = 8
_vo_QBAR = 2
_vo_TILEBAR = 4
_vo_PATCHBAR = 8
_vo_GATEBAR = 10
_vo_CAP_H200 = {2: 66, 3: 39, 4: 30, 5: 22, 6: 17, 7: 15, 8: 15}
_vo_compiled = {}


def _vo_np(splits):
    return 2 if 2 <= splits <= _vo_NP2_SPLITS else 1


def _vo_threads(np_):
    return 128 * (1 + 2 * np_)


assert all((C.NS, C.LA, C.RB, C.OCC) == (_vo_C.NS, _vo_C.LA, _vo_C.RB, 1)
           and C.PREG * 128 + C.CREG * 256 * np_ == C.LREG * _vo_threads(np_) for np_, C in _vo_CFG.items())


def _vo_rpc(splits):
    return -(-_vo_ROWS // splits)


def _vo_smem_bytes(splits):
    C = _vo_C
    rpc = _vo_rpc(splits)
    return (2 * C.NS * _av_TK * _av_ROWB + 2 * _vo_np(splits) * _av_VTB * _av_VTR * _av_TK + 2 * _av_M * _av_D
            + C.RB * _av_TK * 4
            + 2 * C.NS * 8 + splits * rpc * (_av_D + 2) * 4 + rpc * _av_D * 2 + 4096)


def _vo_launch_config(cfg):
    clusters = cfg["batch"] * (cfg["num_kv_heads"] // 2)
    tiles = -(-(cfg["window"] + _av_L - 1) // _av_TK)
    splits = 1
    for s in range(2, min(_vo_MAX_SPLITS, tiles) + 1):
        if clusters <= _vo_CAP_H200[s]:
            splits = s
    return splits, (splits, cfg["batch"], cfg["num_kv_heads"] // 2)


@cute.jit
def _vo_range(n: Int32, split: Int32, WINDOW: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    seq = n - _av_L
    lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    tiles = (n - lo0 + _av_TK - 1) // _av_TK
    q = tiles // SPLITS
    r = tiles - q * SPLITS
    t0 = split * q + cutlass.min(split, r)
    ntiles = q + Int32(split < r)
    c0 = lo0 + t0 * _av_TK
    c1 = cutlass.min(n, c0 + ntiles * _av_TK)
    return seq, lo0, c0, c1, ntiles, cutlass.min(tiles, Int32(SPLITS))


@dsl_user_op
def _vo_mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32), _px_ir(rank, Int32)], "mapa.shared::cluster.u32 $0, $1, $2;",
                         "=r,r,r"))


@dsl_user_op
def _vo_st_cluster_v4(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Float32), _px_ir(b, Float32), _px_ir(c, Float32),
                   _px_ir(d, Float32)], "st.shared::cluster.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f",
            side_effects=True)


@dsl_user_op
def _vo_st_cluster_v2(addr: Int32, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
            "st.shared::cluster.v2.f32 [$0], {$1, $2};", "r,f,f", side_effects=True)


def _vo_cluster_arrive_relaxed():
    cute.arch.inline_ptx("barrier.cluster.arrive.relaxed.aligned;")


def _vo_cluster_arrive():
    cute.arch.inline_ptx("barrier.cluster.arrive.release.aligned;")


def _vo_cluster_wait():
    cute.arch.inline_ptx("barrier.cluster.wait.acquire.aligned;")


@dsl_user_op
def _vo_lds_v2_f32(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(addr, Int32)],
                 "ld.shared.v2.f32 {$0, $1}, [$2];", "=f,=f,r", side_effects=True)
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _vo_lds_v4_f32(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int32)],
                 "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


@cute.jit
def _vo_norm_rope(w, sn: Float32, cs: Float32, c: Int32):
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    r = _px_rsqrt(_pp_add(ss * Float32(1.0 / _av_D), Float32(_pp_EPS)))
    n = [_pp_mul(v, r) for v in x]
    y = []
    for j in cutlass.range_constexpr(4):
        s = _pp_shfl_idx_f32(sn, c * 4 + j)
        co = _pp_shfl_idx_f32(cs, c * 4 + j)
        e, o = n[2 * j], n[2 * j + 1]
        y += [_pp_sub(_pp_mul(e, co), _pp_mul(o, s)), _pp_add(_pp_mul(e, s), _pp_mul(o, co))]
    return x, y


@cute.jit
def _vo_new_row_loads(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, tok: Int32, lane: Int32,
                      HQ: cutlass.Constexpr, HKV: cutlass.Constexpr):
    width = (2 * HQ + 2 * HKV) * _av_D
    w = _pp_ldg16(mQKV.iterator.toint() + (Int64(tok) * width + HQ * _av_D + lane * 8) * 2)
    pos = _pp_ldg_i64(mPos.iterator.toint() + Int64(tok) * 8)
    loc = _pp_ldg_i64(mLoc.iterator.toint() + Int64(tok) * 8)
    return w, pos, loc


@cute.jit
def _vo_new_row(w, pos: Int64, loc: Int64, mK: cute.Tensor, mV: cute.Tensor, ks: Float32, vs: Float32,
                inv_freq: Float32, lane: Int32, store: Int32, HKV: cutlass.Constexpr):
    sn, cs = _pp_sincos(_pp_mul(_pp_f32_s64(pos), inv_freq))
    x, y = _vo_norm_rope(w, sn, cs, lane & 7)
    is_k = lane < 16
    sc = Float32(cutlass.select_(is_k, ks, vs))
    rs = _pp_rcp(sc)
    q = [_pp_div(Float32(cutlass.select_(is_k, y[i], x[i])), sc, rs) for i in range(8)]
    lo = _pp_e4m3x4(q[0], q[1], q[2], q[3])
    hi = _pp_e4m3x4(q[4], q[5], q[6], q[7])
    kc = mK.iterator.toint()
    base = mV.iterator.toint() + Int64(Int32(is_k)) * (kc - mV.iterator.toint())
    if store != 0:
        _px_stg_v2(base + loc * (HKV * _av_D) + Int64((lane & 15) * 8), lo, hi)
    return lo, hi


@cute.jit
def _vo_query_loads(mQKV: cute.Tensor, mPos: cute.Tensor, b: Int32, kvh: Int32, tw: Int32, HQ: cutlass.Constexpr,
                    HKV: cutlass.Constexpr, NP: cutlass.Constexpr):
    width = (2 * HQ + 2 * HKV) * _av_D
    ws, ps = [], []
    for u in cutlass.range_constexpr(_av_M * _av_D // 8 // (128 * NP)):
        i = u * (128 * NP) + tw
        r = i >> 3
        tok = b * _av_L + (r >> 3)
        ws.append(_pp_ldg16(mQKV.iterator.toint() + (Int64(tok) * width + (kvh * _av_G + (r & 7)) * _av_D
                                                     + 8 * (i & 7)) * 2))
        ps.append(_pp_ldg_i64(mPos.iterator.toint() + Int64(tok) * 8))
    return ws, ps


@cute.jit
def _vo_queries(ws, ps, qbase: Int32, inv_freq: Float32, tw: Int32, NP: cutlass.Constexpr):
    for u in cutlass.range_constexpr(_av_M * _av_D // 8 // (128 * NP)):
        i = u * (128 * NP) + tw
        r = i >> 3
        cq = i & 7
        sn, cs = _pp_sincos(_pp_mul(_pp_f32_s64(ps[u]), inv_freq))
        _, y = _vo_norm_rope(ws[u], sn, cs, cq)
        _av_sts64(qbase + r * _av_D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8,
                  _av_f16x4_e4m3x4(_pp_f16x2(y[0], y[1]), _pp_f16x2(y[2], y[3])),
                  _av_f16x4_e4m3x4(_pp_f16x2(y[4], y[5]), _pp_f16x2(y[6], y[7])))


@cute.jit
def _vo_gate_loads(mQKV: cute.Tensor, gate: Int32, b: Int32, split: Int32, tw: Int32, HQ: cutlass.Constexpr,
                   HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    rpc = _vo_rpc(SPLITS)
    width = (2 * HQ + 2 * HKV) * _av_D
    nc = 256 * _vo_np(SPLITS)
    for k in cutlass.range_constexpr(-(-rpc * 8 // nc)):
        c = k * nc + tw
        rl = c >> 3
        row = split * rpc + rl
        if (Int32(rl < rpc) & Int32(row < _vo_ROWS)) != 0:
            src = (Int64(b * _av_L + row // HQ) * width + (HQ + 2 * HKV) * _av_D + (row % HQ) * _av_D
                   + (c & 7) * 8) * 2
            _px_cp_async16(gate + c * 16, mQKV.iterator.toint() + src, Int32(16))


@cute.jit
def _vo_pair_put(acc_O: cute.Tensor, mrun: cute.Tensor, scr: Int32, tw: Int32):
    for i in cutlass.range_constexpr(32):
        _px_sts_f32(scr + (i * 128 + tw) * 4, acc_O[i])
    for v1 in cutlass.range_constexpr(2):
        _px_sts_f32(scr + ((32 + v1) * 128 + tw) * 4, acc_O[32 + 2 * v1])
        _px_sts_f32(scr + ((34 + v1) * 128 + tw) * 4, mrun[v1])


@cute.jit
def _vo_pair_merge(acc_O: cute.Tensor, mrun: cute.Tensor, scr: Int32, tw: Int32):
    for v1 in cutlass.range_constexpr(2):
        m1 = _px_lds_f32(scr + ((34 + v1) * 128 + tw) * 4)
        m0 = mrun[v1]
        mn = _av_fmax(m0, m1)
        mu = _av_finite_or_zero(mn)
        a0 = _av_ex2(m0 - mu)
        a1 = _av_ex2(m1 - mu)
        mrun[v1] = mn
        for cc in cutlass.range_constexpr(8):
            for v0 in cutlass.range_constexpr(2):
                e = v0 + 2 * v1 + 4 * cc
                acc_O[e] = cute.math.fma(acc_O[e], a0, _px_lds_f32(scr + (e * 128 + tw) * 4) * a1)
        e = 32 + 2 * v1
        acc_O[e] = cute.math.fma(acc_O[e], a0, _px_lds_f32(scr + ((32 + v1) * 128 + tw) * 4) * a1)


@cute.jit
def _vo_push(acc_O: cute.Tensor, mrun: cute.Tensor, stage: Int32, mls: Int32, split: Int32, h: Int32, w: Int32,
             g: Int32, t: Int32, SPLITS: cutlass.Constexpr):
    rpc = _vo_rpc(SPLITS)
    for v1 in cutlass.range_constexpr(2):
        row = (2 * w + v1) * 16 + 8 * h + g
        o = row // rpc
        rs = split * rpc + row - o * rpc
        dst = _vo_mapa(stage + rs * (_av_D * 4) + t * 16, o)
        for cp in cutlass.range_constexpr(4):
            e = 2 * v1 + 8 * cp
            _vo_st_cluster_v4(dst + cp * 64, acc_O[e], acc_O[e + 4], acc_O[e + 1], acc_O[e + 5])
        if t == 0:
            _vo_st_cluster_v2(_vo_mapa(mls + rs * 8, o), mrun[v1], acc_O[2 * v1 + 32])


def _vo_live_warp(tw: Int32, pss: int, SPLITS: int):
    return (tw >> 5) * 4 + pss * 32 * _vo_np(SPLITS) < _vo_rpc(SPLITS)


@cute.jit
def _vo_gate_sigmoids(sg: cute.Tensor, gate: Int32, tw: Int32, SPLITS: cutlass.Constexpr):
    rpc = _vo_rpc(SPLITS)
    per = 32 * _vo_np(SPLITS)
    dg = tw & 7
    for pss in cutlass.range_constexpr(-(-rpc // per)):
        if _vo_live_warp(tw, pss, SPLITS):
            rl = cutlass.min(pss * per + (tw >> 3), rpc - 1)
            g01 = _px_lds64(gate + rl * (_av_D * 2) + dg * 8)
            g23 = _px_lds64(gate + rl * (_av_D * 2) + 64 + dg * 8)
            gv = list(_cb_bf16x2_f32(g01[0])) + list(_cb_bf16x2_f32(g01[1])) + list(_cb_bf16x2_f32(g23[0])) \
                + list(_cb_bf16x2_f32(g23[1]))
            for i in cutlass.range_constexpr(8):
                sg[pss * 8 + i] = _cb_sigmoid(gv[i])


@cute.jit
def _vo_merge(stage: Int32, mls: Int32, sg: cute.Tensor, mOut: cute.Tensor, vs: Float32, b: Int32, split: Int32,
              ns: Int32, tw: Int32, SPLITS: cutlass.Constexpr):
    rpc = _vo_rpc(SPLITS)
    grp = tw >> 3
    dg = tw & 7
    neg_inf = Float32(_av_NEG_INF)
    zero = Float32(0.0)
    per = 32 * _vo_np(SPLITS)
    for pss in cutlass.range_constexpr(-(-rpc // per)):
        if _vo_live_warp(tw, pss, SPLITS):
            rl = pss * per + grp
            row = split * rpc + rl
            live = Int32(rl < rpc) & Int32(row < _vo_ROWS)
            rl = cutlass.min(rl, rpc - 1)
            mls_s, o_s = [], []
            for sp in cutlass.range_constexpr(SPLITS):
                rs = sp * rpc + rl
                mls_s.append(list(_vo_lds_v2_f32(mls + rs * 8)))
                oa = stage + rs * (_av_D * 4) + dg * 16
                o_s.append(list(_vo_lds_v4_f32(oa)) + list(_vo_lds_v4_f32(oa + 128)))
            ms = [Float32(cutlass.select_(ns > sp, mls_s[sp][0], neg_inf)) for sp in range(SPLITS)]
            mx = ms[0]
            for sp in cutlass.range_constexpr(1, SPLITS):
                mx = cute.arch.fmax(mx, ms[sp])
            acc = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(8):
                acc[i] = zero
            lsum = zero
            for sp in cutlass.range_constexpr(SPLITS):
                ok = ms[sp] > neg_inf
                wk = _cb_ex2(cute.arch.fmax(ms[sp] - mx, neg_inf))
                lsum = lsum + wk * Float32(cutlass.select_(ok, mls_s[sp][1], zero))
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + wk * Float32(cutlass.select_(ok, o_s[sp][i], zero))
            inv = vs * _cb_rcp(lsum)
            o = [_cb_round_bf16(acc[i] * inv) for i in range(8)]
            ss = o[0] * o[0]
            for i in cutlass.range_constexpr(1, 8):
                ss = cute.math.fma(o[i], o[i], ss)
            for off in (4, 2, 1):
                ss = ss + _px_shfl_xor_f32(ss, Int32(off))
            rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _av_D, _cb_EPS))
            y = [(o[i] * rstd) * sg[pss * 8 + i] for i in range(8)]
            if live != 0:
                dst = mOut.iterator.toint() + ((Int64(b) * _vo_ROWS + row) * _av_D + 4 * dg) * 2
                _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
                _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


@cute.jit
def _vo_entries(ring: Int32, pt_row: Int64, tile: Int32, c0: Int32, c1: Int32, tid: Int32, P: cutlass.Constexpr):
    if tid < _av_TK:
        key = c0 + tile * _av_TK + tid
        ok = Int32(key < c1)
        idx = key
        if const_expr(P > 1):
            idx = key // P
        _av_cp_async4(ring + ((tile & (_vo_C.RB - 1)) * _av_TK + tid) * 4, pt_row + Int64(idx * ok) * 4, ok * 4)


@cute.jit
def _vo_gather(kbase: Int32, vbase: Int32, ring: Int32, kc: Int64, vc: Int64, tile: Int32, c0: Int32, cend: Int32,
               tid: Int32, pair: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr):
    ch = tid & 7
    kk0 = tid >> 3
    C = _vo_C
    off = (tile % C.NS) * (_av_TK * _av_ROWB) + kk0 * _av_ROWB + ((ch ^ (kk0 & 7)) << 4)
    slot = ring + (tile & (C.RB - 1)) * (_av_TK * 4)
    rows = [_px_lds32(slot + (kk0 + 16 * u) * 4) for u in range(_av_TK // 16)]
    for u in cutlass.range_constexpr(_av_TK // 16):
        kk = kk0 + 16 * u
        key = c0 + tile * _av_TK + kk
        row = rows[u]
        if const_expr(P > 1):
            row = row * P + key % P
        ok = Int32(key < cend)
        src = Int64(row * ok) * (HKV * _av_D) + pair * _av_ROWB + ch * 16
        _px_cp_async16(kbase + off + u * 16 * _av_ROWB, kc + src, ok * 16)
        _px_cp_async16(vbase + off + u * 16 * _av_ROWB, vc + src, ok * 16)


@cute.jit
def _vo_producer(mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, ring: Int32, kbase: Int32, vbase: Int32,
                 full: Int32, empty: Int32, tid: Int32, b: Int32, pair: Int32, split: Int32, n: Int32,
                 HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr,
                 SPLITS: cutlass.Constexpr):
    C = _vo_C
    seq, _, c0, c1, ntiles, _ = _vo_range(n, split, WINDOW, SPLITS)
    cend = cutlass.min(c1, seq)
    pt_row = mPT.iterator.toint() + Int64(b) * Int64(mPT.shape[1]) * 4
    for u in cutlass.range_constexpr(C.LA):
        if u < ntiles:
            _vo_entries(ring, pt_row, Int32(u), c0, c1, tid, P)
    _av_cp_async_wait_all()
    _px_bar_sync(Int32(1), Int32(128))
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _vo_entries(ring, pt_row, i + C.LA, c0, c1, tid, P)
        if i >= C.LA:
            _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _vo_gather(kbase, vbase, ring, kc, vc, i, c0, cend, tid, pair, HKV, P)
        _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)
    _vo_cluster_wait()
    _vo_cluster_arrive()


@cute.jit
def _vo_patch(kst: Int32, vst: Int32, kt: Int32, seq: Int32, c1: Int32, jj: Int32, lane: Int32, lo: Int32,
              hi: Int32, p: Int32):
    key = seq + jj
    rr = key - kt
    if (Int32(rr >= 0) & Int32(rr < _av_TK) & Int32(key < c1)) != 0:
        lq = lane & 15
        base = _av_sel_i32(Int32(lane < 16), kst, vst)
        _av_sts64(base + rr * _av_ROWB + (((lq >> 1) ^ (rr & 7)) << 4) + (lq & 1) * 8, lo, hi)
    _av_fence_proxy_async()
    _px_bar_sync(Int32(_vo_PATCHBAR) + p, Int32(256))


@cute.jit
def _vo_tiles(tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, acc_S: cute.Tensor, acc_O: cute.Tensor,
              mrun: cute.Tensor, alpha: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, tOrP: cute.Tensor,
              tOrVt: cute.Tensor, kbase: Int32, vbase: Int32, vtbase: Int32, full: Int32, empty: Int32, h: Int32,
              p: Int32, w: Int32, lane: Int32, t: Int32, seq: Int32, c0: Int32, c1: Int32, own: Int32,
              c: Float32, jj: Int32, lo: Int32, hi: Int32, WINDOW: cutlass.Constexpr, NP: cutlass.Constexpr):
    NS = _vo_C.NS
    stage_b = _av_TK * _av_ROWB
    vb = _av_VTB * (NP * h + p)
    vt_own = vtbase + vb * (_av_VTR * _av_TK)
    bar = Int32(_vo_TILEBAR) + 2 * h + p
    s = p % NS
    kt = c0 + p * _av_TK
    _px_mbar_wait(full + s * 8, (p // NS) & 1)
    if kt + _av_TK > seq:
        _vo_patch(kbase + s * stage_b, vbase + s * stage_b, kt, seq, c1, jj, lane, lo, hi, p)
    _av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
    _av_transpose(vbase + s * stage_b, vt_own, h, w, lane)
    _av_fence_proxy_async()
    warpgroup.wait_group(0)
    if lane == 0:
        _px_mbar_arrive(empty + s * 8)
    if _av_w_need_mask(kt, seq, c1, WINDOW) != 0:
        _av_w_mask(acc_S, kt, t, w, seq, c1, WINDOW)
    _av_softmax(acc_S, mrun, alpha, c)
    _px_bar_sync(bar, Int32(128))
    _av_p_to_a(acc_S, tOrP)
    for k in cutlass.range(1, own, unroll=1):
        it = p + NP * k
        s = it % NS
        kt = c0 + it * _av_TK
        _px_mbar_wait(full + s * 8, (it // NS) & 1)
        if kt + _av_TK > seq:
            _vo_patch(kbase + s * stage_b, vbase + s * stage_b, kt, seq, c1, jj, lane, lo, hi, p)
        _av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
        _av_transpose(vbase + s * stage_b, vt_own + (k & 1) * (_av_VTR * _av_TK), h, w, lane)
        _av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, vb + ((k - 1) & 1))
        warpgroup.wait_group(1)
        if lane == 0:
            _px_mbar_arrive(empty + s * 8)
        if _av_w_need_mask(kt, seq, c1, WINDOW) != 0:
            _av_w_mask(acc_S, kt, t, w, seq, c1, WINDOW)
        _av_softmax(acc_S, mrun, alpha, c)
        warpgroup.wait_group(0)
        _av_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))
        if _av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
            _av_rescale(acc_O, alpha)
        _av_p_to_a(acc_S, tOrP)
    _av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, vb + ((own - 1) & 1))
    warpgroup.wait_group(0)


@cute.jit
def _vo_consumer(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mKs: cute.Tensor, mVs: cute.Tensor,
                 mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32, theta: Float32,
                 tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK: cute.Tensor, sVt: cute.Tensor,
                 sQ: cute.Tensor, kbase: Int32, vbase: Int32, vtbase: Int32, full: Int32, empty: Int32,
                 stage: Int32, mls: Int32, gate: Int32, tid: Int32, cw: Int32, b: Int32, pair: Int32, split: Int32,
                 n: Int32, WINDOW: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr,
                 SPLITS: cutlass.Constexpr):
    NP = _vo_np(SPLITS)
    h = cw & 1
    p = cw >> 1
    ct = tid - 128
    tw = ct & 127
    w = tw >> 5
    lane = tw & 31
    t = lane & 3
    kvh = pair * 2 + h
    jj = 4 * h + w
    tq = p * 128 + tw
    ws, ps = _vo_query_loads(mQKV, mPos, b, kvh, tq, HQ, HKV, NP)
    nw, npos, nloc = _vo_new_row_loads(mQKV, mPos, mLoc, b * _av_L + jj, lane, HQ, HKV)
    _vo_gate_loads(mQKV, gate, b, split, ct, HQ, HKV, SPLITS)
    ks = _px_ldg_cg_f32(mKs.iterator.toint())
    vs = _px_ldg_cg_f32(mVs.iterator.toint())
    c = scale_log2 * ks
    inv_freq = _pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _av_D)))
    seq, _, c0, c1, ntiles, ns = _vo_range(n, split, WINDOW, SPLITS)
    own = (ntiles - p + NP - 1) // NP

    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_av_M, _av_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_av_M, _av_TK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_av_M, _av_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    alpha = cute.make_rmem_tensor((2,), Float32)

    qbar = Int32(_vo_QBAR) + h
    _vo_queries(ws, ps, sQ.iterator.toint() + h * (_av_M * _av_D), inv_freq, tq, NP)
    _av_fence_proxy_async()
    lo = Int32(0)
    hi = Int32(0)
    if (Int32(c0 <= seq + jj) & Int32(seq + jj < c1)) != 0:
        lo, hi = _vo_new_row(nw, npos, nloc, mK, mV, ks, vs, inv_freq, lane, Int32(p == 0), HKV)
    _px_bar_sync(qbar, Int32(128 * NP))
    for i in cutlass.range_constexpr(cute.size(acc_O)):
        acc_O[i] = Float32(0.0)
    for v1 in cutlass.range_constexpr(2):
        mrun[v1] = Float32(_av_NEG_INF)

    if own > 0:
        _vo_tiles(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, mrun, alpha, tSrQ, tSrK, tOrP, tOrVt, kbase, vbase,
                  vtbase, full, empty, h, p, w, lane, t, seq, c0, c1, own, c, jj, lo, hi, WINDOW, NP)
    if const_expr(NP == 2):
        if ntiles > 0:
            scr = vtbase + h * (2 * _av_VTB * _av_VTR * _av_TK)
            _px_bar_sync(qbar, Int32(256))
            if p == 1:
                _vo_pair_put(acc_O, mrun, scr, tw)
            _px_bar_sync(qbar, Int32(256))
            if p == 0:
                _vo_pair_merge(acc_O, mrun, scr, tw)
    _vo_cluster_wait()
    if (Int32(ntiles > 0) & Int32(p == 0)) != 0:
        _vo_push(acc_O, mrun, stage, mls, split, h, w, lane >> 2, t, SPLITS)
    _av_cp_async_wait_all()
    _vo_cluster_arrive()
    _px_bar_sync(Int32(_vo_GATEBAR), Int32(256 * NP))
    sg = cute.make_rmem_tensor((8 * -(-_vo_rpc(SPLITS) // (32 * NP)),), Float32)
    _vo_gate_sigmoids(sg, gate, ct, SPLITS)
    _vo_cluster_wait()
    _vo_merge(stage, mls, sg, mOut, vs, b, split, ns, ct, SPLITS)


@cute.kernel
def _vo_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
               scale_log2: Float32, theta: Float32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
               sK_layout: cute.ComposedLayout, sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout,
               WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr,
               SPLITS: cutlass.Constexpr):
    NP = _vo_np(SPLITS)
    C = _vo_CFG[NP]
    rpc = _vo_rpc(SPLITS)
    tid, _, _ = cute.arch.thread_idx()
    split, b, pair = cute.arch.block_idx()
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _av_TK * _av_ROWB, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _av_TK * _av_ROWB, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=2 * NP * _av_VTB * _av_VTR * _av_TK, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=2 * _av_M * _av_D, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=C.RB * _av_TK, byte_alignment=16).toint()
    bars = smem.allocate_array(cutlass.Int64, num_elems=2 * C.NS, byte_alignment=8).toint()
    stage = smem.allocate_array(Float32, num_elems=SPLITS * rpc * _av_D, byte_alignment=16).toint()
    mls = smem.allocate_array(Float32, num_elems=SPLITS * rpc * 2, byte_alignment=16).toint()
    gate = smem.allocate_array(Uint8, num_elems=rpc * _av_D * 2, byte_alignment=16).toint()
    n = _av_ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)
    full = bars
    empty = bars + C.NS * 8
    vtbase = vt_ptr.toint()
    if tid == 0:
        for s in cutlass.range_constexpr(C.NS):
            _px_mbar_init(full + s * 8, Int32(128))
            _px_mbar_init(empty + s * 8, Int32(8))
        _av_fence_mbar_init()
    if tid < 128:
        per = 8 * _av_TK // 16
        for k in cutlass.range_constexpr(-(-2 * NP * _av_VTB * per // 128)):
            i = k * 128 + tid
            if i < 2 * NP * _av_VTB * per:
                _av_sts128(vtbase + (i // per) * (_av_VTR * _av_TK) + 64 * _av_TK + (i % per) * 16, Int32(_av_ONES))
        _av_fence_proxy_async()
    cute.arch.sync_threads()
    _vo_cluster_arrive_relaxed()
    sK = cute.make_tensor(cute.recast_ptr(k_ptr, sK_layout.inner, dtype=_av_FP8), sK_layout.outer)
    sVt = cute.make_tensor(cute.recast_ptr(vt_ptr, sVt_layout.inner, dtype=_av_FP8), sVt_layout.outer)
    sQ = cute.make_tensor(cute.recast_ptr(q_ptr, sQ_layout.inner, dtype=_av_FP8), sQ_layout.outer)
    wg = cute.arch.make_warp_uniform(tid // 128)
    if wg == 0:
        cute.arch.setmaxregister_decrease(C.PREG)
        _vo_producer(mK, mV, mPT, ring, k_ptr.toint(), v_ptr.toint(), full, empty, tid, b, pair, split, n, HKV, P,
                     WINDOW, SPLITS)
    else:
        cute.arch.setmaxregister_increase(C.CREG)
        _vo_consumer(mQKV, mPos, mLoc, mKs, mVs, mK, mV, mOut, scale_log2, theta, tiled_mma_qk, tiled_mma_pv, sK,
                     sVt, sQ, k_ptr.toint(), v_ptr.toint(), vtbase, full, empty, stage, mls, gate, tid, wg - 1, b,
                     pair, split, n, WINDOW, HQ, HKV, SPLITS)


@cute.jit
def _vo_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
               scale_log2: Float32, theta: Float32, stream, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    C = _vo_C
    K = cute.nvgpu.OperandMajorMode.K
    rmem = warpgroup.OperandSource.RMEM
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_av_FP8, _av_FP8, K, K, Float32, (1, 1, 1), (_av_M, _av_TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(_av_FP8, _av_FP8, K, K, Float32, (1, 1, 1), (_av_M, _av_VTR),
                                                     a_source=rmem)
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _av_FP8),
                                   (_av_TK, _av_ROWB, C.NS), (0, 1, 2))
    vt_kind = kinds.K_SW64 if const_expr(_av_TK == 64) else kinds.K_SW128
    sVt_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(vt_kind, _av_FP8),
                                    (_av_VTR, _av_TK, 2 * _vo_np(SPLITS) * _av_VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _av_FP8), (_av_M, _av_D, 2),
                                   (0, 1, 2))
    _vo_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mOut, scale_log2, theta, tiled_mma_qk, tiled_mma_pv,
               sK_layout, sVt_layout, sQ_layout, WINDOW, P, HQ, HKV, SPLITS).launch(
        grid=(SPLITS, mLen.shape[0], HKV // 2), block=(_vo_threads(_vo_np(SPLITS)), 1, 1), cluster=(SPLITS, 1, 1),
        smem=_vo_smem_bytes(SPLITS), stream=stream, min_blocks_per_mp=C.OCC, preferred_smem_carveout=100)


def _vo_get(WINDOW, P, HQ, HKV, SPLITS):
    key = (WINDOW, P, HQ, HKV, SPLITS)
    fn = _vo_compiled.get(key)
    if fn is None:
        assert WINDOW > 0 and HQ == _av_G * HKV and HKV == 2 and 1 <= SPLITS <= _vo_MAX_SPLITS, key
        assert _vo_rpc(SPLITS) <= 4 * 32 and _vo_smem_bytes(SPLITS) + 1024 <= 228 * 1024, key
        D = _av_D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        cols = (2 * HQ + 2 * HKV) * D
        fn = cute.compile(
            _vo_launch,
            _av_fake(cutlass.BFloat16, (tokens, cols), (cols, 1)),
            _av_fake(Int64, (tokens,), (1,)),
            _av_fake(Int64, (tokens,), (1,)),
            _av_fake(Int32, (batch,), (1,)),
            _av_fake(Int32, (batch, width), (width, 1)),
            _av_fake(Float32, (1,), (1,)),
            _av_fake(Float32, (1,), (1,)),
            _av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _av_fake(cutlass.BFloat16, (batch, _av_L, HQ * D), (_av_L * HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            WINDOW, P, HQ, HKV, SPLITS, options="--enable-tvm-ffi")
        _vo_compiled[key] = fn
    return fn


_vo_HEADS = (16, 2, 64)
_vo_LOG2E = math.log2(math.e)


def _vo_covers(data, window):
    cfg = data["config"]
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == _vo_HEADS and cfg["page_size"] == 1
            and cfg["q_len"] == _av_L and cfg["window"] == window and bool(cfg["rope_theta"]))


def _vo_out(data):
    hq, _, d = _vo_HEADS
    return torch.empty((data["config"]["batch"], _av_L, hq * d), dtype=torch.bfloat16, device=data["qkv"].device)


def _vo_step(data, fn, out):
    cfg = data["config"]
    hkv, d = cfg["num_kv_heads"], cfg["head_dim"]
    fn(data["qkv"].contiguous().view(cfg["batch"] * _av_L, -1), data["positions"], data["cache_loc"],
       data["cache_seqlens"], data["page_table"], data["k_scale"].view(1), data["v_scale"].view(1),
       data["k_cache"].view(torch.uint8).view(-1, hkv * d), data["v_cache"].view(torch.uint8).view(-1, hkv * d), out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _vo_LOG2E, float(cfg["rope_theta"]))
    return out


def _vo_plan_for(window, cfg):
    hq, hkv, _ = _vo_HEADS
    fns = [_vo_get(window, 1, hq, hkv, _vo_launch_config(dict(cfg, batch=b))[0]) for b in range(1, cfg["batch"] + 1)]

    def plan(data):
        if not _vo_covers(data, window):
            return _fb_attention(data)
        return _vo_step(data, fns[min(data["config"]["batch"], len(fns)) - 1], _vo_out(data))

    return plan

# ==== module cell_d1s (5bfe6be04010) ====

# prefix: _d1s_
"""Scored cell d1s (q_len 1, sliding, batch 1): its own copy of v19's ol path, from work/w14/gen_cells.py.
_d1s_xx_name is v19's _xx_name in work/v19src (pp prep.py, ad attn_decode.py, cb combine.py, ol onelaunch.py, ce
cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup
import math
import cutlass.utils


@dsl_user_op
def _d1s_pp_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.nc.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _d1s_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d1s_pp_f32_s64(v: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Int64)], "cvt.rn.f32.s64 $0, $1;", "=f,l"))


def _d1s_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_d1s_pp_mul = _d1s_pp_binop("mul")
_d1s_pp_add = _d1s_pp_binop("add")
_d1s_pp_sub = _d1s_pp_binop("sub")


@dsl_user_op
def _d1s_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _d1s_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d1s_pp_shfl_idx_f32(v: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32), _px_ir(src, Int32)],
                           "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", side_effects=True))


@dsl_user_op
def _d1s_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


# Bit-exact libdevice sincosf, finite |a| < 2^32.
@dsl_user_op
def _d1s_pp_sincos(a: Float32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(a, Float32)], """{
	.reg .pred %pp_slow, %pp_any, %pp_neg, %pp_flip, %pp_odd, %pp_s2, %pp_c2;
	.reg .b32 %pp_a, %pp_j, %pp_js, %pp_e, %pp_m, %pp_w, %pp_c, %pp_p4, %pp_p5, %pp_p6, %pp_sh, %pp_hi, %pp_lo;
	.reg .b32 %pp_q, %pp_t, %pp_y, %pp_s;
	.reg .f32 %pp_fj, %pp_r, %pp_rs, %pp_z, %pp_cp, %pp_t3, %pp_sp, %pp_a1, %pp_a2;
	.reg .b64 %pp_v;
	.reg .f64 %pp_d;
	mul.rn.f32 %pp_z, $2, 0f3F22F983;
	cvt.rni.s32.f32 %pp_j, %pp_z;
	cvt.rn.f32.s32 %pp_fj, %pp_j;
	fma.rn.f32 %pp_r, %pp_fj, 0fBFC90FDA, $2;
	fma.rn.f32 %pp_r, %pp_fj, 0fB3A22168, %pp_r;
	fma.rn.f32 %pp_r, %pp_fj, 0fA7C234C5, %pp_r;
	abs.f32 %pp_z, $2;
	setp.ge.f32 %pp_slow, %pp_z, 0f47CE4780;
	vote.sync.any.pred %pp_any, %pp_slow, 0xffffffff;
	@!%pp_any bra.uni pp_sincos_poly;
	mov.b32 %pp_a, $2;
	shr.u32 %pp_e, %pp_a, 23;
	shl.b32 %pp_m, %pp_a, 8;
	or.b32 %pp_m, %pp_m, 0x80000000;
	mov.b32 %pp_w, 0x3C439041;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, 0;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xDB629599;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xF534DDC0;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xFC2757D1;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0x4E441529;
	mad.lo.cc.u32 %pp_p4, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xA2F9836E;
	mad.lo.cc.u32 %pp_p5, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_p6, %pp_w, %pp_m, 0;
	and.b32 %pp_sh, %pp_e, 31;
	shf.l.wrap.b32 %pp_hi, %pp_p5, %pp_p6, %pp_sh;
	shf.l.wrap.b32 %pp_lo, %pp_p4, %pp_p5, %pp_sh;
	shr.u32 %pp_q, %pp_hi, 30;
	shf.l.wrap.b32 %pp_y, %pp_lo, %pp_hi, 2;
	shl.b32 %pp_lo, %pp_lo, 2;
	shr.u32 %pp_t, %pp_y, 31;
	add.s32 %pp_q, %pp_t, %pp_q;
	neg.s32 %pp_t, %pp_q;
	setp.lt.s32 %pp_neg, %pp_a, 0;
	selp.b32 %pp_js, %pp_t, %pp_q, %pp_neg;
	xor.b32 %pp_t, %pp_y, %pp_a;
	shr.s32 %pp_s, %pp_y, 31;
	xor.b32 %pp_y, %pp_s, %pp_y;
	xor.b32 %pp_lo, %pp_s, %pp_lo;
	mov.b64 %pp_v, {%pp_lo, %pp_y};
	cvt.rn.f64.s64 %pp_d, %pp_v;
	mul.rn.f64 %pp_d, %pp_d, 0d3BF921FB54442D19;
	cvt.rn.f32.f64 %pp_rs, %pp_d;
	neg.f32 %pp_z, %pp_rs;
	setp.lt.s32 %pp_flip, %pp_t, 0;
	selp.f32 %pp_rs, %pp_z, %pp_rs, %pp_flip;
	selp.f32 %pp_r, %pp_rs, %pp_r, %pp_slow;
	selp.b32 %pp_j, %pp_js, %pp_j, %pp_slow;
pp_sincos_poly:
	mul.rn.f32 %pp_z, %pp_r, %pp_r;
	fma.rn.f32 %pp_cp, %pp_z, 0f37CBAC00, 0fBAB607ED;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3D2AAABB;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0fBEFFFFFF;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3F800000;
	fma.rn.f32 %pp_t3, %pp_z, %pp_r, 0f00000000;
	fma.rn.f32 %pp_sp, %pp_z, 0fB94D4153, 0f3C0885E4;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_z, 0fBE2AAAA8;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_t3, %pp_r;
	and.b32 %pp_t, %pp_j, 1;
	setp.ne.b32 %pp_odd, %pp_t, 0;
	selp.f32 %pp_a1, %pp_cp, %pp_sp, %pp_odd;
	selp.f32 %pp_a2, %pp_sp, %pp_cp, %pp_odd;
	and.b32 %pp_t, %pp_j, 2;
	setp.eq.b32 %pp_s2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a1;
	selp.f32 $0, %pp_a1, %pp_z, %pp_s2;
	add.s32 %pp_t, %pp_j, 1;
	and.b32 %pp_t, %pp_t, 2;
	setp.eq.b32 %pp_c2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a2;
	selp.f32 $1, %pp_a2, %pp_z, %pp_c2;
	}""", "=f,=f,f")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d1s_ad_sts_v4_f32(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f", side_effects=True)


@dsl_user_op
def _d1s_ad_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _d1s_ad_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _d1s_ad_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d1s_ad_fmin(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "min.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d1s_ad_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d1s_ad_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _d1s_ad_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _d1s_ad_e4m3x4_f16x2(x: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(x, Int32)],
                 "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.rn.f16x2.e4m3x2 $0, l;\n\t"
                 "cvt.rn.f16x2.e4m3x2 $1, h;\n\t}", "=r,=r,r")
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _d1s_ad_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _d1s_ad_mma_f16(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4),
                 [_px_ir(v, Int32) for v in a] + [_px_ir(b0, Int32), _px_ir(b1, Int32)] + [_px_ir(v, Float32) for v in c],
                 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
                 "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _d1s_cb_rsqrt(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rsqrt.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d1s_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d1s_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d1s_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _d1s_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _d1s_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _d1s_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


_d1s_ol_SM = 132
_d1s_ol_D = 64
_d1s_ol_G = 8
_d1s_ol_TK = 64
_d1s_ol_ROWB = 128
_d1s_ol_TILE = _d1s_ol_TK * _d1s_ol_ROWB
_d1s_ol_THREADS = 128
_d1s_ol_FP8 = cutlass.Float8E4M3FN
_d1s_ol_ONES16 = 0x3C003C00  # f16x2 (1.0, 1.0)
_d1s_ol_EPS = 1e-5
_d1s_ol_NEG_INF = float("-inf")
_d1s_ol_NEW = -2  # this step's key, written by its CTA
_d1s_ol_LAST = "last"
_d1s_ol_HOST = "host"
_d1s_ol_CLUSTER = "cluster"
# Bytes one last-arriver CTA may read: about one L2 round trip at 64 B/clk, the host poll's cost.
_d1s_ol_LAST_MAX_BYTES = 36 * 1024


_d1s_ol_OCCUPANCY = 1
_d1s_ol_SMEM_PER_SM = 228 * 1024
_d1s_ol_SMEM_PER_CTA_FIXED = 2048
_d1s_ol_REGS_PER_SM = 65536


_d1s_ol_RED_FLOATS = 4 + 4 * 72
_d1s_ol_SLOTS_PER_INSTANCE = 64  # one per request: batch <= 64
_d1s_ol_NUM_COUNTERS = 4096
_d1s_ol_PLANTS = (None, "wrap", "early", "nowait", "relaxed", "trace", "tracenc")
_d1s_ol_TRACE_POINTS = ("start", "n", "prep", "tile0", "tiles", "stored", "arrived", "merged")


@dsl_user_op
def _d1s_ol_ldg_v2_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];\n\t}", "=r,=r,l,r", side_effects=True)
    return _px_unpack(st, Int32, 2)


# nc: only for inputs no kernel writes.
@dsl_user_op
def _d1s_ol_ldg_v4_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}", "=r,=r,=r,=r,l,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _d1s_ol_ldg_i64_if(addr: Int64, ok: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b64 $0, 0;\n\t"
                         "@p ld.global.nc.s64 $0, [$1];\n\t}", "=l,l,r", side_effects=True))


@dsl_user_op
def _d1s_ol_ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.nc.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _d1s_ol_ldg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.nc.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


@dsl_user_op
def _d1s_ol_cp_async16_if(dst: Int32, src: Int64, size: Int32, ok: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32), _px_ir(ok, Int32)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16, $2;\n\t}",
            "r,l,r,r", side_effects=True)


@cute.jit
def _d1s_ol_sts64(addr: Int32, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


@cute.jit
def _d1s_ol_prefetch_l2(addr: Int64, nbytes: Int32):
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[addr, nbytes])


@dsl_user_op
def _d1s_ol_mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32), _px_ir(rank, Int32)], "mapa.shared::cluster.u32 $0, $1, $2;",
                         "=r,r,r"))


# complete-tx bytes on the peer's mbarrier.
@dsl_user_op
def _d1s_ol_sta_v4(addr: Int32, mbar: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$2, $3, $4, $5}, [$1];",
            "r,r,f,f,f,f", side_effects=True)


@dsl_user_op
def _d1s_ol_sta_v2(addr: Int32, mbar: Int32, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$2, $3}, [$1];", "r,r,f,f",
            side_effects=True)


# The one arrival (cmb inits to 1), plus nbytes of tx.
@dsl_user_op
def _d1s_ol_mbar_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(nbytes, Int32)],
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r", side_effects=True)


def _d1s_ol_mbar_wait_cluster_fn(sem):
    # Cluster acquire: the peers' st.async bytes are visible after it.
    @dsl_user_op
    def f(addr: Int32, parity: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int32), _px_ir(parity, Int32)],
                "{\n\t.reg .pred q;\nOL_CW:\n\t"
                f"mbarrier.try_wait.parity.{sem}.cluster.shared::cta.b64 q, [$0], $1;\n\t"
                "@!q bra.uni OL_CW;\n\t}", "r,r", side_effects=True)
    return f


_d1s_ol_mbar_wait_cluster = _d1s_ol_mbar_wait_cluster_fn("acquire")


# A release arrive would also wait for the cp.asyncs in flight.
@dsl_user_op
def _d1s_ol_cluster_arrive_relaxed(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", side_effects=True)


@dsl_user_op
def _d1s_ol_cluster_wait(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.wait.aligned;", "", side_effects=True)


@dsl_user_op
def _d1s_ol_bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=f,r"))


def _d1s_ol_query_y(w, sn: Float32, cs: Float32, t: Int32, ROPE: cutlass.Constexpr):
    x = []
    for i in range(8):
        lo, hi = _d1s_pp_bf16x2(w[i])
        x += [lo, hi]
    half = [(x[4 * m] * x[4 * m] + x[4 * m + 1] * x[4 * m + 1]) + (x[4 * m + 2] * x[4 * m + 2]
                                                                  + x[4 * m + 3] * x[4 * m + 3]) for m in range(4)]
    grp = [half[m] + _px_shfl_xor_f32(half[m], Int32(1)) for m in range(4)]
    s2 = (grp[0] + grp[2]) + (grp[1] + grp[3])
    ss = s2 + _px_shfl_xor_f32(s2, Int32(2))
    rr = _px_rsqrt(_d1s_pp_add(ss * Float32(1.0 / _d1s_ol_D), Float32(_d1s_ol_EPS)))
    n = [_d1s_pp_mul(v, rr) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for m in range(4):
            for e in range(2):
                src = 8 * m + 2 * t + e
                s = _d1s_pp_shfl_idx_f32(sn, src)
                co = _d1s_pp_shfl_idx_f32(cs, src)
                ev, od = n[4 * m + 2 * e], n[4 * m + 2 * e + 1]
                y += [_d1s_pp_sub(_d1s_pp_mul(ev, co), _d1s_pp_mul(od, s)), _d1s_pp_add(_d1s_pp_mul(ev, s), _d1s_pp_mul(od, co))]
    return y


@cute.jit
def _d1s_ol_new_row(w, sn: Float32, cs: Float32, ks: Float32, vs: Float32, krow: Int64, vrow: Int64, slot: Int32,
                kk: Int32, lane: Int32, ROPE: cutlass.Constexpr, VOFF: cutlass.Constexpr = _d1s_ol_TILE,
                hsel: Int32 = Int32(-1)):
    c = lane & 7
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _d1s_pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    r = _px_rsqrt(_d1s_pp_add(ss * Float32(1.0 / _d1s_ol_D), Float32(_d1s_ol_EPS)))
    n = [_d1s_pp_mul(v, r) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for j in cutlass.range_constexpr(4):
            s = _d1s_pp_shfl_idx_f32(sn, c * 4 + j)
            co = _d1s_pp_shfl_idx_f32(cs, c * 4 + j)
            e, o = n[2 * j], n[2 * j + 1]
            y += [_d1s_pp_sub(_d1s_pp_mul(e, co), _d1s_pp_mul(o, s)), _d1s_pp_add(_d1s_pp_mul(e, s), _d1s_pp_mul(o, co))]
    keys = y
    if lane < 16:
        rk = _d1s_pp_rcp(ks)
        q = [_d1s_pp_div(v, ks, rk) for v in keys]
        w0, w1 = _d1s_pp_e4m3x4(q[0], q[1], q[2], q[3]), _d1s_pp_e4m3x4(q[4], q[5], q[6], q[7])
        if Int32(hsel < 0) | Int32((lane >> 3) == hsel):
            _px_stg_v2(krow + Int64(lane * 8), w0, w1)
            _d1s_ol_sts64(slot + ((((lane >> 1) ^ (kk & 7)) << 4) + (lane & 1) * 8), w0, w1)
    else:
        rv = _d1s_pp_rcp(vs)
        q = [_d1s_pp_div(v, vs, rv) for v in x]
        w0, w1 = _d1s_pp_e4m3x4(q[0], q[1], q[2], q[3]), _d1s_pp_e4m3x4(q[4], q[5], q[6], q[7])
        lv = lane - 16
        if Int32(hsel < 0) | Int32((lv >> 3) == hsel):
            _px_stg_v2(vrow + Int64(lv * 8), w0, w1)
            _d1s_ol_sts64(slot + VOFF + ((((lv >> 1) ^ (kk & 7)) << 4) + (lv & 1) * 8), w0, w1)


@cute.jit
def _d1s_ol_issue_tile_rt(tile: Int32, ring: Int32, mbar: Int32, kc: Int64, vc: Int64, rows, t: Int32,
                      SST: cutlass.Constexpr = 2 * _d1s_ol_TILE, VOFF: cutlass.Constexpr = _d1s_ol_TILE):
    st = ring + tile * SST
    ch = t & 7
    kk0 = t >> 3
    dst0 = st + kk0 * _d1s_ol_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        row = rows[i]
        size = _d1s_ad_sel_i32(Int32(row >= 0), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * _d1s_ol_ROWB + ch * 16
        ok = Int32(row != _d1s_ol_NEW)
        _d1s_ol_cp_async16_if(dst0 + 16 * i * _d1s_ol_ROWB, kc + src, size, ok)
        _d1s_ol_cp_async16_if(dst0 + 16 * i * _d1s_ol_ROWB + VOFF, vc + src, size, ok)
    _px_cp_async_mbar_arrive(mbar + tile * 8)


@cute.jit
def _d1s_ol_issue_tile_half(tile: Int32, ring: Int32, mbar: Int32, kc: Int64, vc: Int64, rows, t: Int32, hk: Int32,
                            SST: cutlass.Constexpr, VOFF: cutlass.Constexpr):
    # Kv head hk's 64-byte half of each row, at its place in the 128-byte smem row: 4 chunks x 32 rows per pass.
    st = ring + tile * SST
    ch = (t & 3) + 4 * hk
    kk0 = t >> 2
    dst0 = st + kk0 * _d1s_ol_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(2):
        row = rows[i]
        size = _d1s_ad_sel_i32(Int32(row >= 0), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * _d1s_ol_ROWB + ch * 16
        ok = Int32(row != _d1s_ol_NEW)
        _d1s_ol_cp_async16_if(dst0 + 32 * i * _d1s_ol_ROWB, kc + src, size, ok)
        _d1s_ol_cp_async16_if(dst0 + 32 * i * _d1s_ol_ROWB + VOFF, vc + src, size, ok)
    _px_cp_async_mbar_arrive(mbar + tile * 8)


_d1s_ol_CROW = 68  # floats per slot: O[64], m, l, 2 of pad
_d1s_ol_CBYTES = (_d1s_ol_D + 2) * 4


@cute.jit
def _d1s_ol_merge_cluster(xs: Int32, mOut: cute.Tensor, g01, g23, vs: Float32, b: Int32, row: Int32, rloc: Int32,
                      ns: Int32, lane: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr,
                      SPLITS: cutlass.Constexpr, RPC: cutlass.Constexpr, PERM: cutlass.Constexpr = False):
    q = lane >> 3
    dg = lane & 7
    neg_inf = Float32(_d1s_ol_NEG_INF)
    zero = Float32(0.0)
    ms, ls, os = [], [], []
    for k in cutlass.range_constexpr(SPLITS // 4):
        s = q + 4 * k
        live = s < ns
        base = xs + ((s * RPC + rloc) * _d1s_ol_CROW) * 4
        ms.append(cutlass.select_(live, _px_lds_f32(base + 64 * 4), neg_inf))
        ls.append(cutlass.select_(live, _px_lds_f32(base + 65 * 4), zero))
        w = list(_px_lds128(base + 16 * dg)) + list(_px_lds128(base + 128 + 16 * dg))
        os.append([cutlass.select_(live, _d1s_ol_bits_f32(x), zero) for x in w])
    mx = _d1s_cb_max_tree(ms)
    for off in (8, 16):
        mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    acc = [zero] * 8
    lsum = zero
    for k in cutlass.range_constexpr(SPLITS // 4):
        live = ms[k] > neg_inf
        wk = _d1s_cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + wk * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + wk * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
    inv = vs * _d1s_cb_rcp(lsum)
    o = [_d1s_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _d1s_ol_D, _d1s_ol_EPS))
    gv = list(_d1s_cb_bf16x2_f32(g01[0])) + list(_d1s_cb_bf16x2_f32(g01[1])) + list(_d1s_cb_bf16x2_f32(g23[0])) \
        + list(_d1s_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _d1s_cb_sigmoid(gv[i]) for i in range(8)]
    if q == 0:
        dst = _px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _d1s_ol_D + (8 if const_expr(PERM) else 4) * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + (8 if const_expr(PERM) else 64), _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


# KVH's merge, transposed: lane p owns dims 2p and 2p+1 of the row in every split's slot, so the splits reduce in
# registers with no shuffle and only the norm's sum crosses lanes. A PERM slot holds dim 8*dg + j at float 4*dg + j
# and dim 8*dg + 4 + j at float 32 + 4*dg + j (j < 4), which puts dims 2p, 2p+1 at floats fo, fo + 1. A split without
# keys holds m -inf, l 0, O 0 (written at entry), and split 0 always has keys, so every slot is read with no select.
@cute.jit
def _d1s_ol_merge_kvh(xs: Int32, mOut: cute.Tensor, gw: Int32, vs: Float32, b: Int32, row: Int32, rloc: Int32,
                      lane: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr, SPLITS: cutlass.Constexpr,
                      RPC: cutlass.Constexpr):
    zero = Float32(0.0)
    fo = ((lane & 2) << 4) + ((lane >> 2) << 2) + ((lane & 1) << 1)
    mv, lv, av, cv = [], [], [], []
    for s in cutlass.range_constexpr(SPLITS):
        base = xs + ((s * RPC + rloc) * _d1s_ol_CROW) * 4
        ml = _px_lds64(base + 64 * 4)  # m, l: one address for the whole warp
        ov = _px_lds64(base + 4 * fo)
        mv.append(_d1s_ol_bits_f32(ml[0]))
        lv.append(_d1s_ol_bits_f32(ml[1]))
        av.append(_d1s_ol_bits_f32(ov[0]))
        cv.append(_d1s_ol_bits_f32(ov[1]))
    mx = _d1s_cb_max_tree(mv)
    # Two interleaved chains per sum: FMA depth SPLITS / 2.
    ls2 = [zero, zero]
    a2 = [zero, zero]
    c2 = [zero, zero]
    for s in cutlass.range_constexpr(SPLITS):
        w = _d1s_cb_ex2(mv[s] - mx)
        ls2[s & 1] = cute.math.fma(w, lv[s], ls2[s & 1])
        a2[s & 1] = cute.math.fma(w, av[s], a2[s & 1])
        c2[s & 1] = cute.math.fma(w, cv[s], c2[s & 1])
    inv = vs * _d1s_cb_rcp(ls2[0] + ls2[1])
    o0 = _d1s_cb_round_bf16((a2[0] + a2[1]) * inv)
    o1 = _d1s_cb_round_bf16((c2[0] + c2[1]) * inv)
    ss = cute.math.fma(o1, o1, o0 * o0)
    for off in (16, 8, 4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _d1s_cb_rsqrt(cute.math.fma(ss, 1.0 / _d1s_ol_D, _d1s_ol_EPS))
    g0, g1 = _d1s_cb_bf16x2_f32(gw)
    y0 = (o0 * rstd) * _d1s_cb_sigmoid(g0)
    y1 = (o1 * rstd) * _d1s_cb_sigmoid(g1)
    _px_stg_b32(_px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _d1s_ol_D + 2 * lane) * 2, _px_pack_bf16x2(y0, y1))


_d1s_ol_WG_SLOT = 20 * 32 * 4  # bytes: 20 words per lane (O^T 16, m 2, l 2)


@dsl_user_op
def _d1s_ol_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _d1s_ol_movmatrix(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;", "=r,r"))


@dsl_user_op
def _d1s_ol_p2_f16x2(s0: Float32, s1: Float32, sl2: Float32, nm0: Float32, nm1: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (s0, s1, sl2, nm0, nm1)],
                         "{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $5;\n\t"
                         "ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}",
                         "=r,f,f,f,f,f"))


# Generic-proxy smem writes before later wgmma reads.
def _d1s_ol_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


# Not committed: the caller commits and waits.
def _d1s_ol_wg_qk(tiled_mma, acc, tCrK, tCrQ, hh, s):
    atom = cute.make_mma_atom(tiled_mma.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in range(2):
        cute.gemm(atom, acc, tCrK[None, None, 2 * hh + kq, s], tCrQ[None, None, 2 * hh + kq], acc)
        atom.set(warpgroup.Field.ACCUMULATE, True)


def _d1s_ol_wg_v_frags(vst, hh, w4, lane):
    g = lane >> 2
    t = lane & 3
    ch = 4 * hh + (g >> 1)
    rv = []
    for dk in (0, 1, 8, 9):
        key = 16 * w4 + 2 * t + dk
        rv.append(_px_lds64(vst + key * _d1s_ol_ROWB + ((ch ^ (key & 7)) << 4) + 8 * (g & 1)))
    a = [[None] * 4 for _ in range(4)]
    for q in range(2):
        for half in range(2):
            f0, f1 = _d1s_ad_e4m3x4_f16x2(_d1s_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x5140))
            f2, f3 = _d1s_ad_e4m3x4_f16x2(_d1s_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x7362))
            a[0][2 * q + half] = f0
            a[1][2 * q + half] = f1
            a[2][2 * q + half] = f2
            a[3][2 * q + half] = f3
    return a


@cute.jit
def _d1s_ol_wg_tile(tiled_mma: cute.TiledMma, acc: cute.Tensor, tCrK: cute.Tensor, tCrQ: cute.Tensor, stg: Int32,
                hh: Int32, vst: Int32, kt: Int32, c1: Int32, o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor,
                sl2: Float32, w4: Int32, lane: Int32):
    g = lane >> 2
    warpgroup.fence()
    _d1s_ol_wg_qk(tiled_mma, acc, tCrK, tCrQ, hh, stg)
    warpgroup.commit_group()
    a = _d1s_ol_wg_v_frags(vst, hh, w4, lane)  # converted while the wgmmas run
    warpgroup.wait_group(0)
    # At L = 1 a split's keys are all in the window: only c1 masks.
    k0 = kt + 16 * w4 + g
    for v1 in cutlass.range_constexpr(2):
        ok = Int32(k0 + 8 * v1 < c1)
        for v0 in cutlass.range_constexpr(2):
            acc[2 * v1 + v0] = _d1s_ad_keep_or_ninf(ok, acc[2 * v1 + v0])
    nm = []
    alpha = []
    for c in cutlass.range_constexpr(2):
        mx = _d1s_ad_fmax(acc[c], acc[2 + c])
        for off in (4, 8, 16):
            mx = _d1s_ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        m_old = wm[c]
        m_new = _d1s_ad_fmax(m_old, mx * sl2)
        m_use = _d1s_ad_finite_or_zero(m_new)
        alpha.append(_d1s_ad_ex2(m_old - m_use))
        wm[c] = m_new
        nm.append(Float32(0.0) - m_use)
    pk0 = _d1s_ol_p2_f16x2(acc[0], acc[1], sl2, nm[0], nm[1])
    pk1 = _d1s_ol_p2_f16x2(acc[2], acc[3], sl2, nm[0], nm[1])
    if _d1s_ad_any_below_one(_d1s_ad_fmin(alpha[0], alpha[1])) != 0:
        for e in cutlass.range_constexpr(16):
            o[e] = o[e] * alpha[e & 1]
        for c in cutlass.range_constexpr(2):
            wl[c] = wl[c] * alpha[c]
    b0 = _d1s_ol_movmatrix(pk0)
    b1 = _d1s_ol_movmatrix(pk1)
    for i in cutlass.range_constexpr(4):
        d = _d1s_ad_mma_f16(a[i], b0, b1, [o[4 * i + e] for e in range(4)])
        for e in cutlass.range_constexpr(4):
            o[4 * i + e] = d[e]
    d = _d1s_ad_mma_f16([Int32(_d1s_ol_ONES16)] * 4, b0, b1, [wl[0], wl[1], wl[0], wl[1]])
    wl[0] = d[0]
    wl[1] = d[1]


@cute.jit
def _d1s_ol_wg_pair(tiled_mma: cute.TiledMma, acc0: cute.Tensor, acc1: cute.Tensor, tCrK: cute.Tensor,
                tCrQ: cute.Tensor, stg: Int32, hh: Int32, vst: Int32, kt: Int32, c1: Int32, o: cute.Tensor,
                wl: cute.Tensor, wm: cute.Tensor, sl2: Float32, w4: Int32, lane: Int32, FIRST: cutlass.Constexpr):
    g = lane >> 2
    warpgroup.fence()
    _d1s_ol_wg_qk(tiled_mma, acc0, tCrK, tCrQ, hh, stg)
    _d1s_ol_wg_qk(tiled_mma, acc1, tCrK, tCrQ, hh, stg + 1)
    warpgroup.commit_group()
    a0 = _d1s_ol_wg_v_frags(vst, hh, w4, lane)
    a1 = _d1s_ol_wg_v_frags(vst + _d1s_ol_TILE, hh, w4, lane)
    warpgroup.wait_group(0)
    sv = [acc0[e] for e in range(4)] + [acc1[e] for e in range(4)]
    k0 = kt + 16 * w4 + g
    for s in cutlass.range_constexpr(2):
        for v1 in cutlass.range_constexpr(2):
            ok = Int32(k0 + 64 * s + 8 * v1 < c1)
            for v0 in cutlass.range_constexpr(2):
                sv[4 * s + 2 * v1 + v0] = _d1s_ad_keep_or_ninf(ok, sv[4 * s + 2 * v1 + v0])
    nm = []
    alpha = []
    for c in cutlass.range_constexpr(2):
        mx = _d1s_ad_fmax(_d1s_ad_fmax(sv[c], sv[2 + c]), _d1s_ad_fmax(sv[4 + c], sv[6 + c]))
        for off in (4, 8, 16):
            mx = _d1s_ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        if const_expr(FIRST):
            wm[c] = mx * sl2
            nm.append(Float32(0.0) - _d1s_ad_finite_or_zero(mx * sl2))
        else:
            m_old = wm[c]
            m_new = _d1s_ad_fmax(m_old, mx * sl2)
            m_use = _d1s_ad_finite_or_zero(m_new)
            alpha.append(_d1s_ad_ex2(m_old - m_use))
            wm[c] = m_new
            nm.append(Float32(0.0) - m_use)
    zero = Float32(0.0)
    d = [[zero] * 4 for _ in range(4)]
    dl = [zero] * 4
    if const_expr(not FIRST):
        if _d1s_ad_any_below_one(_d1s_ad_fmin(alpha[0], alpha[1])) != 0:
            for e in cutlass.range_constexpr(16):
                o[e] = o[e] * alpha[e & 1]
            for c in cutlass.range_constexpr(2):
                wl[c] = wl[c] * alpha[c]
        d = [[o[4 * i + e] for e in range(4)] for i in range(4)]
        dl = [wl[0], wl[1], wl[0], wl[1]]
    aa = [a0, a1]
    for s in cutlass.range_constexpr(2):
        b0 = _d1s_ol_movmatrix(_d1s_ol_p2_f16x2(sv[4 * s], sv[4 * s + 1], sl2, nm[0], nm[1]))
        b1 = _d1s_ol_movmatrix(_d1s_ol_p2_f16x2(sv[4 * s + 2], sv[4 * s + 3], sl2, nm[0], nm[1]))
        a = aa[s]
        for i in cutlass.range_constexpr(4):
            d[i] = _d1s_ad_mma_f16(a[i], b0, b1, d[i])
        dl = _d1s_ad_mma_f16([Int32(_d1s_ol_ONES16)] * 4, b0, b1, dl)
    for i in cutlass.range_constexpr(4):
        for e in cutlass.range_constexpr(4):
            o[4 * i + e] = d[i][e]
    wl[0] = dl[0]
    wl[1] = dl[1]


# 20-word lane stride: no bank conflicts.
@cute.jit
def _d1s_ol_wg_hand_over(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xo: Int32):
    for j in cutlass.range_constexpr(4):
        _d1s_ad_sts_v4_f32(xo + 16 * j, o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3])
    _d1s_ad_sts_v4_f32(xo + 64, wm[0], wm[1], wl[0], wl[1])


@cute.jit
def _d1s_ol_wg_take_over(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xh: Int32):
    w = [[_d1s_ol_bits_f32(x) for j in range(5) for x in _px_lds128(xh + s * _d1s_ol_WG_SLOT + 16 * j)] for s in range(3)]
    for c in cutlass.range_constexpr(2):
        ms = [w[s][16 + c] for s in range(3)]
        m_all = _d1s_ad_fmax(_d1s_ad_fmax(wm[c], ms[0]), _d1s_ad_fmax(ms[1], ms[2]))
        m_use = _d1s_ad_finite_or_zero(m_all)
        a0 = _d1s_ad_ex2(wm[c] - m_use)
        a = [_d1s_ad_ex2(ms[s] - m_use) for s in range(3)]
        for i in cutlass.range_constexpr(8):
            e = 2 * i + c
            acc = o[e] * a0
            for s in cutlass.range_constexpr(3):
                acc = acc + w[s][e] * a[s]
            o[e] = acc
        lacc = wl[c] * a0
        for s in cutlass.range_constexpr(3):
            lacc = lacc + w[s][18 + c] * a[s]
        wl[c] = lacc
        wm[c] = m_all


# PERM slot order: each st.async writes 128 contiguous bytes per row.
@cute.jit
def _d1s_ol_wg_put_cluster(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xs: Int32, cmb: Int32, split: Int32,
                       hh: Int32, lane: Int32, RPC: cutlass.Constexpr):
    g = lane >> 2
    t = lane & 3
    for c in cutlass.range_constexpr(2):
        row = hh * _d1s_ol_G + 2 * t + c
        slot = xs + ((split * RPC + row % RPC) * _d1s_ol_CROW) * 4
        rank = row // RPC
        dst = _d1s_ol_mapa(slot + 16 * g, rank)
        rmb = _d1s_ol_mapa(cmb, rank)
        _d1s_ol_sta_v4(dst, rmb, o[c], o[4 + c], o[8 + c], o[12 + c])
        _d1s_ol_sta_v4(dst + 128, rmb, o[2 + c], o[6 + c], o[10 + c], o[14 + c])
        if g == 0:
            _d1s_ol_sta_v2(_d1s_ol_mapa(slot + 64 * 4, rank), rmb, wm[c], wl[c])


def _d1s_ol_hosts(L, HQ, SPLITS):
    rows = L * HQ
    nh = 1
    while nh * 2 <= min(SPLITS, rows) and rows % (nh * 2) == 0:
        nh *= 2
    rpc = rows // nh
    assert rpc <= 16 and 16 % rpc == 0, (L, HQ, SPLITS)
    return nh, 16 // rpc


def _d1s_ol_merge_kind(L, HQ, SPLITS):
    last_bytes = SPLITS * L * HQ * (_d1s_ol_D * 4 + 8)
    return _d1s_ol_LAST if last_bytes <= _d1s_ol_LAST_MAX_BYTES and L * HQ == 16 else _d1s_ol_HOST


@cute.kernel
def _d1s_ol_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, tiled_mma: cute.TiledMma, sK_layout: cute.ComposedLayout,
               sQ_layout: cute.ComposedLayout, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               NWG: cutlass.Constexpr, NS: cutlass.Constexpr, NRW: cutlass.Constexpr,
               WG1: cutlass.Constexpr, KVH: cutlass.Constexpr):
    RING = NS > 0
    NT = (CHUNK + _d1s_ol_TK - 1) // _d1s_ol_TK
    NSTG = NS if const_expr(RING) else NT
    NTH = _d1s_ol_THREADS * NWG
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    M = L * _d1s_ol_G
    W = (2 * HQ + 2 * HKV) * _d1s_ol_D
    ROPE = WINDOW > 0
    LAST = MERGE == _d1s_ol_LAST
    CLU = MERGE == _d1s_ol_CLUSTER
    RPC = (L * HQ) // SPLITS
    NH, SL = _d1s_ol_hosts(L, HQ, SPLITS)
    tid, _, _ = cute.arch.thread_idx()
    split, b, _ = cute.arch.block_idx()
    nsplit, nb, _ = cute.arch.grid_dim()
    hk = Int32(0)
    if const_expr(KVH):
        # One cluster per kv head: blockIdx.y is the head, batch 1.
        hk = b
        b = Int32(0)
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    t128 = tid
    grp = Int32(0)
    if const_expr(NWG > 1):
        t128 = tid & (_d1s_ol_THREADS - 1)
        grp = warp >> 2
    h = warp & 1
    if const_expr(KVH):
        h = hk
    kvh_head = grp
    if const_expr(KVH):
        kvh_head = hk
    sub = (warp >> 1) & 1
    width = mPT.shape[1]
    qkv = _px_addr(mQKV)

    smem = cutlass.memory.SmemAllocator()
    ring_p = smem.allocate_array(Uint8, num_elems=NSTG * 2 * _d1s_ol_TILE, byte_alignment=1024 if WG1 else 128)
    ring = ring_p.toint()
    SST = _d1s_ol_TILE if const_expr(WG1) else 2 * _d1s_ol_TILE
    VOFF = NSTG * _d1s_ol_TILE
    mbar = smem.allocate_array(Int64, num_elems=NSTG, byte_alignment=8).toint()
    srows = smem.allocate_array(Int32, num_elems=NT * _d1s_ol_TK, byte_alignment=16).toint()
    red = smem.allocate_array(Float32, num_elems=_d1s_ol_red_floats(MERGE, SL), byte_alignment=16).toint()
    flag = smem.allocate_array(Int32, num_elems=4, byte_alignment=16).toint()
    xo = ring
    NXS = 2 * NWG - 1
    xo = smem.allocate_array(Float32, num_elems=2 * 3 * _d1s_ol_WG_SLOT // 4, byte_alignment=16).toint()
    qsm = flag
    q_p = ring_p
    q_p = smem.allocate_array(Uint8, num_elems=_d1s_ol_G * _d1s_ol_ROWB, byte_alignment=1024)  # e4m3, 128-byte swizzle
    qsm = q_p.toint()
    nrow = flag
    xs = flag
    cmb = flag
    if const_expr(CLU):
        # One slot per (split, row) merged here, its bytes counted on cmb.
        xs = smem.allocate_array(Float32, num_elems=SPLITS * RPC * _d1s_ol_CROW, byte_alignment=16).toint()
        cmb = smem.allocate_array(Int64, num_elems=1, byte_alignment=8).toint()

    TRACE = PLANT in ("trace", "tracenc")
    NOCOMP = PLANT == "tracenc"
    ts = []
    tsm = flag
    n = _d1s_ol_ldg_i32(_px_addr(mLen) + Int64(b) * 4)
    qown = Int32(1)
    pown = Int32(1)
    if const_expr(L == 1):
        qown = Int32(warp < 2)
        if const_expr(KVH):
            qown = Int32(warp == 0)
        pown = qown | Int32(warp == NRW)
    qw = []
    qpos = []
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            j = 0 if const_expr(L == 1) else 2 * (2 * sub + i) + r
            src = qkv + ((Int64(b * L + j) * W + (h * _d1s_ol_G + g) * _d1s_ol_D + 4 * t) * 2)
            words = []
            for m in cutlass.range_constexpr(4):
                a, c = _d1s_ol_ldg_v2_if(src + 32 * m, qown)
                words += [a, c]
            qw.append(words)
            if const_expr(ROPE):
                qpos.append(_d1s_ol_ldg_i64_if(_px_addr(mPos) + Int64(b * L + j) * 8, pown))
    NR = 1 if const_expr(L == 1) else 2
    nown = Int32(1)
    if const_expr(L == 1):
        nown = Int32(warp == NRW)
    nw, nloc = [], []
    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        nw.append(_d1s_ol_ldg_v4_if(qkv + (Int64(b * L + j) * W + HQ * _d1s_ol_D + lane * 8) * 2, nown))
        nloc.append(_d1s_ol_ldg_i64_if(_px_addr(mLoc) + Int64(b * L + j) * 8, nown))
    ks = _d1s_pp_ldg_f32(_px_addr(mKs))
    vs = _d1s_pp_ldg_f32(_px_addr(mVs))
    row0 = Int32(0)
    is_host = Int32(1)
    row0 = split * RPC  # warp w < RPC merges row row0 + w
    merger = Int32(1)
    if const_expr(KVH):
        # Cluster hk merges its head's G rows, one per CTA of the first G.
        row0 = hk * _d1s_ol_G + cutlass.min(split, Int32(_d1s_ol_G - 1))
        merger = Int32(split < _d1s_ol_G)
    mrow = row0 + cutlass.min(warp, Int32(RPC - 1))
    PERM = CLU and WG1 > 0
    gate = qkv + (Int64(b * L + mrow // HQ) * W + (HQ + 2 * HKV) * _d1s_ol_D + (mrow % HQ) * _d1s_ol_D
                  + (8 if const_expr(PERM) else 4) * (t128 & 7)) * 2
    gown = is_host & Int32(tid < _d1s_ol_THREADS)
    if const_expr(CLU):
        gown = Int32(warp < RPC) & merger
    g01 = [Int32(0), Int32(0)]
    g23 = [Int32(0), Int32(0)]
    gw = Int32(0)
    if const_expr(KVH):
        # The transposed merge's lane p gates dims 2p and 2p+1: one word.
        gw = _d1s_ol_ldg_i32_or(qkv + (Int64(b * L + mrow // HQ) * W + (HQ + 2 * HKV) * _d1s_ol_D
                                       + (mrow % HQ) * _d1s_ol_D + 2 * lane) * 2, gown, Int32(0))
    else:
        g01 = _d1s_ol_ldg_v2_if(gate, gown)
        g23 = _d1s_ol_ldg_v2_if(gate + (8 if const_expr(PERM) else 64), gown)
    pt_base = _px_addr(mPT) + Int64(b) * Int64(width) * 4
    kq = t128 >> 3
    NPT = (NT * _d1s_ol_TK + NTH - 1) // NTH
    chunk = Int32(CHUNK)
    slice_ = []
    if const_expr(ROPE and PREFETCH):
        # Sliding: the slice starts at the window, which needs n, so warm this CTA's share of the row in L2.
        if tid == 0:
            pf_n = nsplit
            pf_i = split
            if const_expr(KVH):
                pf_n = nsplit * HKV
                pf_i = split + nsplit * hk
            share = ((width * 4 + pf_n - 1) // pf_n + 15) // 16 * 16
            first = cutlass.min(pf_i * share, width * 4)
            last = cutlass.min(first + share, width * 4)
            a0 = (Int64(b) * Int64(width) * 4 + Int64(first)) // 16 * 16
            a1 = (Int64(b) * Int64(width) * 4 + Int64(last)) // 16 * 16
            if a1 > a0:
                _d1s_ol_prefetch_l2(_px_addr(mPT) + a0, Int32(a1 - a0))
    if tid == 0:
        for i in cutlass.range_constexpr(NSTG):
            _px_mbar_init(mbar + i * 8, Int32(_d1s_ol_THREADS))
        if const_expr(CLU):
            _px_mbar_init(cmb, Int32(1))
        cute.arch.mbarrier_init_fence()  # init visible to the CTA and cluster peers
    if const_expr(CLU):
        _d1s_ol_cluster_arrive_relaxed()
    if const_expr(ROPE):
        cute.arch.barrier()  # mbarrier inits before any arrive; no load waits here

    seq = n - L
    lo0 = Int32(0)
    if const_expr(ROPE):
        lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * chunk
    c1 = cutlass.min(n, c0 + chunk)
    ns = (n - lo0 + chunk - 1) // chunk  # coverage keeps it <= SPLITS
    ntiles = (cutlass.max(c1 - c0, Int32(0)) + _d1s_ol_TK - 1) // _d1s_ol_TK
    if const_expr(CLU and KVH):
        if merger != 0:
            # Slots of splits without keys: m -inf, l 0, O 0, so the merge reads every slot with no select. Those
            # splits never put, so no remote write races these stores; the prep barrier orders them before the merge.
            NCH = _d1s_ol_CROW // 4  # 16-byte chunks per slot
            for r in cutlass.range_constexpr((SPLITS * NCH + _d1s_ol_THREADS - 1) // _d1s_ol_THREADS):
                i = t128 + r * _d1s_ol_THREADS
                sd = i // NCH
                cq = i - sd * NCH
                if Int32(i < SPLITS * NCH) & Int32(sd >= ns):
                    _d1s_ad_sts_v4_f32(xs + sd * (_d1s_ol_CROW * 4) + cq * 16,
                                       cutlass.select_(cq == 16, Float32(_d1s_ol_NEG_INF), Float32(0.0)),
                                       Float32(0.0), Float32(0.0), Float32(0.0))
    if const_expr(CLU):
        if Int32(tid == 0) & merger:
            _d1s_ol_mbar_expect_tx(cmb, ns * RPC * _d1s_ol_CBYTES)  # each split with keys sends its RPC rows here

    NIG = 1 if const_expr(WG1 and RING) else NWG
    NK0 = (NSTG + NIG - 1) // NIG
    ig = cutlass.min(grp, Int32(NIG - 1))
    issuer = Int32(grp < NIG)
    pts = []
    NPI = 2 if const_expr(KVH) else 4
    RPP = 32 if const_expr(KVH) else 16
    kqi = (t128 >> 2) if const_expr(KVH) else kq
    for k in cutlass.range_constexpr(NK0):
        tt = ig + k * NIG
        for i in cutlass.range_constexpr(NPI):
            key = c0 + (tt * _d1s_ol_TK + RPP * i) + kqi
            pts.append(_d1s_ol_ldg_i32_or(pt_base + Int64(key // P) * 4, Int32(key < c1), Int32(-1)))

    kc = _px_addr(mK)
    vc = _px_addr(mV)
    lim = cutlass.min(seq, c1)
    limn = cutlass.min(n, c1)
    for k in cutlass.range_constexpr(NK0):
        tt = ig + k * NIG
        if (tt < ntiles) & (issuer != 0):
            rows = []
            for i in cutlass.range_constexpr(NPI):
                key = c0 + (tt * _d1s_ol_TK + RPP * i) + kqi
                v = pts[k * NPI + i]
                rows.append(_d1s_ad_sel_i32(Int32(key < lim), v,
                                        _d1s_ad_sel_i32(Int32(key < limn), Int32(_d1s_ol_NEW), Int32(-1))))
            if const_expr(KVH):
                _d1s_ol_issue_tile_half(tt, ring, mbar, kc, vc, rows, t128, hk, SST, VOFF)
            else:
                _d1s_ol_issue_tile_rt(tt, ring, mbar, kc, vc, rows, t128, SST, VOFF)

    qa = cute.make_rmem_tensor((MT * 16,), Int32)
    sn = [Float32(0.0)] * (MT * R)
    cs = [Float32(0.0)] * (MT * R)
    if const_expr(ROPE):
        inv_freq = _d1s_pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _d1s_ol_D)))
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            if const_expr(ROPE):
                sn[i * R + r], cs[i * R + r] = _d1s_pp_sincos(_d1s_pp_mul(_d1s_pp_f32_s64(qpos[i * R + r]), inv_freq))
    if qown != 0:
        y = _d1s_ol_query_y(qw[0], sn[0], cs[0], t, ROPE)
        for m in cutlass.range_constexpr(4):
            _px_sts32(qsm + g * _d1s_ol_ROWB + (((4 * h + m) ^ g) << 4) + 4 * t,
                      _d1s_ol_e4m3x4(y[4 * m], y[4 * m + 1], y[4 * m + 2], y[4 * m + 3]))
        _d1s_ol_fence_proxy_async()
    if const_expr(R == 1):
        for m in cutlass.range_constexpr(4):
            qa[m * 4 + 1] = Int32(0)
            qa[m * 4 + 3] = Int32(0)

    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        p = seq + j
        take = Int32(warp == NRW) & Int32(p >= c0) & Int32(p < c1)
        sn_u = sn[0]
        cs_u = cs[0]
        if take != 0:
            kk = p - c0
            slot = ring + (kk >> 6) * SST + (kk & 63) * _d1s_ol_ROWB
            row = nloc[u] * (HKV * _d1s_ol_D)
            _d1s_ol_new_row(nw[u], sn_u, cs_u, ks, vs, _px_addr(mK) + row, _px_addr(mV) + row, slot, kk & 7, lane,
                        ROPE, VOFF, hk if const_expr(KVH) else Int32(-1))
            if const_expr(WG1):
                _d1s_ol_fence_proxy_async()  # the K row's st.shared before the groups' wgmma reads

    sl2 = scale_log2 * ks
    cute.arch.barrier()  # new rows in their tiles, query fragments in qsm

    o = cute.make_rmem_tensor((MT * 8 * R * 2,), Float32)
    ol = cute.make_rmem_tensor((MT * R,), Float32)
    mrun = cute.make_rmem_tensor((MT * R,), Float32)
    for k in cutlass.range_constexpr(MT * 8 * R * 2):
        o[k] = Float32(0.0)
    for k in cutlass.range_constexpr(MT * R):
        ol[k] = Float32(0.0)
        mrun[k] = Float32(_d1s_ol_NEG_INF)
    wo = cute.make_rmem_tensor((16,), Float32)
    wl = cute.make_rmem_tensor((2,), Float32)
    wm = cute.make_rmem_tensor((2,), Float32)
    w4 = warp & 3
    # Both groups compute every tile, group grp on kv head grp.
    for k in cutlass.range_constexpr(16):
        wo[k] = Float32(0.0)
    for c in cutlass.range_constexpr(2):
        wl[c] = Float32(0.0)
        wm[c] = Float32(_d1s_ol_NEG_INF)
    sK = cute.make_tensor(cute.recast_ptr(ring_p, sK_layout.inner, dtype=_d1s_ol_FP8), sK_layout.outer)
    sQ = cute.make_tensor(cute.recast_ptr(q_p, sQ_layout.inner, dtype=_d1s_ol_FP8), sQ_layout.outer)
    thr = tiled_mma.get_slice(t128)
    tCrK = thr.make_fragment_A(thr.partition_A(sK))
    tCrQ = thr.make_fragment_B(thr.partition_B(sQ))
    acc = cute.make_rmem_tensor(thr.partition_shape_C((_d1s_ol_TK, _d1s_ol_G)), Float32)
    stg = Int32(0)
    par = Int32(0)
    it0 = Int32(0)
    if const_expr(WG1 == 2):
        acc1 = cute.make_rmem_tensor(thr.partition_shape_C((_d1s_ol_TK, _d1s_ol_G)), Float32)
        npr = ntiles >> 1
        if npr > 0:
            _px_mbar_wait(mbar, Int32(0))
            _px_mbar_wait(mbar + 8, Int32(0))
            if const_expr(not NOCOMP):
                _d1s_ol_wg_pair(tiled_mma, acc, acc1, tCrK, tCrQ, Int32(0), kvh_head, ring + VOFF, c0, c1, wo, wl, wm,
                            sl2, w4, lane, True)
            stg = Int32(2 % NSTG)
            par = Int32(2 // NSTG)
        for ip in cutlass.range(cutlass.max(npr - 1, Int32(0)), unroll=1):
            it = 2 * ip + 2
            _px_mbar_wait(mbar + stg * 8, par)
            _px_mbar_wait(mbar + (stg + 1) * 8, par)
            if const_expr(not NOCOMP):
                _d1s_ol_wg_pair(tiled_mma, acc, acc1, tCrK, tCrQ, stg, kvh_head, ring + VOFF + stg * SST,
                            c0 + it * _d1s_ol_TK, c1, wo, wl, wm, sl2, w4, lane, False)
            stg = stg + 2
            if stg >= NSTG:
                stg = stg - NSTG
                par = par ^ 1
        it0 = 2 * npr
    for j in cutlass.range(ntiles - it0, unroll=1):
        it = it0 + j
        _px_mbar_wait(mbar + stg * 8, par)
        if const_expr(not NOCOMP):
            _d1s_ol_wg_tile(tiled_mma, acc, tCrK, tCrQ, stg, kvh_head, ring + VOFF + stg * SST, c0 + it * _d1s_ol_TK, c1,
                        wo, wl, wm, sl2, w4, lane)
        stg = stg + 1
        if stg >= NSTG:
            stg = stg - NSTG
            par = par ^ 1


    prow = ((b * HKV + h) * SPLITS + split) * M
    # Per-group named barrier: neither group waits for the other.
    xh = xo + grp * (3 * _d1s_ol_WG_SLOT) + lane * 80
    if w4 != 0:
        _d1s_ol_wg_hand_over(wo, wl, wm, xh + (w4 - 1) * _d1s_ol_WG_SLOT)
        cute.arch.barrier_arrive(barrier_id=2 + grp, number_of_threads=_d1s_ol_THREADS)
    else:
        cute.arch.barrier(barrier_id=2 + grp, number_of_threads=_d1s_ol_THREADS)
    _d1s_ol_cluster_wait()  # peers started (they arrive at entry): smem writable
    if ntiles > 0:
        if w4 == 0:
            _d1s_ol_wg_take_over(wo, wl, wm, xh)
            _d1s_ol_wg_put_cluster(wo, wl, wm, xs, cmb, split, Int32(0) if const_expr(KVH) else grp, lane, RPC)

    ctr = _px_addr(mCtr)
    # Wait for all bytes first: no peer may still write this CTA's smem when it exits.
    if Int32(warp < RPC) & merger:
        if const_expr(PLANT != "nowait"):
            _d1s_ol_mbar_wait_cluster(cmb, Int32(0))
    if Int32(warp < RPC) & merger:
        if const_expr(KVH):
            _d1s_ol_merge_kvh(xs, mOut, gw, vs, b, row0 + warp, warp, lane, L, HQ, SPLITS, RPC)
        else:
            _d1s_ol_merge_cluster(xs, mOut, g01, g23, vs, b, row0 + warp, warp, ns, lane, L, HQ, SPLITS, RPC, PERM)
        if const_expr(PLANT == "nowait"):
            _d1s_ol_mbar_wait_cluster(cmb, Int32(0))


def _d1s_ol_red_floats(MERGE, SL):
    return _d1s_ol_RED_FLOATS


def _d1s_ol_smem_bytes(L, CHUNK, NWG=1, MERGE=None, SPLITS=1, NS=0, WG1=0):
    nt = (CHUNK + _d1s_ol_TK - 1) // _d1s_ol_TK
    stages = NS or nt
    xo = 2 * 3 * _d1s_ol_WG_SLOT + 2 * 1024
    sl = 0
    return (stages * 2 * _d1s_ol_TILE + stages * 8 + nt * _d1s_ol_TK * 4 + 2 * _d1s_ol_ROWB + _d1s_ol_red_floats(MERGE, sl) * 4 + 16
            + (xo) + 16 * len(_d1s_ol_TRACE_POINTS)
            + (L * 16 * _d1s_ol_CROW * 4 + 8) + 512 + (1024))


@cute.jit
def _d1s_ol_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, stream, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               NWG: cutlass.Constexpr, NS: cutlass.Constexpr, NRW: cutlass.Constexpr,
               WG1: cutlass.Constexpr, KVH: cutlass.Constexpr):
    cluster = {"cluster": [SPLITS, 1, 1]}
    K = cute.nvgpu.OperandMajorMode.K
    tiled_mma = sm90_utils.make_trivial_tiled_mma(_d1s_ol_FP8, _d1s_ol_FP8, K, K, Float32, (1, 1, 1), (_d1s_ol_TK, _d1s_ol_G))
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _d1s_ol_FP8),
                                   (_d1s_ol_TK, _d1s_ol_ROWB, NS or (CHUNK + _d1s_ol_TK - 1) // _d1s_ol_TK), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _d1s_ol_FP8), (_d1s_ol_G, _d1s_ol_ROWB), (0, 1))
    _d1s_ol_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mO, mM, mL, mCtr, mOut, scale_log2, theta, tiled_mma,
               sK_layout, sQ_layout, L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW,
               WG1, KVH).launch(
        grid=(SPLITS, HKV if const_expr(KVH) else mLen.shape[0], 1), block=(_d1s_ol_THREADS * NWG, 1, 1),
        smem=_d1s_ol_smem_bytes(L, CHUNK, NWG, MERGE, SPLITS, NS, WG1), stream=stream, **cluster,
        min_blocks_per_mp=_d1s_ol_OCCUPANCY, preferred_smem_carveout=100)


_d1s_ol_compiled = {}
_d1s_ol_slots = {}
_d1s_ol_COUNTERS = None


def _d1s_ol_counters():
    global _d1s_ol_COUNTERS
    if _d1s_ol_COUNTERS is None:
        _d1s_ol_COUNTERS = torch.zeros(_d1s_ol_NUM_COUNTERS, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _d1s_ol_COUNTERS


def _d1s_ol_slot(key):
    if key not in _d1s_ol_slots:
        _d1s_ol_slots[key] = len(_d1s_ol_slots) * _d1s_ol_SLOTS_PER_INSTANCE
        assert _d1s_ol_slots[key] + _d1s_ol_SLOTS_PER_INSTANCE <= _d1s_ol_NUM_COUNTERS
    return _d1s_ol_slots[key]


def _d1s_ol_fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


# WG1 2: a ring's NS is even, so a tile pair never wraps.
def _d1s_ol_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE=None, PREFETCH=1, PLANT=None, NWG=1, NS=0, NRW=0, WG1=0,
                KVH=0):
    MERGE = MERGE or _d1s_ol_merge_kind(L, HQ, SPLITS)
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW, WG1, KVH)
    if key not in _d1s_ol_compiled:
        assert L in (1, 8) and HKV == 2 and HQ == _d1s_ol_G * HKV and WINDOW in (0, 2048) and P >= 1, key
        assert MERGE in (_d1s_ol_LAST, _d1s_ol_HOST, _d1s_ol_CLUSTER) and PLANT in _d1s_ol_PLANTS and PREFETCH in (0, 1), key
        assert 0 <= NRW < 4 and (L == 1 or NRW == 0), key
        assert WG1 == 0 or (L == 1 and (NWG == 2 or KVH) and MERGE in (_d1s_ol_HOST, _d1s_ol_CLUSTER)), key
        # KVH: batch 1, one 128-thread CTA per (split, kv head), one cluster per kv head, a pair per CTA.
        assert not KVH or (L == 1 and NWG == 1 and WG1 == 2 and MERGE == _d1s_ol_CLUSTER and SPLITS == 16
                           and CHUNK == 2 * _d1s_ol_TK and NRW < 4), key
        assert WG1 in (0, 1, 2) and (WG1 != 2 or NS % 2 == 0), key
        assert MERGE == _d1s_ol_HOST or L * HQ == 16, "the last arriver and the cluster merge one 16-row pass"
        # <= 16 CTAs per cluster, non-portable above 8.
        assert MERGE != _d1s_ol_CLUSTER or (L == 1 and SPLITS in (4, 8, 16)), key
        # All CTAs must be co-resident, since merges wait on peers; this checks batch 1 only.
        assert NWG in (1, 2, 4) and (NWG == 1 or L == 1), key
        # NWG divides NS: a stage holds one group's tiles. NS >= 2 NWG: a barrier orders a parked row's copy.
        assert NS == 0 or (WINDOW == 0 and L == 1 and NS % NWG == 0 and 2 * NWG <= NS < (CHUNK + 63) // 64), key
        smem = _d1s_ol_smem_bytes(L, CHUNK, NWG, MERGE, SPLITS, NS, WG1)
        assert SPLITS <= _d1s_ol_SM * _d1s_ol_OCCUPANCY, (key, "the grid must fit in one wave")
        assert _d1s_ol_OCCUPANCY * (smem + _d1s_ol_SMEM_PER_CTA_FIXED) <= _d1s_ol_SMEM_PER_SM, (key, smem)
        # 512 threads leave 128 registers each.
        assert _d1s_ol_OCCUPANCY * _d1s_ol_THREADS * NWG * 128 <= _d1s_ol_REGS_PER_SM
        M, D = L * _d1s_ol_G, _d1s_ol_D
        tokens, rows, batch, width, nctr = (cute.sym_int() for _ in range(5))
        W = (2 * HQ + 2 * HKV) * D
        part = (batch, HKV, SPLITS, M, D)
        _d1s_ol_compiled[key] = cute.compile(
            _d1s_ol_launch,
            _d1s_ol_fake(BFloat16, (tokens, W), (W, 1)),
            _d1s_ol_fake(Int64, (tokens,), (1,)),
            _d1s_ol_fake(Int64, (tokens,), (1,)),
            _d1s_ol_fake(Int32, (batch,), (1,)),
            _d1s_ol_fake(Int32, (batch, width), (width, 1)),
            _d1s_ol_fake(Float32, (1,), (1,)),
            _d1s_ol_fake(Float32, (1,), (1,)),
            _d1s_ol_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d1s_ol_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d1s_ol_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _d1s_ol_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _d1s_ol_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _d1s_ol_fake(Int32, (nctr,), (1,), align=4),
            _d1s_ol_fake(BFloat16, (batch, L, HQ * D), (L * HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW, WG1, KVH,
            options="--enable-tvm-ffi")
        _d1s_ol_slot(key)
    return _d1s_ol_compiled[key], key


_d1s_ol_LOG2E = math.log2(math.e)
_d1s_ol_HEADS = (16, 2, 64)
# Sliding: 16 x 128 keys cover the 2048 window. Full: 126 splits x 21 tiles x 64 keys = 169344 keys.
_d1s_ol_CELLS = {
    (1, 2048): (16, 128, _d1s_ol_CLUSTER, 1, 0, dict(NRW=2, WG1=2, KVH=1)),
}


def _d1s_ol_step(data, inst, part_o, part_m, part_l, out, ctr=None):
    fn, key = inst
    cfg = data["config"]
    hq, hkv, d = _d1s_ol_HEADS
    tokens = cfg["batch"] * cfg["q_len"]
    if ctr is None:
        assert key[9] not in ("trace", "tracenc"), "a trace launch writes stamps past its counters: pass its own ctr"
        base = _d1s_ol_slot(key)
        ctr = _d1s_ol_counters()[base:base + _d1s_ol_SLOTS_PER_INSTANCE]
    fn(data["qkv"].contiguous().view(tokens, -1), data["positions"], data["cache_loc"], data["cache_seqlens"], data["page_table"],
       data["k_scale"].view(1), data["v_scale"].view(1), data["k_cache"].view(torch.uint8).view(-1, hkv * d),
       data["v_cache"].view(torch.uint8).view(-1, hkv * d), part_o, part_m, part_l, ctr, out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _d1s_ol_LOG2E, float(cfg["rope_theta"]))
    return out


def _d1s_ol_buffers(data, splits):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = _d1s_ol_HEADS
    dev = data["qkv"].device
    part_o = torch.empty((batch, hkv, splits, length * hq // hkv, d), dtype=torch.float32, device=dev)
    part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    return part_o, part_m, part_l, out


def _d1s_ol_covers(data, key):
    L, window, page, _, _, splits, chunk = key[:7]
    cfg = data["config"]
    span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == _d1s_ol_HEADS and cfg["page_size"] == page
            and cfg["q_len"] == L and cfg["window"] == window and bool(cfg["rope_theta"]) == bool(window)
            and splits * chunk >= span and cfg["batch"] * splits <= _d1s_ol_SM * _d1s_ol_OCCUPANCY
            and cfg["batch"] <= _d1s_ol_SLOTS_PER_INSTANCE)


def _d1s_ol_build():
    table = {}
    for (L, window), (splits, chunk, merge, nwg, ns, *extra) in _d1s_ol_CELLS.items():
        table[(L, window)] = _d1s_ol_get(L, window, 1, *_d1s_ol_HEADS[:2], splits, chunk, merge, NWG=nwg, NS=ns,
                                     **(extra[0]))
    return table


_d1s_ol_TABLE = _d1s_ol_build()
if torch.cuda.is_available():
    _d1s_ol_counters()


def _d1s_ol_plan(data):
    cfg = data["config"]
    inst = _d1s_ol_TABLE.get((cfg["q_len"], cfg["window"])) if cfg["batch"] == 1 else None
    if inst is None or not _d1s_ol_covers(data, inst[1]):
        return _fb_attention(data)
    return _d1s_ol_step(data, inst, *_d1s_ol_buffers(data, inst[1][5]))


_d1s_ce_HEADS = (16, 2, 64)


def _d1s_ce_ol(L, window, cfg, width):
    assert cfg["batch"] == 1 and (L, window) in _d1s_ol_TABLE, ("no one-launch instance", L, window, cfg["batch"])
    return _d1s_ol_plan


_d1s_ROW = (1, 2048, 1, 80001)


def _d1s_build():
    q_len, window, batch, width = _d1s_ROW
    hq, hkv, d = _d1s_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _d1s_ce_ol(q_len, window, cfg, width)


_d1s_PLAN = _d1s_build()

# ==== module cell_d1f (e023971a8999) ====

# prefix: _d1f_
"""Scored cell d1f (q_len 1, full, batch 1): its own copy of v19's ol path, from work/w14/gen_cells.py. _d1f_xx_name
is v19's _xx_name in work/v19src (pp prep.py, ad attn_decode.py, cb combine.py, ol onelaunch.py, ce cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup
import math
import cutlass.utils


@dsl_user_op
def _d1f_pp_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.nc.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _d1f_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


def _d1f_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_d1f_pp_mul = _d1f_pp_binop("mul")
_d1f_pp_add = _d1f_pp_binop("add")


@dsl_user_op
def _d1f_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _d1f_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d1f_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _d1f_ad_sts32_if(addr: Int32, v: Int32, ok: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int32), _px_ir(ok, Int32)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t@p st.shared.b32 [$0], $1;\n\t}", "r,r,r",
            side_effects=True)


@dsl_user_op
def _d1f_ad_stg_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", side_effects=True)


@dsl_user_op
def _d1f_ad_sts_v4_f32(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f", side_effects=True)


@dsl_user_op
def _d1f_ad_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _d1f_ad_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _d1f_ad_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d1f_ad_fmin(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "min.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d1f_ad_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d1f_ad_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _d1f_ad_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _d1f_ad_e4m3x4_f16x2(x: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(x, Int32)],
                 "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.rn.f16x2.e4m3x2 $0, l;\n\t"
                 "cvt.rn.f16x2.e4m3x2 $1, h;\n\t}", "=r,=r,r")
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _d1f_ad_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _d1f_ad_mma_f16(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4),
                 [_px_ir(v, Int32) for v in a] + [_px_ir(b0, Int32), _px_ir(b1, Int32)] + [_px_ir(v, Float32) for v in c],
                 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
                 "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _px_unpack(st, Float32, 4)


@cute.jit
def _d1f_ad_store_ml(mM: cute.Tensor, mL: cute.Tensor, row: Int32, m: Float32, l: Float32):
    _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, m)
    _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, l)


@dsl_user_op
def _d1f_cb_ldcg_v4_if(addr: Int64, take: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64), _px_ir(take, Int32)],
                 "{\n\t.reg .pred q;\n\tsetp.ne.b32 q, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@q ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}",
                 "=f,=f,=f,=f,l,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _d1f_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d1f_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d1f_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _d1f_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _d1f_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _d1f_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


_d1f_ol_SM = 132
_d1f_ol_D = 64
_d1f_ol_G = 8
_d1f_ol_TK = 64
_d1f_ol_ROWB = 128
_d1f_ol_TILE = _d1f_ol_TK * _d1f_ol_ROWB
_d1f_ol_THREADS = 128
_d1f_ol_FP8 = cutlass.Float8E4M3FN
_d1f_ol_ONES16 = 0x3C003C00  # f16x2 (1.0, 1.0)
_d1f_ol_EPS = 1e-5
_d1f_ol_NEG_INF = float("-inf")
_d1f_ol_NEW = -2  # this step's key, written by its CTA
_d1f_ol_LAST = "last"
_d1f_ol_HOST = "host"
_d1f_ol_CLUSTER = "cluster"


_d1f_ol_SPIN_LIMIT = 1 << 22  # polls before the spin traps instead of hanging the GPU
_d1f_ol_OCCUPANCY = 1
_d1f_ol_SMEM_PER_SM = 228 * 1024
_d1f_ol_SMEM_PER_CTA_FIXED = 2048
_d1f_ol_REGS_PER_SM = 65536
_d1f_ol_RED_FLOATS_ROWS = 4 + 4 * 96  # 16 B header, then 96 floats per warp: 12 per lane dg


_d1f_ol_SLOTS_PER_INSTANCE = 64  # one per request: batch <= 64
_d1f_ol_NUM_COUNTERS = 4096
_d1f_ol_PLANTS = (None, "wrap", "early", "nowait", "relaxed", "trace", "tracenc")
_d1f_ol_TRACE_POINTS = ("start", "n", "prep", "tile0", "tiles", "stored", "arrived", "merged")


@dsl_user_op
def _d1f_ol_ldg_v2_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];\n\t}", "=r,=r,l,r", side_effects=True)
    return _px_unpack(st, Int32, 2)


# nc: only for inputs no kernel writes.
@dsl_user_op
def _d1f_ol_ldg_v4_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}", "=r,=r,=r,=r,l,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _d1f_ol_ldg_i64_if(addr: Int64, ok: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b64 $0, 0;\n\t"
                         "@p ld.global.nc.s64 $0, [$1];\n\t}", "=l,l,r", side_effects=True))


@dsl_user_op
def _d1f_ol_ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.nc.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _d1f_ol_ldg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.nc.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


# Another CTA's partial: ld.global.cg reads it at L2, past a possibly stale L1.
@dsl_user_op
def _d1f_ol_ldcg_f32_or(addr: Int64, ok: Int32, other: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Float32)],
                           "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                           "@p ld.global.cg.f32 $0, [$1];\n\t}", "=f,l,r,f", side_effects=True))


@dsl_user_op
def _d1f_ol_cp_async16_if(dst: Int32, src: Int64, size: Int32, ok: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32), _px_ir(ok, Int32)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16, $2;\n\t}",
            "r,l,r,r", side_effects=True)


@cute.jit
def _d1f_ol_sts64(addr: Int32, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


def _d1f_ol_atom_add_fn(sem):
    @dsl_user_op
    def f(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(v, Int32)],
                             f"atom.{sem}.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r", side_effects=True))
    return f


def _d1f_ol_red_add_fn(sem):
    @dsl_user_op
    def f(addr: Int64, v: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int64), _px_ir(v, Int32)], f"red.{sem}.gpu.global.add.u32 [$0], $1;", "l,r",
                side_effects=True)
    return f


def _d1f_ol_spin_fn(sem):
    @dsl_user_op
    def f(addr: Int64, old: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int64), _px_ir(old, Int32)],
                "{\n\t.reg .pred p;\n\t.reg .b32 v, x, i;\n\tmov.b32 i, 0;\n"
                f"OL_SPIN:\n\tld.{sem}.gpu.global.b32 v, [$0];\n\txor.b32 x, v, $1;\n\t"
                "and.b32 x, x, 0x80000000;\n\tsetp.ne.b32 p, x, 0;\n\t@p bra.uni OL_DONE;\n\tadd.s32 i, i, 1;\n\t"
                f"setp.lt.s32 p, i, {_d1f_ol_SPIN_LIMIT};\n\t@p bra.uni OL_SPIN;\n\ttrap;\nOL_DONE:\n\t}}", "l,r",
                side_effects=True)
    return f


_d1f_ol_atom_add_release = _d1f_ol_atom_add_fn("release")


_d1f_ol_red_add_release = _d1f_ol_red_add_fn("release")


_d1f_ol_spin_acquire = _d1f_ol_spin_fn("acquire")


@dsl_user_op
def _d1f_ol_bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=f,r"))


# CTA (0, 0) adds 0x80000001 - n, every other CTA 1: n adds sum to 1 << 31, so bit 31 flips at the
# last arrival and the counter needs no reset between launches.
@dsl_user_op
def _d1f_ol_flip_add(n: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(n, Int32)],
                         "{\n\t.reg .b32 c;\n\tmov.b32 c, 0x80000001;\n\tsub.s32 $0, c, $1;\n\t}", "=r,r"))


def _d1f_ol_query_y(w, sn: Float32, cs: Float32, t: Int32, ROPE: cutlass.Constexpr):
    x = []
    for i in range(8):
        lo, hi = _d1f_pp_bf16x2(w[i])
        x += [lo, hi]
    half = [(x[4 * m] * x[4 * m] + x[4 * m + 1] * x[4 * m + 1]) + (x[4 * m + 2] * x[4 * m + 2]
                                                                  + x[4 * m + 3] * x[4 * m + 3]) for m in range(4)]
    grp = [half[m] + _px_shfl_xor_f32(half[m], Int32(1)) for m in range(4)]
    s2 = (grp[0] + grp[2]) + (grp[1] + grp[3])
    ss = s2 + _px_shfl_xor_f32(s2, Int32(2))
    rr = _px_rsqrt(_d1f_pp_add(ss * Float32(1.0 / _d1f_ol_D), Float32(_d1f_ol_EPS)))
    n = [_d1f_pp_mul(v, rr) for v in x]
    y = n
    return y


@cute.jit
def _d1f_ol_new_row(w, sn: Float32, cs: Float32, ks: Float32, vs: Float32, krow: Int64, vrow: Int64, slot: Int32,
                kk: Int32, lane: Int32, ROPE: cutlass.Constexpr, VOFF: cutlass.Constexpr = _d1f_ol_TILE):
    c = lane & 7
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _d1f_pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    r = _px_rsqrt(_d1f_pp_add(ss * Float32(1.0 / _d1f_ol_D), Float32(_d1f_ol_EPS)))
    n = [_d1f_pp_mul(v, r) for v in x]
    y = n
    keys = y
    if lane < 16:
        rk = _d1f_pp_rcp(ks)
        q = [_d1f_pp_div(v, ks, rk) for v in keys]
        w0, w1 = _d1f_pp_e4m3x4(q[0], q[1], q[2], q[3]), _d1f_pp_e4m3x4(q[4], q[5], q[6], q[7])
        _px_stg_v2(krow + Int64(lane * 8), w0, w1)
        _d1f_ol_sts64(slot + ((((lane >> 1) ^ (kk & 7)) << 4) + (lane & 1) * 8), w0, w1)
    else:
        rv = _d1f_pp_rcp(vs)
        q = [_d1f_pp_div(v, vs, rv) for v in x]
        w0, w1 = _d1f_pp_e4m3x4(q[0], q[1], q[2], q[3]), _d1f_pp_e4m3x4(q[4], q[5], q[6], q[7])
        lv = lane - 16
        _px_stg_v2(vrow + Int64(lv * 8), w0, w1)
        _d1f_ol_sts64(slot + VOFF + ((((lv >> 1) ^ (kk & 7)) << 4) + (lv & 1) * 8), w0, w1)


@cute.jit
def _d1f_ol_issue_tile_rt(tile: Int32, ring: Int32, mbar: Int32, kc: Int64, vc: Int64, rows, t: Int32,
                      SST: cutlass.Constexpr = 2 * _d1f_ol_TILE, VOFF: cutlass.Constexpr = _d1f_ol_TILE):
    st = ring + tile * SST
    ch = t & 7
    kk0 = t >> 3
    dst0 = st + kk0 * _d1f_ol_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        row = rows[i]
        size = _d1f_ad_sel_i32(Int32(row >= 0), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * _d1f_ol_ROWB + ch * 16
        ok = Int32(row != _d1f_ol_NEW)
        _d1f_ol_cp_async16_if(dst0 + 16 * i * _d1f_ol_ROWB, kc + src, size, ok)
        _d1f_ol_cp_async16_if(dst0 + 16 * i * _d1f_ol_ROWB + VOFF, vc + src, size, ok)
    _px_cp_async_mbar_arrive(mbar + tile * 8)


@cute.jit
def _d1f_ol_tile_rows(srows: Int32, tt: Int32, c0: Int32, lim: Int32, limn: Int32, kq: Int32, P: cutlass.Constexpr):
    rows = []
    for i in cutlass.range_constexpr(4):
        key = c0 + (tt * _d1f_ol_TK + 16 * i) + kq
        v = _px_lds32(srows + (tt * _d1f_ol_TK + 16 * i + kq) * 4)
        rows.append(_d1f_ad_sel_i32(Int32(key < lim), v, _d1f_ad_sel_i32(Int32(key < limn), Int32(_d1f_ol_NEW), Int32(-1))))
    return rows


@cute.jit
def _d1f_ol_copy_row(src: Int32, dst: Int32, lane: Int32, VOFF: cutlass.Constexpr = _d1f_ol_TILE):
    off = (lane & 15) * 8
    a, c = _px_lds64(src + (lane >> 4) * 128 + off)
    _d1f_ol_sts64(dst + (lane >> 4) * VOFF + off, a, c)


# Call after a barrier frees stage stg in both groups; the parked row is fenced before wgmma reads.
@cute.jit
def _d1f_ol_wg_issue_next(stg: Int32, nt: Int32, ntiles: Int32, grp: Int32, w4: Int32, seq: Int32, c0: Int32,
                      nrow: Int32, ring: Int32, lane: Int32, mbar: Int32, kc: Int64, vc: Int64, srows: Int32,
                      lim: Int32, limn: Int32, kq: Int32, t128: Int32, P: cutlass.Constexpr, SST: cutlass.Constexpr,
                      VOFF: cutlass.Constexpr):
    if (nt < ntiles) & (grp == 0):
        if ((seq - c0) >> 6 == nt) & (w4 == 0):
            _d1f_ol_copy_row(nrow, ring + stg * SST + ((seq - c0) & 63) * _d1f_ol_ROWB, lane, VOFF)
            _d1f_ol_fence_proxy_async()
        _d1f_ol_issue_tile_rt(stg, ring, mbar, kc, vc, _d1f_ol_tile_rows(srows, nt, c0, lim, limn, kq, P), t128, SST, VOFF)


# Named barrier 1 over warps 0-3, the merge threads; the other warps never call it.
@cute.jit
def _d1f_ol_bar(NAMED: cutlass.Constexpr):
    cute.arch.barrier(barrier_id=1, number_of_threads=_d1f_ol_THREADS)


@cute.jit
def _d1f_ol_merge(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mOut: cute.Tensor, g01, g23, vs: Float32,
              b: Int32, row0: Int32, ns: Int32, red: Int32, tid: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr,
              HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, SL: cutlass.Constexpr,
              NAMED: cutlass.Constexpr = False):
    G = HQ // HKV
    M = L * G
    K = (SPLITS + SL - 1) // SL
    WPR = SL // 4  # warps per row (4 lane groups per warp)
    grp = tid >> 3
    dg = tid & 7
    slot = grp % SL
    row = row0 + grp // SL
    hq = row % HQ
    j = row // HQ
    r = j * G + hq % G
    kvh = hq // G
    ml0 = ((b * HKV + kvh) * SPLITS + slot) * M + r
    m_base = _px_addr(mM) + Int64(ml0) * 4
    l_base = _px_addr(mL) + Int64(ml0) * 4
    o_base = _px_addr(mO) + (Int64(ml0) * _d1f_ol_D + 4 * dg) * 4
    neg_inf = Float32(_d1f_ol_NEG_INF)
    zero = Float32(0.0)
    ms, ls, os = [], [], []
    for k in cutlass.range_constexpr(K):
        live = Int32(slot + k * SL < ns)
        step = Int64(k * SL * M)
        ms.append(_d1f_ol_ldcg_f32_or(m_base + step * 4, live, neg_inf))
        ls.append(_d1f_ol_ldcg_f32_or(l_base + step * 4, live, zero))
        os.append(list(_d1f_cb_ldcg_v4_if(o_base + step * (_d1f_ol_D * 4), live))
                  + list(_d1f_cb_ldcg_v4_if(o_base + step * (_d1f_ol_D * 4) + 128, live)))

    g = list(_d1f_cb_bf16x2_f32(g01[0])) + list(_d1f_cb_bf16x2_f32(g01[1])) + list(_d1f_cb_bf16x2_f32(g23[0])) \
        + list(_d1f_cb_bf16x2_f32(g23[1]))
    _d1f_ol_merge_rows(mOut, ms, ls, os, [_d1f_cb_sigmoid(x) for x in g], vs, b, row, red, tid, dg, L, HQ, K, WPR,
                   NAMED)


# Each side is a sum of 2^(score - m) terms; an empty side is (m, l, a) = (-inf, 0, 0).
def _d1f_ol_mla_combine(m, l, a, m2, l2, a2):
    mn = cute.arch.fmax(m, m2)
    mu = _d1f_ad_finite_or_zero(mn)
    s = _d1f_cb_ex2(m - mu)
    s2 = _d1f_cb_ex2(m2 - mu)
    return mn, l * s + l2 * s2, [a[i] * s + a2[i] * s2 for i in range(len(a))]


@cute.jit
def _d1f_ol_merge_rows(mOut: cute.Tensor, ms, ls, os, sg, vs: Float32, b: Int32, row: Int32, red: Int32, tid: Int32,
                   dg: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr, K: cutlass.Constexpr,
                   WPR: cutlass.Constexpr, NAMED: cutlass.Constexpr):
    neg_inf = Float32(_d1f_ol_NEG_INF)
    zero = Float32(0.0)
    warp = tid >> 5
    lane = tid & 31
    m = _d1f_cb_max_tree(ms)
    mu = _d1f_ad_finite_or_zero(m)
    acc = [zero] * 8
    lsum = zero
    for k in cutlass.range_constexpr(K):
        live = ms[k] > neg_inf
        wk = _d1f_cb_ex2(cute.arch.fmax(ms[k] - mu, neg_inf))
        lsum = lsum + wk * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + wk * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        m, lsum, acc = _d1f_ol_mla_combine(m, lsum, acc, _px_shfl_xor_f32(m, Int32(off)),
                                       _px_shfl_xor_f32(lsum, Int32(off)),
                                       [_px_shfl_xor_f32(acc[i], Int32(off)) for i in range(8)])
    ro = red + 16 + (warp * 96 + dg * 12) * 4  # 12 floats per (warp, dg): m, l, acc[8], 2 of pad
    if lane < 8:
        _d1f_ad_sts_v4_f32(ro, m, lsum, acc[0], acc[1])
        _d1f_ad_sts_v4_f32(ro + 16, acc[2], acc[3], acc[4], acc[5])
        _d1f_ad_sts_v4_f32(ro + 32, acc[6], acc[7], zero, zero)
    _d1f_ol_bar(NAMED)
    w0 = (warp // WPR) * WPR
    if warp == w0:
        for w in cutlass.range_constexpr(1, WPR):
            src = red + 16 + ((w0 + w) * 96 + dg * 12) * 4
            v = [_d1f_ol_bits_f32(x) for j in range(3) for x in _px_lds128(src + 16 * j)]
            m, lsum, acc = _d1f_ol_mla_combine(m, lsum, acc, v[0], v[1], v[2:10])
        inv = vs * _d1f_cb_rcp(lsum)  # lsum >= 1: the split with the row's max has l >= 1
        o = [_d1f_cb_round_bf16(acc[i] * inv) for i in range(8)]
        ss = o[0] * o[0]
        for i in cutlass.range_constexpr(1, 8):
            ss = cute.math.fma(o[i], o[i], ss)
        for off in (4, 2, 1):
            ss = ss + _px_shfl_xor_f32(ss, Int32(off))
        rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _d1f_ol_D, _d1f_ol_EPS))
        y = [(o[i] * rstd) * sg[i] for i in range(8)]
        if lane < 8:
            dst = _px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _d1f_ol_D + 4 * dg) * 2
            _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
            _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


_d1f_ol_WG_SLOT = 20 * 32 * 4  # bytes: 20 words per lane (O^T 16, m 2, l 2)


@dsl_user_op
def _d1f_ol_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _d1f_ol_movmatrix(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;", "=r,r"))


@dsl_user_op
def _d1f_ol_p2_f16x2(s0: Float32, s1: Float32, sl2: Float32, nm0: Float32, nm1: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (s0, s1, sl2, nm0, nm1)],
                         "{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $5;\n\t"
                         "ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}",
                         "=r,f,f,f,f,f"))


# Generic-proxy smem writes before later wgmma reads.
def _d1f_ol_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


# Not committed: the caller commits and waits.
def _d1f_ol_wg_qk(tiled_mma, acc, tCrK, tCrQ, hh, s):
    atom = cute.make_mma_atom(tiled_mma.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in range(2):
        cute.gemm(atom, acc, tCrK[None, None, 2 * hh + kq, s], tCrQ[None, None, 2 * hh + kq], acc)
        atom.set(warpgroup.Field.ACCUMULATE, True)


def _d1f_ol_wg_v_frags(vst, hh, w4, lane):
    g = lane >> 2
    t = lane & 3
    ch = 4 * hh + (g >> 1)
    rv = []
    for dk in (0, 1, 8, 9):
        key = 16 * w4 + 2 * t + dk
        rv.append(_px_lds64(vst + key * _d1f_ol_ROWB + ((ch ^ (key & 7)) << 4) + 8 * (g & 1)))
    a = [[None] * 4 for _ in range(4)]
    for q in range(2):
        for half in range(2):
            f0, f1 = _d1f_ad_e4m3x4_f16x2(_d1f_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x5140))
            f2, f3 = _d1f_ad_e4m3x4_f16x2(_d1f_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x7362))
            a[0][2 * q + half] = f0
            a[1][2 * q + half] = f1
            a[2][2 * q + half] = f2
            a[3][2 * q + half] = f3
    return a


@cute.jit
def _d1f_ol_wg_tile(tiled_mma: cute.TiledMma, acc: cute.Tensor, tCrK: cute.Tensor, tCrQ: cute.Tensor, stg: Int32,
                hh: Int32, vst: Int32, kt: Int32, c1: Int32, o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor,
                sl2: Float32, w4: Int32, lane: Int32):
    g = lane >> 2
    warpgroup.fence()
    _d1f_ol_wg_qk(tiled_mma, acc, tCrK, tCrQ, hh, stg)
    warpgroup.commit_group()
    a = _d1f_ol_wg_v_frags(vst, hh, w4, lane)  # converted while the wgmmas run
    warpgroup.wait_group(0)
    # At L = 1 a split's keys are all in the window: only c1 masks.
    k0 = kt + 16 * w4 + g
    for v1 in cutlass.range_constexpr(2):
        ok = Int32(k0 + 8 * v1 < c1)
        for v0 in cutlass.range_constexpr(2):
            acc[2 * v1 + v0] = _d1f_ad_keep_or_ninf(ok, acc[2 * v1 + v0])
    nm = []
    alpha = []
    for c in cutlass.range_constexpr(2):
        mx = _d1f_ad_fmax(acc[c], acc[2 + c])
        for off in (4, 8, 16):
            mx = _d1f_ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        m_old = wm[c]
        m_new = _d1f_ad_fmax(m_old, mx * sl2)
        m_use = _d1f_ad_finite_or_zero(m_new)
        alpha.append(_d1f_ad_ex2(m_old - m_use))
        wm[c] = m_new
        nm.append(Float32(0.0) - m_use)
    pk0 = _d1f_ol_p2_f16x2(acc[0], acc[1], sl2, nm[0], nm[1])
    pk1 = _d1f_ol_p2_f16x2(acc[2], acc[3], sl2, nm[0], nm[1])
    if _d1f_ad_any_below_one(_d1f_ad_fmin(alpha[0], alpha[1])) != 0:
        for e in cutlass.range_constexpr(16):
            o[e] = o[e] * alpha[e & 1]
        for c in cutlass.range_constexpr(2):
            wl[c] = wl[c] * alpha[c]
    b0 = _d1f_ol_movmatrix(pk0)
    b1 = _d1f_ol_movmatrix(pk1)
    for i in cutlass.range_constexpr(4):
        d = _d1f_ad_mma_f16(a[i], b0, b1, [o[4 * i + e] for e in range(4)])
        for e in cutlass.range_constexpr(4):
            o[4 * i + e] = d[e]
    d = _d1f_ad_mma_f16([Int32(_d1f_ol_ONES16)] * 4, b0, b1, [wl[0], wl[1], wl[0], wl[1]])
    wl[0] = d[0]
    wl[1] = d[1]


@cute.jit
def _d1f_ol_wg_pair(tiled_mma: cute.TiledMma, acc0: cute.Tensor, acc1: cute.Tensor, tCrK: cute.Tensor,
                tCrQ: cute.Tensor, stg: Int32, hh: Int32, vst: Int32, kt: Int32, c1: Int32, o: cute.Tensor,
                wl: cute.Tensor, wm: cute.Tensor, sl2: Float32, w4: Int32, lane: Int32, FIRST: cutlass.Constexpr):
    g = lane >> 2
    warpgroup.fence()
    _d1f_ol_wg_qk(tiled_mma, acc0, tCrK, tCrQ, hh, stg)
    _d1f_ol_wg_qk(tiled_mma, acc1, tCrK, tCrQ, hh, stg + 1)
    warpgroup.commit_group()
    a0 = _d1f_ol_wg_v_frags(vst, hh, w4, lane)
    a1 = _d1f_ol_wg_v_frags(vst + _d1f_ol_TILE, hh, w4, lane)
    warpgroup.wait_group(0)
    sv = [acc0[e] for e in range(4)] + [acc1[e] for e in range(4)]
    k0 = kt + 16 * w4 + g
    for s in cutlass.range_constexpr(2):
        for v1 in cutlass.range_constexpr(2):
            ok = Int32(k0 + 64 * s + 8 * v1 < c1)
            for v0 in cutlass.range_constexpr(2):
                sv[4 * s + 2 * v1 + v0] = _d1f_ad_keep_or_ninf(ok, sv[4 * s + 2 * v1 + v0])
    nm = []
    alpha = []
    for c in cutlass.range_constexpr(2):
        mx = _d1f_ad_fmax(_d1f_ad_fmax(sv[c], sv[2 + c]), _d1f_ad_fmax(sv[4 + c], sv[6 + c]))
        for off in (4, 8, 16):
            mx = _d1f_ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        if const_expr(FIRST):
            wm[c] = mx * sl2
            nm.append(Float32(0.0) - _d1f_ad_finite_or_zero(mx * sl2))
        else:
            m_old = wm[c]
            m_new = _d1f_ad_fmax(m_old, mx * sl2)
            m_use = _d1f_ad_finite_or_zero(m_new)
            alpha.append(_d1f_ad_ex2(m_old - m_use))
            wm[c] = m_new
            nm.append(Float32(0.0) - m_use)
    zero = Float32(0.0)
    d = [[zero] * 4 for _ in range(4)]
    dl = [zero] * 4
    if const_expr(not FIRST):
        if _d1f_ad_any_below_one(_d1f_ad_fmin(alpha[0], alpha[1])) != 0:
            for e in cutlass.range_constexpr(16):
                o[e] = o[e] * alpha[e & 1]
            for c in cutlass.range_constexpr(2):
                wl[c] = wl[c] * alpha[c]
        d = [[o[4 * i + e] for e in range(4)] for i in range(4)]
        dl = [wl[0], wl[1], wl[0], wl[1]]
    aa = [a0, a1]
    for s in cutlass.range_constexpr(2):
        b0 = _d1f_ol_movmatrix(_d1f_ol_p2_f16x2(sv[4 * s], sv[4 * s + 1], sl2, nm[0], nm[1]))
        b1 = _d1f_ol_movmatrix(_d1f_ol_p2_f16x2(sv[4 * s + 2], sv[4 * s + 3], sl2, nm[0], nm[1]))
        a = aa[s]
        for i in cutlass.range_constexpr(4):
            d[i] = _d1f_ad_mma_f16(a[i], b0, b1, d[i])
        dl = _d1f_ad_mma_f16([Int32(_d1f_ol_ONES16)] * 4, b0, b1, dl)
    for i in cutlass.range_constexpr(4):
        for e in cutlass.range_constexpr(4):
            o[4 * i + e] = d[i][e]
    wl[0] = dl[0]
    wl[1] = dl[1]


# 20-word lane stride: no bank conflicts.
@cute.jit
def _d1f_ol_wg_hand_over(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xo: Int32):
    for j in cutlass.range_constexpr(4):
        _d1f_ad_sts_v4_f32(xo + 16 * j, o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3])
    _d1f_ad_sts_v4_f32(xo + 64, wm[0], wm[1], wl[0], wl[1])


@cute.jit
def _d1f_ol_wg_take_over(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xh: Int32):
    w = [[_d1f_ol_bits_f32(x) for j in range(5) for x in _px_lds128(xh + s * _d1f_ol_WG_SLOT + 16 * j)] for s in range(3)]
    for c in cutlass.range_constexpr(2):
        ms = [w[s][16 + c] for s in range(3)]
        m_all = _d1f_ad_fmax(_d1f_ad_fmax(wm[c], ms[0]), _d1f_ad_fmax(ms[1], ms[2]))
        m_use = _d1f_ad_finite_or_zero(m_all)
        a0 = _d1f_ad_ex2(wm[c] - m_use)
        a = [_d1f_ad_ex2(ms[s] - m_use) for s in range(3)]
        for i in cutlass.range_constexpr(8):
            e = 2 * i + c
            acc = o[e] * a0
            for s in cutlass.range_constexpr(3):
                acc = acc + w[s][e] * a[s]
            o[e] = acc
        lacc = wl[c] * a0
        for s in cutlass.range_constexpr(3):
            lacc = lacc + w[s][18 + c] * a[s]
        wl[c] = lacc
        wm[c] = m_all


@cute.jit
def _d1f_ol_wg_store(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, o: cute.Tensor, wl: cute.Tensor,
                 wm: cute.Tensor, prow: Int32, lane: Int32):
    g = lane >> 2
    t = lane & 3
    for c in cutlass.range_constexpr(2):
        row = prow + 2 * t + c
        dst = _px_addr(mO) + (Int64(row) * _d1f_ol_D + 8 * g) * 4
        _d1f_ad_stg_v4_f32(dst, o[c], o[4 + c], o[8 + c], o[12 + c])
        _d1f_ad_stg_v4_f32(dst + 16, o[2 + c], o[6 + c], o[10 + c], o[14 + c])
        if g == 0:
            _d1f_ad_store_ml(mM, mL, row, wm[c], wl[c])


def _d1f_ol_hosts(L, HQ, SPLITS):
    rows = L * HQ
    nh = 1
    while nh * 2 <= min(SPLITS, rows) and rows % (nh * 2) == 0:
        nh *= 2
    rpc = rows // nh
    assert rpc <= 16 and 16 % rpc == 0, (L, HQ, SPLITS)
    return nh, 16 // rpc


def _d1f_ol_merge_kind(L, HQ, SPLITS):
    last_bytes = SPLITS * L * HQ * (_d1f_ol_D * 4 + 8)
    return _d1f_ol_HOST


@cute.kernel
def _d1f_ol_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, tiled_mma: cute.TiledMma, sK_layout: cute.ComposedLayout,
               sQ_layout: cute.ComposedLayout, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               NWG: cutlass.Constexpr, NS: cutlass.Constexpr, NRW: cutlass.Constexpr,
               WG1: cutlass.Constexpr):
    RING = NS > 0
    NT = (CHUNK + _d1f_ol_TK - 1) // _d1f_ol_TK
    NSTG = NS if const_expr(RING) else NT
    NTH = _d1f_ol_THREADS * NWG
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    M = L * _d1f_ol_G
    W = (2 * HQ + 2 * HKV) * _d1f_ol_D
    ROPE = WINDOW > 0
    LAST = MERGE == _d1f_ol_LAST
    CLU = MERGE == _d1f_ol_CLUSTER
    RPC = (L * HQ) // SPLITS if const_expr(CLU) else 1
    NH, SL = _d1f_ol_hosts(L, HQ, SPLITS)
    tid, _, _ = cute.arch.thread_idx()
    split, b, _ = cute.arch.block_idx()
    nsplit, nb, _ = cute.arch.grid_dim()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    t128 = tid
    grp = Int32(0)
    if const_expr(NWG > 1):
        t128 = tid & (_d1f_ol_THREADS - 1)
        grp = warp >> 2
    h = warp & 1
    sub = (warp >> 1) & 1
    width = mPT.shape[1]
    qkv = _px_addr(mQKV)

    smem = cutlass.memory.SmemAllocator()
    ring_p = smem.allocate_array(Uint8, num_elems=NSTG * 2 * _d1f_ol_TILE, byte_alignment=1024 if WG1 else 128)
    ring = ring_p.toint()
    SST = _d1f_ol_TILE if const_expr(WG1) else 2 * _d1f_ol_TILE
    VOFF = NSTG * _d1f_ol_TILE
    mbar = smem.allocate_array(Int64, num_elems=NSTG, byte_alignment=8).toint()
    srows = smem.allocate_array(Int32, num_elems=NT * _d1f_ol_TK, byte_alignment=16).toint()
    red = smem.allocate_array(Float32, num_elems=_d1f_ol_red_floats(MERGE, SL), byte_alignment=16).toint()
    flag = smem.allocate_array(Int32, num_elems=4, byte_alignment=16).toint()
    xo = ring
    NXS = 2 * NWG - 1
    xo = smem.allocate_array(Float32, num_elems=2 * 3 * _d1f_ol_WG_SLOT // 4, byte_alignment=16).toint()
    qsm = flag
    q_p = ring_p
    q_p = smem.allocate_array(Uint8, num_elems=_d1f_ol_G * _d1f_ol_ROWB, byte_alignment=1024)  # e4m3, 128-byte swizzle
    qsm = q_p.toint()
    nrow = flag
    if const_expr(RING):
        nrow = smem.allocate_array(Uint8, num_elems=2 * _d1f_ol_ROWB, byte_alignment=16).toint()  # parked new row: K then V, 128 B each
    xs = flag
    cmb = flag

    TRACE = PLANT in ("trace", "tracenc")
    NOCOMP = PLANT == "tracenc"
    ts = []
    tsm = flag
    n = _d1f_ol_ldg_i32(_px_addr(mLen) + Int64(b) * 4)
    qown = Int32(1)
    pown = Int32(1)
    if const_expr(L == 1):
        qown = Int32(warp < 2)
        pown = qown | Int32(warp == NRW)
    qw = []
    qpos = []
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            j = 0 if const_expr(L == 1) else 2 * (2 * sub + i) + r
            src = qkv + ((Int64(b * L + j) * W + (h * _d1f_ol_G + g) * _d1f_ol_D + 4 * t) * 2)
            words = []
            for m in cutlass.range_constexpr(4):
                a, c = _d1f_ol_ldg_v2_if(src + 32 * m, qown)
                words += [a, c]
            qw.append(words)
    NR = 1 if const_expr(L == 1) else 2
    nown = Int32(1)
    if const_expr(L == 1):
        nown = Int32(warp == NRW)
    nw, nloc = [], []
    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        nw.append(_d1f_ol_ldg_v4_if(qkv + (Int64(b * L + j) * W + HQ * _d1f_ol_D + lane * 8) * 2, nown))
        nloc.append(_d1f_ol_ldg_i64_if(_px_addr(mLoc) + Int64(b * L + j) * 8, nown))
    ks = _d1f_pp_ldg_f32(_px_addr(mKs))
    vs = _d1f_pp_ldg_f32(_px_addr(mVs))
    row0 = Int32(0)
    is_host = Int32(1)
    if const_expr(not LAST):
        row0 = cutlass.min(split, Int32(NH - 1)) * (L * HQ // NH)
        is_host = Int32(split < NH)
    mrow = row0 + (t128 >> 3) // SL
    PERM = CLU and WG1 > 0
    gate = qkv + (Int64(b * L + mrow // HQ) * W + (HQ + 2 * HKV) * _d1f_ol_D + (mrow % HQ) * _d1f_ol_D
                  + (8 if const_expr(PERM) else 4) * (t128 & 7)) * 2
    gown = is_host & Int32(tid < _d1f_ol_THREADS)
    g01 = _d1f_ol_ldg_v2_if(gate, gown)
    g23 = _d1f_ol_ldg_v2_if(gate + (8 if const_expr(PERM) else 64), gown)
    pt_base = _px_addr(mPT) + Int64(b) * Int64(width) * 4
    kq = t128 >> 3
    NPT = (NT * _d1f_ol_TK + NTH - 1) // NTH
    chunk = Int32(CHUNK)
    if const_expr(RING):
        # Smallest whole-tile chunk covering the width with SPLITS splits; _d1f_ol_covers keeps it <= CHUNK.
        chunk = ((width * P + SPLITS - 1) // SPLITS + _d1f_ol_TK - 1) // _d1f_ol_TK * _d1f_ol_TK
    slice_ = []
    if const_expr(not ROPE):
        for u in cutlass.range_constexpr(NPT):
            kin = u * NTH + tid
            key = split * chunk + kin
            ok = Int32(key < width * P) & Int32(kin < chunk)
            slice_.append(_d1f_ol_ldg_i32_or(pt_base + Int64(key // P) * 4, ok, Int32(-1)))
    if tid == 0:
        for i in cutlass.range_constexpr(NSTG):
            _px_mbar_init(mbar + i * 8, Int32(_d1f_ol_THREADS))
        cute.arch.mbarrier_init_fence()  # init visible to the CTA and cluster peers

    seq = n - L
    lo0 = Int32(0)
    c0 = lo0 + split * chunk
    c1 = cutlass.min(n, c0 + chunk)
    ns = (n - lo0 + chunk - 1) // chunk  # coverage keeps it <= SPLITS
    ntiles = (cutlass.max(c1 - c0, Int32(0)) + _d1f_ol_TK - 1) // _d1f_ol_TK

    NIG = 1 if const_expr(WG1 and RING) else NWG
    NK0 = (NSTG + NIG - 1) // NIG
    ig = cutlass.min(grp, Int32(NIG - 1))
    issuer = Int32(grp < NIG)
    pts = []
    for u in cutlass.range_constexpr(NPT):
        kin = u * NTH + tid
        _d1f_ad_sts32_if(srows + kin * 4, slice_[u], Int32(kin < NT * _d1f_ol_TK))
    cute.arch.barrier()  # srows stored, mbarriers inited before any arrive
    for k in cutlass.range_constexpr(NK0):
        tt = cutlass.min(ig + k * NIG, Int32(NT - 1))  # clamped load only: a tile past NT is never issued
        for i in cutlass.range_constexpr(4):
            pts.append(_px_lds32(srows + (tt * _d1f_ol_TK + 16 * i + kq) * 4))

    kc = _px_addr(mK)
    vc = _px_addr(mV)
    lim = cutlass.min(seq, c1)
    limn = cutlass.min(n, c1)
    for k in cutlass.range_constexpr(NK0):
        tt = ig + k * NIG
        if (tt < ntiles) & (issuer != 0):
            rows = []
            for i in cutlass.range_constexpr(4):
                key = c0 + (tt * _d1f_ol_TK + 16 * i) + kq
                v = pts[k * 4 + i]
                rows.append(_d1f_ad_sel_i32(Int32(key < lim), v,
                                        _d1f_ad_sel_i32(Int32(key < limn), Int32(_d1f_ol_NEW), Int32(-1))))
            _d1f_ol_issue_tile_rt(tt, ring, mbar, kc, vc, rows, t128, SST, VOFF)

    qa = cute.make_rmem_tensor((MT * 16,), Int32)
    sn = [Float32(0.0)] * (MT * R)
    cs = [Float32(0.0)] * (MT * R)
    if qown != 0:
        y = _d1f_ol_query_y(qw[0], sn[0], cs[0], t, ROPE)
        for m in cutlass.range_constexpr(4):
            _px_sts32(qsm + g * _d1f_ol_ROWB + (((4 * h + m) ^ g) << 4) + 4 * t,
                      _d1f_ol_e4m3x4(y[4 * m], y[4 * m + 1], y[4 * m + 2], y[4 * m + 3]))
        _d1f_ol_fence_proxy_async()
    if const_expr(R == 1):
        for m in cutlass.range_constexpr(4):
            qa[m * 4 + 1] = Int32(0)
            qa[m * 4 + 3] = Int32(0)

    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        p = seq + j
        take = Int32(warp == NRW) & Int32(p >= c0) & Int32(p < c1)
        sn_u = sn[0]
        cs_u = cs[0]
        if take != 0:
            kk = p - c0
            slot = ring + (kk >> 6) * SST + (kk & 63) * _d1f_ol_ROWB
            row = nloc[u] * (HKV * _d1f_ol_D)
            # A tile past the first NS has no stage yet: park the row; group 0 copies it in at the tile's issue.
            if (kk >> 6) >= NS:
                _d1f_ol_new_row(nw[u], sn_u, cs_u, ks, vs, _px_addr(mK) + row, _px_addr(mV) + row, nrow, kk & 7,
                            lane, ROPE, _d1f_ol_ROWB)
            else:
                _d1f_ol_new_row(nw[u], sn_u, cs_u, ks, vs, _px_addr(mK) + row, _px_addr(mV) + row, slot, kk & 7,
                            lane, ROPE, VOFF)
            if const_expr(WG1):
                _d1f_ol_fence_proxy_async()  # the K row's st.shared before the groups' wgmma reads

    sl2 = scale_log2 * ks
    cute.arch.barrier()  # new rows in their tiles, query fragments in qsm

    o = cute.make_rmem_tensor((MT * 8 * R * 2,), Float32)
    ol = cute.make_rmem_tensor((MT * R,), Float32)
    mrun = cute.make_rmem_tensor((MT * R,), Float32)
    for k in cutlass.range_constexpr(MT * 8 * R * 2):
        o[k] = Float32(0.0)
    for k in cutlass.range_constexpr(MT * R):
        ol[k] = Float32(0.0)
        mrun[k] = Float32(_d1f_ol_NEG_INF)
    wo = cute.make_rmem_tensor((16,), Float32)
    wl = cute.make_rmem_tensor((2,), Float32)
    wm = cute.make_rmem_tensor((2,), Float32)
    w4 = warp & 3
    # Both groups compute every tile, group grp on kv head grp.
    for k in cutlass.range_constexpr(16):
        wo[k] = Float32(0.0)
    for c in cutlass.range_constexpr(2):
        wl[c] = Float32(0.0)
        wm[c] = Float32(_d1f_ol_NEG_INF)
    sK = cute.make_tensor(cute.recast_ptr(ring_p, sK_layout.inner, dtype=_d1f_ol_FP8), sK_layout.outer)
    sQ = cute.make_tensor(cute.recast_ptr(q_p, sQ_layout.inner, dtype=_d1f_ol_FP8), sQ_layout.outer)
    thr = tiled_mma.get_slice(t128)
    tCrK = thr.make_fragment_A(thr.partition_A(sK))
    tCrQ = thr.make_fragment_B(thr.partition_B(sQ))
    acc = cute.make_rmem_tensor(thr.partition_shape_C((_d1f_ol_TK, _d1f_ol_G)), Float32)
    stg = Int32(0)
    par = Int32(0)
    it0 = Int32(0)
    if const_expr(WG1 == 2):
        acc1 = cute.make_rmem_tensor(thr.partition_shape_C((_d1f_ol_TK, _d1f_ol_G)), Float32)
        npr = ntiles >> 1
        if npr > 0:
            _px_mbar_wait(mbar, Int32(0))
            _px_mbar_wait(mbar + 8, Int32(0))
            if const_expr(not NOCOMP):
                _d1f_ol_wg_pair(tiled_mma, acc, acc1, tCrK, tCrQ, Int32(0), grp, ring + VOFF, c0, c1, wo, wl, wm,
                            sl2, w4, lane, True)
            if const_expr(RING):
                if ntiles > NS:
                    cute.arch.barrier()  # both groups are done with stages 0 and 1
                    for e in cutlass.range_constexpr(2):
                        _d1f_ol_wg_issue_next(Int32(e), Int32(e + NS), ntiles, grp, w4, seq, c0, nrow, ring, lane,
                                          mbar, kc, vc, srows, lim, limn, kq, t128, P, SST, VOFF)
            stg = Int32(2 % NSTG)
            par = Int32(2 // NSTG)
        for ip in cutlass.range(cutlass.max(npr - 1, Int32(0)), unroll=1):
            it = 2 * ip + 2
            _px_mbar_wait(mbar + stg * 8, par)
            _px_mbar_wait(mbar + (stg + 1) * 8, par)
            if const_expr(not NOCOMP):
                _d1f_ol_wg_pair(tiled_mma, acc, acc1, tCrK, tCrQ, stg, grp, ring + VOFF + stg * SST, c0 + it * _d1f_ol_TK,
                            c1, wo, wl, wm, sl2, w4, lane, False)
            if const_expr(RING):
                if ntiles > NS:
                    cute.arch.barrier()  # both groups are done with stages stg and stg + 1
                    for e in cutlass.range_constexpr(2):
                        _d1f_ol_wg_issue_next(stg + e, it + e + NS, ntiles, grp, w4, seq, c0, nrow, ring, lane,
                                          mbar, kc, vc, srows, lim, limn, kq, t128, P, SST, VOFF)
            stg = stg + 2
            if stg >= NSTG:
                stg = stg - NSTG
                par = par ^ 1
        it0 = 2 * npr
    for j in cutlass.range(ntiles - it0, unroll=1):
        it = it0 + j
        _px_mbar_wait(mbar + stg * 8, par)
        if const_expr(not NOCOMP):
            _d1f_ol_wg_tile(tiled_mma, acc, tCrK, tCrQ, stg, grp, ring + VOFF + stg * SST, c0 + it * _d1f_ol_TK, c1, wo,
                        wl, wm, sl2, w4, lane)
        if const_expr(RING):
            if ntiles > NS:
                cute.arch.barrier()  # both groups are done with stage stg (wgmma reads waited)
                _d1f_ol_wg_issue_next(stg, it + NS, ntiles, grp, w4, seq, c0, nrow, ring, lane, mbar, kc, vc, srows,
                                  lim, limn, kq, t128, P, SST, VOFF)
        stg = stg + 1
        if stg >= NSTG:
            stg = stg - NSTG
            par = par ^ 1


    prow = ((b * HKV + h) * SPLITS + split) * M
    # Per-group named barrier: neither group waits for the other.
    xh = xo + grp * (3 * _d1f_ol_WG_SLOT) + lane * 80
    if w4 != 0:
        _d1f_ol_wg_hand_over(wo, wl, wm, xh + (w4 - 1) * _d1f_ol_WG_SLOT)
        cute.arch.barrier_arrive(barrier_id=2 + grp, number_of_threads=_d1f_ol_THREADS)
    else:
        cute.arch.barrier(barrier_id=2 + grp, number_of_threads=_d1f_ol_THREADS)
    if ntiles > 0:
        if w4 == 0:
            _d1f_ol_wg_take_over(wo, wl, wm, xh)
            _d1f_ol_wg_store(mO, mM, mL, wo, wl, wm, ((b * HKV + grp) * SPLITS + split) * M, lane)

    if const_expr(PLANT != "early" and not CLU):
        cute.arch.barrier()  # this CTA's partial stores precede thread 0's release add
    ctr = _px_addr(mCtr)
    if tid == 0:
        add = _d1f_ad_sel_i32(Int32(split == 0) & Int32(b == 0), _d1f_ol_flip_add(nsplit * nb), Int32(1))
        if is_host != 0:
            old = _d1f_ol_atom_add_release(ctr, add)
            if const_expr(PLANT != "nowait"):
                _d1f_ol_spin_acquire(ctr, old)
        else:
            _d1f_ol_red_add_release(ctr, add)
    cute.arch.barrier()
    if (is_host != 0) & (tid < _d1f_ol_THREADS):
        _d1f_ol_merge(mO, mM, mL, mOut, g01, g23, vs, b, row0, ns, red, tid, L, HQ, HKV, SPLITS, SL, NWG > 1)


def _d1f_ol_red_floats(MERGE, SL):
    return _d1f_ol_RED_FLOATS_ROWS


def _d1f_ol_smem_bytes(L, CHUNK, NWG=1, MERGE=None, SPLITS=1, NS=0, WG1=0):
    nt = (CHUNK + _d1f_ol_TK - 1) // _d1f_ol_TK
    stages = NS or nt
    xo = 2 * 3 * _d1f_ol_WG_SLOT + 2 * 1024
    sl = _d1f_ol_hosts(L, 2 * _d1f_ol_G, SPLITS)[1]
    return (stages * 2 * _d1f_ol_TILE + stages * 8 + nt * _d1f_ol_TK * 4 + 2 * _d1f_ol_ROWB + _d1f_ol_red_floats(MERGE, sl) * 4 + 16
            + (xo) + 16 * len(_d1f_ol_TRACE_POINTS)
            + (0) + 512 + (1024))


@cute.jit
def _d1f_ol_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, stream, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               NWG: cutlass.Constexpr, NS: cutlass.Constexpr, NRW: cutlass.Constexpr,
               WG1: cutlass.Constexpr):
    cluster = {"cluster": [SPLITS, 1, 1]} if const_expr(MERGE == _d1f_ol_CLUSTER) else {}
    K = cute.nvgpu.OperandMajorMode.K
    tiled_mma = sm90_utils.make_trivial_tiled_mma(_d1f_ol_FP8, _d1f_ol_FP8, K, K, Float32, (1, 1, 1), (_d1f_ol_TK, _d1f_ol_G))
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _d1f_ol_FP8),
                                   (_d1f_ol_TK, _d1f_ol_ROWB, NS or (CHUNK + _d1f_ol_TK - 1) // _d1f_ol_TK), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _d1f_ol_FP8), (_d1f_ol_G, _d1f_ol_ROWB), (0, 1))
    _d1f_ol_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mO, mM, mL, mCtr, mOut, scale_log2, theta, tiled_mma,
               sK_layout, sQ_layout, L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW,
               WG1).launch(
        grid=(SPLITS, mLen.shape[0], 1), block=(_d1f_ol_THREADS * NWG, 1, 1),
        smem=_d1f_ol_smem_bytes(L, CHUNK, NWG, MERGE, SPLITS, NS, WG1), stream=stream, **cluster,
        min_blocks_per_mp=_d1f_ol_OCCUPANCY, preferred_smem_carveout=100)


_d1f_ol_compiled = {}
_d1f_ol_slots = {}
_d1f_ol_COUNTERS = None


def _d1f_ol_counters():
    global _d1f_ol_COUNTERS
    if _d1f_ol_COUNTERS is None:
        _d1f_ol_COUNTERS = torch.zeros(_d1f_ol_NUM_COUNTERS, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _d1f_ol_COUNTERS


def _d1f_ol_slot(key):
    if key not in _d1f_ol_slots:
        _d1f_ol_slots[key] = len(_d1f_ol_slots) * _d1f_ol_SLOTS_PER_INSTANCE
        assert _d1f_ol_slots[key] + _d1f_ol_SLOTS_PER_INSTANCE <= _d1f_ol_NUM_COUNTERS
    return _d1f_ol_slots[key]


def _d1f_ol_fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


# WG1 2: a ring's NS is even, so a tile pair never wraps.
def _d1f_ol_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE=None, PREFETCH=1, PLANT=None, NWG=1, NS=0, NRW=0, WG1=0):
    MERGE = MERGE or _d1f_ol_merge_kind(L, HQ, SPLITS)
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW, WG1)
    if key not in _d1f_ol_compiled:
        assert L in (1, 8) and HKV == 2 and HQ == _d1f_ol_G * HKV and WINDOW in (0, 2048) and P >= 1, key
        assert MERGE in (_d1f_ol_LAST, _d1f_ol_HOST, _d1f_ol_CLUSTER) and PLANT in _d1f_ol_PLANTS and PREFETCH in (0, 1), key
        assert 0 <= NRW < 4 and (L == 1 or NRW == 0), key
        assert WG1 == 0 or (L == 1 and NWG == 2 and MERGE in (_d1f_ol_HOST, _d1f_ol_CLUSTER)), key
        assert WG1 in (0, 1, 2) and (WG1 != 2 or NS % 2 == 0), key
        assert MERGE == _d1f_ol_HOST or L * HQ == 16, "the last arriver and the cluster merge one 16-row pass"
        # <= 16 CTAs per cluster, non-portable above 8.
        assert MERGE != _d1f_ol_CLUSTER or (L == 1 and SPLITS in (4, 8, 16)), key
        if MERGE == _d1f_ol_HOST:
            _d1f_ol_hosts(L, HQ, SPLITS)
        # All CTAs must be co-resident, since merges wait on peers; this checks batch 1 only.
        assert NWG in (1, 2, 4) and (NWG == 1 or L == 1), key
        # NWG divides NS: a stage holds one group's tiles. NS >= 2 NWG: a barrier orders a parked row's copy.
        assert NS == 0 or (WINDOW == 0 and L == 1 and NS % NWG == 0 and 2 * NWG <= NS < (CHUNK + 63) // 64), key
        smem = _d1f_ol_smem_bytes(L, CHUNK, NWG, MERGE, SPLITS, NS, WG1)
        assert SPLITS <= _d1f_ol_SM * _d1f_ol_OCCUPANCY, (key, "the grid must fit in one wave")
        assert _d1f_ol_OCCUPANCY * (smem + _d1f_ol_SMEM_PER_CTA_FIXED) <= _d1f_ol_SMEM_PER_SM, (key, smem)
        # 512 threads leave 128 registers each.
        assert _d1f_ol_OCCUPANCY * _d1f_ol_THREADS * NWG * 128 <= _d1f_ol_REGS_PER_SM
        M, D = L * _d1f_ol_G, _d1f_ol_D
        tokens, rows, batch, width, nctr = (cute.sym_int() for _ in range(5))
        W = (2 * HQ + 2 * HKV) * D
        part = (batch, HKV, SPLITS, M, D)
        _d1f_ol_compiled[key] = cute.compile(
            _d1f_ol_launch,
            _d1f_ol_fake(BFloat16, (tokens, W), (W, 1)),
            _d1f_ol_fake(Int64, (tokens,), (1,)),
            _d1f_ol_fake(Int64, (tokens,), (1,)),
            _d1f_ol_fake(Int32, (batch,), (1,)),
            _d1f_ol_fake(Int32, (batch, width), (width, 1)),
            _d1f_ol_fake(Float32, (1,), (1,)),
            _d1f_ol_fake(Float32, (1,), (1,)),
            _d1f_ol_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d1f_ol_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d1f_ol_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _d1f_ol_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _d1f_ol_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _d1f_ol_fake(Int32, (nctr,), (1,), align=4),
            _d1f_ol_fake(BFloat16, (batch, L, HQ * D), (L * HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW, WG1,
            options="--enable-tvm-ffi")
        _d1f_ol_slot(key)
    return _d1f_ol_compiled[key], key


_d1f_ol_LOG2E = math.log2(math.e)
_d1f_ol_HEADS = (16, 2, 64)
# Sliding: 16 x 128 keys cover the 2048 window. Full: 126 splits x 21 tiles x 64 keys = 169344 keys.
_d1f_ol_CELLS = {
    (1, 0): (126, 1344, None, 2, 6, dict(NRW=2, WG1=2)),
}


def _d1f_ol_step(data, inst, part_o, part_m, part_l, out, ctr=None):
    fn, key = inst
    cfg = data["config"]
    hq, hkv, d = _d1f_ol_HEADS
    tokens = cfg["batch"] * cfg["q_len"]
    if ctr is None:
        assert key[9] not in ("trace", "tracenc"), "a trace launch writes stamps past its counters: pass its own ctr"
        base = _d1f_ol_slot(key)
        ctr = _d1f_ol_counters()[base:base + _d1f_ol_SLOTS_PER_INSTANCE]
    fn(data["qkv"].contiguous().view(tokens, -1), data["positions"], data["cache_loc"], data["cache_seqlens"], data["page_table"],
       data["k_scale"].view(1), data["v_scale"].view(1), data["k_cache"].view(torch.uint8).view(-1, hkv * d),
       data["v_cache"].view(torch.uint8).view(-1, hkv * d), part_o, part_m, part_l, ctr, out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _d1f_ol_LOG2E, float(cfg["rope_theta"]))
    return out


def _d1f_ol_buffers(data, splits):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = _d1f_ol_HEADS
    dev = data["qkv"].device
    part_o = torch.empty((batch, hkv, splits, length * hq // hkv, d), dtype=torch.float32, device=dev)
    part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    return part_o, part_m, part_l, out


def _d1f_ol_covers(data, key):
    L, window, page, _, _, splits, chunk = key[:7]
    cfg = data["config"]
    span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == _d1f_ol_HEADS and cfg["page_size"] == page
            and cfg["q_len"] == L and cfg["window"] == window and bool(cfg["rope_theta"]) == bool(window)
            and splits * chunk >= span and cfg["batch"] * splits <= _d1f_ol_SM * _d1f_ol_OCCUPANCY
            and cfg["batch"] <= _d1f_ol_SLOTS_PER_INSTANCE)


def _d1f_ol_build():
    table = {}
    for (L, window), (splits, chunk, merge, nwg, ns, *extra) in _d1f_ol_CELLS.items():
        table[(L, window)] = _d1f_ol_get(L, window, 1, *_d1f_ol_HEADS[:2], splits, chunk, merge, NWG=nwg, NS=ns,
                                     **(extra[0]))
    return table


_d1f_ol_TABLE = _d1f_ol_build()
if torch.cuda.is_available():
    _d1f_ol_counters()


def _d1f_ol_plan(data):
    cfg = data["config"]
    inst = _d1f_ol_TABLE.get((cfg["q_len"], cfg["window"])) if cfg["batch"] == 1 else None
    if inst is None or not _d1f_ol_covers(data, inst[1]):
        return _fb_attention(data)
    return _d1f_ol_step(data, inst, *_d1f_ol_buffers(data, inst[1][5]))


_d1f_ce_HEADS = (16, 2, 64)


def _d1f_ce_ol(L, window, cfg, width):
    assert cfg["batch"] == 1 and (L, window) in _d1f_ol_TABLE, ("no one-launch instance", L, window, cfg["batch"])
    return _d1f_ol_plan


_d1f_ROW = (1, 0, 1, 80001)


def _d1f_build():
    q_len, window, batch, width = _d1f_ROW
    hq, hkv, d = _d1f_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _d1f_ce_ol(q_len, window, cfg, width)


_d1f_PLAN = _d1f_build()

# ==== module cell_d16s (d0e8d7e22e56) ====

# prefix: _d16s_
"""Scored cell d16s (q_len 1, sliding, batch 16): its own copy of v19's ob path, from work/w14/gen_cells.py.
_d16s_xx_name is v19's _xx_name in work/v19src (pp prep.py, ad attn_decode.py, cb combine.py, ol onelaunch.py, os
onestep.py, ce cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup
import math
import cutlass.utils


@dsl_user_op
def _d16s_pp_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.nc.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _d16s_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d16s_pp_f32_s64(v: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Int64)], "cvt.rn.f32.s64 $0, $1;", "=f,l"))


def _d16s_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_d16s_pp_mul = _d16s_pp_binop("mul")
_d16s_pp_add = _d16s_pp_binop("add")
_d16s_pp_sub = _d16s_pp_binop("sub")


@dsl_user_op
def _d16s_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _d16s_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d16s_pp_shfl_idx_f32(v: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32), _px_ir(src, Int32)],
                           "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", side_effects=True))


@dsl_user_op
def _d16s_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


# Bit-exact libdevice sincosf, finite |a| < 2^32.
@dsl_user_op
def _d16s_pp_sincos(a: Float32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(a, Float32)], """{
	.reg .pred %pp_slow, %pp_any, %pp_neg, %pp_flip, %pp_odd, %pp_s2, %pp_c2;
	.reg .b32 %pp_a, %pp_j, %pp_js, %pp_e, %pp_m, %pp_w, %pp_c, %pp_p4, %pp_p5, %pp_p6, %pp_sh, %pp_hi, %pp_lo;
	.reg .b32 %pp_q, %pp_t, %pp_y, %pp_s;
	.reg .f32 %pp_fj, %pp_r, %pp_rs, %pp_z, %pp_cp, %pp_t3, %pp_sp, %pp_a1, %pp_a2;
	.reg .b64 %pp_v;
	.reg .f64 %pp_d;
	mul.rn.f32 %pp_z, $2, 0f3F22F983;
	cvt.rni.s32.f32 %pp_j, %pp_z;
	cvt.rn.f32.s32 %pp_fj, %pp_j;
	fma.rn.f32 %pp_r, %pp_fj, 0fBFC90FDA, $2;
	fma.rn.f32 %pp_r, %pp_fj, 0fB3A22168, %pp_r;
	fma.rn.f32 %pp_r, %pp_fj, 0fA7C234C5, %pp_r;
	abs.f32 %pp_z, $2;
	setp.ge.f32 %pp_slow, %pp_z, 0f47CE4780;
	vote.sync.any.pred %pp_any, %pp_slow, 0xffffffff;
	@!%pp_any bra.uni pp_sincos_poly;
	mov.b32 %pp_a, $2;
	shr.u32 %pp_e, %pp_a, 23;
	shl.b32 %pp_m, %pp_a, 8;
	or.b32 %pp_m, %pp_m, 0x80000000;
	mov.b32 %pp_w, 0x3C439041;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, 0;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xDB629599;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xF534DDC0;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xFC2757D1;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0x4E441529;
	mad.lo.cc.u32 %pp_p4, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xA2F9836E;
	mad.lo.cc.u32 %pp_p5, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_p6, %pp_w, %pp_m, 0;
	and.b32 %pp_sh, %pp_e, 31;
	shf.l.wrap.b32 %pp_hi, %pp_p5, %pp_p6, %pp_sh;
	shf.l.wrap.b32 %pp_lo, %pp_p4, %pp_p5, %pp_sh;
	shr.u32 %pp_q, %pp_hi, 30;
	shf.l.wrap.b32 %pp_y, %pp_lo, %pp_hi, 2;
	shl.b32 %pp_lo, %pp_lo, 2;
	shr.u32 %pp_t, %pp_y, 31;
	add.s32 %pp_q, %pp_t, %pp_q;
	neg.s32 %pp_t, %pp_q;
	setp.lt.s32 %pp_neg, %pp_a, 0;
	selp.b32 %pp_js, %pp_t, %pp_q, %pp_neg;
	xor.b32 %pp_t, %pp_y, %pp_a;
	shr.s32 %pp_s, %pp_y, 31;
	xor.b32 %pp_y, %pp_s, %pp_y;
	xor.b32 %pp_lo, %pp_s, %pp_lo;
	mov.b64 %pp_v, {%pp_lo, %pp_y};
	cvt.rn.f64.s64 %pp_d, %pp_v;
	mul.rn.f64 %pp_d, %pp_d, 0d3BF921FB54442D19;
	cvt.rn.f32.f64 %pp_rs, %pp_d;
	neg.f32 %pp_z, %pp_rs;
	setp.lt.s32 %pp_flip, %pp_t, 0;
	selp.f32 %pp_rs, %pp_z, %pp_rs, %pp_flip;
	selp.f32 %pp_r, %pp_rs, %pp_r, %pp_slow;
	selp.b32 %pp_j, %pp_js, %pp_j, %pp_slow;
pp_sincos_poly:
	mul.rn.f32 %pp_z, %pp_r, %pp_r;
	fma.rn.f32 %pp_cp, %pp_z, 0f37CBAC00, 0fBAB607ED;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3D2AAABB;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0fBEFFFFFF;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3F800000;
	fma.rn.f32 %pp_t3, %pp_z, %pp_r, 0f00000000;
	fma.rn.f32 %pp_sp, %pp_z, 0fB94D4153, 0f3C0885E4;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_z, 0fBE2AAAA8;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_t3, %pp_r;
	and.b32 %pp_t, %pp_j, 1;
	setp.ne.b32 %pp_odd, %pp_t, 0;
	selp.f32 %pp_a1, %pp_cp, %pp_sp, %pp_odd;
	selp.f32 %pp_a2, %pp_sp, %pp_cp, %pp_odd;
	and.b32 %pp_t, %pp_j, 2;
	setp.eq.b32 %pp_s2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a1;
	selp.f32 $0, %pp_a1, %pp_z, %pp_s2;
	add.s32 %pp_t, %pp_j, 1;
	and.b32 %pp_t, %pp_t, 2;
	setp.eq.b32 %pp_c2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a2;
	selp.f32 $1, %pp_a2, %pp_z, %pp_c2;
	}""", "=f,=f,f")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d16s_ad_sts_v4_f32(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f", side_effects=True)


@dsl_user_op
def _d16s_ad_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _d16s_ad_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _d16s_ad_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d16s_ad_fmin(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "min.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d16s_ad_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d16s_ad_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _d16s_ad_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _d16s_ad_e4m3x4_f16x2(x: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(x, Int32)],
                 "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.rn.f16x2.e4m3x2 $0, l;\n\t"
                 "cvt.rn.f16x2.e4m3x2 $1, h;\n\t}", "=r,=r,r")
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _d16s_ad_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _d16s_ad_mma_f16(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4),
                 [_px_ir(v, Int32) for v in a] + [_px_ir(b0, Int32), _px_ir(b1, Int32)] + [_px_ir(v, Float32) for v in c],
                 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
                 "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _d16s_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d16s_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d16s_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _d16s_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _d16s_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _d16s_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


# Off: at batch 16 and 32 the L2 warm-up pulls each request's whole 344 KB page-table row (5.5 and
# 11 MB) to use 8 KB of it, on the bus during the dependent hops.
_d16s_os_PREFETCH = 0
_d16s_os_LOOKAHEAD = 2  # tile pairs: pairs issued up front; pair j + LOOKAHEAD goes out once pair j landed (0: all)


_d16s_ol_SM = 132
_d16s_ol_D = 64
_d16s_ol_G = 8
_d16s_ol_TK = 64
_d16s_ol_ROWB = 128
_d16s_ol_TILE = _d16s_ol_TK * _d16s_ol_ROWB
_d16s_ol_THREADS = 128
_d16s_ol_FP8 = cutlass.Float8E4M3FN
_d16s_ol_ONES16 = 0x3C003C00  # f16x2 (1.0, 1.0)
_d16s_ol_EPS = 1e-5
_d16s_ol_NEG_INF = float("-inf")
_d16s_ol_NEW = -2  # this step's key, written by its CTA
_d16s_ol_LAST = "last"
_d16s_ol_HOST = "host"
_d16s_ol_CLUSTER = "cluster"
# Bytes one last-arriver CTA may read: about one L2 round trip at 64 B/clk, the host poll's cost.
_d16s_ol_LAST_MAX_BYTES = 36 * 1024


_d16s_ol_OCCUPANCY = 1
_d16s_ol_SMEM_PER_SM = 228 * 1024
_d16s_ol_SMEM_PER_CTA_FIXED = 2048
_d16s_ol_REGS_PER_SM = 65536


_d16s_ol_RED_FLOATS = 4 + 4 * 72
_d16s_ol_SLOTS_PER_INSTANCE = 64  # one per request: batch <= 64
_d16s_ol_NUM_COUNTERS = 4096
# Cluster race plants: "cskew" holds the odd splits' DSMEM puts _d16s_x_SKEW_NS (production order); "cskewc" does the
# same and merges without waiting for the bytes (must be caught). "laskew" holds group 1's lookahead tile issue
# _d16s_x_SKEW_NS; "laskewc" does the same and lets group 0 read those tiles without their wait (must be caught; group 1
# still waits, so no copy is in flight when the CTA exits).
_d16s_ol_PLANTS = (None, "wrap", "early", "nowait", "relaxed", "trace", "tracenc", "cskew", "cskewc", "laskew",
                   "laskewc")
_d16s_x_SKEW_NS = 3000


@dsl_user_op
def _d16s_x_gt(*, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [], "mov.u32 $0, %globaltimer_lo;", "=r", side_effects=True))


# Holds the calling thread about ns nanoseconds (race plants only).
@cute.jit
def _d16s_x_spin(ns: Int32):
    t0 = _d16s_x_gt()
    t = t0
    while t - t0 < ns:
        t = _d16s_x_gt()
_d16s_ol_TRACE_POINTS = ("start", "n", "prep", "tile0", "tiles", "stored", "arrived", "merged")


@dsl_user_op
def _d16s_ol_ldg_v2_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];\n\t}", "=r,=r,l,r", side_effects=True)
    return _px_unpack(st, Int32, 2)


# nc: only for inputs no kernel writes.
@dsl_user_op
def _d16s_ol_ldg_v4_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}", "=r,=r,=r,=r,l,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _d16s_ol_ldg_i64_if(addr: Int64, ok: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b64 $0, 0;\n\t"
                         "@p ld.global.nc.s64 $0, [$1];\n\t}", "=l,l,r", side_effects=True))


@dsl_user_op
def _d16s_ol_ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.nc.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _d16s_ol_ldg_i32_off(addr: Int64, off: int, ok: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, -1;\n\t"
                         f"@p ld.global.nc.b32 $0, [$1+{off}];\n\t}}", "=r,l,r", side_effects=True))


# Row r's K and V chunks (kb, vb: the caches plus this thread's chunk); r -1 zero-fills, NEW skips the copy.
@dsl_user_op
def _d16s_ol_cp_row(dst: Int32, row: Int32, kb: Int64, vb: Int64, voff: int, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(row, Int32), _px_ir(kb, Int64), _px_ir(vb, Int64)],
            "{\n\t.reg .pred p, q;\n\t.reg .b32 r, sz;\n\t.reg .b64 ka, va;\n\t"
            "setp.ne.s32 p, $1, -2;\n\tsetp.ge.s32 q, $1, 0;\n\tmax.s32 r, $1, 0;\n\t"
            "selp.b32 sz, 16, 0, q;\n\t"
            "mad.wide.u32 ka, r, 128, $2;\n\tmad.wide.u32 va, r, 128, $3;\n\t"
            "@p cp.async.cg.shared.global [$0], [ka], 16, sz;\n\t"
            f"@p cp.async.cg.shared.global [$0+{voff}], [va], 16, sz;\n\t}}", "r,r,l,l", side_effects=True)


@cute.jit
def _d16s_ol_sts64(addr: Int32, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


@dsl_user_op
def _d16s_ol_mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32), _px_ir(rank, Int32)], "mapa.shared::cluster.u32 $0, $1, $2;",
                         "=r,r,r"))


# complete-tx bytes on the peer's mbarrier.
@dsl_user_op
def _d16s_ol_sta_v4(addr: Int32, mbar: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$2, $3, $4, $5}, [$1];",
            "r,r,f,f,f,f", side_effects=True)


@dsl_user_op
def _d16s_ol_sta_v2(addr: Int32, mbar: Int32, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$2, $3}, [$1];", "r,r,f,f",
            side_effects=True)


# The one arrival (cmb inits to 1), plus nbytes of tx.
@dsl_user_op
def _d16s_ol_mbar_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(nbytes, Int32)],
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r", side_effects=True)


def _d16s_ol_mbar_wait_cluster_fn(sem):
    # Cluster acquire: the peers' st.async bytes are visible after it.
    @dsl_user_op
    def f(addr: Int32, parity: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int32), _px_ir(parity, Int32)],
                "{\n\t.reg .pred q;\nOL_CW:\n\t"
                f"mbarrier.try_wait.parity.{sem}.cluster.shared::cta.b64 q, [$0], $1;\n\t"
                "@!q bra.uni OL_CW;\n\t}", "r,r", side_effects=True)
    return f


_d16s_ol_mbar_wait_cluster = _d16s_ol_mbar_wait_cluster_fn("acquire")


# A release arrive would also wait for the cp.asyncs in flight.
@dsl_user_op
def _d16s_ol_cluster_arrive_relaxed(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", side_effects=True)


@dsl_user_op
def _d16s_ol_cluster_wait(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.wait.aligned;", "", side_effects=True)


@dsl_user_op
def _d16s_ol_bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=f,r"))


def _d16s_ol_query_y(w, sn: Float32, cs: Float32, t: Int32, ROPE: cutlass.Constexpr):
    x = []
    for i in range(8):
        lo, hi = _d16s_pp_bf16x2(w[i])
        x += [lo, hi]
    half = [(x[4 * m] * x[4 * m] + x[4 * m + 1] * x[4 * m + 1]) + (x[4 * m + 2] * x[4 * m + 2]
                                                                  + x[4 * m + 3] * x[4 * m + 3]) for m in range(4)]
    grp = [half[m] + _px_shfl_xor_f32(half[m], Int32(1)) for m in range(4)]
    s2 = (grp[0] + grp[2]) + (grp[1] + grp[3])
    ss = s2 + _px_shfl_xor_f32(s2, Int32(2))
    rr = _px_rsqrt(_d16s_pp_add(ss * Float32(1.0 / _d16s_ol_D), Float32(_d16s_ol_EPS)))
    n = [_d16s_pp_mul(v, rr) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for m in range(4):
            for e in range(2):
                src = 8 * m + 2 * t + e
                s = _d16s_pp_shfl_idx_f32(sn, src)
                co = _d16s_pp_shfl_idx_f32(cs, src)
                ev, od = n[4 * m + 2 * e], n[4 * m + 2 * e + 1]
                y += [_d16s_pp_sub(_d16s_pp_mul(ev, co), _d16s_pp_mul(od, s)), _d16s_pp_add(_d16s_pp_mul(ev, s), _d16s_pp_mul(od, co))]
    return y


@cute.jit
def _d16s_ol_new_row(w, sn: Float32, cs: Float32, ks: Float32, vs: Float32, krow: Int64, vrow: Int64, slot: Int32,
                kk: Int32, lane: Int32, ROPE: cutlass.Constexpr, VOFF: cutlass.Constexpr = _d16s_ol_TILE):
    c = lane & 7
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _d16s_pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    r = _px_rsqrt(_d16s_pp_add(ss * Float32(1.0 / _d16s_ol_D), Float32(_d16s_ol_EPS)))
    n = [_d16s_pp_mul(v, r) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for j in cutlass.range_constexpr(4):
            s = _d16s_pp_shfl_idx_f32(sn, c * 4 + j)
            co = _d16s_pp_shfl_idx_f32(cs, c * 4 + j)
            e, o = n[2 * j], n[2 * j + 1]
            y += [_d16s_pp_sub(_d16s_pp_mul(e, co), _d16s_pp_mul(o, s)), _d16s_pp_add(_d16s_pp_mul(e, s), _d16s_pp_mul(o, co))]
    keys = y
    if lane < 16:
        rk = _d16s_pp_rcp(ks)
        q = [_d16s_pp_div(v, ks, rk) for v in keys]
        w0, w1 = _d16s_pp_e4m3x4(q[0], q[1], q[2], q[3]), _d16s_pp_e4m3x4(q[4], q[5], q[6], q[7])
        _px_stg_v2(krow + Int64(lane * 8), w0, w1)
        _d16s_ol_sts64(slot + ((((lane >> 1) ^ (kk & 7)) << 4) + (lane & 1) * 8), w0, w1)
    else:
        rv = _d16s_pp_rcp(vs)
        q = [_d16s_pp_div(v, vs, rv) for v in x]
        w0, w1 = _d16s_pp_e4m3x4(q[0], q[1], q[2], q[3]), _d16s_pp_e4m3x4(q[4], q[5], q[6], q[7])
        lv = lane - 16
        _px_stg_v2(vrow + Int64(lv * 8), w0, w1)
        _d16s_ol_sts64(slot + VOFF + ((((lv >> 1) ^ (kk & 7)) << 4) + (lv & 1) * 8), w0, w1)


# Group ig's k-th tile (ig + NIG k), rows from its page-table entries pts[4 k ..] (already in registers).
@cute.jit
def _d16s_ol_issue_k(k: cutlass.Constexpr, ig: Int32, NIG: cutlass.Constexpr, ntiles: Int32, issuer: Int32, dseq: Int32,
                     pts, ring: Int32, mbar: Int32, kb: Int64, vb: Int64, t128: Int32, SST: cutlass.Constexpr,
                     VOFF: cutlass.Constexpr):
    tt = ig + k * NIG
    if (tt < ntiles) & (issuer != 0):
        rows = []
        for i in cutlass.range_constexpr(4):
            off = k * NIG * _d16s_ol_TK + 16 * i
            rows.append(_d16s_ad_sel_i32(Int32(dseq == off), Int32(_d16s_ol_NEW), pts[k * 4 + i]))
        _d16s_ol_issue_tile_rt(tt, ring, mbar, kb, vb, rows, t128, SST, VOFF)


@cute.jit
def _d16s_ol_issue_tile_rt(tile: Int32, ring: Int32, mbar: Int32, kb: Int64, vb: Int64, rows, t: Int32,
                      SST: cutlass.Constexpr = 2 * _d16s_ol_TILE, VOFF: cutlass.Constexpr = _d16s_ol_TILE):
    st = ring + tile * SST
    ch = t & 7
    kk0 = t >> 3
    dst0 = st + kk0 * _d16s_ol_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        _d16s_ol_cp_row(dst0 + 16 * i * _d16s_ol_ROWB, rows[i], kb, vb, VOFF)
    _px_cp_async_mbar_arrive(mbar + tile * 8)


_d16s_ol_CROW = 68  # floats per slot: O[64], m, l, 2 of pad
_d16s_ol_CBYTES = (_d16s_ol_D + 2) * 4


@cute.jit
def _d16s_ol_merge_cluster(xs: Int32, mOut: cute.Tensor, g01, g23, vs: Float32, b: Int32, row: Int32, rloc: Int32,
                      ns: Int32, lane: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr,
                      SPLITS: cutlass.Constexpr, RPC: cutlass.Constexpr, PERM: cutlass.Constexpr = False):
    q = lane >> 3
    dg = lane & 7
    neg_inf = Float32(_d16s_ol_NEG_INF)
    zero = Float32(0.0)
    ms, ls, os = [], [], []
    for k in cutlass.range_constexpr((SPLITS + 3) // 4):
        s = q + 4 * k
        live = s < ns
        base = xs + ((cutlass.min(s, Int32(SPLITS - 1)) * RPC + rloc) * _d16s_ol_CROW) * 4
        ms.append(cutlass.select_(live, _px_lds_f32(base + 64 * 4), neg_inf))
        ls.append(cutlass.select_(live, _px_lds_f32(base + 65 * 4), zero))
        w = list(_px_lds128(base + 16 * dg)) + list(_px_lds128(base + 128 + 16 * dg))
        os.append([cutlass.select_(live, _d16s_ol_bits_f32(x), zero) for x in w])
    mx = _d16s_cb_max_tree(ms)
    for off in (8, 16):
        mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    acc = [zero] * 8
    lsum = zero
    for k in cutlass.range_constexpr((SPLITS + 3) // 4):
        live = ms[k] > neg_inf
        wk = _d16s_cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + wk * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + wk * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
    inv = vs * _d16s_cb_rcp(lsum)
    o = [_d16s_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _d16s_ol_D, _d16s_ol_EPS))
    gv = list(_d16s_cb_bf16x2_f32(g01[0])) + list(_d16s_cb_bf16x2_f32(g01[1])) + list(_d16s_cb_bf16x2_f32(g23[0])) \
        + list(_d16s_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _d16s_cb_sigmoid(gv[i]) for i in range(8)]
    if q == 0:
        dst = _px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _d16s_ol_D + (8 if const_expr(PERM) else 4) * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + (8 if const_expr(PERM) else 64), _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


_d16s_ol_WG_SLOT = 20 * 32 * 4  # bytes: 20 words per lane (O^T 16, m 2, l 2)


@dsl_user_op
def _d16s_ol_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _d16s_ol_movmatrix(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;", "=r,r"))


@dsl_user_op
def _d16s_ol_p2_f16x2(s0: Float32, s1: Float32, sl2: Float32, nm0: Float32, nm1: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (s0, s1, sl2, nm0, nm1)],
                         "{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $5;\n\t"
                         "ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}",
                         "=r,f,f,f,f,f"))


# Generic-proxy smem writes before later wgmma reads.
def _d16s_ol_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


# Not committed: the caller commits and waits.
def _d16s_ol_wg_qk(tiled_mma, acc, tCrK, tCrQ, hh, s):
    atom = cute.make_mma_atom(tiled_mma.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in range(2):
        cute.gemm(atom, acc, tCrK[None, None, 2 * hh + kq, s], tCrQ[None, None, 2 * hh + kq], acc)
        atom.set(warpgroup.Field.ACCUMULATE, True)


def _d16s_ol_wg_v_frags(vst, hh, w4, lane):
    g = lane >> 2
    t = lane & 3
    ch = 4 * hh + (g >> 1)
    rv = []
    for dk in (0, 1, 8, 9):
        key = 16 * w4 + 2 * t + dk
        rv.append(_px_lds64(vst + key * _d16s_ol_ROWB + ((ch ^ (key & 7)) << 4) + 8 * (g & 1)))
    a = [[None] * 4 for _ in range(4)]
    for q in range(2):
        for half in range(2):
            f0, f1 = _d16s_ad_e4m3x4_f16x2(_d16s_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x5140))
            f2, f3 = _d16s_ad_e4m3x4_f16x2(_d16s_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x7362))
            a[0][2 * q + half] = f0
            a[1][2 * q + half] = f1
            a[2][2 * q + half] = f2
            a[3][2 * q + half] = f3
    return a


@cute.jit
def _d16s_ol_wg_tile(tiled_mma: cute.TiledMma, acc: cute.Tensor, tCrK: cute.Tensor, tCrQ: cute.Tensor, stg: Int32,
                hh: Int32, vst: Int32, kt: Int32, c1: Int32, o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor,
                sl2: Float32, w4: Int32, lane: Int32):
    g = lane >> 2
    warpgroup.fence()
    _d16s_ol_wg_qk(tiled_mma, acc, tCrK, tCrQ, hh, stg)
    warpgroup.commit_group()
    a = _d16s_ol_wg_v_frags(vst, hh, w4, lane)  # converted while the wgmmas run
    warpgroup.wait_group(0)
    # At L = 1 a split's keys are all in the window: only c1 masks.
    k0 = kt + 16 * w4 + g
    for v1 in cutlass.range_constexpr(2):
        ok = Int32(k0 + 8 * v1 < c1)
        for v0 in cutlass.range_constexpr(2):
            acc[2 * v1 + v0] = _d16s_ad_keep_or_ninf(ok, acc[2 * v1 + v0])
    nm = []
    alpha = []
    for c in cutlass.range_constexpr(2):
        mx = _d16s_ad_fmax(acc[c], acc[2 + c])
        for off in (4, 8, 16):
            mx = _d16s_ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        m_old = wm[c]
        m_new = _d16s_ad_fmax(m_old, mx * sl2)
        m_use = _d16s_ad_finite_or_zero(m_new)
        alpha.append(_d16s_ad_ex2(m_old - m_use))
        wm[c] = m_new
        nm.append(Float32(0.0) - m_use)
    pk0 = _d16s_ol_p2_f16x2(acc[0], acc[1], sl2, nm[0], nm[1])
    pk1 = _d16s_ol_p2_f16x2(acc[2], acc[3], sl2, nm[0], nm[1])
    if _d16s_ad_any_below_one(_d16s_ad_fmin(alpha[0], alpha[1])) != 0:
        for e in cutlass.range_constexpr(16):
            o[e] = o[e] * alpha[e & 1]
        for c in cutlass.range_constexpr(2):
            wl[c] = wl[c] * alpha[c]
    b0 = _d16s_ol_movmatrix(pk0)
    b1 = _d16s_ol_movmatrix(pk1)
    for i in cutlass.range_constexpr(4):
        d = _d16s_ad_mma_f16(a[i], b0, b1, [o[4 * i + e] for e in range(4)])
        for e in cutlass.range_constexpr(4):
            o[4 * i + e] = d[e]
    d = _d16s_ad_mma_f16([Int32(_d16s_ol_ONES16)] * 4, b0, b1, [wl[0], wl[1], wl[0], wl[1]])
    wl[0] = d[0]
    wl[1] = d[1]


@cute.jit
def _d16s_ol_wg_pair(tiled_mma: cute.TiledMma, acc0: cute.Tensor, acc1: cute.Tensor, tCrK: cute.Tensor,
                tCrQ: cute.Tensor, stg: Int32, hh: Int32, vst: Int32, kt: Int32, c1: Int32, o: cute.Tensor,
                wl: cute.Tensor, wm: cute.Tensor, sl2: Float32, w4: Int32, lane: Int32, FIRST: cutlass.Constexpr):
    g = lane >> 2
    warpgroup.fence()
    _d16s_ol_wg_qk(tiled_mma, acc0, tCrK, tCrQ, hh, stg)
    _d16s_ol_wg_qk(tiled_mma, acc1, tCrK, tCrQ, hh, stg + 1)
    warpgroup.commit_group()
    a0 = _d16s_ol_wg_v_frags(vst, hh, w4, lane)
    a1 = _d16s_ol_wg_v_frags(vst + _d16s_ol_TILE, hh, w4, lane)
    warpgroup.wait_group(0)
    sv = [acc0[e] for e in range(4)] + [acc1[e] for e in range(4)]
    k0 = kt + 16 * w4 + g
    for s in cutlass.range_constexpr(2):
        for v1 in cutlass.range_constexpr(2):
            ok = Int32(k0 + 64 * s + 8 * v1 < c1)
            for v0 in cutlass.range_constexpr(2):
                sv[4 * s + 2 * v1 + v0] = _d16s_ad_keep_or_ninf(ok, sv[4 * s + 2 * v1 + v0])
    nm = []
    alpha = []
    for c in cutlass.range_constexpr(2):
        mx = _d16s_ad_fmax(_d16s_ad_fmax(sv[c], sv[2 + c]), _d16s_ad_fmax(sv[4 + c], sv[6 + c]))
        for off in (4, 8, 16):
            mx = _d16s_ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        if const_expr(FIRST):
            wm[c] = mx * sl2
            nm.append(Float32(0.0) - _d16s_ad_finite_or_zero(mx * sl2))
        else:
            m_old = wm[c]
            m_new = _d16s_ad_fmax(m_old, mx * sl2)
            m_use = _d16s_ad_finite_or_zero(m_new)
            alpha.append(_d16s_ad_ex2(m_old - m_use))
            wm[c] = m_new
            nm.append(Float32(0.0) - m_use)
    zero = Float32(0.0)
    d = [[zero] * 4 for _ in range(4)]
    dl = [zero] * 4
    if const_expr(not FIRST):
        if _d16s_ad_any_below_one(_d16s_ad_fmin(alpha[0], alpha[1])) != 0:
            for e in cutlass.range_constexpr(16):
                o[e] = o[e] * alpha[e & 1]
            for c in cutlass.range_constexpr(2):
                wl[c] = wl[c] * alpha[c]
        d = [[o[4 * i + e] for e in range(4)] for i in range(4)]
        dl = [wl[0], wl[1], wl[0], wl[1]]
    aa = [a0, a1]
    for s in cutlass.range_constexpr(2):
        b0 = _d16s_ol_movmatrix(_d16s_ol_p2_f16x2(sv[4 * s], sv[4 * s + 1], sl2, nm[0], nm[1]))
        b1 = _d16s_ol_movmatrix(_d16s_ol_p2_f16x2(sv[4 * s + 2], sv[4 * s + 3], sl2, nm[0], nm[1]))
        a = aa[s]
        for i in cutlass.range_constexpr(4):
            d[i] = _d16s_ad_mma_f16(a[i], b0, b1, d[i])
        dl = _d16s_ad_mma_f16([Int32(_d16s_ol_ONES16)] * 4, b0, b1, dl)
    for i in cutlass.range_constexpr(4):
        for e in cutlass.range_constexpr(4):
            o[4 * i + e] = d[i][e]
    wl[0] = dl[0]
    wl[1] = dl[1]


# 20-word lane stride: no bank conflicts.
@cute.jit
def _d16s_ol_wg_hand_over(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xo: Int32):
    for j in cutlass.range_constexpr(4):
        _d16s_ad_sts_v4_f32(xo + 16 * j, o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3])
    _d16s_ad_sts_v4_f32(xo + 64, wm[0], wm[1], wl[0], wl[1])


@cute.jit
def _d16s_ol_wg_take_over(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xh: Int32):
    w = [[_d16s_ol_bits_f32(x) for j in range(5) for x in _px_lds128(xh + s * _d16s_ol_WG_SLOT + 16 * j)] for s in range(3)]
    for c in cutlass.range_constexpr(2):
        ms = [w[s][16 + c] for s in range(3)]
        m_all = _d16s_ad_fmax(_d16s_ad_fmax(wm[c], ms[0]), _d16s_ad_fmax(ms[1], ms[2]))
        m_use = _d16s_ad_finite_or_zero(m_all)
        a0 = _d16s_ad_ex2(wm[c] - m_use)
        a = [_d16s_ad_ex2(ms[s] - m_use) for s in range(3)]
        for i in cutlass.range_constexpr(8):
            e = 2 * i + c
            acc = o[e] * a0
            for s in cutlass.range_constexpr(3):
                acc = acc + w[s][e] * a[s]
            o[e] = acc
        lacc = wl[c] * a0
        for s in cutlass.range_constexpr(3):
            lacc = lacc + w[s][18 + c] * a[s]
        wl[c] = lacc
        wm[c] = m_all


# PERM slot order: each st.async writes 128 contiguous bytes per row.
@cute.jit
def _d16s_ol_wg_put_cluster(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xs: Int32, cmb: Int32, split: Int32,
                       hh: Int32, lane: Int32, RPC: cutlass.Constexpr):
    g = lane >> 2
    t = lane & 3
    for c in cutlass.range_constexpr(2):
        row = hh * _d16s_ol_G + 2 * t + c
        slot = xs + ((split * RPC + row % RPC) * _d16s_ol_CROW) * 4
        rank = row // RPC
        dst = _d16s_ol_mapa(slot + 16 * g, rank)
        rmb = _d16s_ol_mapa(cmb, rank)
        _d16s_ol_sta_v4(dst, rmb, o[c], o[4 + c], o[8 + c], o[12 + c])
        _d16s_ol_sta_v4(dst + 128, rmb, o[2 + c], o[6 + c], o[10 + c], o[14 + c])
        if g == 0:
            _d16s_ol_sta_v2(_d16s_ol_mapa(slot + 64 * 4, rank), rmb, wm[c], wl[c])


def _d16s_ol_hosts(L, HQ, SPLITS):
    rows = L * HQ
    nh = 1
    while nh * 2 <= min(SPLITS, rows) and rows % (nh * 2) == 0:
        nh *= 2
    rpc = rows // nh
    assert rpc <= 16 and 16 % rpc == 0, (L, HQ, SPLITS)
    return nh, 16 // rpc


def _d16s_ol_merge_kind(L, HQ, SPLITS):
    last_bytes = SPLITS * L * HQ * (_d16s_ol_D * 4 + 8)
    return _d16s_ol_LAST if last_bytes <= _d16s_ol_LAST_MAX_BYTES and L * HQ == 16 else _d16s_ol_HOST


@cute.kernel
def _d16s_ol_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, tiled_mma: cute.TiledMma, sK_layout: cute.ComposedLayout,
               sQ_layout: cute.ComposedLayout, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               NWG: cutlass.Constexpr, NS: cutlass.Constexpr, NRW: cutlass.Constexpr,
               WG1: cutlass.Constexpr):
    RING = NS > 0
    NT = (CHUNK + _d16s_ol_TK - 1) // _d16s_ol_TK
    NSTG = NS if const_expr(RING) else NT
    NTH = _d16s_ol_THREADS * NWG
    MT = 1 if const_expr(L == 1) else 2
    R = 1 if const_expr(L == 1) else 2
    M = L * _d16s_ol_G
    W = (2 * HQ + 2 * HKV) * _d16s_ol_D
    ROPE = WINDOW > 0
    LAST = MERGE == _d16s_ol_LAST
    CLU = MERGE == _d16s_ol_CLUSTER
    RPC = (L * HQ + SPLITS - 1) // SPLITS  # rows merged per CTA; the last ranks may hold fewer
    NH, SL = _d16s_ol_hosts(L, HQ, SPLITS)
    tid, _, _ = cute.arch.thread_idx()
    split, b, _ = cute.arch.block_idx()
    nsplit, nb, _ = cute.arch.grid_dim()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    t128 = tid
    grp = Int32(0)
    if const_expr(NWG > 1):
        t128 = tid & (_d16s_ol_THREADS - 1)
        grp = warp >> 2
    h = warp & 1
    sub = (warp >> 1) & 1
    width = mPT.shape[1]
    qkv = _px_addr(mQKV)

    smem = cutlass.memory.SmemAllocator()
    ring_p = smem.allocate_array(Uint8, num_elems=NSTG * 2 * _d16s_ol_TILE, byte_alignment=1024 if WG1 else 128)
    ring = ring_p.toint()
    SST = _d16s_ol_TILE if const_expr(WG1) else 2 * _d16s_ol_TILE
    VOFF = NSTG * _d16s_ol_TILE
    mbar = smem.allocate_array(Int64, num_elems=NSTG, byte_alignment=8).toint()
    srows = smem.allocate_array(Int32, num_elems=NT * _d16s_ol_TK, byte_alignment=16).toint()
    red = smem.allocate_array(Float32, num_elems=_d16s_ol_red_floats(MERGE, SL), byte_alignment=16).toint()
    flag = smem.allocate_array(Int32, num_elems=4, byte_alignment=16).toint()
    xo = ring
    NXS = 2 * NWG - 1
    xo = smem.allocate_array(Float32, num_elems=2 * 3 * _d16s_ol_WG_SLOT // 4, byte_alignment=16).toint()
    qsm = flag
    q_p = ring_p
    q_p = smem.allocate_array(Uint8, num_elems=_d16s_ol_G * _d16s_ol_ROWB, byte_alignment=1024)  # e4m3, 128-byte swizzle
    qsm = q_p.toint()
    nrow = flag
    xs = flag
    cmb = flag
    if const_expr(CLU):
        # One slot per (split, row) merged here, its bytes counted on cmb.
        xs = smem.allocate_array(Float32, num_elems=SPLITS * RPC * _d16s_ol_CROW, byte_alignment=16).toint()
        cmb = smem.allocate_array(Int64, num_elems=1, byte_alignment=8).toint()

    TRACE = PLANT in ("trace", "tracenc")
    NOCOMP = PLANT == "tracenc"
    ts = []
    tsm = flag
    n = _d16s_ol_ldg_i32(_px_addr(mLen) + Int64(b) * 4)
    qown = Int32(1)
    pown = Int32(1)
    if const_expr(L == 1):
        qown = Int32(warp < 2)
        pown = qown | Int32(warp == NRW)
    qw = []
    qpos = []
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            j = 0 if const_expr(L == 1) else 2 * (2 * sub + i) + r
            src = qkv + ((Int64(b * L + j) * W + (h * _d16s_ol_G + g) * _d16s_ol_D + 4 * t) * 2)
            words = []
            for m in cutlass.range_constexpr(4):
                a, c = _d16s_ol_ldg_v2_if(src + 32 * m, qown)
                words += [a, c]
            qw.append(words)
            if const_expr(ROPE):
                qpos.append(_d16s_ol_ldg_i64_if(_px_addr(mPos) + Int64(b * L + j) * 8, pown))
    NR = 1 if const_expr(L == 1) else 2
    nown = Int32(1)
    if const_expr(L == 1):
        nown = Int32(warp == NRW)
    nw, nloc = [], []
    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        nw.append(_d16s_ol_ldg_v4_if(qkv + (Int64(b * L + j) * W + HQ * _d16s_ol_D + lane * 8) * 2, nown))
        nloc.append(_d16s_ol_ldg_i64_if(_px_addr(mLoc) + Int64(b * L + j) * 8, nown))
    ks = _d16s_pp_ldg_f32(_px_addr(mKs))
    vs = _d16s_pp_ldg_f32(_px_addr(mVs))
    row0 = Int32(0)
    is_host = Int32(1)
    row0 = split * RPC  # warp w < nrows merges row row0 + w
    nrows = Int32(RPC)
    mrow = row0 + cutlass.min(warp, Int32(RPC - 1))
    if const_expr((L * HQ) % SPLITS != 0):
        nrows = cutlass.max(cutlass.min(Int32(RPC), Int32(L * HQ) - row0), Int32(0))
        mrow = row0 + cutlass.min(warp, cutlass.max(nrows - 1, Int32(0)))
    PERM = CLU and WG1 > 0
    gate = qkv + (Int64(b * L + mrow // HQ) * W + (HQ + 2 * HKV) * _d16s_ol_D + (mrow % HQ) * _d16s_ol_D
                  + (8 if const_expr(PERM) else 4) * (t128 & 7)) * 2
    gown = is_host & Int32(tid < _d16s_ol_THREADS)
    if const_expr(CLU):
        gown = Int32(warp < nrows)
    g01 = _d16s_ol_ldg_v2_if(gate, gown)
    g23 = _d16s_ol_ldg_v2_if(gate + (8 if const_expr(PERM) else 64), gown)
    pt_base = _px_addr(mPT) + Int64(b) * Int64(width) * 4
    kq = t128 >> 3
    NPT = (NT * _d16s_ol_TK + NTH - 1) // NTH
    chunk = Int32(CHUNK)
    slice_ = []
    if tid == 0:
        for i in cutlass.range_constexpr(NSTG):
            _px_mbar_init(mbar + i * 8, Int32(_d16s_ol_THREADS))
        if const_expr(CLU):
            _px_mbar_init(cmb, Int32(1))
        cute.arch.mbarrier_init_fence()  # init visible to the CTA and cluster peers
    if const_expr(CLU):
        _d16s_ol_cluster_arrive_relaxed()
    if const_expr(ROPE):
        cute.arch.barrier()  # mbarrier inits before any arrive; no load waits here

    seq = n - L
    lo0 = Int32(0)
    if const_expr(ROPE):
        lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * chunk
    c1 = cutlass.min(n, c0 + chunk)
    ns = (n - lo0 + chunk - 1) // chunk  # coverage keeps it <= SPLITS
    ntiles = (cutlass.max(c1 - c0, Int32(0)) + _d16s_ol_TK - 1) // _d16s_ol_TK
    if const_expr(CLU):
        if tid == 0:
            _d16s_ol_mbar_expect_tx(cmb, ns * nrows * _d16s_ol_CBYTES)  # each split with keys sends its rows here

    NIG = 1 if const_expr(WG1 and RING) else NWG
    NK0 = (NSTG + NIG - 1) // NIG
    ig = cutlass.min(grp, Int32(NIG - 1))
    issuer = Int32(grp < NIG)
    # Thread t128 of group ig loads keys kbase + off, off = 64 NIG k + 16 i: one base address, immediate offsets
    # (page size 1). The step's key (L = 1) is below c1 whenever it falls in this chunk.
    kbase = c0 + ig * _d16s_ol_TK + kq
    nrem = c1 - kbase
    dseq = seq - kbase
    pta = pt_base + Int64(kbase) * 4
    pts = []
    for k in cutlass.range_constexpr(NK0):
        for i in cutlass.range_constexpr(4):
            off = k * NIG * _d16s_ol_TK + 16 * i
            pts.append(_d16s_ol_ldg_i32_off(pta, 4 * off, Int32(off < nrem)))

    kc = _px_addr(mK)
    vc = _px_addr(mV)
    ch16 = Int64((t128 & 7) * 16)
    kb = kc + ch16
    vb = vc + ch16
    # Lookahead: with LAP, each group issues its tiles of pairs 0 .. LA - 1 here and of pair j + LA once pair j landed.
    LA = _d16s_os_LOOKAHEAD
    LAP = WG1 == 2 and not RING and 0 < LA < NK0
    for k in cutlass.range_constexpr(LA if LAP else NK0):
        _d16s_ol_issue_k(k, ig, NIG, ntiles, issuer, dseq, pts, ring, mbar, kb, vb, t128, SST, VOFF)

    qa = cute.make_rmem_tensor((MT * 16,), Int32)
    sn = [Float32(0.0)] * (MT * R)
    cs = [Float32(0.0)] * (MT * R)
    if const_expr(ROPE):
        inv_freq = _d16s_pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _d16s_ol_D)))
    for i in cutlass.range_constexpr(MT):
        for r in cutlass.range_constexpr(R):
            if const_expr(ROPE):
                sn[i * R + r], cs[i * R + r] = _d16s_pp_sincos(_d16s_pp_mul(_d16s_pp_f32_s64(qpos[i * R + r]), inv_freq))
    if qown != 0:
        y = _d16s_ol_query_y(qw[0], sn[0], cs[0], t, ROPE)
        for m in cutlass.range_constexpr(4):
            _px_sts32(qsm + g * _d16s_ol_ROWB + (((4 * h + m) ^ g) << 4) + 4 * t,
                      _d16s_ol_e4m3x4(y[4 * m], y[4 * m + 1], y[4 * m + 2], y[4 * m + 3]))
        _d16s_ol_fence_proxy_async()
    if const_expr(R == 1):
        for m in cutlass.range_constexpr(4):
            qa[m * 4 + 1] = Int32(0)
            qa[m * 4 + 3] = Int32(0)

    for u in cutlass.range_constexpr(NR):
        j = 0 if const_expr(L == 1) else 2 * warp + u
        p = seq + j
        take = Int32(warp == NRW) & Int32(p >= c0) & Int32(p < c1)
        sn_u = sn[0]
        cs_u = cs[0]
        if take != 0:
            kk = p - c0
            slot = ring + (kk >> 6) * SST + (kk & 63) * _d16s_ol_ROWB
            row = nloc[u] * (HKV * _d16s_ol_D)
            _d16s_ol_new_row(nw[u], sn_u, cs_u, ks, vs, _px_addr(mK) + row, _px_addr(mV) + row, slot, kk & 7, lane,
                        ROPE, VOFF)
            if const_expr(WG1):
                _d16s_ol_fence_proxy_async()  # the K row's st.shared before the groups' wgmma reads

    sl2 = scale_log2 * ks
    cute.arch.barrier()  # new rows in their tiles, query fragments in qsm

    o = cute.make_rmem_tensor((MT * 8 * R * 2,), Float32)
    ol = cute.make_rmem_tensor((MT * R,), Float32)
    mrun = cute.make_rmem_tensor((MT * R,), Float32)
    for k in cutlass.range_constexpr(MT * 8 * R * 2):
        o[k] = Float32(0.0)
    for k in cutlass.range_constexpr(MT * R):
        ol[k] = Float32(0.0)
        mrun[k] = Float32(_d16s_ol_NEG_INF)
    wo = cute.make_rmem_tensor((16,), Float32)
    wl = cute.make_rmem_tensor((2,), Float32)
    wm = cute.make_rmem_tensor((2,), Float32)
    w4 = warp & 3
    # Both groups compute every tile, group grp on kv head grp.
    for k in cutlass.range_constexpr(16):
        wo[k] = Float32(0.0)
    for c in cutlass.range_constexpr(2):
        wl[c] = Float32(0.0)
        wm[c] = Float32(_d16s_ol_NEG_INF)
    sK = cute.make_tensor(cute.recast_ptr(ring_p, sK_layout.inner, dtype=_d16s_ol_FP8), sK_layout.outer)
    sQ = cute.make_tensor(cute.recast_ptr(q_p, sQ_layout.inner, dtype=_d16s_ol_FP8), sQ_layout.outer)
    thr = tiled_mma.get_slice(t128)
    tCrK = thr.make_fragment_A(thr.partition_A(sK))
    tCrQ = thr.make_fragment_B(thr.partition_B(sQ))
    acc = cute.make_rmem_tensor(thr.partition_shape_C((_d16s_ol_TK, _d16s_ol_G)), Float32)
    stg = Int32(0)
    par = Int32(0)
    it0 = Int32(0)
    if const_expr(WG1 == 2):
        acc1 = cute.make_rmem_tensor(thr.partition_shape_C((_d16s_ol_TK, _d16s_ol_G)), Float32)
        npr = ntiles >> 1
        if npr > 0:
            _px_mbar_wait(mbar, Int32(0))
            _px_mbar_wait(mbar + 8, Int32(0))
            if const_expr(LAP):
                if const_expr(PLANT in ("laskew", "laskewc")):
                    if grp == 1:
                        _d16s_x_spin(Int32(_d16s_x_SKEW_NS))
                _d16s_ol_issue_k(LA, ig, NIG, ntiles, issuer, dseq, pts, ring, mbar, kb, vb, t128, SST, VOFF)
            if const_expr(not NOCOMP):
                _d16s_ol_wg_pair(tiled_mma, acc, acc1, tCrK, tCrQ, Int32(0), grp, ring + VOFF, c0, c1, wo, wl, wm,
                            sl2, w4, lane, True)
            stg = Int32(2 % NSTG)
            par = Int32(2 // NSTG)
        for ip in cutlass.range(cutlass.max(npr - 1, Int32(0)), unroll=1):
            it = 2 * ip + 2
            _px_mbar_wait(mbar + stg * 8, par)
            if const_expr(PLANT == "laskewc"):
                if (grp == 1) | (ip + 1 < LA):
                    _px_mbar_wait(mbar + (stg + 1) * 8, par)
            else:
                _px_mbar_wait(mbar + (stg + 1) * 8, par)
            if const_expr(LAP):
                for k in cutlass.range_constexpr(LA + 1, NK0):
                    if ip + 1 + LA == k:
                        if const_expr(PLANT in ("laskew", "laskewc")):
                            if grp == 1:
                                _d16s_x_spin(Int32(_d16s_x_SKEW_NS))
                        _d16s_ol_issue_k(k, ig, NIG, ntiles, issuer, dseq, pts, ring, mbar, kb, vb, t128, SST, VOFF)
            if const_expr(not NOCOMP):
                _d16s_ol_wg_pair(tiled_mma, acc, acc1, tCrK, tCrQ, stg, grp, ring + VOFF + stg * SST, c0 + it * _d16s_ol_TK,
                            c1, wo, wl, wm, sl2, w4, lane, False)
            stg = stg + 2
            if stg >= NSTG:
                stg = stg - NSTG
                par = par ^ 1
        it0 = 2 * npr
    for j in cutlass.range(ntiles - it0, unroll=1):
        it = it0 + j
        _px_mbar_wait(mbar + stg * 8, par)
        if const_expr(not NOCOMP):
            _d16s_ol_wg_tile(tiled_mma, acc, tCrK, tCrQ, stg, grp, ring + VOFF + stg * SST, c0 + it * _d16s_ol_TK, c1, wo,
                        wl, wm, sl2, w4, lane)
        stg = stg + 1
        if stg >= NSTG:
            stg = stg - NSTG
            par = par ^ 1


    prow = ((b * HKV + h) * SPLITS + split) * M
    # Per-group named barrier: neither group waits for the other.
    xh = xo + grp * (3 * _d16s_ol_WG_SLOT) + lane * 80
    if w4 != 0:
        _d16s_ol_wg_hand_over(wo, wl, wm, xh + (w4 - 1) * _d16s_ol_WG_SLOT)
        cute.arch.barrier_arrive(barrier_id=2 + grp, number_of_threads=_d16s_ol_THREADS)
    else:
        cute.arch.barrier(barrier_id=2 + grp, number_of_threads=_d16s_ol_THREADS)
    _d16s_ol_cluster_wait()  # peers started (they arrive at entry): smem writable
    if ntiles > 0:
        if w4 == 0:
            _d16s_ol_wg_take_over(wo, wl, wm, xh)
            if const_expr(PLANT in ("cskew", "cskewc")):
                if (split & 1) != 0:
                    _d16s_x_spin(Int32(_d16s_x_SKEW_NS))
            _d16s_ol_wg_put_cluster(wo, wl, wm, xs, cmb, split, grp, lane, RPC)

    ctr = _px_addr(mCtr)
    # Wait for all bytes first: no peer may still write this CTA's smem when it exits.
    if warp < nrows:
        if const_expr(PLANT not in ("nowait", "cskewc")):
            _d16s_ol_mbar_wait_cluster(cmb, Int32(0))
    if warp < nrows:
        _d16s_ol_merge_cluster(xs, mOut, g01, g23, vs, b, row0 + warp, warp, ns, lane, L, HQ, SPLITS, RPC, PERM)
        if const_expr(PLANT in ("nowait", "cskewc")):
            _d16s_ol_mbar_wait_cluster(cmb, Int32(0))


def _d16s_ol_red_floats(MERGE, SL):
    return _d16s_ol_RED_FLOATS


def _d16s_ol_smem_bytes(L, CHUNK, NWG=1, MERGE=None, SPLITS=1, NS=0, WG1=0):
    nt = (CHUNK + _d16s_ol_TK - 1) // _d16s_ol_TK
    stages = NS or nt
    xo = 2 * 3 * _d16s_ol_WG_SLOT + 2 * 1024
    sl = 0
    return (stages * 2 * _d16s_ol_TILE + stages * 8 + nt * _d16s_ol_TK * 4 + 2 * _d16s_ol_ROWB + _d16s_ol_red_floats(MERGE, sl) * 4 + 16
            + (xo) + 16 * len(_d16s_ol_TRACE_POINTS)
            + (SPLITS * ((L * 16 + SPLITS - 1) // SPLITS) * _d16s_ol_CROW * 4 + 8) + 512 + (1024))


@cute.jit
def _d16s_ol_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, stream, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               NWG: cutlass.Constexpr, NS: cutlass.Constexpr, NRW: cutlass.Constexpr,
               WG1: cutlass.Constexpr):
    cluster = {"cluster": [SPLITS, 1, 1]}
    K = cute.nvgpu.OperandMajorMode.K
    tiled_mma = sm90_utils.make_trivial_tiled_mma(_d16s_ol_FP8, _d16s_ol_FP8, K, K, Float32, (1, 1, 1), (_d16s_ol_TK, _d16s_ol_G))
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _d16s_ol_FP8),
                                   (_d16s_ol_TK, _d16s_ol_ROWB, NS or (CHUNK + _d16s_ol_TK - 1) // _d16s_ol_TK), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _d16s_ol_FP8), (_d16s_ol_G, _d16s_ol_ROWB), (0, 1))
    _d16s_ol_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mO, mM, mL, mCtr, mOut, scale_log2, theta, tiled_mma,
               sK_layout, sQ_layout, L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW,
               WG1).launch(
        grid=(SPLITS, mLen.shape[0], 1), block=(_d16s_ol_THREADS * NWG, 1, 1),
        smem=_d16s_ol_smem_bytes(L, CHUNK, NWG, MERGE, SPLITS, NS, WG1), stream=stream, **cluster,
        min_blocks_per_mp=_d16s_ol_OCCUPANCY, preferred_smem_carveout=100)


_d16s_ol_compiled = {}
_d16s_ol_slots = {}
_d16s_ol_COUNTERS = None


def _d16s_ol_counters():
    global _d16s_ol_COUNTERS
    if _d16s_ol_COUNTERS is None:
        _d16s_ol_COUNTERS = torch.zeros(_d16s_ol_NUM_COUNTERS, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _d16s_ol_COUNTERS


def _d16s_ol_slot(key):
    if key not in _d16s_ol_slots:
        _d16s_ol_slots[key] = len(_d16s_ol_slots) * _d16s_ol_SLOTS_PER_INSTANCE
        assert _d16s_ol_slots[key] + _d16s_ol_SLOTS_PER_INSTANCE <= _d16s_ol_NUM_COUNTERS
    return _d16s_ol_slots[key]


def _d16s_ol_fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


# WG1 2: a ring's NS is even, so a tile pair never wraps.
def _d16s_ol_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE=None, PREFETCH=1, PLANT=None, NWG=1, NS=0, NRW=0, WG1=0):
    MERGE = MERGE or _d16s_ol_merge_kind(L, HQ, SPLITS)
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW, WG1)
    if key not in _d16s_ol_compiled:
        # The tile issue assumes one new key (L 1) and one key per page.
        assert L == 1 and HKV == 2 and HQ == _d16s_ol_G * HKV and WINDOW in (0, 2048) and P == 1, key
        assert MERGE in (_d16s_ol_LAST, _d16s_ol_HOST, _d16s_ol_CLUSTER) and PLANT in _d16s_ol_PLANTS and PREFETCH in (0, 1), key
        assert 0 <= NRW < 4 and (L == 1 or NRW == 0), key
        assert WG1 == 0 or (L == 1 and NWG == 2 and MERGE in (_d16s_ol_HOST, _d16s_ol_CLUSTER)), key
        assert WG1 in (0, 1, 2) and (WG1 != 2 or NS % 2 == 0), key
        assert MERGE == _d16s_ol_HOST or L * HQ == 16, "the last arriver and the cluster merge one 16-row pass"
        # <= 16 CTAs per cluster, non-portable above 8.
        assert MERGE != _d16s_ol_CLUSTER or (L == 1 and SPLITS in (4, 6, 8, 16)), key
        # All CTAs must be co-resident, since merges wait on peers; this checks batch 1 only.
        assert NWG in (1, 2, 4) and (NWG == 1 or L == 1), key
        # NWG divides NS: a stage holds one group's tiles. NS >= 2 NWG: a barrier orders a parked row's copy.
        assert NS == 0 or (WINDOW == 0 and L == 1 and NS % NWG == 0 and 2 * NWG <= NS < (CHUNK + 63) // 64), key
        smem = _d16s_ol_smem_bytes(L, CHUNK, NWG, MERGE, SPLITS, NS, WG1)
        assert SPLITS <= _d16s_ol_SM * _d16s_ol_OCCUPANCY, (key, "the grid must fit in one wave")
        assert _d16s_ol_OCCUPANCY * (smem + _d16s_ol_SMEM_PER_CTA_FIXED) <= _d16s_ol_SMEM_PER_SM, (key, smem)
        # 512 threads leave 128 registers each.
        assert _d16s_ol_OCCUPANCY * _d16s_ol_THREADS * NWG * 128 <= _d16s_ol_REGS_PER_SM
        M, D = L * _d16s_ol_G, _d16s_ol_D
        tokens, rows, batch, width, nctr = (cute.sym_int() for _ in range(5))
        W = (2 * HQ + 2 * HKV) * D
        part = (batch, HKV, SPLITS, M, D)
        _d16s_ol_compiled[key] = cute.compile(
            _d16s_ol_launch,
            _d16s_ol_fake(BFloat16, (tokens, W), (W, 1)),
            _d16s_ol_fake(Int64, (tokens,), (1,)),
            _d16s_ol_fake(Int64, (tokens,), (1,)),
            _d16s_ol_fake(Int32, (batch,), (1,)),
            _d16s_ol_fake(Int32, (batch, width), (width, 1)),
            _d16s_ol_fake(Float32, (1,), (1,)),
            _d16s_ol_fake(Float32, (1,), (1,)),
            _d16s_ol_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d16s_ol_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d16s_ol_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _d16s_ol_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _d16s_ol_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _d16s_ol_fake(Int32, (nctr,), (1,), align=4),
            _d16s_ol_fake(BFloat16, (batch, L, HQ * D), (L * HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, NWG, NS, NRW, WG1,
            options="--enable-tvm-ffi")
        _d16s_ol_slot(key)
    return _d16s_ol_compiled[key], key


_d16s_ol_LOG2E = math.log2(math.e)
_d16s_ol_HEADS = (16, 2, 64)


def _d16s_ol_step(data, inst, part_o, part_m, part_l, out, ctr=None):
    fn, key = inst
    cfg = data["config"]
    hq, hkv, d = _d16s_ol_HEADS
    tokens = cfg["batch"] * cfg["q_len"]
    if ctr is None:
        assert key[9] not in ("trace", "tracenc"), "a trace launch writes stamps past its counters: pass its own ctr"
        base = _d16s_ol_slot(key)
        ctr = _d16s_ol_counters()[base:base + _d16s_ol_SLOTS_PER_INSTANCE]
    fn(data["qkv"].contiguous().view(tokens, -1), data["positions"], data["cache_loc"], data["cache_seqlens"], data["page_table"],
       data["k_scale"].view(1), data["v_scale"].view(1), data["k_cache"].view(torch.uint8).view(-1, hkv * d),
       data["v_cache"].view(torch.uint8).view(-1, hkv * d), part_o, part_m, part_l, ctr, out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _d16s_ol_LOG2E, float(cfg["rope_theta"]))
    return out


def _d16s_ol_buffers(data, splits):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = _d16s_ol_HEADS
    dev = data["qkv"].device
    part_o = torch.empty((batch, hkv, splits, length * hq // hkv, d), dtype=torch.float32, device=dev)
    part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    return part_o, part_m, part_l, out


if torch.cuda.is_available():
    _d16s_ol_counters()


_d16s_ce_HEADS = (16, 2, 64)


# One cluster per request, splits merged in DSMEM; all clusters must be resident at once (1 CTA per SM). 8-CTA
# clusters (15 fit) up to _d16s_ce_C8_MAX requests, 6-CTA clusters of 384 keys (17 fit) above.
_d16s_ce_C8_MAX = 15


def _d16s_ce_ob(L, window, cfg, width):
    assert L == 1 and window and 6 * 384 >= window and 8 * 256 >= window, (L, window)
    insts = {sc: _d16s_ol_get(L, window, 1, *_d16s_ce_HEADS[:2], sc[0], sc[1], _d16s_ol_CLUSTER,
                              PREFETCH=_d16s_os_PREFETCH, NWG=2, NS=0, NRW=2, WG1=2)
             for sc in ((8, 256), (6, 384))}

    def step(data):
        sc = (8, 256) if data["config"]["batch"] <= _d16s_ce_C8_MAX else (6, 384)
        return _d16s_ol_step(data, insts[sc], *_d16s_ol_buffers(data, sc[0]))

    def plan(data):
        c = data["config"]
        if ((c["num_q_heads"], c["num_kv_heads"], c["head_dim"]) == _d16s_ce_HEADS and c["page_size"] == 1
                and c["q_len"] == L and c["window"] == window and c["rope_theta"]):
            return step(data)
        return _fb_attention(data)

    return plan


_d16s_ROW = (1, 2048, 16, 86001)


def _d16s_build():
    q_len, window, batch, width = _d16s_ROW
    hq, hkv, d = _d16s_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _d16s_ce_ob(q_len, window, cfg, width)


_d16s_PLAN = _d16s_build()

# ==== module cell_d32s (bf50231bba4c) ====

# prefix: _d32s_
"""Scored cell d32s (q_len 1, sliding, batch 32): its own copy of v19's ob path, from work/w14/gen_cells.py.
_d32s_xx_name is v19's _xx_name in work/v19src (pp prep.py, ad attn_decode.py, cb combine.py, ol onelaunch.py, os
onestep.py, ce cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import math
import cutlass.utils


@dsl_user_op
def _d32s_pp_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.nc.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _d32s_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d32s_pp_f32_s64(v: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Int64)], "cvt.rn.f32.s64 $0, $1;", "=f,l"))


def _d32s_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_d32s_pp_mul = _d32s_pp_binop("mul")
_d32s_pp_add = _d32s_pp_binop("add")
_d32s_pp_sub = _d32s_pp_binop("sub")


@dsl_user_op
def _d32s_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _d32s_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d32s_pp_shfl_idx_f32(v: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32), _px_ir(src, Int32)],
                           "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", side_effects=True))


@dsl_user_op
def _d32s_pp_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(lo, Float32), _px_ir(hi, Float32)], "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _d32s_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


# Bit-exact libdevice sincosf, finite |a| < 2^32.
@dsl_user_op
def _d32s_pp_sincos(a: Float32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(a, Float32)], """{
	.reg .pred %pp_slow, %pp_any, %pp_neg, %pp_flip, %pp_odd, %pp_s2, %pp_c2;
	.reg .b32 %pp_a, %pp_j, %pp_js, %pp_e, %pp_m, %pp_w, %pp_c, %pp_p4, %pp_p5, %pp_p6, %pp_sh, %pp_hi, %pp_lo;
	.reg .b32 %pp_q, %pp_t, %pp_y, %pp_s;
	.reg .f32 %pp_fj, %pp_r, %pp_rs, %pp_z, %pp_cp, %pp_t3, %pp_sp, %pp_a1, %pp_a2;
	.reg .b64 %pp_v;
	.reg .f64 %pp_d;
	mul.rn.f32 %pp_z, $2, 0f3F22F983;
	cvt.rni.s32.f32 %pp_j, %pp_z;
	cvt.rn.f32.s32 %pp_fj, %pp_j;
	fma.rn.f32 %pp_r, %pp_fj, 0fBFC90FDA, $2;
	fma.rn.f32 %pp_r, %pp_fj, 0fB3A22168, %pp_r;
	fma.rn.f32 %pp_r, %pp_fj, 0fA7C234C5, %pp_r;
	abs.f32 %pp_z, $2;
	setp.ge.f32 %pp_slow, %pp_z, 0f47CE4780;
	vote.sync.any.pred %pp_any, %pp_slow, 0xffffffff;
	@!%pp_any bra.uni pp_sincos_poly;
	mov.b32 %pp_a, $2;
	shr.u32 %pp_e, %pp_a, 23;
	shl.b32 %pp_m, %pp_a, 8;
	or.b32 %pp_m, %pp_m, 0x80000000;
	mov.b32 %pp_w, 0x3C439041;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, 0;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xDB629599;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xF534DDC0;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xFC2757D1;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0x4E441529;
	mad.lo.cc.u32 %pp_p4, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xA2F9836E;
	mad.lo.cc.u32 %pp_p5, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_p6, %pp_w, %pp_m, 0;
	and.b32 %pp_sh, %pp_e, 31;
	shf.l.wrap.b32 %pp_hi, %pp_p5, %pp_p6, %pp_sh;
	shf.l.wrap.b32 %pp_lo, %pp_p4, %pp_p5, %pp_sh;
	shr.u32 %pp_q, %pp_hi, 30;
	shf.l.wrap.b32 %pp_y, %pp_lo, %pp_hi, 2;
	shl.b32 %pp_lo, %pp_lo, 2;
	shr.u32 %pp_t, %pp_y, 31;
	add.s32 %pp_q, %pp_t, %pp_q;
	neg.s32 %pp_t, %pp_q;
	setp.lt.s32 %pp_neg, %pp_a, 0;
	selp.b32 %pp_js, %pp_t, %pp_q, %pp_neg;
	xor.b32 %pp_t, %pp_y, %pp_a;
	shr.s32 %pp_s, %pp_y, 31;
	xor.b32 %pp_y, %pp_s, %pp_y;
	xor.b32 %pp_lo, %pp_s, %pp_lo;
	mov.b64 %pp_v, {%pp_lo, %pp_y};
	cvt.rn.f64.s64 %pp_d, %pp_v;
	mul.rn.f64 %pp_d, %pp_d, 0d3BF921FB54442D19;
	cvt.rn.f32.f64 %pp_rs, %pp_d;
	neg.f32 %pp_z, %pp_rs;
	setp.lt.s32 %pp_flip, %pp_t, 0;
	selp.f32 %pp_rs, %pp_z, %pp_rs, %pp_flip;
	selp.f32 %pp_r, %pp_rs, %pp_r, %pp_slow;
	selp.b32 %pp_j, %pp_js, %pp_j, %pp_slow;
pp_sincos_poly:
	mul.rn.f32 %pp_z, %pp_r, %pp_r;
	fma.rn.f32 %pp_cp, %pp_z, 0f37CBAC00, 0fBAB607ED;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3D2AAABB;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0fBEFFFFFF;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3F800000;
	fma.rn.f32 %pp_t3, %pp_z, %pp_r, 0f00000000;
	fma.rn.f32 %pp_sp, %pp_z, 0fB94D4153, 0f3C0885E4;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_z, 0fBE2AAAA8;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_t3, %pp_r;
	and.b32 %pp_t, %pp_j, 1;
	setp.ne.b32 %pp_odd, %pp_t, 0;
	selp.f32 %pp_a1, %pp_cp, %pp_sp, %pp_odd;
	selp.f32 %pp_a2, %pp_sp, %pp_cp, %pp_odd;
	and.b32 %pp_t, %pp_j, 2;
	setp.eq.b32 %pp_s2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a1;
	selp.f32 $0, %pp_a1, %pp_z, %pp_s2;
	add.s32 %pp_t, %pp_j, 1;
	and.b32 %pp_t, %pp_t, 2;
	setp.eq.b32 %pp_c2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a2;
	selp.f32 $1, %pp_a2, %pp_z, %pp_c2;
	}""", "=f,=f,f")
    return _px_unpack(st, Float32, 2)


_d32s_ad_ROWB = 128  # bytes/key: 2 kv heads x 64 e4m3


_d32s_ad_ONES = 0x3C003C00  # f16x2 (1.0, 1.0)


@dsl_user_op
def _d32s_ad_sts_v4_f32(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f", side_effects=True)


@dsl_user_op
def _d32s_ad_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _d32s_ad_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _d32s_ad_opaque(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=r,r"))


@dsl_user_op
def _d32s_ad_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d32s_ad_fmin(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "min.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d32s_ad_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d32s_ad_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _d32s_ad_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _d32s_ad_e4m3x4_f16x2(x: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(x, Int32)],
                 "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.rn.f16x2.e4m3x2 $0, l;\n\t"
                 "cvt.rn.f16x2.e4m3x2 $1, h;\n\t}", "=r,=r,r")
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _d32s_ad_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _d32s_ad_mma_f16(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4),
                 [_px_ir(v, Int32) for v in a] + [_px_ir(b0, Int32), _px_ir(b1, Int32)] + [_px_ir(v, Float32) for v in c],
                 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
                 "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _d32s_ad_movmatrix(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;", "=r,r"))


@dsl_user_op
def _d32s_ad_p2_f16x2(s0: Float32, s1: Float32, sl2: Float32, nm0: Float32, nm1: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (s0, s1, sl2, nm0, nm1)],
                         "{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $5;\n\t"
                         "ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}",
                         "=r,f,f,f,f,f"))


# V^T A fragments of keys kb..kb+15 (head h): lane (g, t) owns dims 8g..8g+7; a[i] is mma i's rows g (dim 8g+i) and
# g+8 (dim 8g+i+4).
def _d32s_ad_v_frags(vst, h, kb, lane):
    g = lane >> 2
    t = lane & 3
    ch = 4 * h + (g >> 1)
    rv = []
    for dk in (0, 1, 8, 9):
        key = kb + 2 * t + dk
        rv.append(_px_lds64(vst + key * _d32s_ad_ROWB + ((ch ^ (key & 7)) << 4) + 8 * (g & 1)))
    a = [[None] * 4 for _ in range(4)]
    for q in range(2):
        for half in range(2):
            f0, f1 = _d32s_ad_e4m3x4_f16x2(_d32s_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x5140))
            f2, f3 = _d32s_ad_e4m3x4_f16x2(_d32s_ad_prmt(rv[2 * q][half], rv[2 * q + 1][half], 0x7362))
            a[0][2 * q + half] = f0
            a[1][2 * q + half] = f1
            a[2][2 * q + half] = f2
            a[3][2 * q + half] = f3
    return a


# One warp's 32 keys key_off.. of a tile, kv head h: S^T = K Q^T in e4m3 (rows: 16 keys, cols: the 8 query heads),
# then O^T += V^T P^T in f16. Lane (g, t) holds queries 2t, 2t+1: o[4i + e] is (query 2t + (e & 1), dim 8g + i +
# 4 (e >> 1)); wl, wm are those queries' sum and max, the same in every g.
def _d32s_ad_max_tree(vals):
    # Plain Python: unrolled at trace time.
    while len(vals) > 1:
        vals = [_d32s_ad_fmax(vals[2 * u], vals[2 * u + 1]) for u in range(len(vals) // 2)]
    return vals[0]


@cute.jit
def _d32s_ad_block2(ks: Int32, vs: Int32, key_off: Int32, kabs: Int32, qb: cute.Tensor, o: cute.Tensor,
                    wl: cute.Tensor, wm: cute.Tensor, sl2: Float32, lane: Int32, h: Int32, seq: Int32, c1: Int32,
                    MT: cutlass.Constexpr = 2):
    g = lane >> 2
    j = lane >> 3
    r8 = lane & 7
    # k order inside 16-dim chunk m: k 2t, 2t+1 <-> dims 16m + 4t, +1; k 2t+8, 2t+9 <-> dims 16m + 4t + 2, +3.
    s = [[Float32(0.0)] * 4 for _ in range(MT)]
    for mt in cutlass.range_constexpr(MT):
        for kq in cutlass.range_constexpr(2):
            row = key_off + 16 * mt + (j & 1) * 8 + r8
            r = _px_ldsm4(ks + row * _d32s_ad_ROWB + (((4 * h + 2 * kq + (j >> 1)) ^ r8) << 4))
            for cc in cutlass.range_constexpr(2):
                lo0, hi0 = _d32s_ad_e4m3x4_f16x2(r[2 * cc])
                lo1, hi1 = _d32s_ad_e4m3x4_f16x2(r[2 * cc + 1])
                m = 2 * kq + cc
                s[mt] = list(_d32s_ad_mma_f16([lo0, lo1, hi0, hi1], qb[2 * m], qb[2 * m + 1], s[mt]))
    va = [_d32s_ad_v_frags(vs, h, key_off + 16 * mt, lane) for mt in range(MT)]
    need = Int32(kabs + 16 * MT > cutlass.min(c1, seq + 1))
    hi = cutlass.min(c1 - 1, seq)
    sv = cute.make_rmem_tensor((4 * MT,), Float32)
    for mt in cutlass.range_constexpr(MT):
        for e in cutlass.range_constexpr(4):
            sv[4 * mt + e] = s[mt][e]
    # A 0-or-1-trip loop, not an if (ptxas if-converts it); _d32s_ad_opaque stops LLVM folding it back.
    for _ in cutlass.range(_d32s_ad_opaque(need), unroll=1):
        for mt in cutlass.range_constexpr(MT):
            for v1 in cutlass.range_constexpr(2):
                ok = Int32(kabs + 16 * mt + 8 * v1 + g <= hi)
                for v0 in cutlass.range_constexpr(2):
                    sv[4 * mt + 2 * v1 + v0] = _d32s_ad_keep_or_ninf(ok, sv[4 * mt + 2 * v1 + v0])
    nm = []
    alpha = []
    for c in cutlass.range_constexpr(2):
        mx = _d32s_ad_max_tree([sv[2 * u + c] for u in range(2 * MT)])
        for off in (4, 8, 16):
            mx = _d32s_ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
        m_old = wm[c]
        m_new = _d32s_ad_fmax(m_old, mx * sl2)
        m_use = _d32s_ad_finite_or_zero(m_new)
        alpha.append(_d32s_ad_ex2(m_old - m_use))
        wm[c] = m_new
        nm.append(Float32(0.0) - m_use)
    pk = [[_d32s_ad_p2_f16x2(sv[4 * mt + 2 * v1], sv[4 * mt + 2 * v1 + 1], sl2, nm[0], nm[1]) for v1 in range(2)]
          for mt in range(MT)]
    if _d32s_ad_any_below_one(_d32s_ad_fmin(alpha[0], alpha[1])) != 0:
        for e in cutlass.range_constexpr(16):
            o[e] = o[e] * alpha[e & 1]
        for c in cutlass.range_constexpr(2):
            wl[c] = wl[c] * alpha[c]
    d = [[o[4 * i + e] for e in range(4)] for i in range(4)]
    dl = [wl[0], wl[1], wl[0], wl[1]]
    for mt in cutlass.range_constexpr(MT):
        b0 = _d32s_ad_movmatrix(pk[mt][0])
        b1 = _d32s_ad_movmatrix(pk[mt][1])
        for i in cutlass.range_constexpr(4):
            d[i] = _d32s_ad_mma_f16(va[mt][i], b0, b1, d[i])
        dl = _d32s_ad_mma_f16([Int32(_d32s_ad_ONES)] * 4, b0, b1, dl)
    for i in cutlass.range_constexpr(4):
        for e in cutlass.range_constexpr(4):
            o[4 * i + e] = d[i][e]
    wl[0] = dl[0]
    wl[1] = dl[1]


# 20 values per lane, 128-byte stride: no bank conflicts.
@cute.jit
def _d32s_ad_hand_over2(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xo: Int32):
    for k in cutlass.range_constexpr(16):
        _px_sts_f32(xo + k * 128, o[k])
    for c in cutlass.range_constexpr(2):
        _px_sts_f32(xo + (16 + c) * 128, wm[c])
        _px_sts_f32(xo + (18 + c) * 128, wl[c])


@cute.jit
def _d32s_ad_take_over2(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xo: Int32):
    for c in cutlass.range_constexpr(2):
        m2 = _px_lds_f32(xo + (16 + c) * 128)
        l2 = _px_lds_f32(xo + (18 + c) * 128)
        m_all = _d32s_ad_fmax(wm[c], m2)
        m_use = _d32s_ad_finite_or_zero(m_all)
        a1 = _d32s_ad_ex2(wm[c] - m_use)
        a2 = _d32s_ad_ex2(m2 - m_use)
        for i in cutlass.range_constexpr(8):
            e = 2 * i + c
            o[e] = o[e] * a1 + _px_lds_f32(xo + e * 128) * a2
        wl[c] = wl[c] * a1 + l2 * a2
        wm[c] = m_all


@dsl_user_op
def _d32s_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d32s_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d32s_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _d32s_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _d32s_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _d32s_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


_d32s_os_D = 64
_d32s_os_G = 8
_d32s_os_TK = 64
_d32s_os_ROWB = 128
_d32s_os_TILE = _d32s_os_TK * _d32s_os_ROWB
_d32s_os_THREADS = 128


_d32s_os_NEG_INF = float("-inf")
_d32s_os_NEW = -2  # this step's key, written by its CTA


_d32s_os_SMEM_PER_SM = 228 * 1024


def _d32s_os_fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


_d32s_os_LOG2E = math.log2(math.e)
_d32s_os_HEADS = (16, 2, 64)


# A CTA small enough for _d32s_os_COCC per SM, so all of a batch's clusters are resident at batch 32.
# The warps' hand-over uses tile 0's rows 32-63, read only by the handing-over warps.
_d32s_os_COCC = 3  # 3 x 128 threads leave ptxas 170 registers each
# Race plants: "nowait" merges before the peers' bytes land; "laskew" holds the odd warps' lookahead tile issue
# _d32s_x_SKEW_NS (production order); "laskewc" does the same and lets the even warps read tiles 2 on without their wait
# (must be caught; the odd warps still wait, so no copy is in flight when the CTA exits).
_d32s_os_PLANTS_C = (None, "nowait", "laskew", "laskewc")
_d32s_x_SKEW_NS = 3000


@dsl_user_op
def _d32s_x_gt(*, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [], "mov.u32 $0, %globaltimer_lo;", "=r", side_effects=True))


# Holds the calling thread about ns nanoseconds (race plants only).
@cute.jit
def _d32s_x_spin(ns: Int32):
    t0 = _d32s_x_gt()
    t = t0
    while t - t0 < ns:
        t = _d32s_x_gt()


# The cache row a thread copies for key: its page-table entry, the step's own key (NEW: written in smem), or -1.
def _d32s_os_row_of(key, v, lim, limn):
    return _d32s_ad_sel_i32(Int32(key < lim), v, _d32s_ad_sel_i32(Int32(key < limn), Int32(_d32s_os_NEW), Int32(-1)))


@cute.kernel
def _d32s_os_ckernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
                mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
                scale_log2: Float32, theta: Float32, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
                HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
                NRW: cutlass.Constexpr, PLANT: cutlass.Constexpr):
    # Warp w: kv head h = w & 1 on all 64 keys of tiles par, par + 2, par = w >> 1.
    NT = (CHUNK + _d32s_os_TK - 1) // _d32s_os_TK
    RPC = HQ // SPLITS  # warp w < RPC merges row split RPC + w
    W = (2 * HQ + 2 * HKV) * _d32s_os_D
    tid, _, _ = cute.arch.thread_idx()
    split, b, _ = cute.arch.block_idx()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    h = warp & 1
    par = warp >> 1
    width = mPT.shape[1]
    qkv = _px_addr(mQKV)

    smem = cutlass.memory.SmemAllocator()
    ring = smem.allocate_array(Uint8, num_elems=NT * 2 * _d32s_os_TILE, byte_alignment=128).toint()
    mbar = smem.allocate_array(Int64, num_elems=NT, byte_alignment=8).toint()
    qsm = smem.allocate_array(Int32, num_elems=2 * 32 * 8, byte_alignment=16).toint()
    xs = smem.allocate_array(Float32, num_elems=SPLITS * RPC * _d32s_ol_CROW, byte_alignment=16).toint()
    cmb = smem.allocate_array(Int64, num_elems=1, byte_alignment=8).toint()
    # Head h's hand-over, par 1 to par 0: tile 1's K (h 0) or V (h 1) rows 0-19, read only by par 1.
    xo = ring + 2 * _d32s_os_TILE + h * _d32s_os_TILE + lane * 4

    n = _d32s_ol_ldg_i32(_px_addr(mLen) + Int64(b) * 4)
    qown = Int32(warp < 2)  # warps 0, 1: query fragments; warp NRW: the new row
    nown = Int32(warp == NRW)
    pown = qown | nown
    src = qkv + ((Int64(b) * W + (h * _d32s_os_G + g) * _d32s_os_D + 4 * t) * 2)
    qw = []
    for m in cutlass.range_constexpr(4):
        a, c = _d32s_ol_ldg_v2_if(src + 32 * m, qown)
        qw += [a, c]
    qpos = _d32s_ol_ldg_i64_if(_px_addr(mPos) + Int64(b) * 8, pown)
    nw = _d32s_ol_ldg_v4_if(qkv + (Int64(b) * W + HQ * _d32s_os_D + lane * 8) * 2, nown)
    nloc = _d32s_ol_ldg_i64_if(_px_addr(mLoc) + Int64(b) * 8, nown)
    ks = _d32s_pp_ldg_f32(_px_addr(mKs))
    vs = _d32s_pp_ldg_f32(_px_addr(mVs))
    row0 = split * RPC
    mrow = row0 + cutlass.min(warp, Int32(RPC - 1))
    gate = qkv + (Int64(b) * W + (HQ + 2 * HKV) * _d32s_os_D + mrow * _d32s_os_D + 8 * (lane & 7)) * 2
    gown = Int32(warp < RPC)
    g01 = _d32s_ol_ldg_v2_if(gate, gown)
    g23 = _d32s_ol_ldg_v2_if(gate + 8, gown)
    if tid == 0:
        for i in cutlass.range_constexpr(NT):
            # Tiles 0, 1: all threads issue; tiles 2 on: the 64 threads of the tile's parity group (lookahead 2).
            _px_mbar_init(mbar + i * 8, Int32(_d32s_os_THREADS if i < 2 else _d32s_os_THREADS // 2))
        _px_mbar_init(cmb, Int32(1))
        cute.arch.mbarrier_init_fence()  # init visible to the CTA and cluster peers
    _d32s_ol_cluster_arrive_relaxed()
    cute.arch.barrier()  # mbarrier inits before any arrive; no load waits here

    seq = n - 1
    lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * CHUNK
    c1 = cutlass.min(n, c0 + CHUNK)
    ns = (n - lo0 + CHUNK - 1) // CHUNK  # coverage keeps it <= SPLITS
    ntiles = (cutlass.max(c1 - c0, Int32(0)) + _d32s_os_TK - 1) // _d32s_os_TK
    if tid == 0:
        _d32s_ol_mbar_expect_tx(cmb, ns * RPC * _d32s_ol_CBYTES)  # each split with keys sends its RPC rows here

    pt_base = _px_addr(mPT) + Int64(b) * Int64(width) * 4
    kq = tid >> 3
    t64 = tid & 63
    kq2 = t64 >> 3
    kc = _px_addr(mK)
    vc = _px_addr(mV)
    lim = cutlass.min(seq, c1)
    limn = cutlass.min(n, c1)

    # Tiles 0, 1: thread tid's rows kq + 16 i. Tiles par + 2 k (k >= 1): this group's thread t64 rows kq2 + 8 i.
    pts = []
    for tt in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(4):
            key = c0 + (tt * _d32s_os_TK + 16 * i) + kq
            pts.append(_d32s_ol_ldg_i32_or(pt_base + Int64(key // P) * 4, Int32(key < c1), Int32(-1)))
    lpts = []
    for k in cutlass.range_constexpr(1, NT // 2):
        for i in cutlass.range_constexpr(8):
            key = c0 + ((par + 2 * k) * _d32s_os_TK + 8 * i) + kq2
            lpts.append(_d32s_ol_ldg_i32_or(pt_base + Int64(key // P) * 4, Int32(key < c1), Int32(-1)))
    for tt in cutlass.range_constexpr(2):
        if tt < ntiles:
            rows = []
            for i in cutlass.range_constexpr(4):
                key = c0 + (tt * _d32s_os_TK + 16 * i) + kq
                rows.append(_d32s_os_row_of(key, pts[tt * 4 + i], lim, limn))
            _d32s_ol_issue_tile_rt(Int32(tt), ring, mbar, kc, vc, rows, tid)

    # qb: lane (g, t)'s f16 B fragments of query g: qb[2m] dims 16m + 4t, +1; qb[2m + 1] dims 16m + 4t + 2, +3.
    qb = cute.make_rmem_tensor((8,), Int32)
    inv_freq = _d32s_pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _d32s_os_D)))
    sn, cs = _d32s_pp_sincos(_d32s_pp_mul(_d32s_pp_f32_s64(qpos), inv_freq))
    if qown != 0:
        y = _d32s_ol_query_y(qw, sn, cs, t, True)
        for k in cutlass.range_constexpr(8):
            qb[k] = _d32s_pp_f16x2(y[2 * k], y[2 * k + 1])
        for m in cutlass.range_constexpr(2):
            _d32s_ad_sts_v4_f32(qsm + (h * 32 + lane) * 32 + 16 * m, _d32s_ol_bits_f32(qb[4 * m]),
                                _d32s_ol_bits_f32(qb[4 * m + 1]), _d32s_ol_bits_f32(qb[4 * m + 2]),
                                _d32s_ol_bits_f32(qb[4 * m + 3]))
    if nown & Int32(seq >= c0) & Int32(seq < c1):
        kk = seq - c0
        row = nloc * (HKV * _d32s_os_D)
        _d32s_ol_new_row(nw, sn, cs, ks, vs, kc + row, vc + row, ring + (kk >> 6) * (2 * _d32s_os_TILE) + (kk & 63) * _d32s_os_ROWB,
                    kk & 7, lane, True, _d32s_os_TILE)
    sl2 = scale_log2 * ks
    cute.arch.barrier()  # new row in its tile, query fragments in qsm
    if qown == 0:
        for m in cutlass.range_constexpr(2):
            x = _px_lds128(qsm + (h * 32 + lane) * 32 + 16 * m)
            for k in cutlass.range_constexpr(4):
                qb[4 * m + k] = x[k]

    o = cute.make_rmem_tensor((16,), Float32)
    wl = cute.make_rmem_tensor((2,), Float32)
    wm = cute.make_rmem_tensor((2,), Float32)
    for k in cutlass.range_constexpr(16):
        o[k] = Float32(0.0)
    for c in cutlass.range_constexpr(2):
        wl[c] = Float32(0.0)
        wm[c] = Float32(_d32s_os_NEG_INF)
    for it in cutlass.range(par, ntiles, 2, unroll=1):
        if const_expr(PLANT == "laskewc"):
            if (it < 2) | ((tid & 32) != 0):
                _px_mbar_wait(mbar + it * 8, Int32(0))
        else:
            _px_mbar_wait(mbar + it * 8, Int32(0))
        # Lookahead 2: this group's next tile goes out once its current one landed (entries already in registers).
        for k in cutlass.range_constexpr(1, NT // 2):
            nt = par + 2 * k
            if (it == nt - 2) & (nt < ntiles):
                if const_expr(PLANT in ("laskew", "laskewc")):
                    if (tid & 32) != 0:
                        _d32s_x_spin(Int32(_d32s_x_SKEW_NS))
                rows = []
                for i in cutlass.range_constexpr(8):
                    key = c0 + (nt * _d32s_os_TK + 8 * i) + kq2
                    rows.append(_d32s_os_row_of(key, lpts[(k - 1) * 8 + i], lim, limn))
                _d32s_ol_issue_tile_rt(nt, ring, mbar, kc, vc, rows, t64)
        kst = ring + it * (2 * _d32s_os_TILE)
        _d32s_ad_block2(kst, kst + _d32s_os_TILE, Int32(0), c0 + it * _d32s_os_TK, qb, o, wl, wm, sl2, lane, h, seq,
                        c1, 4)

    if par != 0:
        # Both handing-over warps, the only readers of tiles 1 and 3, are past their last read; each landed.
        cute.arch.barrier(barrier_id=1, number_of_threads=64)
        _d32s_ad_hand_over2(o, wl, wm, xo)
    cute.arch.barrier()
    _d32s_ol_cluster_wait()  # peers started (they arrive at entry): smem writable
    if ntiles > 0:
        if par == 0:
            _d32s_ad_take_over2(o, wl, wm, xo)
            _d32s_ol_put_cluster2(o, wl, wm, xs, cmb, split, h, lane, RPC)

    # Warp w < RPC waits for every byte its row expects, so no peer still writes this CTA's smem when it
    # exits, then merges the row.
    if warp < RPC:
        if const_expr(PLANT != "nowait"):
            _d32s_ol_mbar_wait_cluster(cmb, Int32(0))
        _d32s_ol_merge_cluster(xs, mOut, g01, g23, vs, b, row0 + warp, warp, ns, lane, 1, HQ, SPLITS, RPC, True)
        if const_expr(PLANT == "nowait"):
            _d32s_ol_mbar_wait_cluster(cmb, Int32(0))


def _d32s_os_csmem_bytes(SPLITS, CHUNK, HQ):
    nt = (CHUNK + _d32s_os_TK - 1) // _d32s_os_TK
    return nt * 2 * _d32s_os_TILE + nt * 8 + 2 * 32 * 8 * 4 + HQ * _d32s_ol_CROW * 4 + 8 + 512


@cute.jit
def _d32s_os_claunch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
                mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
                scale_log2: Float32, theta: Float32, stream, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
                HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
                NRW: cutlass.Constexpr, PLANT: cutlass.Constexpr):
    _d32s_os_ckernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mOut, scale_log2, theta, WINDOW, P, HQ, HKV, SPLITS,
                CHUNK, NRW, PLANT).launch(
        grid=(SPLITS, mLen.shape[0], 1), block=(_d32s_os_THREADS, 1, 1), smem=_d32s_os_csmem_bytes(SPLITS, CHUNK, HQ),
        stream=stream, cluster=[SPLITS, 1, 1], min_blocks_per_mp=_d32s_os_COCC, preferred_smem_carveout=100)


_d32s_os_ccompiled = {}


def _d32s_os_cget(WINDOW, P, HQ, HKV, SPLITS, CHUNK, NRW=2, PLANT=None):
    key = (WINDOW, P, HQ, HKV, SPLITS, CHUNK, NRW, PLANT)
    if key not in _d32s_os_ccompiled:
        assert WINDOW > 0 and P >= 1 and HKV == 2 and HQ == _d32s_os_G * HKV and PLANT in _d32s_os_PLANTS_C, key
        # A portable cluster (<= 8 CTAs); each CTA merges whole rows, one warp each.
        assert SPLITS in (4, 8) and HQ % SPLITS == 0 and 0 <= NRW < 4 and CHUNK % _d32s_os_TK == 0, key
        assert SPLITS * CHUNK >= WINDOW, key
        assert _d32s_os_COCC * (_d32s_os_csmem_bytes(SPLITS, CHUNK, HQ) + 1024) <= _d32s_os_SMEM_PER_SM, key
        D = _d32s_os_D
        tokens, rows, batch, width = (cute.sym_int() for _ in range(4))
        W = (2 * HQ + 2 * HKV) * D
        _d32s_os_ccompiled[key] = cute.compile(
            _d32s_os_claunch,
            _d32s_os_fake(BFloat16, (tokens, W), (W, 1)),
            _d32s_os_fake(Int64, (tokens,), (1,)),
            _d32s_os_fake(Int64, (tokens,), (1,)),
            _d32s_os_fake(Int32, (batch,), (1,)),
            _d32s_os_fake(Int32, (batch, width), (width, 1)),
            _d32s_os_fake(Float32, (1,), (1,)),
            _d32s_os_fake(Float32, (1,), (1,)),
            _d32s_os_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d32s_os_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d32s_os_fake(BFloat16, (batch, 1, HQ * D), (HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            WINDOW, P, HQ, HKV, SPLITS, CHUNK, NRW, PLANT, options="--enable-tvm-ffi")
    return _d32s_os_ccompiled[key], key


def _d32s_os_cstep(data, fn):
    cfg = data["config"]
    hq, hkv, d = _d32s_os_HEADS
    batch = cfg["batch"]
    out = torch.empty((batch, 1, hq * d), dtype=torch.bfloat16, device=data["qkv"].device)
    fn(data["qkv"].contiguous().view(batch, -1), data["positions"], data["cache_loc"], data["cache_seqlens"],
       data["page_table"], data["k_scale"].view(1), data["v_scale"].view(1),
       data["k_cache"].view(torch.uint8).view(-1, hkv * d), data["v_cache"].view(torch.uint8).view(-1, hkv * d), out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _d32s_os_LOG2E, float(cfg["rope_theta"]))
    return out


_d32s_ol_D = 64
_d32s_ol_G = 8
_d32s_ol_TK = 64
_d32s_ol_ROWB = 128
_d32s_ol_TILE = _d32s_ol_TK * _d32s_ol_ROWB


_d32s_ol_EPS = 1e-5
_d32s_ol_NEG_INF = float("-inf")
_d32s_ol_NEW = -2  # this step's key, written by its CTA


@dsl_user_op
def _d32s_ol_ldg_v2_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];\n\t}", "=r,=r,l,r", side_effects=True)
    return _px_unpack(st, Int32, 2)


# nc: only for inputs no kernel writes.
@dsl_user_op
def _d32s_ol_ldg_v4_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t"
                 "@p ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}", "=r,=r,=r,=r,l,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _d32s_ol_ldg_i64_if(addr: Int64, ok: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b64 $0, 0;\n\t"
                         "@p ld.global.nc.s64 $0, [$1];\n\t}", "=l,l,r", side_effects=True))


@dsl_user_op
def _d32s_ol_ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.nc.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _d32s_ol_ldg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.nc.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


@dsl_user_op
def _d32s_ol_cp_async16_if(dst: Int32, src: Int64, size: Int32, ok: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32), _px_ir(ok, Int32)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16, $2;\n\t}",
            "r,l,r,r", side_effects=True)


@cute.jit
def _d32s_ol_sts64(addr: Int32, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


@dsl_user_op
def _d32s_ol_mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32), _px_ir(rank, Int32)], "mapa.shared::cluster.u32 $0, $1, $2;",
                         "=r,r,r"))


# complete-tx bytes on the peer's mbarrier.
@dsl_user_op
def _d32s_ol_sta_v4(addr: Int32, mbar: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$2, $3, $4, $5}, [$1];",
            "r,r,f,f,f,f", side_effects=True)


@dsl_user_op
def _d32s_ol_sta_v2(addr: Int32, mbar: Int32, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$2, $3}, [$1];", "r,r,f,f",
            side_effects=True)


# The one arrival (cmb inits to 1), plus nbytes of tx.
@dsl_user_op
def _d32s_ol_mbar_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(nbytes, Int32)],
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r", side_effects=True)


def _d32s_ol_mbar_wait_cluster_fn(sem):
    # Cluster acquire: the peers' st.async bytes are visible after it.
    @dsl_user_op
    def f(addr: Int32, parity: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int32), _px_ir(parity, Int32)],
                "{\n\t.reg .pred q;\nOL_CW:\n\t"
                f"mbarrier.try_wait.parity.{sem}.cluster.shared::cta.b64 q, [$0], $1;\n\t"
                "@!q bra.uni OL_CW;\n\t}", "r,r", side_effects=True)
    return f


_d32s_ol_mbar_wait_cluster = _d32s_ol_mbar_wait_cluster_fn("acquire")


# A release arrive would also wait for the cp.asyncs in flight.
@dsl_user_op
def _d32s_ol_cluster_arrive_relaxed(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", side_effects=True)


@dsl_user_op
def _d32s_ol_cluster_wait(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.wait.aligned;", "", side_effects=True)


@dsl_user_op
def _d32s_ol_bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=f,r"))


def _d32s_ol_query_y(w, sn: Float32, cs: Float32, t: Int32, ROPE: cutlass.Constexpr):
    x = []
    for i in range(8):
        lo, hi = _d32s_pp_bf16x2(w[i])
        x += [lo, hi]
    half = [(x[4 * m] * x[4 * m] + x[4 * m + 1] * x[4 * m + 1]) + (x[4 * m + 2] * x[4 * m + 2]
                                                                  + x[4 * m + 3] * x[4 * m + 3]) for m in range(4)]
    grp = [half[m] + _px_shfl_xor_f32(half[m], Int32(1)) for m in range(4)]
    s2 = (grp[0] + grp[2]) + (grp[1] + grp[3])
    ss = s2 + _px_shfl_xor_f32(s2, Int32(2))
    rr = _px_rsqrt(_d32s_pp_add(ss * Float32(1.0 / _d32s_ol_D), Float32(_d32s_ol_EPS)))
    n = [_d32s_pp_mul(v, rr) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for m in range(4):
            for e in range(2):
                src = 8 * m + 2 * t + e
                s = _d32s_pp_shfl_idx_f32(sn, src)
                co = _d32s_pp_shfl_idx_f32(cs, src)
                ev, od = n[4 * m + 2 * e], n[4 * m + 2 * e + 1]
                y += [_d32s_pp_sub(_d32s_pp_mul(ev, co), _d32s_pp_mul(od, s)), _d32s_pp_add(_d32s_pp_mul(ev, s), _d32s_pp_mul(od, co))]
    return y


@cute.jit
def _d32s_ol_new_row(w, sn: Float32, cs: Float32, ks: Float32, vs: Float32, krow: Int64, vrow: Int64, slot: Int32,
                kk: Int32, lane: Int32, ROPE: cutlass.Constexpr, VOFF: cutlass.Constexpr = _d32s_ol_TILE):
    c = lane & 7
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _d32s_pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    r = _px_rsqrt(_d32s_pp_add(ss * Float32(1.0 / _d32s_ol_D), Float32(_d32s_ol_EPS)))
    n = [_d32s_pp_mul(v, r) for v in x]
    y = n
    if const_expr(ROPE):
        y = []
        for j in cutlass.range_constexpr(4):
            s = _d32s_pp_shfl_idx_f32(sn, c * 4 + j)
            co = _d32s_pp_shfl_idx_f32(cs, c * 4 + j)
            e, o = n[2 * j], n[2 * j + 1]
            y += [_d32s_pp_sub(_d32s_pp_mul(e, co), _d32s_pp_mul(o, s)), _d32s_pp_add(_d32s_pp_mul(e, s), _d32s_pp_mul(o, co))]
    keys = y
    if lane < 16:
        rk = _d32s_pp_rcp(ks)
        q = [_d32s_pp_div(v, ks, rk) for v in keys]
        w0, w1 = _d32s_pp_e4m3x4(q[0], q[1], q[2], q[3]), _d32s_pp_e4m3x4(q[4], q[5], q[6], q[7])
        _px_stg_v2(krow + Int64(lane * 8), w0, w1)
        _d32s_ol_sts64(slot + ((((lane >> 1) ^ (kk & 7)) << 4) + (lane & 1) * 8), w0, w1)
    else:
        rv = _d32s_pp_rcp(vs)
        q = [_d32s_pp_div(v, vs, rv) for v in x]
        w0, w1 = _d32s_pp_e4m3x4(q[0], q[1], q[2], q[3]), _d32s_pp_e4m3x4(q[4], q[5], q[6], q[7])
        lv = lane - 16
        _px_stg_v2(vrow + Int64(lv * 8), w0, w1)
        _d32s_ol_sts64(slot + VOFF + ((((lv >> 1) ^ (kk & 7)) << 4) + (lv & 1) * 8), w0, w1)


@cute.jit
def _d32s_ol_issue_tile_rt(tile: Int32, ring: Int32, mbar: Int32, kc: Int64, vc: Int64, rows, t: Int32,
                      SST: cutlass.Constexpr = 2 * _d32s_ol_TILE, VOFF: cutlass.Constexpr = _d32s_ol_TILE):
    st = ring + tile * SST
    ch = t & 7
    kk0 = t >> 3
    dst0 = st + kk0 * _d32s_ol_ROWB + ((ch ^ (kk0 & 7)) << 4)
    ks = _d32s_ol_TK // len(rows)  # keys between a thread's rows
    for i in cutlass.range_constexpr(len(rows)):
        row = rows[i]
        size = _d32s_ad_sel_i32(Int32(row >= 0), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * _d32s_ol_ROWB + ch * 16
        ok = Int32(row != _d32s_ol_NEW)
        _d32s_ol_cp_async16_if(dst0 + ks * i * _d32s_ol_ROWB, kc + src, size, ok)
        _d32s_ol_cp_async16_if(dst0 + ks * i * _d32s_ol_ROWB + VOFF, vc + src, size, ok)
    _px_cp_async_mbar_arrive(mbar + tile * 8)


_d32s_ol_CROW = 68  # floats per slot: O[64], m, l, 2 of pad
_d32s_ol_CBYTES = (_d32s_ol_D + 2) * 4


# The merge's PERM slot order: lane (g, t) puts query 2t + c's dims 8g..8g+3 at floats 4g.., 8g+4.. at 32 + 4g...
@cute.jit
def _d32s_ol_put_cluster2(o: cute.Tensor, wl: cute.Tensor, wm: cute.Tensor, xs: Int32, cmb: Int32, split: Int32,
                          h: Int32, lane: Int32, RPC: cutlass.Constexpr):
    g = lane >> 2
    t = lane & 3
    for c in cutlass.range_constexpr(2):
        row = h * _d32s_ol_G + 2 * t + c
        slot = xs + ((split * RPC + row % RPC) * _d32s_ol_CROW) * 4
        rank = row // RPC
        dst = _d32s_ol_mapa(slot + 16 * g, rank)
        rmb = _d32s_ol_mapa(cmb, rank)
        _d32s_ol_sta_v4(dst, rmb, o[c], o[4 + c], o[8 + c], o[12 + c])
        _d32s_ol_sta_v4(dst + 128, rmb, o[2 + c], o[6 + c], o[10 + c], o[14 + c])
        if g == 0:
            _d32s_ol_sta_v2(_d32s_ol_mapa(slot + 64 * 4, rank), rmb, wm[c], wl[c])


@cute.jit
def _d32s_ol_merge_cluster(xs: Int32, mOut: cute.Tensor, g01, g23, vs: Float32, b: Int32, row: Int32, rloc: Int32,
                      ns: Int32, lane: Int32, L: cutlass.Constexpr, HQ: cutlass.Constexpr,
                      SPLITS: cutlass.Constexpr, RPC: cutlass.Constexpr, PERM: cutlass.Constexpr = False):
    q = lane >> 3
    dg = lane & 7
    neg_inf = Float32(_d32s_ol_NEG_INF)
    zero = Float32(0.0)
    ms, ls, os = [], [], []
    for k in cutlass.range_constexpr(SPLITS // 4):
        s = q + 4 * k
        live = s < ns
        base = xs + ((s * RPC + rloc) * _d32s_ol_CROW) * 4
        ms.append(cutlass.select_(live, _px_lds_f32(base + 64 * 4), neg_inf))
        ls.append(cutlass.select_(live, _px_lds_f32(base + 65 * 4), zero))
        w = list(_px_lds128(base + 16 * dg)) + list(_px_lds128(base + 128 + 16 * dg))
        os.append([cutlass.select_(live, _d32s_ol_bits_f32(x), zero) for x in w])
    mx = _d32s_cb_max_tree(ms)
    for off in (8, 16):
        mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    acc = [zero] * 8
    lsum = zero
    for k in cutlass.range_constexpr(SPLITS // 4):
        live = ms[k] > neg_inf
        wk = _d32s_cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + wk * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + wk * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
    inv = vs * _d32s_cb_rcp(lsum)
    o = [_d32s_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _d32s_ol_D, _d32s_ol_EPS))
    gv = list(_d32s_cb_bf16x2_f32(g01[0])) + list(_d32s_cb_bf16x2_f32(g01[1])) + list(_d32s_cb_bf16x2_f32(g23[0])) \
        + list(_d32s_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _d32s_cb_sigmoid(gv[i]) for i in range(8)]
    if q == 0:
        dst = _px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _d32s_ol_D + (8 if const_expr(PERM) else 4) * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + (8 if const_expr(PERM) else 64), _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


_d32s_ce_HEADS = (16, 2, 64)


# One 8-CTA cluster per request, splits merged in DSMEM; all clusters must be resident at once.
def _d32s_ce_ob(L, window, cfg, width):
    splits, chunk = 8, 256
    assert L == 1 and window and splits * chunk >= window, (L, window)
    fn, _ = _d32s_os_cget(window, 1, *_d32s_ce_HEADS[:2], splits, chunk)

    def step(data):
        return _d32s_os_cstep(data, fn)

    def plan(data):
        c = data["config"]
        if ((c["num_q_heads"], c["num_kv_heads"], c["head_dim"]) == _d32s_ce_HEADS and c["page_size"] == 1
                and c["q_len"] == L and c["window"] == window and c["rope_theta"]):
            return step(data)
        return _fb_attention(data)

    return plan


_d32s_ROW = (1, 2048, 32, 86001)


def _d32s_build():
    q_len, window, batch, width = _d32s_ROW
    hq, hkv, d = _d32s_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _d32s_ce_ob(q_len, window, cfg, width)


_d32s_PLAN = _d32s_build()

# ==== module cell_v1s (5bfd09ed067f) ====

# prefix: _v1s_
"""Scored cell v1s (q_len 8, sliding, batch 1): its own copy of v19's ow path, from work/w14/gen_cells.py.
_v1s_xx_name is v19's _xx_name in work/v19src (pp prep.py, cb combine.py, ol onelaunch.py, ow onelaunch_wg.py, ce
cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import collections
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup
import math
import cutlass.utils


@dsl_user_op
def _v1s_pp_ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64)], "ld.global.nc.s64 $0, [$1];", "=l,l", side_effects=True))


@dsl_user_op
def _v1s_pp_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.nc.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _v1s_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v1s_pp_f32_s64(v: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Int64)], "cvt.rn.f32.s64 $0, $1;", "=f,l"))


def _v1s_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_v1s_pp_mul = _v1s_pp_binop("mul")
_v1s_pp_add = _v1s_pp_binop("add")
_v1s_pp_sub = _v1s_pp_binop("sub")


@dsl_user_op
def _v1s_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _v1s_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


# Bit-exact libdevice sincosf, finite |a| < 2^32.
@dsl_user_op
def _v1s_pp_sincos(a: Float32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(a, Float32)], """{
	.reg .pred %pp_slow, %pp_any, %pp_neg, %pp_flip, %pp_odd, %pp_s2, %pp_c2;
	.reg .b32 %pp_a, %pp_j, %pp_js, %pp_e, %pp_m, %pp_w, %pp_c, %pp_p4, %pp_p5, %pp_p6, %pp_sh, %pp_hi, %pp_lo;
	.reg .b32 %pp_q, %pp_t, %pp_y, %pp_s;
	.reg .f32 %pp_fj, %pp_r, %pp_rs, %pp_z, %pp_cp, %pp_t3, %pp_sp, %pp_a1, %pp_a2;
	.reg .b64 %pp_v;
	.reg .f64 %pp_d;
	mul.rn.f32 %pp_z, $2, 0f3F22F983;
	cvt.rni.s32.f32 %pp_j, %pp_z;
	cvt.rn.f32.s32 %pp_fj, %pp_j;
	fma.rn.f32 %pp_r, %pp_fj, 0fBFC90FDA, $2;
	fma.rn.f32 %pp_r, %pp_fj, 0fB3A22168, %pp_r;
	fma.rn.f32 %pp_r, %pp_fj, 0fA7C234C5, %pp_r;
	abs.f32 %pp_z, $2;
	setp.ge.f32 %pp_slow, %pp_z, 0f47CE4780;
	vote.sync.any.pred %pp_any, %pp_slow, 0xffffffff;
	@!%pp_any bra.uni pp_sincos_poly;
	mov.b32 %pp_a, $2;
	shr.u32 %pp_e, %pp_a, 23;
	shl.b32 %pp_m, %pp_a, 8;
	or.b32 %pp_m, %pp_m, 0x80000000;
	mov.b32 %pp_w, 0x3C439041;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, 0;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xDB629599;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xF534DDC0;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xFC2757D1;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0x4E441529;
	mad.lo.cc.u32 %pp_p4, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xA2F9836E;
	mad.lo.cc.u32 %pp_p5, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_p6, %pp_w, %pp_m, 0;
	and.b32 %pp_sh, %pp_e, 31;
	shf.l.wrap.b32 %pp_hi, %pp_p5, %pp_p6, %pp_sh;
	shf.l.wrap.b32 %pp_lo, %pp_p4, %pp_p5, %pp_sh;
	shr.u32 %pp_q, %pp_hi, 30;
	shf.l.wrap.b32 %pp_y, %pp_lo, %pp_hi, 2;
	shl.b32 %pp_lo, %pp_lo, 2;
	shr.u32 %pp_t, %pp_y, 31;
	add.s32 %pp_q, %pp_t, %pp_q;
	neg.s32 %pp_t, %pp_q;
	setp.lt.s32 %pp_neg, %pp_a, 0;
	selp.b32 %pp_js, %pp_t, %pp_q, %pp_neg;
	xor.b32 %pp_t, %pp_y, %pp_a;
	shr.s32 %pp_s, %pp_y, 31;
	xor.b32 %pp_y, %pp_s, %pp_y;
	xor.b32 %pp_lo, %pp_s, %pp_lo;
	mov.b64 %pp_v, {%pp_lo, %pp_y};
	cvt.rn.f64.s64 %pp_d, %pp_v;
	mul.rn.f64 %pp_d, %pp_d, 0d3BF921FB54442D19;
	cvt.rn.f32.f64 %pp_rs, %pp_d;
	neg.f32 %pp_z, %pp_rs;
	setp.lt.s32 %pp_flip, %pp_t, 0;
	selp.f32 %pp_rs, %pp_z, %pp_rs, %pp_flip;
	selp.f32 %pp_r, %pp_rs, %pp_r, %pp_slow;
	selp.b32 %pp_j, %pp_js, %pp_j, %pp_slow;
pp_sincos_poly:
	mul.rn.f32 %pp_z, %pp_r, %pp_r;
	fma.rn.f32 %pp_cp, %pp_z, 0f37CBAC00, 0fBAB607ED;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3D2AAABB;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0fBEFFFFFF;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3F800000;
	fma.rn.f32 %pp_t3, %pp_z, %pp_r, 0f00000000;
	fma.rn.f32 %pp_sp, %pp_z, 0fB94D4153, 0f3C0885E4;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_z, 0fBE2AAAA8;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_t3, %pp_r;
	and.b32 %pp_t, %pp_j, 1;
	setp.ne.b32 %pp_odd, %pp_t, 0;
	selp.f32 %pp_a1, %pp_cp, %pp_sp, %pp_odd;
	selp.f32 %pp_a2, %pp_sp, %pp_cp, %pp_odd;
	and.b32 %pp_t, %pp_j, 2;
	setp.eq.b32 %pp_s2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a1;
	selp.f32 $0, %pp_a1, %pp_z, %pp_s2;
	add.s32 %pp_t, %pp_j, 1;
	and.b32 %pp_t, %pp_t, 2;
	setp.eq.b32 %pp_c2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a2;
	selp.f32 $1, %pp_a2, %pp_z, %pp_c2;
	}""", "=f,=f,f")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v1s_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v1s_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v1s_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _v1s_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _v1s_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


# ss / D + eps >= eps is never denormal, so ftz returns rsqrt.approx.f32's value without its denormal fix-up.
@dsl_user_op
def _v1s_cb_rsqrt(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rsqrt.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v1s_cb_lds128f(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int32)],
                 "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _v1s_cb_sts128f(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f", side_effects=True)


# The merge lane's 8 gate sigmoids, parked in shared memory so they are computed early, off the merge's path.
@cute.jit
def _v1s_cb_park_sigmoids(sga: Int32, g01, g23):
    gv = list(_v1s_cb_bf16x2_f32(g01[0])) + list(_v1s_cb_bf16x2_f32(g01[1])) + list(_v1s_cb_bf16x2_f32(g23[0])) \
        + list(_v1s_cb_bf16x2_f32(g23[1]))
    sg = [_v1s_cb_sigmoid(v) for v in gv]
    _v1s_cb_sts128f(sga, sg[0], sg[1], sg[2], sg[3])
    _v1s_cb_sts128f(sga + 16, sg[4], sg[5], sg[6], sg[7])


def _v1s_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


_v1s_ol_SM = 132
_v1s_ol_D = 64


_v1s_ol_EPS = 1e-5
_v1s_ol_NEG_INF = float("-inf")


_v1s_ol_OCCUPANCY = 1


_v1s_ol_SLOTS_PER_INSTANCE = 64  # one per request: batch <= 64
_v1s_ol_NUM_COUNTERS = 4096


# nc: inputs no kernel writes. Volatile: first-hop loads issue in program order.
@dsl_user_op
def _v1s_ol_ldg_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _v1s_ol_ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.nc.b32 $0, [$1];", "=r,l", side_effects=True))


# The timer reads are predicated on a test of dep, so they cannot issue before dep is known.
@dsl_user_op
def _v1s_ol_stamp(dep: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i64()] * 2), [_px_ir(dep, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0x7fffffff;\n\tmov.u64 $0, 0;\n\tmov.u64 $1, 0;\n\t"
                 "@p mov.u64 $0, %globaltimer;\n\t@p mov.u64 $1, %clock64;\n\t}", "=l,=l,r", side_effects=True)
    return _px_unpack(st, Int64, 2)


@dsl_user_op
def _v1s_ol_mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32), _px_ir(rank, Int32)], "mapa.shared::cluster.u32 $0, $1, $2;",
                         "=r,r,r"))


# complete-tx bytes on the peer's mbarrier.
@dsl_user_op
def _v1s_ol_sta_v4(addr: Int32, mbar: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$2, $3, $4, $5}, [$1];",
            "r,r,f,f,f,f", side_effects=True)


@dsl_user_op
def _v1s_ol_sta_v2(addr: Int32, mbar: Int32, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(mbar, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [$0], {$2, $3}, [$1];", "r,r,f,f",
            side_effects=True)


# The one arrival (cmb inits to 1), plus nbytes of tx.
@dsl_user_op
def _v1s_ol_mbar_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(nbytes, Int32)],
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r", side_effects=True)


def _v1s_ol_mbar_wait_cluster_fn(sem):
    # Cluster acquire: the peers' st.async bytes are visible after it.
    @dsl_user_op
    def f(addr: Int32, parity: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int32), _px_ir(parity, Int32)],
                "{\n\t.reg .pred q;\nOL_CW:\n\t"
                f"mbarrier.try_wait.parity.{sem}.cluster.shared::cta.b64 q, [$0], $1;\n\t"
                "@!q bra.uni OL_CW;\n\t}", "r,r", side_effects=True)
    return f


_v1s_ol_mbar_wait_cluster = _v1s_ol_mbar_wait_cluster_fn("acquire")


# A release arrive would also wait for the cp.asyncs in flight.
@dsl_user_op
def _v1s_ol_cluster_arrive_relaxed(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.arrive.relaxed.aligned;", "", side_effects=True)


@dsl_user_op
def _v1s_ol_cluster_wait(*, loc=None, ip=None):
    _px_asm(None, [], "barrier.cluster.wait.aligned;", "", side_effects=True)


@dsl_user_op
def _v1s_ol_bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=f,r"))


_v1s_ol_CROW = 68  # floats per slot: O[64], m, l, 2 of pad
_v1s_ol_CBYTES = (_v1s_ol_D + 2) * 4


@cute.jit
def _v1s_ol_merge_cluster(xs: Int32, mOut: cute.Tensor, sga: Int32, vs: Float32, b: Int32, row: Int32, rloc: Int32,
                      ns: Int32, lane: Int32, cmb: Int32, WAIT: cutlass.Constexpr, L: cutlass.Constexpr,
                      HQ: cutlass.Constexpr, SPLITS: cutlass.Constexpr, RPC: cutlass.Constexpr,
                      PERM: cutlass.Constexpr = False):
    q = lane >> 3
    dg = lane & 7
    neg_inf = Float32(_v1s_ol_NEG_INF)
    zero = Float32(0.0)
    sg = list(_v1s_cb_lds128f(sga)) + list(_v1s_cb_lds128f(sga + 16))
    # Phase 1, on cmb: every split's (m, l) and columns 0-31 (this lane's 4 of them).
    if const_expr(WAIT):
        _v1s_ol_mbar_wait_cluster(cmb, Int32(0))
    ms, ls, os = [], [], []
    for k in cutlass.range_constexpr(SPLITS // 4):
        s = q + 4 * k
        live = s < ns
        base = xs + ((s * RPC + rloc) * _v1s_ol_CROW) * 4
        mlb = xs + (s * RPC * _v1s_ol_CROW + 64 + 2 * rloc) * 4  # the split's row pair keeps (m, l) in its first slot
        ms.append(cutlass.select_(live, _px_lds_f32(mlb), neg_inf))
        ls.append(cutlass.select_(live, _px_lds_f32(mlb + 4), zero))
        os.append([cutlass.select_(live, _v1s_ol_bits_f32(x), zero) for x in _px_lds128(base + 16 * dg)])
    mx = _v1s_cb_max_tree(ms)
    for off in (8, 16):
        mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    acc = [zero] * 8
    lsum = zero
    wks, lives = [], []
    for k in cutlass.range_constexpr(SPLITS // 4):
        live = ms[k] > neg_inf
        wk = _v1s_cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        wks.append(wk)
        lives.append(live)
        lsum = lsum + wk * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(4):
            acc[i] = acc[i] + wk * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
        for i in cutlass.range_constexpr(4):
            acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
    inv = vs * _v1s_cb_rcp(lsum)
    # Phase 2, on cmb + 8: columns 32-63.
    if const_expr(WAIT):
        _v1s_ol_mbar_wait_cluster(cmb + 8, Int32(0))
    for k in cutlass.range_constexpr(SPLITS // 4):
        s = q + 4 * k
        base = xs + ((s * RPC + rloc) * _v1s_ol_CROW) * 4
        w = _px_lds128(base + 128 + 16 * dg)
        for i in cutlass.range_constexpr(4):
            acc[4 + i] = acc[4 + i] + wks[k] * Float32(cutlass.select_(lives[k], _v1s_ol_bits_f32(w[i]), zero))
    for off in (8, 16):
        for i in cutlass.range_constexpr(4, 8):
            acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
    o = [_v1s_cb_round_bf16(acc[i] * inv) for i in range(8)]
    sq = [cute.math.fma(o[2 * i + 1], o[2 * i + 1], o[2 * i] * o[2 * i]) for i in range(4)]
    ss = (sq[0] + sq[1]) + (sq[2] + sq[3])
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _v1s_cb_rsqrt(cute.math.fma(ss, 1.0 / _v1s_ol_D, _v1s_ol_EPS))
    y = [(o[i] * rstd) * sg[i] for i in range(8)]
    if q == 0:
        dst = _px_addr(mOut) + ((Int64(b) * (L * HQ) + row) * _v1s_ol_D + (8 if const_expr(PERM) else 4) * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + (8 if const_expr(PERM) else 64), _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


_v1s_ol_slots = {}
_v1s_ol_COUNTERS = None


def _v1s_ol_counters():
    global _v1s_ol_COUNTERS
    if _v1s_ol_COUNTERS is None:
        _v1s_ol_COUNTERS = torch.zeros(_v1s_ol_NUM_COUNTERS, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _v1s_ol_COUNTERS


def _v1s_ol_slot(key):
    if key not in _v1s_ol_slots:
        _v1s_ol_slots[key] = len(_v1s_ol_slots) * _v1s_ol_SLOTS_PER_INSTANCE
        assert _v1s_ol_slots[key] + _v1s_ol_SLOTS_PER_INSTANCE <= _v1s_ol_NUM_COUNTERS
    return _v1s_ol_slots[key]


_v1s_ol_LOG2E = math.log2(math.e)
_v1s_ol_HEADS = (16, 2, 64)


def _v1s_ol_step(data, inst, part_o, part_m, part_l, out, ctr=None):
    fn, key = inst
    cfg = data["config"]
    hq, hkv, d = _v1s_ol_HEADS
    tokens = cfg["batch"] * cfg["q_len"]
    if ctr is None:
        assert key[9] not in ("trace", "tracenc"), "a trace launch writes stamps past its counters: pass its own ctr"
        base = _v1s_ol_slot(key)
        ctr = _v1s_ol_counters()[base:base + _v1s_ol_SLOTS_PER_INSTANCE]
    fn(data["qkv"].contiguous().view(tokens, -1), data["positions"], data["cache_loc"], data["cache_seqlens"], data["page_table"],
       data["k_scale"].view(1), data["v_scale"].view(1), data["k_cache"].view(torch.uint8).view(-1, hkv * d),
       data["v_cache"].view(torch.uint8).view(-1, hkv * d), part_o, part_m, part_l, ctr, out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _v1s_ol_LOG2E, float(cfg["rope_theta"]))
    return out


def _v1s_ol_buffers(data, splits):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = _v1s_ol_HEADS
    dev = data["qkv"].device
    part_o = torch.empty((batch, hkv, splits, length * hq // hkv, d), dtype=torch.float32, device=dev)
    part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    return part_o, part_m, part_l, out


def _v1s_ol_covers(data, key):
    L, window, page, _, _, splits, chunk = key[:7]
    cfg = data["config"]
    span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == _v1s_ol_HEADS and cfg["page_size"] == page
            and cfg["q_len"] == L and cfg["window"] == window and bool(cfg["rope_theta"]) == bool(window)
            and splits * chunk >= span and cfg["batch"] * splits <= _v1s_ol_SM * _v1s_ol_OCCUPANCY
            and cfg["batch"] <= _v1s_ol_SLOTS_PER_INSTANCE)


if torch.cuda.is_available():
    _v1s_ol_counters()


_v1s_ow_D = 64
_v1s_ow_G = 8
_v1s_ow_L = 8
_v1s_ow_HQ = 16
_v1s_ow_M = _v1s_ow_L * _v1s_ow_G


_v1s_ow_ROWB = 128
_v1s_ow_VTR = 72  # 64 dims + 8 rows of ones
_v1s_ow_TK = 64
_v1s_ow_VTB = 2
_v1s_ow_EPS = 1e-5
_v1s_ow_FP8 = cutlass.Float8E4M3FN
_v1s_ow_ONES = 0x38383838  # four e4m3 1.0
_v1s_ow_P_SCALE = 1.0 / 256  # P carries 2^8; O and l are stored without it
_v1s_ow_NEG_INF = float("-inf")
_v1s_ow_KIND = "wg"
_v1s_ow_HOST = "host"


_v1s_ow_SC_BYTES = _v1s_ow_L * 32 * 8  # one head's (sin, cos) of 8 tokens x 32 pairs


# NS: stages. LA: entry lookahead, tiles. RB: entry ring, tiles.
_v1s_ow_Cfg = collections.namedtuple("_v1s_ow_Cfg", "NS LA RB")
_v1s_ow_CFG = _v1s_ow_Cfg(NS=8, LA=7, RB=16)
assert _v1s_ow_CFG.LA < _v1s_ow_CFG.NS and _v1s_ow_CFG.RB >= 2 * _v1s_ow_CFG.LA and _v1s_ow_CFG.RB & (_v1s_ow_CFG.RB - 1) == 0


@dsl_user_op
def _v1s_ow_ldg16_nc(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v1s_ow_sts64(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Int32), _px_ir(b, Int32)], "st.shared.v2.b32 [$0], {$1, $2};",
            "r,r,r", side_effects=True)


@dsl_user_op
def _v1s_ow_sts64f(addr: Int32, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Float32), _px_ir(b, Float32)], "st.shared.v2.f32 [$0], {$1, $2};",
            "r,f,f", side_effects=True)


@dsl_user_op
def _v1s_ow_lds128f(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int32)],
                 "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _v1s_ow_stg_u64(addr: Int64, v: Int64, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64), _px_ir(v, Int64)], "st.global.u64 [$0], $1;", "l,l", side_effects=True)


@dsl_user_op
def _v1s_ow_cp_async4(dst: Int32, src: Int64, size: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32)],
            "cp.async.ca.shared.global [$0], [$1], 4, $2;", "r,l,r", side_effects=True)


@dsl_user_op
def _v1s_ow_cp_async16_if(dst: Int32, src: Int64, size: Int32, go: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32), _px_ir(go, Int32)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16, $2;\n\t}",
            "r,l,r,r", side_effects=True)


def _v1s_ow_cp_async_wait_all():
    cute.arch.inline_ptx("cp.async.wait_all;")


def _v1s_ow_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _v1s_ow_fence_mbar_init():
    cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")


@dsl_user_op
def _v1s_ow_sts128(addr: Int32, v: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int32)], "st.shared.v4.b32 [$0], {$1, $1, $1, $1};", "r,r",
            side_effects=True)


@dsl_user_op
def _v1s_ow_ldsm4t(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int32)],
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v1s_ow_stsm4(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Int32) for v in (a, b, c, d)],
            "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", side_effects=True)


@dsl_user_op
def _v1s_ow_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _v1s_ow_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _v1s_ow_sel_f32(p: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(p, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, $3, q;\n\t}", "=f,r,f,f"))


@dsl_user_op
def _v1s_ow_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _v1s_ow_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _v1s_ow_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v1s_ow_exp2_fma(s: Float32, c: Float32, bias: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (s, c, bias)],
                           "{\n\t.reg .f32 a;\n\tfma.rn.f32 a, $1, $2, $3;\n\tex2.approx.ftz.f32 $0, a;\n\t}",
                           "=f,f,f,f"))


@dsl_user_op
def _v1s_ow_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _v1s_ow_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _v1s_ow_f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)], "mov.b32 $0, $1;", "=r,f"))


@cute.jit
def _v1s_ow_prefetch_l2(addr: Int64, nbytes: Int32):
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[addr, nbytes])


@cute.jit
def _v1s_ow_trace(ctr: Int64, cta: Int32, k: cutlass.Constexpr, dep: Int32):
    gt, ck = _v1s_ol_stamp(dep)
    at = ctr + Int64(_v1s_ol_SLOTS_PER_INSTANCE * 4) + Int64(cta) * (16 * 8)
    _v1s_ow_stg_u64(at + 8 * k, gt)
    _v1s_ow_stg_u64(at + 8 * (8 + k), ck)


@cute.jit
def _v1s_ow_entries(ring: Int32, pt_row: Int64, tile: Int32, c0: Int32, lim: Int32, tid: Int32, P: cutlass.Constexpr):
    if tid < _v1s_ow_TK:
        key = c0 + tile * _v1s_ow_TK + tid
        ok = Int32(key < lim)
        idx = key
        _v1s_ow_cp_async4(ring + ((tile & (_v1s_ow_CFG.RB - 1)) * _v1s_ow_TK + tid) * 4, pt_row + Int64(idx * ok) * 4, ok * 4)


# A key of the step ([seq, c1)) is not copied: its owner writes it. Keys past the split zero-fill.
@cute.jit
def _v1s_ow_gather(kbase: Int32, vbase: Int32, ring: Int32, kc: Int64, vc: Int64, tile: Int32, c0: Int32, seq: Int32,
               c1: Int32, tid: Int32, h: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr,
               HPC: cutlass.Constexpr):
    SH = 3 if const_expr(HPC == 2) else 2
    NU = _v1s_ow_TK * (1 << SH) // 128
    ch = tid & 7
    if const_expr(HPC == 1):
        ch = 4 * h + (tid & 3)
    kk0 = tid >> SH
    off = (tile % _v1s_ow_CFG.NS) * (_v1s_ow_TK * _v1s_ow_ROWB) + kk0 * _v1s_ow_ROWB + ((ch ^ (kk0 & 7)) << 4)
    slot = ring + (tile & (_v1s_ow_CFG.RB - 1)) * (_v1s_ow_TK * 4)
    step = _v1s_ow_TK // NU
    rows = [_px_lds32(slot + (kk0 + step * u) * 4) for u in range(NU)]
    lim = cutlass.min(seq, c1)
    for u in cutlass.range_constexpr(NU):
        key = c0 + tile * _v1s_ow_TK + kk0 + step * u
        row = rows[u]
        ok = Int32(key < lim)
        go = ok | Int32(key >= c1)
        src = Int64(row * ok) * (HKV * _v1s_ow_D) + ch * 16
        _v1s_ow_cp_async16_if(kbase + off + u * step * _v1s_ow_ROWB, kc + src, ok * 16, go)
        _v1s_ow_cp_async16_if(vbase + off + u * step * _v1s_ow_ROWB, vc + src, ok * 16, go)


@cute.jit
def _v1s_ow_producer(mK: cute.Tensor, mV: cute.Tensor, ring: Int32, pt_row: Int64, kbase: Int32, vbase: Int32,
                 full: Int32, empty: Int32, tid: Int32, h: Int32, c0: Int32, seq: Int32, c1: Int32, ntiles: Int32,
                 HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr, HPC: cutlass.Constexpr):
    C = _v1s_ow_CFG
    if const_expr(WINDOW > 0):  # full layers requested these before n landed
        for u in cutlass.range_constexpr(C.LA):
            _v1s_ow_entries(ring, pt_row, Int32(u), c0, c1, tid, P)
    _v1s_ow_cp_async_wait_all()
    _px_bar_sync(Int32(1), Int32(128))  # entries of the first LA tiles visible to all
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _v1s_ow_entries(ring, pt_row, i + C.LA, c0, c1, tid, P)
        if i >= C.LA:
            # Tile i's entries went out before tile i - LA's cp.asyncs, so its full barrier covers them.
            _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _v1s_ow_gather(kbase, vbase, ring, kc, vc, i, c0, seq, c1, tid, h, HKV, P, HPC)
        _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)


@dsl_user_op
def _v1s_ow_ldg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.nc.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


# The t1 producer: its (at most 2) tiles' page-table entries straight into registers, one hop, no ring.
@cute.jit
def _v1s_ow_t1_producer(mK: cute.Tensor, mV: cute.Tensor, pt_row: Int64, kbase: Int32, vbase: Int32, full: Int32,
                        tid: Int32, h: Int32, c0: Int32, seq: Int32, c1: Int32, ntiles: Int32,
                        HKV: cutlass.Constexpr):
    NU = _v1s_ow_TK * 4 // 128
    step = _v1s_ow_TK // NU
    kk0 = tid >> 2
    ch = 4 * h + (tid & 3)
    rows = []
    for i in cutlass.range_constexpr(2):
        for u in cutlass.range_constexpr(NU):
            key = c0 + i * _v1s_ow_TK + kk0 + step * u
            rows.append(_v1s_ow_ldg_i32_or(pt_row + Int64(key) * 4, Int32(key < c1), Int32(0)))
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    lim = cutlass.min(seq, c1)
    for i in cutlass.range_constexpr(2):
        if i < ntiles:
            off = i * (_v1s_ow_TK * _v1s_ow_ROWB) + kk0 * _v1s_ow_ROWB + ((ch ^ (kk0 & 7)) << 4)
            for u in cutlass.range_constexpr(NU):
                key = c0 + i * _v1s_ow_TK + kk0 + step * u
                ok = Int32(key < lim)
                go = ok | Int32(key >= c1)
                src = Int64(rows[i * NU + u] * ok) * (HKV * _v1s_ow_D) + ch * 16
                _v1s_ow_cp_async16_if(kbase + off + u * step * _v1s_ow_ROWB, kc + src, ok * 16, go)
                _v1s_ow_cp_async16_if(vbase + off + u * step * _v1s_ow_ROWB, vc + src, ok * 16, go)
            _px_cp_async_mbar_arrive(full + i * 8)


@cute.jit
def _v1s_ow_vt_swizzle(n: Int32) -> Int32:
    return (n >> 1) & 3


@cute.jit
def _v1s_ow_transpose(vst: Int32, vt: Int32, h: Int32, warp: Int32, lane: Int32):
    m = lane >> 3
    n = 16 * warp + (lane & 7) + 8 * (m & 1)
    sw = _v1s_ow_vt_swizzle(n)
    src = vst + lane * _v1s_ow_ROWB + (((h * 4 + warp) ^ (lane & 7)) << 4)
    r = [_v1s_ow_ldsm4t(src + kq * 32 * _v1s_ow_ROWB) for kq in range(_v1s_ow_TK // 32)]
    for kq in cutlass.range_constexpr(_v1s_ow_TK // 32):
        a = _v1s_ow_prmt(r[kq][0], r[kq][1], 0x6420)
        b = _v1s_ow_prmt(r[kq][0], r[kq][1], 0x7531)
        c = _v1s_ow_prmt(r[kq][2], r[kq][3], 0x6420)
        d = _v1s_ow_prmt(r[kq][2], r[kq][3], 0x7531)
        _v1s_ow_stsm4(vt + n * _v1s_ow_TK + (((2 * kq + (m >> 1)) ^ sw) << 4), a, b, c, d)


@cute.jit
def _v1s_ow_softmax(acc: cute.Tensor, mrun: cute.Tensor, alpha: cute.Tensor, c: Float32, ROWS: cutlass.Constexpr = 2):
    for v1 in cutlass.range_constexpr(ROWS):
        part = [acc[2 * v1 + v0 + 4 * k] for v0 in range(2) for k in range(2)]
        for cc in cutlass.range_constexpr(2, _v1s_ow_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                q = v0 * 2 + (cc & 1)
                part[q] = _v1s_ow_fmax(part[q], acc[2 * v1 + v0 + 4 * cc])
        mx = _v1s_ow_fmax(_v1s_ow_fmax(part[0], part[1]), _v1s_ow_fmax(part[2], part[3]))
        mx = _v1s_ow_fmax(mx, _px_shfl_xor_f32(mx, Int32(1)))
        mx = _v1s_ow_fmax(mx, _px_shfl_xor_f32(mx, Int32(2)))
        m_old = mrun[v1]
        m_new = _v1s_ow_fmax(m_old, mx * c)
        m_use = _v1s_ow_finite_or_zero(m_new)
        alpha[v1] = _v1s_ow_ex2(m_old - m_use)
        mrun[v1] = m_new
        bias = Float32(8.0) - m_use
        for cc in cutlass.range_constexpr(_v1s_ow_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                i = 2 * v1 + v0 + 4 * cc
                acc[i] = _v1s_ow_exp2_fma(acc[i], c, bias)


@cute.jit
def _v1s_ow_p_to_a(acc: cute.Tensor, tOrP: cute.Tensor):
    p32 = cute.recast_tensor(tOrP, Int32)
    for kb in cutlass.range_constexpr(_v1s_ow_TK // 32):
        for v1 in cutlass.range_constexpr(2):
            for hh in cutlass.range_constexpr(2):
                i = 16 * kb + 2 * v1 + 8 * hh
                p32[4 * kb + v1 + 2 * hh] = _v1s_ow_e4m3x4(acc[i], acc[i + 1], acc[i + 4], acc[i + 5])


@cute.jit
def _v1s_ow_qk(tiled_mma_qk: cute.TiledMma, acc_S: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, h: Int32,
           s: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_qk.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in cutlass.range_constexpr(2):
        cute.gemm(atom, acc_S, tSrQ[None, None, kq, h], tSrK[None, None, 2 * h + kq, s], acc_S)
        atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _v1s_ow_pv(tiled_mma_pv: cute.TiledMma, acc_O: cute.Tensor, tOrP: cute.Tensor, tOrVt: cute.Tensor, buf: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_pv.op)
    atom.set(warpgroup.Field.ACCUMULATE, True)
    for k in cutlass.range_constexpr(_v1s_ow_TK // 32):
        cute.gemm(atom, acc_O, tOrP[None, None, k], tOrVt[None, None, k, buf], acc_O)
    warpgroup.commit_group()


@cute.jit
def _v1s_ow_need_mask(kt: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr) -> Int32:
    need = Int32(kt + _v1s_ow_TK > cutlass.min(c1, seq + 1))
    if const_expr(WINDOW > 0):
        need = need | Int32(kt < seq + (_v1s_ow_L - 1) - (WINDOW - 1))
    return need


# Same ops as _pp_kernel (its sum tree, separate .rn ops).
@cute.jit
def _v1s_ow_norm_rope(w, sc: Int32, ROPE: cutlass.Constexpr):
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _v1s_pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    rr = _px_rsqrt(_v1s_pp_add(ss * Float32(1.0 / _v1s_ow_D), Float32(_v1s_ow_EPS)))
    y = [_v1s_pp_mul(v, rr) for v in x]
    if const_expr(ROPE):
        s0, k0, s1, k1 = _v1s_ow_lds128f(sc)
        s2, k2, s3, k3 = _v1s_ow_lds128f(sc + 16)
        sn = [s0, s1, s2, s3]
        cs = [k0, k1, k2, k3]
        e = y
        y = []
        for k in cutlass.range_constexpr(4):
            ev, od = e[2 * k], e[2 * k + 1]
            y += [_v1s_pp_sub(_v1s_pp_mul(ev, cs[k]), _v1s_pp_mul(od, sn[k])), _v1s_pp_add(_v1s_pp_mul(ev, sn[k]), _v1s_pp_mul(od, cs[k]))]
    return x, y


# After the tile's full barrier: no cp.async of this stage in flight. fence.proxy.async orders
# st.shared before wgmma reads; the barrier orders writers before K and V readers.
@cute.jit
def _v1s_ow_put_new(kbase: Int32, vbase: Int32, s: Int32, kt: Int32, seq: Int32, c1: Int32, jn: Int32, kind: Int32,
                c8: Int32, h: Int32, nw0: Int32, nw1: Int32, bar: Int32):
    if Int32(kt + _v1s_ow_TK > seq) & Int32(kt < c1):
        p = seq + jn
        if Int32(p >= kt) & Int32(p < kt + _v1s_ow_TK) & Int32(p < c1):
            kk = p - kt
            base = _v1s_ow_sel_i32(kind, vbase, kbase) + s * (_v1s_ow_TK * _v1s_ow_ROWB) + kk * _v1s_ow_ROWB
            _v1s_ow_sts64(base + (((4 * h + (c8 >> 1)) ^ (kk & 7)) << 4) + (c8 & 1) * 8, nw0, nw1)
        _v1s_ow_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))


_v1s_ow_compiled = {}


def _v1s_ow_fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _v1s_ow_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE=None, PREFETCH=1, PLANT=None, HPC=1):
    MERGE = MERGE or _v1s_ow_HOST
    return _v1s_ow_t1_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, HPC)


_v1s_ow_T1_TH = "t1th"


_v1s_ow_T1_CTAS = 16  # CTAs per (kv head, token half): a cluster holds <= 16
_v1s_ow_T1_HALVES = 2  # token halves: clusters per kv head
_v1s_ow_T1_KEYS = 2 * _v1s_ow_TK  # keys per CTA; the last CTA takes the rest of the span
_v1s_ow_T1_NS = 3  # K/V stages: two tiles, then the last CTA's remainder
_v1s_ow_T1_RK = 8
_v1s_ow_T1_NT = 384
_v1s_ow_T1_BAR_PREP = 4  # consumer groups' prep barrier (256); 2 + k is group k's
_v1s_ow_T1_BAR_X = 5  # group 2's partial to group 1 (256 threads)
_v1s_ow_T1_BAR_REM = 6  # group 1's new keys in stage 2, to the producer (256)
_v1s_ow_T1_BAR_X2 = 7  # producer's remainder partial to group 1 (256 threads)
_v1s_ow_T1_XV = 5  # 16 B words per thread per hand-over: acc_O's 18 live-row values, m0 (rows g + 8 are zero rows)
_v1s_ow_T1_ROWS = _v1s_ow_M // _v1s_ow_T1_HALVES
_v1s_ow_T1_RPC = _v1s_ow_T1_ROWS // _v1s_ow_T1_CTAS
_v1s_ow_T1_PLANTS = (None, "nowait", "relaxed", "trace", "nobar5", "nobar6", "nobar7", "nobar7late", "late7", "tracebar")


@dsl_user_op
def _v1s_ow_sts128f(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f", side_effects=True)


@cute.jit
def _v1s_ow_t1_prep(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, theta: Float32, ks: Float32, vs: Float32,
                q_ptr, scb: Int32, h: Int32, qh: Int32, q: Int32, b: Int32, WINDOW: cutlass.Constexpr,
                HQ: cutlass.Constexpr, HKV: cutlass.Constexpr):
    ROPE = WINDOW > 0
    W = (2 * HQ + 2 * HKV) * _v1s_ow_D
    qkv = _px_addr(mQKV)
    tok0 = b * _v1s_ow_L
    bar = Int32(_v1s_ow_T1_BAR_PREP)
    cq = q & 7
    j = q >> 3
    tok = 4 * qh + (j >> 3)
    rq = 16 * (j >> 3) + (j & 7)
    qw = _v1s_ow_ldg16_nc(qkv + ((Int64(tok0 + tok) * W + (h * _v1s_ow_G + (j & 7)) * _v1s_ow_D + 8 * cq) * 2))
    tw = q & 127
    jn = tw >> 4
    kind = (tw >> 3) & 1
    c8 = tw & 7
    nwd = _v1s_ow_ldg16_nc(qkv + ((Int64(tok0 + jn) * W + (HQ + kind * HKV + h) * _v1s_ow_D + 8 * c8) * 2))
    loc = _v1s_pp_ldg_i64(_px_addr(mLoc) + Int64(tok0 + jn) * 8)
    sch = scb + h * _v1s_ow_SC_BYTES
    if const_expr(ROPE):
        pos = _v1s_pp_ldg_i64(_px_addr(mPos) + Int64(tok0 + (q >> 5)) * 8)
        inv_freq = _v1s_pp_rcp(cute.math.pow(theta, Float32(2 * (q & 31)) * Float32(1.0 / _v1s_ow_D)))
        sa, ca = _v1s_pp_sincos(_v1s_pp_mul(_v1s_pp_f32_s64(pos), inv_freq))
        _v1s_ow_sts64f(sch + q * 8, sa, ca)
        _px_bar_sync(bar, Int32(256))
    qbase = q_ptr.toint() + h * (_v1s_ow_M * _v1s_ow_D)
    _, y = _v1s_ow_norm_rope(qw, sch + (tok * 32 + 4 * cq) * 8, ROPE)
    live = (_v1s_ow_e4m3x4(y[0], y[1], y[2], y[3]), _v1s_ow_e4m3x4(y[4], y[5], y[6], y[7]))
    for v1, (lo, hi) in enumerate((live, (Int32(0), Int32(0)))):  # the live row, then the zero row 8 below it
        r = rq + 8 * v1
        _v1s_ow_sts64(qbase + r * _v1s_ow_D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8, lo, hi)
    xn, yn = _v1s_ow_norm_rope(nwd, sch + (jn * 32 + 4 * c8) * 8, ROPE)
    scale = _v1s_ow_sel_f32(kind, vs, ks)
    rs = _v1s_pp_rcp(scale)
    qn = [_v1s_pp_div(_v1s_ow_sel_f32(kind, xn[i], yn[i]), scale, rs) for i in range(8)]
    nw0 = _v1s_ow_e4m3x4(qn[0], qn[1], qn[2], qn[3])
    nw1 = _v1s_ow_e4m3x4(qn[4], qn[5], qn[6], qn[7])
    _v1s_ow_fence_proxy_async()
    _px_bar_sync(bar, Int32(256))  # sQ is complete
    return nw0, nw1, loc


# Each row is _v1s_ol_CBYTES bytes of tx on the merging rank's mbarrier cmb.
@cute.jit
def _v1s_ow_push_cluster(acc_O: cute.Tensor, mrun: cute.Tensor, xs: Int32, cmb: Int32, split: Int32, w: Int32, g: Int32,
                     t: Int32):
    RPC = _v1s_ow_T1_RPC
    sc = Float32(_v1s_ow_P_SCALE)
    j = 8 * w + g
    rank = j // RPC
    slot = xs + ((split * RPC + j % RPC) * _v1s_ol_CROW) * 4
    rmb = _v1s_ol_mapa(cmb, rank)  # columns 0-31 and the (m, l) words; columns 32-63 count on cmb + 8
    rmb1 = _v1s_ol_mapa(cmb + 8, rank)
    # Lanes g and g ^ 1 (rows 2p, 2p + 1, both owned by rank p) trade half their quads, so each st.async writes
    # 128 contiguous bytes of one row: lane parity e takes the row's quads e and 2 + e.
    e = g & 1
    own = [[acc_O[8 * cp] * sc, acc_O[8 * cp + 4] * sc, acc_O[8 * cp + 1] * sc, acc_O[8 * cp + 5] * sc]
           for cp in range(4)]
    got = [[_px_shfl_xor_f32(_v1s_ow_sel_f32(e, own[2 * k][i], own[2 * k + 1][i]), Int32(4)) for i in range(4)]
           for k in range(2)]
    row0 = _v1s_ol_mapa(xs + (split * RPC * _v1s_ol_CROW) * 4 + 64 * e + 16 * t, rank)
    # The row pair's (m, l) go first, as one 16-byte st.async into the pair's first slot, words 64-67.
    ml_m = _px_shfl_xor_f32(mrun[0], Int32(4))
    ml_l = _px_shfl_xor_f32(acc_O[32] * sc, Int32(4))
    if Int32(t == 0) & Int32(e == 0):
        _v1s_ol_sta_v4(_v1s_ol_mapa(xs + (split * RPC * _v1s_ol_CROW + 64) * 4, rank), rmb, mrun[0], acc_O[32] * sc,
                       ml_m, ml_l)
    # Columns 0-31 of both rows before columns 32-63, so the merge starts on the first half while the second flies.
    for k in cutlass.range_constexpr(2):
        for r in cutlass.range_constexpr(2):
            # Row 2p + r: the even lane writes quad 2k (its own on row 2p, received on row 2p + 1), the odd lane
            # quad 2k + 1 (received on row 2p, its own on row 2p + 1).
            v = [_v1s_ow_sel_f32(e ^ r, got[k][i], own[2 * k + r][i]) for i in range(4)]
            _v1s_ol_sta_v4(row0 + r * (_v1s_ol_CROW * 4) + 128 * k, rmb if k == 0 else rmb1, v[0], v[1], v[2], v[3])


@cute.jit
def _v1s_ow_t1_mask(acc: cute.Tensor, kt: Int32, t: Int32, j: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr):
    hi = cutlass.min(c1 - 1, seq + j)
    lo = seq + j - (WINDOW - 1)
    for c in cutlass.range_constexpr(_v1s_ow_TK // 8):
        for v0 in cutlass.range_constexpr(2):
            key = kt + 2 * t + v0 + 8 * c
            acc[v0 + 4 * c] = _v1s_ow_keep_or_ninf(Int32(key <= hi) & Int32(key >= lo), acc[v0 + 4 * c])


# acc_O index i holds row g + 8 * ((i >> 1) & 1): only the live row g (i & 2 == 0) is handed over and combined.
_v1s_ow_T1_LIVE = [i for i in range(36) if (i >> 1) & 1 == 0]


@cute.jit
def _v1s_ow_t1_hand_over(acc_O: cute.Tensor, mrun: cute.Tensor, at: Int32):
    v = [acc_O[i] for i in _v1s_ow_T1_LIVE] + [mrun[0], Float32(0.0)]
    for e in cutlass.range_constexpr(_v1s_ow_T1_XV):
        _v1s_ow_sts128f(at + e * (128 * 16), v[4 * e], v[4 * e + 1], v[4 * e + 2], v[4 * e + 3])


# Same thread holds the same (row, column) in each partial; all -inf rows stay (0, -inf, 0).
@cute.jit
def _v1s_ow_t1_combine(acc_O: cute.Tensor, mrun: cute.Tensor, at: Int32, at2: Int32, THREE: cutlass.Constexpr):
    srcs = [at, at2] if const_expr(THREE) else [at]
    os = [[x for e in range(_v1s_ow_T1_XV) for x in _v1s_ow_lds128f(a + e * (128 * 16))] for a in srcs]
    m = mrun[0]
    for o in os:
        m = _v1s_ow_fmax(m, o[18])
    mz = _v1s_ow_finite_or_zero(m)
    wts = [_v1s_ow_ex2(mrun[0] - mz)] + [_v1s_ow_ex2(o[18] - mz) for o in os]
    mrun[0] = m
    for k, i in enumerate(_v1s_ow_T1_LIVE):
        acc = acc_O[i] * wts[0]
        for q in cutlass.range_constexpr(len(srcs)):
            acc = acc + os[q][k] * wts[q + 1]
        acc_O[i] = acc


# Keys [rk0, c1), at most 7, on an N = 8 wgmma. The window never cuts them, only causality.
@cute.jit
def _v1s_ow_t1_rem(tiled_mma_qk8: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK8: cute.Tensor, sVt: cute.Tensor,
               sQ: cute.Tensor, vbase: Int32, vtbase: Int32, xch2: Int32, h: Int32, qh: Int32, tw: Int32,
               seq: Int32, rk0: Int32, c1: Int32, sl2: Float32):
    w = tw >> 5
    lane = tw & 31
    g = lane >> 2
    t = lane & 3
    thr_qk = tiled_mma_qk8.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK8))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_v1s_ow_M, _v1s_ow_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_v1s_ow_M, _v1s_ow_T1_RK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_v1s_ow_M, _v1s_ow_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    _v1s_ow_qk(tiled_mma_qk8, acc_S, tSrQ, tSrK, h, Int32(0))
    _v1s_ow_transpose(vbase + 2 * (_v1s_ow_TK * _v1s_ow_ROWB), vtbase + _v1s_ow_VTR * _v1s_ow_TK, h, w, lane)
    _v1s_ow_fence_proxy_async()
    warpgroup.wait_group(0)
    hi = cutlass.min(c1 - 1, seq + 4 * qh + w)
    for v0 in cutlass.range_constexpr(2):
        acc_S[v0] = _v1s_ow_keep_or_ninf(Int32(rk0 + 2 * t + v0 <= hi), acc_S[v0])
    mx = _v1s_ow_fmax(acc_S[0], acc_S[1])
    mx = _v1s_ow_fmax(mx, _px_shfl_xor_f32(mx, Int32(1)))
    mx = _v1s_ow_fmax(mx, _px_shfl_xor_f32(mx, Int32(2)))
    m_new = mx * sl2
    mrun[0] = m_new
    mrun[1] = Float32(_v1s_ow_NEG_INF)
    bias = Float32(8.0) - _v1s_ow_finite_or_zero(m_new)
    for v0 in cutlass.range_constexpr(2):
        acc_S[v0] = _v1s_ow_exp2_fma(acc_S[v0], sl2, bias)
    p32 = cute.recast_tensor(tOrP, Int32)
    p32[0] = _v1s_ow_e4m3x4(acc_S[0], acc_S[1], Float32(0.0), Float32(0.0))
    for i in cutlass.range_constexpr(1, 4):
        p32[i] = Int32(0)
    for i in cutlass.range_constexpr(cute.size(acc_O)):
        acc_O[i] = Float32(0.0)
    _px_bar_sync(Int32(1), Int32(128))  # every warp's V^T rows before the PV reads them
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_pv.op)
    atom.set(warpgroup.Field.ACCUMULATE, True)
    cute.gemm(atom, acc_O, tOrP[None, None, 0], tOrVt[None, None, 0, 1], acc_O)
    warpgroup.commit_group()
    warpgroup.wait_group(0)
    _v1s_ow_t1_hand_over(acc_O, mrun, xch2 + tw * 16)


# Group k + 1 runs tile k; group 2 hands its partial to group 1 (barrier 5), which combines it with
# the producer's remainder (barrier 7) and pushes to the cluster. With a remainder, group 1 first
# fills stage 2.
@cute.jit
def _v1s_ow_t1_consumer(mK: cute.Tensor, mV: cute.Tensor, sl2: Float32, tiled_mma_qk: cute.TiledMma,
                    tiled_mma_pv: cute.TiledMma, sK: cute.Tensor,
                    sVt: cute.Tensor, sQ: cute.Tensor, kbase: Int32, vbase: Int32, vtbase: Int32, full: Int32,
                    xch: Int32, xch2: Int32, xs: Int32, cmb: Int32, h: Int32, qh: Int32, k: Int32, tw: Int32,
                    split: Int32, seq: Int32, c0: Int32, c1: Int32, ntiles: Int32, has_rem: Int32, nw0: Int32,
                    nw1: Int32, loc: Int64, ctr: Int64, row: Int32, trc: Int32, WINDOW: cutlass.Constexpr,
                    HKV: cutlass.Constexpr, PLANT: cutlass.Constexpr):
    TRACE = PLANT == "trace"
    BARS = PLANT == "tracebar"
    trb = Int32(h == 0) & Int32(qh == 0) & Int32(tw == 0)
    w = tw >> 5
    lane = tw & 31
    g = lane >> 2
    t = lane & 3
    bar = Int32(2) + k
    jn = tw >> 4
    kind = (tw >> 3) & 1
    c8 = tw & 7
    p = seq + jn
    if Int32(k == 0) & Int32(qh == 0) & Int32(p >= c0) & Int32(p < c1):
        cache = _px_addr(mK) + Int64(kind) * (_px_addr(mV) - _px_addr(mK))
        _px_stg_v2(cache + loc * (HKV * _v1s_ow_D) + Int64(h * _v1s_ow_D + 8 * c8), nw0, nw1)
    if Int32(k == 0) & has_rem:
        rk0 = c0 + _v1s_ow_T1_KEYS
        if Int32(p >= rk0) & Int32(p < c1):
            kk = p - rk0
            base = _v1s_ow_sel_i32(kind, vbase, kbase) + 2 * (_v1s_ow_TK * _v1s_ow_ROWB) + kk * _v1s_ow_ROWB
            _v1s_ow_sts64(base + (((4 * h + (c8 >> 1)) ^ (kk & 7)) << 4) + (c8 & 1) * 8, nw0, nw1)
        _v1s_ow_fence_proxy_async()
        if const_expr(PLANT != "nobar6"):
            cute.arch.barrier_arrive(barrier_id=_v1s_ow_T1_BAR_REM, number_of_threads=256)

    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_v1s_ow_M, _v1s_ow_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_v1s_ow_M, _v1s_ow_TK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_v1s_ow_M, _v1s_ow_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    alpha = cute.make_rmem_tensor((2,), Float32)
    for i in cutlass.range_constexpr(cute.size(acc_O)):
        acc_O[i] = Float32(0.0)
    for v1 in cutlass.range_constexpr(2):
        mrun[v1] = Float32(_v1s_ow_NEG_INF)

    if ntiles > k:
        kt = c0 + k * _v1s_ow_TK
        _px_mbar_wait(full + k * 8, Int32(0))
        _v1s_ow_put_new(kbase, vbase, k, kt, seq, c1, jn, kind, c8, h, nw0, nw1, bar)
        _v1s_ow_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, k)
        _v1s_ow_transpose(vbase + k * (_v1s_ow_TK * _v1s_ow_ROWB), vtbase + k * (_v1s_ow_VTB * _v1s_ow_VTR * _v1s_ow_TK), h, w, lane)
        _v1s_ow_fence_proxy_async()
        warpgroup.wait_group(0)
        if _v1s_ow_need_mask(kt, seq, c1, WINDOW) != 0:
            _v1s_ow_t1_mask(acc_S, kt, t, 4 * qh + w, seq, c1, WINDOW)
        _v1s_ow_softmax(acc_S, mrun, alpha, sl2, 1)
        _px_bar_sync(bar, Int32(128))
        _v1s_ow_p_to_a(acc_S, tOrP)
        _v1s_ow_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _v1s_ow_VTB * k)
        warpgroup.wait_group(0)

    if ntiles > 0:
        at = xch + tw * 16
        if k == 1:
            _v1s_ow_t1_hand_over(acc_O, mrun, at)
            if const_expr(PLANT != "nobar5"):
                cute.arch.barrier_arrive(barrier_id=_v1s_ow_T1_BAR_X, number_of_threads=256)
        else:
            if const_expr(PLANT != "nobar5"):
                cute.arch.barrier(barrier_id=_v1s_ow_T1_BAR_X, number_of_threads=256)
            if has_rem != 0:
                if const_expr(PLANT not in ("nobar7", "nobar7late")):
                    cute.arch.barrier(barrier_id=_v1s_ow_T1_BAR_X2, number_of_threads=256)
                _v1s_ow_t1_combine(acc_O, mrun, at, xch2 + tw * 16, True)
            else:
                _v1s_ow_t1_combine(acc_O, mrun, at, at, False)
            _v1s_ol_cluster_wait()  # peers started (they arrive at entry): smem writable
            _v1s_ow_push_cluster(acc_O, mrun, xs, cmb, split, w, g, t)
            if const_expr(TRACE):
                if trc != 0:
                    _v1s_ow_trace(ctr, row, 5, _v1s_ow_f32_bits(acc_O[0]))


@cute.kernel
def _v1s_ow_t1_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
                  mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mCtr: cute.Tensor,
                  mOut: cute.Tensor, scale_log2: Float32, theta: Float32, tiled_mma_qk: cute.TiledMma,
                  tiled_mma_pv: cute.TiledMma, tiled_mma_qk8: cute.TiledMma, sK_layout: cute.ComposedLayout,
                  sK8_layout: cute.ComposedLayout,
                  sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout,
                  WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr,
                  PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr):
    TRACE = PLANT == "trace"
    RPC = _v1s_ow_T1_RPC
    tid, _, _ = cute.arch.thread_idx()
    split, b, z = cute.arch.block_idx()
    h = z & 1  # kv head
    qh = z >> 1  # token half: tokens 4 qh .. + 3, merge rows 32 qh .. + 31
    nsplit, _, _ = cute.arch.grid_dim()
    wg = cute.arch.make_warp_uniform(tid // 128)
    warp = tid >> 5
    trc = Int32(z == 0) & Int32(tid == 128)
    trm = Int32(tid == 0) & Int32(z == 0)
    row = split
    ctr = _px_addr(mCtr)
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=_v1s_ow_T1_NS * _v1s_ow_TK * _v1s_ow_ROWB, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=_v1s_ow_T1_NS * _v1s_ow_TK * _v1s_ow_ROWB, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=2 * _v1s_ow_VTB * _v1s_ow_VTR * _v1s_ow_TK, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=2 * _v1s_ow_M * _v1s_ow_D, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=_v1s_ow_CFG.RB * _v1s_ow_TK, byte_alignment=16).toint()
    full = smem.allocate_array(Int64, num_elems=_v1s_ow_T1_NS, byte_alignment=8).toint()
    scb = smem.allocate_array(Uint8, num_elems=2 * _v1s_ow_SC_BYTES, byte_alignment=16).toint()
    xch = smem.allocate_array(Float32, num_elems=_v1s_ow_T1_XV * 128 * 4, byte_alignment=16).toint()
    xch2 = smem.allocate_array(Float32, num_elems=_v1s_ow_T1_XV * 128 * 4, byte_alignment=16).toint()
    # Slot (split, row) of the CTA's RPC rows, filled by the peers' st.async; cmb counts the bytes.
    xs = smem.allocate_array(Float32, num_elems=_v1s_ow_T1_CTAS * RPC * _v1s_ol_CROW, byte_alignment=16).toint()
    cmb = smem.allocate_array(Int64, num_elems=2, byte_alignment=8).toint()  # columns 0-31 + (m, l); columns 32-63
    sga = smem.allocate_array(Float32, num_elems=RPC * 32 * 8, byte_alignment=16).toint() + (tid & 63) * 32
    vtbase = vt_ptr.toint()

    n = _v1s_ol_ldg_i32(_px_addr(mLen) + Int64(b) * 4)
    ks = _v1s_pp_ldg_f32(_px_addr(mKs))
    vs = _v1s_pp_ldg_f32(_px_addr(mVs))
    r = _v1s_ow_T1_ROWS * qh + split * RPC + cutlass.min(warp, Int32(RPC - 1))
    W = (2 * HQ + 2 * HKV) * _v1s_ow_D
    gate = _px_addr(mQKV) + (Int64(b * _v1s_ow_L + (r >> 3)) * W + (HQ + 2 * HKV + h * _v1s_ow_G + (r & 7)) * _v1s_ow_D
                             + 4 * (tid & 7)) * 2
    g01, g23 = _v1s_ol_ldg_v2(gate), _v1s_ol_ldg_v2(gate + 64)
    width = mPT.shape[1]
    pt_row = _px_addr(mPT) + Int64(b) * Int64(width) * 4
    if const_expr(PREFETCH):
        if tid == 0:  # slice needs n: warm this CTA's page-table share in L2
            share = ((width * 4 + nsplit - 1) // nsplit + 15) // 16 * 16
            first = cutlass.min(split * share, width * 4)
            last = cutlass.min(first + share, width * 4)
            a0 = (Int64(b) * Int64(width) * 4 + Int64(first)) // 16 * 16
            a1 = (Int64(b) * Int64(width) * 4 + Int64(last)) // 16 * 16
            if a1 > a0:
                _v1s_ow_prefetch_l2(_px_addr(mPT) + a0, Int32(a1 - a0))
    if tid == 0:
        for s in cutlass.range_constexpr(_v1s_ow_T1_NS):
            _px_mbar_init(full + s * 8, Int32(128))
        _px_mbar_init(cmb, Int32(1))
        _px_mbar_init(cmb + 8, Int32(1))
        _v1s_ow_fence_mbar_init()  # cluster scope: cmb's init precedes the peers' bytes
    _v1s_ol_cluster_arrive_relaxed()
    if tid < 128:  # rows 64-71 = 1: PV columns 64-71 are row sums
        per = 8 * _v1s_ow_TK // 16
        for kk in cutlass.range_constexpr(-(-2 * _v1s_ow_VTB * per // 128)):
            i = kk * 128 + tid
            if i < 2 * _v1s_ow_VTB * per:
                _v1s_ow_sts128(vtbase + (i // per) * (_v1s_ow_VTR * _v1s_ow_TK) + 64 * _v1s_ow_TK + (i % per) * 16, Int32(_v1s_ow_ONES))
        _v1s_ow_fence_proxy_async()
    cute.arch.sync_threads()
    nw0 = Int32(0)
    nw1 = Int32(0)
    loc = Int64(0)
    if wg != 0:
        nw0, nw1, loc = _v1s_ow_t1_prep(mQKV, mPos, mLoc, theta, ks, vs, q_ptr, scb, h, qh, tid - 128, b, WINDOW, HQ,
                                    HKV)
        if const_expr(TRACE):
            if trc != 0:
                _v1s_ow_trace(ctr, row, 2, _px_lds32(q_ptr.toint() + h * (_v1s_ow_M * _v1s_ow_D)))

    seq = n - _v1s_ow_L
    lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * _v1s_ow_T1_KEYS
    c1 = _v1s_ow_sel_i32(Int32(split == nsplit - 1), n, cutlass.min(n, c0 + _v1s_ow_T1_KEYS))
    ntiles = (cutlass.max(c1 - c0, Int32(0)) + _v1s_ow_TK - 1) // _v1s_ow_TK
    ns = cutlass.min((n - lo0 + _v1s_ow_T1_KEYS - 1) // _v1s_ow_T1_KEYS, nsplit)
    if tid == 0:
        # Each CTA with keys sends its RPC rows here: columns 0-31 and the (m, l) words on cmb, columns 32-63 on cmb + 8.
        _v1s_ol_mbar_expect_tx(cmb, ns * RPC * (_v1s_ol_CBYTES - 32 * 4))
        _v1s_ol_mbar_expect_tx(cmb + 8, ns * RPC * (32 * 4))
    # The last CTA's keys past its 2 tiles (the step's newest) go to the producer group, never gathered.
    has_rem = Int32(split == nsplit - 1) & Int32(c1 > c0 + _v1s_ow_T1_KEYS)
    sVt = cute.make_tensor(cute.recast_ptr(vt_ptr, sVt_layout.inner, dtype=_v1s_ow_FP8), sVt_layout.outer)
    sQ = cute.make_tensor(cute.recast_ptr(q_ptr, sQ_layout.inner, dtype=_v1s_ow_FP8), sQ_layout.outer)
    if wg == 0:
        if c0 < n:
            _v1s_ow_t1_producer(mK, mV, pt_row, k_ptr.toint(), v_ptr.toint(), full, tid, h, c0, seq, c1,
                                cutlass.min(ntiles, Int32(2)), HKV)
        if has_rem != 0:
            # Zero V rows c1 - rk0 .. 31 of stage 2: PV k-block 0 reads them with P = 0.
            rk0 = c0 + _v1s_ow_T1_KEYS
            kk = tid >> 2
            if kk >= c1 - rk0:
                _v1s_ow_sts128(v_ptr.toint() + 2 * (_v1s_ow_TK * _v1s_ow_ROWB) + kk * _v1s_ow_ROWB
                           + (((4 * h + (tid & 3)) ^ (kk & 7)) << 4), Int32(0))
            # Barrier 6: group 1's keys and these zeros are in stage 2, and sQ is complete.
            if const_expr(PLANT != "nobar6"):
                cute.arch.barrier(barrier_id=_v1s_ow_T1_BAR_REM, number_of_threads=256)
            sK8 = cute.make_tensor(cute.recast_ptr(k_ptr + 2 * (_v1s_ow_TK * _v1s_ow_ROWB), sK8_layout.inner,
                                                   dtype=_v1s_ow_FP8), sK8_layout.outer)
            _v1s_ow_t1_rem(tiled_mma_qk8, tiled_mma_pv, sK8, sVt, sQ, v_ptr.toint(), vtbase, xch2, h, qh, tid, seq,
                       rk0, c1, scale_log2 * ks)
            if const_expr(PLANT not in ("nobar7", "nobar7late")):
                cute.arch.barrier_arrive(barrier_id=_v1s_ow_T1_BAR_X2, number_of_threads=256)
    else:
        sK = cute.make_tensor(cute.recast_ptr(k_ptr, sK_layout.inner, dtype=_v1s_ow_FP8), sK_layout.outer)
        _v1s_ow_t1_consumer(mK, mV, scale_log2 * ks, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ, k_ptr.toint(),
                        v_ptr.toint(), vtbase, full, xch, xch2, xs, cmb, h, qh, wg - 1, tid - 128 * wg, split, seq,
                        c0, c1, ntiles, has_rem, nw0, nw1, loc, ctr, row, trc, WINDOW, HKV, PLANT)

    # Cluster merge: the merge warps wait for every byte their rows expect,
    # so no peer still writes this CTA's smem when it exits.
    if warp < RPC:
        _v1s_cb_park_sigmoids(sga, g01, g23)  # the producer warps are idle here, before the bytes land
        r = _v1s_ow_T1_ROWS * qh + split * RPC + warp
        orow = (r >> 3) * HQ + h * _v1s_ow_G + (r & 7)
        # The merge waits on cmb (first half) and cmb + 8 (second half) itself.
        _v1s_ol_merge_cluster(xs, mOut, sga, vs, b, orow, warp, ns, tid & 31, cmb, PLANT != "nowait", _v1s_ow_L, HQ,
                              _v1s_ow_T1_CTAS, RPC)
        if const_expr(TRACE):
                if trm != 0:
                    _v1s_ow_trace(ctr, row, 7, _px_lds32(ring))


def _v1s_ow_t1_smem_bytes():
    return (2 * _v1s_ow_T1_NS * _v1s_ow_TK * _v1s_ow_ROWB + 2 * _v1s_ow_VTB * _v1s_ow_VTR * _v1s_ow_TK + 2 * _v1s_ow_M * _v1s_ow_D
            + _v1s_ow_CFG.RB * _v1s_ow_TK * 4 + _v1s_ow_T1_NS * 8 + 2 * _v1s_ow_SC_BYTES + 2 * _v1s_ow_T1_XV * 128 * 16
            + _v1s_ow_T1_CTAS * _v1s_ow_T1_RPC * _v1s_ol_CROW * 4 + 8 + 1024 + 128
            + _v1s_ow_T1_RPC * 32 * 8 * 4 + 16  # the merge lanes' parked sigmoids
            + 8)  # the second arrival barrier


@cute.jit
def _v1s_ow_t1_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
                  mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
                  mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
                  theta: Float32, stream, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr,
                  HKV: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr):
    K = cute.nvgpu.OperandMajorMode.K
    rmem = warpgroup.OperandSource.RMEM
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_v1s_ow_FP8, _v1s_ow_FP8, K, K, Float32, (1, 1, 1), (_v1s_ow_M, _v1s_ow_TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(_v1s_ow_FP8, _v1s_ow_FP8, K, K, Float32, (1, 1, 1), (_v1s_ow_M, _v1s_ow_VTR),
                                                     a_source=rmem)
    tiled_mma_qk8 = sm90_utils.make_trivial_tiled_mma(_v1s_ow_FP8, _v1s_ow_FP8, K, K, Float32, (1, 1, 1),
                                                      (_v1s_ow_M, _v1s_ow_T1_RK))
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _v1s_ow_FP8),
                                   (_v1s_ow_TK, _v1s_ow_ROWB, _v1s_ow_T1_NS), (0, 1, 2))
    sK8_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _v1s_ow_FP8),
                                    (_v1s_ow_T1_RK, _v1s_ow_ROWB, 1), (0, 1, 2))
    sVt_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _v1s_ow_FP8),
                                    (_v1s_ow_VTR, _v1s_ow_TK, 2 * _v1s_ow_VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _v1s_ow_FP8), (_v1s_ow_M, _v1s_ow_D, 2),
                                   (0, 1, 2))
    _v1s_ow_t1_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mCtr, mOut, scale_log2, theta, tiled_mma_qk,
                  tiled_mma_pv, tiled_mma_qk8, sK_layout, sK8_layout, sVt_layout, sQ_layout, WINDOW, P, HQ, HKV,
                  PREFETCH, PLANT).launch(grid=(_v1s_ow_T1_CTAS, mLen.shape[0], HKV * _v1s_ow_T1_HALVES),
                                          block=(_v1s_ow_T1_NT, 1, 1),
                                          smem=_v1s_ow_t1_smem_bytes(), stream=stream, cluster=[_v1s_ow_T1_CTAS, 1, 1],
                                          min_blocks_per_mp=1, preferred_smem_carveout=100)


# SPLITS is the CTAs per kv head and CHUNK the last CTA's keys, so SPLITS x CHUNK >= span holds.
def _v1s_ow_t1_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, HPC):
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, _v1s_ow_KIND, HPC)
    if key not in _v1s_ow_compiled:
        span = WINDOW + L - 1
        last = span - (_v1s_ow_T1_CTAS - 1) * _v1s_ow_T1_KEYS
        assert L == _v1s_ow_L and HQ == _v1s_ow_HQ and HKV == 2 and WINDOW == 2048 and P == 1 and HPC == 1, key
        assert MERGE == _v1s_ow_T1_TH and PREFETCH in (0, 1) and PLANT in _v1s_ow_T1_PLANTS, key
        assert SPLITS == _v1s_ow_T1_CTAS and _v1s_ow_T1_KEYS < last <= _v1s_ow_T1_KEYS + _v1s_ow_T1_RK and CHUNK >= last, (key, last)
        assert _v1s_ow_t1_smem_bytes() + 2048 <= 228 * 1024, (key, _v1s_ow_t1_smem_bytes())
        M, D = L * _v1s_ow_G, _v1s_ow_D
        tokens, rows, batch, width, nctr = (cute.sym_int() for _ in range(5))
        W = (2 * HQ + 2 * HKV) * D
        part = (batch, HKV, SPLITS, M, D)
        _v1s_ow_compiled[key] = cute.compile(
            _v1s_ow_t1_launch,
            _v1s_ow_fake(BFloat16, (tokens, W), (W, 1)),
            _v1s_ow_fake(Int64, (tokens,), (1,)),
            _v1s_ow_fake(Int64, (tokens,), (1,)),
            _v1s_ow_fake(Int32, (batch,), (1,)),
            _v1s_ow_fake(Int32, (batch, width), (width, 1)),
            _v1s_ow_fake(Float32, (1,), (1,)),
            _v1s_ow_fake(Float32, (1,), (1,)),
            _v1s_ow_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _v1s_ow_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _v1s_ow_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _v1s_ow_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _v1s_ow_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _v1s_ow_fake(Int32, (nctr,), (1,), align=4),
            _v1s_ow_fake(BFloat16, (batch, L, HQ * D), (L * HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            WINDOW, P, HQ, HKV, PREFETCH, PLANT, options="--enable-tvm-ffi")
        _v1s_ol_slot(key)
    return _v1s_ow_compiled[key], key


_v1s_ow_CELLS = {
    (8, 2048): (_v1s_ow_T1_CTAS, _v1s_ow_T1_KEYS + 7, 1, _v1s_ow_T1_TH),
}
_v1s_ow_TABLE = {cell: _v1s_ow_get(cell[0], cell[1], 1, _v1s_ow_HQ, 2, splits, chunk, merge, HPC=hpc)
             for cell, (splits, chunk, hpc, merge) in _v1s_ow_CELLS.items()}


def _v1s_ow_plan(data):
    cfg = data["config"]
    inst = _v1s_ow_TABLE.get((cfg["q_len"], cfg["window"])) if cfg["batch"] == 1 else None
    if inst is None or not _v1s_ol_covers(data, inst[1]):
        return _fb_attention(data)
    return _v1s_ol_step(data, inst, *_v1s_ol_buffers(data, inst[1][5]))


_v1s_ce_HEADS = (16, 2, 64)


def _v1s_ce_ow(L, window, cfg, width):
    assert cfg["batch"] == 1 and (L, window) in _v1s_ow_TABLE, ("no wgmma one-launch instance", L, window, cfg["batch"])
    return _v1s_ow_plan


_v1s_ROW = (8, 2048, 1, 80008)


def _v1s_build():
    q_len, window, batch, width = _v1s_ROW
    hq, hkv, d = _v1s_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _v1s_ce_ow(q_len, window, cfg, width)


_v1s_PLAN = _v1s_build()

# ==== module cell_v1f (1eb5ee571026) ====

# prefix: _v1f_
"""Scored cell v1f (q_len 8, full, batch 1): its own copy of v19's ow path, from work/w14/gen_cells.py. _v1f_xx_name
is v19's _xx_name in work/v19src (pp prep.py, cb combine.py, ol onelaunch.py, ow onelaunch_wg.py, ce cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import collections
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup
import math
import cutlass.utils


@dsl_user_op
def _v1f_pp_ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64)], "ld.global.nc.s64 $0, [$1];", "=l,l", side_effects=True))


@dsl_user_op
def _v1f_pp_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.nc.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _v1f_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


def _v1f_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_v1f_pp_mul = _v1f_pp_binop("mul")
_v1f_pp_add = _v1f_pp_binop("add")


@dsl_user_op
def _v1f_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _v1f_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v1f_cb_ldcg_v4_if(addr: Int64, take: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64), _px_ir(take, Int32)],
                 "{\n\t.reg .pred q;\n\tsetp.ne.b32 q, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@q ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}",
                 "=f,=f,=f,=f,l,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _v1f_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v1f_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v1f_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _v1f_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _v1f_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _v1f_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) if i + 1 < len(vals) else vals[i] for i in range(0, len(vals), 2)]
    return vals[0]


_v1f_ol_SM = 132


_v1f_ol_SPIN_LIMIT = 1 << 22  # polls before the spin traps instead of hanging the GPU
_v1f_ol_OCCUPANCY = 1


_v1f_ol_SLOTS_PER_INSTANCE = 64  # one per request: batch <= 64
_v1f_ol_NUM_COUNTERS = 4096


# nc: inputs no kernel writes. Volatile: first-hop loads issue in program order.
@dsl_user_op
def _v1f_ol_ldg_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _v1f_ol_ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.nc.b32 $0, [$1];", "=r,l", side_effects=True))


def _v1f_ol_atom_add_fn(sem):
    @dsl_user_op
    def f(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(v, Int32)],
                             f"atom.{sem}.gpu.global.add.u32 $0, [$1], $2;", "=r,l,r", side_effects=True))
    return f


def _v1f_ol_red_add_fn(sem):
    @dsl_user_op
    def f(addr: Int64, v: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int64), _px_ir(v, Int32)], f"red.{sem}.gpu.global.add.u32 [$0], $1;", "l,r",
                side_effects=True)
    return f


def _v1f_ol_spin_fn(sem):
    @dsl_user_op
    def f(addr: Int64, old: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int64), _px_ir(old, Int32)],
                "{\n\t.reg .pred p;\n\t.reg .b32 v, x, i;\n\tmov.b32 i, 0;\n"
                f"OL_SPIN:\n\tld.{sem}.gpu.global.b32 v, [$0];\n\txor.b32 x, v, $1;\n\t"
                "and.b32 x, x, 0x80000000;\n\tsetp.ne.b32 p, x, 0;\n\t@p bra.uni OL_DONE;\n\tadd.s32 i, i, 1;\n\t"
                f"setp.lt.s32 p, i, {_v1f_ol_SPIN_LIMIT};\n\t@p bra.uni OL_SPIN;\n\ttrap;\nOL_DONE:\n\t}}", "l,r",
                side_effects=True)
    return f


_v1f_ol_atom_add_release = _v1f_ol_atom_add_fn("release")


_v1f_ol_red_add_release = _v1f_ol_red_add_fn("release")


_v1f_ol_spin_acquire = _v1f_ol_spin_fn("acquire")


# CTA (0, 0) adds 0x80000001 - n, every other CTA 1: n adds sum to 1 << 31, so bit 31 flips at the
# last arrival and the counter needs no reset between launches.
@dsl_user_op
def _v1f_ol_flip_add(n: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(n, Int32)],
                         "{\n\t.reg .b32 c;\n\tmov.b32 c, 0x80000001;\n\tsub.s32 $0, c, $1;\n\t}", "=r,r"))


_v1f_ol_slots = {}
_v1f_ol_COUNTERS = None


def _v1f_ol_counters():
    global _v1f_ol_COUNTERS
    if _v1f_ol_COUNTERS is None:
        _v1f_ol_COUNTERS = torch.zeros(_v1f_ol_NUM_COUNTERS, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _v1f_ol_COUNTERS


def _v1f_ol_slot(key):
    if key not in _v1f_ol_slots:
        _v1f_ol_slots[key] = len(_v1f_ol_slots) * _v1f_ol_SLOTS_PER_INSTANCE
        assert _v1f_ol_slots[key] + _v1f_ol_SLOTS_PER_INSTANCE <= _v1f_ol_NUM_COUNTERS
    return _v1f_ol_slots[key]


_v1f_ol_LOG2E = math.log2(math.e)
_v1f_ol_HEADS = (16, 2, 64)


def _v1f_ol_step(data, inst, part_o, part_m, part_l, out, ctr=None):
    fn, key = inst
    cfg = data["config"]
    hq, hkv, d = _v1f_ol_HEADS
    tokens = cfg["batch"] * cfg["q_len"]
    if ctr is None:
        assert key[9] not in ("trace", "tracenc"), "a trace launch writes stamps past its counters: pass its own ctr"
        base = _v1f_ol_slot(key)
        ctr = _v1f_ol_counters()[base:base + _v1f_ol_SLOTS_PER_INSTANCE]
    fn(data["qkv"].contiguous().view(tokens, -1), data["positions"], data["cache_loc"], data["cache_seqlens"], data["page_table"],
       data["k_scale"].view(1), data["v_scale"].view(1), data["k_cache"].view(torch.uint8).view(-1, hkv * d),
       data["v_cache"].view(torch.uint8).view(-1, hkv * d), part_o, part_m, part_l, ctr, out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _v1f_ol_LOG2E, float(cfg["rope_theta"]))
    return out


def _v1f_ol_buffers(data, splits):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = _v1f_ol_HEADS
    dev = data["qkv"].device
    part_o = torch.empty((batch, hkv, splits, length * hq // hkv, d), dtype=torch.float32, device=dev)
    part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=dev)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=dev)
    return part_o, part_m, part_l, out


def _v1f_ol_covers(data, key):
    L, window, page, _, _, splits, chunk = key[:7]
    cfg = data["config"]
    span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == _v1f_ol_HEADS and cfg["page_size"] == page
            and cfg["q_len"] == L and cfg["window"] == window and bool(cfg["rope_theta"]) == bool(window)
            and splits * chunk >= span and cfg["batch"] * splits <= _v1f_ol_SM * _v1f_ol_OCCUPANCY
            and cfg["batch"] <= _v1f_ol_SLOTS_PER_INSTANCE)


if torch.cuda.is_available():
    _v1f_ol_counters()


_v1f_ow_SM = 132
_v1f_ow_D = 64
_v1f_ow_G = 8
_v1f_ow_L = 8
_v1f_ow_HQ = 16
_v1f_ow_M = _v1f_ow_L * _v1f_ow_G
_v1f_ow_ROWS = _v1f_ow_L * _v1f_ow_HQ  # merge rows per request
_v1f_ow_ROWB = 128
_v1f_ow_VTR = 72  # 64 dims + 8 rows of ones
_v1f_ow_TK = 64
_v1f_ow_VTB = 2
_v1f_ow_EPS = 1e-5
_v1f_ow_FP8 = cutlass.Float8E4M3FN
_v1f_ow_ONES = 0x38383838  # four e4m3 1.0
_v1f_ow_P_SCALE = 1.0 / 256  # P carries 2^8; O and l are stored without it
_v1f_ow_NEG_INF = float("-inf")
_v1f_ow_KIND = "wg"
_v1f_ow_HOST = "host"
_v1f_ow_PLANTS = (None, "early", "nowait", "relaxed", "trace", "tracekv")
_v1f_ow_SC_BYTES = _v1f_ow_L * 32 * 8  # one head's (sin, cos) of 8 tokens x 32 pairs
_v1f_ow_RED_FLOATS = 2 * 12 * 8 * 10  # 2 buffers of (max, sum, 8 dims) per (warp, lane group)
# NS: stages. LA: entry lookahead, tiles. RB: entry ring, tiles.
_v1f_ow_Cfg = collections.namedtuple("_v1f_ow_Cfg", "NS LA RB")
_v1f_ow_CFG = _v1f_ow_Cfg(NS=8, LA=7, RB=16)
assert _v1f_ow_CFG.LA < _v1f_ow_CFG.NS and _v1f_ow_CFG.RB >= 2 * _v1f_ow_CFG.LA and _v1f_ow_CFG.RB & (_v1f_ow_CFG.RB - 1) == 0
# SM cycles group 2 waits after tile 0 lands, if the split has >= DEPHASE_MIN tiles:
# about half a ~1150-cycle tile period.
_v1f_ow_DEPHASE = 550
_v1f_ow_DEPHASE_MIN = 4


def _v1f_ow_threads(HPC):
    return 128 * (1 + HPC)


def _v1f_ow_rows_per_pass(ctas, HPC):
    groups = _v1f_ow_threads(HPC) // 8
    fits = [pr for pr in (1, 2, 4, 8) if groups % pr == 0 and (groups // pr) % 4 == 0]
    for pr in fits:
        if _v1f_ow_ROWS // pr <= ctas:
            return pr
    return fits[-1]


@dsl_user_op
def _v1f_ow_ldg16_nc(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


# Another CTA's partial: ld.global.cg reads it at L2, past a possibly stale L1.
@dsl_user_op
def _v1f_ow_ldcg_f32_or(addr: Int64, ok: Int32, other: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Float32)],
                           "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                           "@p ld.global.cg.f32 $0, [$1];\n\t}", "=f,l,r,f", side_effects=True))


@dsl_user_op
def _v1f_ow_sts64(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Int32), _px_ir(b, Int32)], "st.shared.v2.b32 [$0], {$1, $2};",
            "r,r,r", side_effects=True)


@dsl_user_op
def _v1f_ow_stg_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", side_effects=True)


@dsl_user_op
def _v1f_ow_cp_async4(dst: Int32, src: Int64, size: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32)],
            "cp.async.ca.shared.global [$0], [$1], 4, $2;", "r,l,r", side_effects=True)


@dsl_user_op
def _v1f_ow_cp_async16_if(dst: Int32, src: Int64, size: Int32, go: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32), _px_ir(go, Int32)],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p cp.async.cg.shared.global [$0], [$1], 16, $2;\n\t}",
            "r,l,r,r", side_effects=True)


def _v1f_ow_cp_async_wait_all():
    cute.arch.inline_ptx("cp.async.wait_all;")


def _v1f_ow_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _v1f_ow_fence_mbar_init():
    cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")


@dsl_user_op
def _v1f_ow_sts128(addr: Int32, v: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int32)], "st.shared.v4.b32 [$0], {$1, $1, $1, $1};", "r,r",
            side_effects=True)


@dsl_user_op
def _v1f_ow_ldsm4t(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int32)],
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v1f_ow_stsm4(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Int32) for v in (a, b, c, d)],
            "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", side_effects=True)


@dsl_user_op
def _v1f_ow_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _v1f_ow_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _v1f_ow_sel_f32(p: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(p, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, $3, q;\n\t}", "=f,r,f,f"))


@dsl_user_op
def _v1f_ow_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _v1f_ow_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _v1f_ow_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v1f_ow_exp2_fma(s: Float32, c: Float32, bias: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (s, c, bias)],
                           "{\n\t.reg .f32 a;\n\tfma.rn.f32 a, $1, $2, $3;\n\tex2.approx.ftz.f32 $0, a;\n\t}",
                           "=f,f,f,f"))


@dsl_user_op
def _v1f_ow_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _v1f_ow_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _v1f_ow_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@cute.jit
def _v1f_ow_entries(ring: Int32, pt_row: Int64, tile: Int32, c0: Int32, lim: Int32, tid: Int32, P: cutlass.Constexpr):
    if tid < _v1f_ow_TK:
        key = c0 + tile * _v1f_ow_TK + tid
        ok = Int32(key < lim)
        idx = key
        _v1f_ow_cp_async4(ring + ((tile & (_v1f_ow_CFG.RB - 1)) * _v1f_ow_TK + tid) * 4, pt_row + Int64(idx * ok) * 4, ok * 4)


# A key of the step ([seq, c1)) is not copied: its owner writes it. Keys past the split zero-fill.
@cute.jit
def _v1f_ow_gather(kbase: Int32, vbase: Int32, ring: Int32, kc: Int64, vc: Int64, tile: Int32, c0: Int32, seq: Int32,
               c1: Int32, tid: Int32, h: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr,
               HPC: cutlass.Constexpr):
    SH = 3 if const_expr(HPC == 2) else 2
    NU = _v1f_ow_TK * (1 << SH) // 128
    ch = tid & 7
    kk0 = tid >> SH
    off = (tile % _v1f_ow_CFG.NS) * (_v1f_ow_TK * _v1f_ow_ROWB) + kk0 * _v1f_ow_ROWB + ((ch ^ (kk0 & 7)) << 4)
    slot = ring + (tile & (_v1f_ow_CFG.RB - 1)) * (_v1f_ow_TK * 4)
    step = _v1f_ow_TK // NU
    rows = [_px_lds32(slot + (kk0 + step * u) * 4) for u in range(NU)]
    lim = cutlass.min(seq, c1)
    for u in cutlass.range_constexpr(NU):
        key = c0 + tile * _v1f_ow_TK + kk0 + step * u
        row = rows[u]
        ok = Int32(key < lim)
        go = ok | Int32(key >= c1)
        src = Int64(row * ok) * (HKV * _v1f_ow_D) + ch * 16
        _v1f_ow_cp_async16_if(kbase + off + u * step * _v1f_ow_ROWB, kc + src, ok * 16, go)
        _v1f_ow_cp_async16_if(vbase + off + u * step * _v1f_ow_ROWB, vc + src, ok * 16, go)


@cute.jit
def _v1f_ow_producer(mK: cute.Tensor, mV: cute.Tensor, ring: Int32, pt_row: Int64, kbase: Int32, vbase: Int32,
                 full: Int32, empty: Int32, tid: Int32, h: Int32, c0: Int32, seq: Int32, c1: Int32, ntiles: Int32,
                 HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr, HPC: cutlass.Constexpr):
    C = _v1f_ow_CFG
    _v1f_ow_cp_async_wait_all()
    _px_bar_sync(Int32(1), Int32(128))  # entries of the first LA tiles visible to all
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _v1f_ow_entries(ring, pt_row, i + C.LA, c0, c1, tid, P)
        if i >= C.LA:
            # Tile i's entries went out before tile i - LA's cp.asyncs, so its full barrier covers them.
            _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _v1f_ow_gather(kbase, vbase, ring, kc, vc, i, c0, seq, c1, tid, h, HKV, P, HPC)
        _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)


@cute.jit
def _v1f_ow_vt_swizzle(n: Int32) -> Int32:
    return (n >> 1) & 3


@cute.jit
def _v1f_ow_transpose(vst: Int32, vt: Int32, h: Int32, warp: Int32, lane: Int32):
    m = lane >> 3
    n = 16 * warp + (lane & 7) + 8 * (m & 1)
    sw = _v1f_ow_vt_swizzle(n)
    src = vst + lane * _v1f_ow_ROWB + (((h * 4 + warp) ^ (lane & 7)) << 4)
    r = [_v1f_ow_ldsm4t(src + kq * 32 * _v1f_ow_ROWB) for kq in range(_v1f_ow_TK // 32)]
    for kq in cutlass.range_constexpr(_v1f_ow_TK // 32):
        a = _v1f_ow_prmt(r[kq][0], r[kq][1], 0x6420)
        b = _v1f_ow_prmt(r[kq][0], r[kq][1], 0x7531)
        c = _v1f_ow_prmt(r[kq][2], r[kq][3], 0x6420)
        d = _v1f_ow_prmt(r[kq][2], r[kq][3], 0x7531)
        _v1f_ow_stsm4(vt + n * _v1f_ow_TK + (((2 * kq + (m >> 1)) ^ sw) << 4), a, b, c, d)


@cute.jit
def _v1f_ow_mask(acc: cute.Tensor, kt: Int32, t: Int32, w: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr):
    for v1 in cutlass.range_constexpr(2):
        j = 2 * w + v1
        hi = cutlass.min(c1 - 1, seq + j)
        lo = Int32(0)
        for c in cutlass.range_constexpr(_v1f_ow_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                key = kt + 2 * t + v0 + 8 * c
                i = v0 + 2 * v1 + 4 * c
                acc[i] = _v1f_ow_keep_or_ninf(Int32(key <= hi) & Int32(key >= lo), acc[i])


@cute.jit
def _v1f_ow_softmax(acc: cute.Tensor, mrun: cute.Tensor, alpha: cute.Tensor, c: Float32, ROWS: cutlass.Constexpr = 2):
    for v1 in cutlass.range_constexpr(ROWS):
        part = [acc[2 * v1 + v0 + 4 * k] for v0 in range(2) for k in range(2)]
        for cc in cutlass.range_constexpr(2, _v1f_ow_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                q = v0 * 2 + (cc & 1)
                part[q] = _v1f_ow_fmax(part[q], acc[2 * v1 + v0 + 4 * cc])
        mx = _v1f_ow_fmax(_v1f_ow_fmax(part[0], part[1]), _v1f_ow_fmax(part[2], part[3]))
        mx = _v1f_ow_fmax(mx, _px_shfl_xor_f32(mx, Int32(1)))
        mx = _v1f_ow_fmax(mx, _px_shfl_xor_f32(mx, Int32(2)))
        m_old = mrun[v1]
        m_new = _v1f_ow_fmax(m_old, mx * c)
        m_use = _v1f_ow_finite_or_zero(m_new)
        alpha[v1] = _v1f_ow_ex2(m_old - m_use)
        mrun[v1] = m_new
        bias = Float32(8.0) - m_use
        for cc in cutlass.range_constexpr(_v1f_ow_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                i = 2 * v1 + v0 + 4 * cc
                acc[i] = _v1f_ow_exp2_fma(acc[i], c, bias)


@cute.jit
def _v1f_ow_p_to_a(acc: cute.Tensor, tOrP: cute.Tensor):
    p32 = cute.recast_tensor(tOrP, Int32)
    for kb in cutlass.range_constexpr(_v1f_ow_TK // 32):
        for v1 in cutlass.range_constexpr(2):
            for hh in cutlass.range_constexpr(2):
                i = 16 * kb + 2 * v1 + 8 * hh
                p32[4 * kb + v1 + 2 * hh] = _v1f_ow_e4m3x4(acc[i], acc[i + 1], acc[i + 4], acc[i + 5])


@cute.jit
def _v1f_ow_rescale(acc_O: cute.Tensor, alpha: cute.Tensor):
    for c in cutlass.range_constexpr(_v1f_ow_VTR // 8):
        for v1 in cutlass.range_constexpr(2):
            for v0 in cutlass.range_constexpr(2):
                i = v0 + 2 * v1 + 4 * c
                acc_O[i] = acc_O[i] * alpha[v1]


@cute.jit
def _v1f_ow_qk(tiled_mma_qk: cute.TiledMma, acc_S: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, h: Int32,
           s: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_qk.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in cutlass.range_constexpr(2):
        cute.gemm(atom, acc_S, tSrQ[None, None, kq, h], tSrK[None, None, 2 * h + kq, s], acc_S)
        atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _v1f_ow_pv(tiled_mma_pv: cute.TiledMma, acc_O: cute.Tensor, tOrP: cute.Tensor, tOrVt: cute.Tensor, buf: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_pv.op)
    atom.set(warpgroup.Field.ACCUMULATE, True)
    for k in cutlass.range_constexpr(_v1f_ow_TK // 32):
        cute.gemm(atom, acc_O, tOrP[None, None, k], tOrVt[None, None, k, buf], acc_O)
    warpgroup.commit_group()


@cute.jit
def _v1f_ow_need_mask(kt: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr) -> Int32:
    need = Int32(kt + _v1f_ow_TK > cutlass.min(c1, seq + 1))
    return need


# Same ops as _pp_kernel (its sum tree, separate .rn ops).
@cute.jit
def _v1f_ow_norm_rope(w, sc: Int32, ROPE: cutlass.Constexpr):
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _v1f_pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    rr = _px_rsqrt(_v1f_pp_add(ss * Float32(1.0 / _v1f_ow_D), Float32(_v1f_ow_EPS)))
    y = [_v1f_pp_mul(v, rr) for v in x]
    return x, y


# After the tile's full barrier: no cp.async of this stage in flight. fence.proxy.async orders
# st.shared before wgmma reads; the barrier orders writers before K and V readers.
@cute.jit
def _v1f_ow_put_new(kbase: Int32, vbase: Int32, s: Int32, kt: Int32, seq: Int32, c1: Int32, jn: Int32, kind: Int32,
                c8: Int32, h: Int32, nw0: Int32, nw1: Int32, bar: Int32):
    if Int32(kt + _v1f_ow_TK > seq) & Int32(kt < c1):
        p = seq + jn
        if Int32(p >= kt) & Int32(p < kt + _v1f_ow_TK) & Int32(p < c1):
            kk = p - kt
            base = _v1f_ow_sel_i32(kind, vbase, kbase) + s * (_v1f_ow_TK * _v1f_ow_ROWB) + kk * _v1f_ow_ROWB
            _v1f_ow_sts64(base + (((4 * h + (c8 >> 1)) ^ (kk & 7)) << 4) + (c8 & 1) * 8, nw0, nw1)
        _v1f_ow_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))


# Uses the step's inputs alone, so it runs while cache_seqlens is in flight.
@cute.jit
def _v1f_ow_prep(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, theta: Float32, ks: Float32, vs: Float32,
             q_ptr, scb: Int32, h: Int32, tw: Int32, b: Int32, ctr: Int64, cta: Int32, trc: Int32,
             WINDOW: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, TRACE: cutlass.Constexpr):
    ROPE = WINDOW > 0
    W = (2 * HQ + 2 * HKV) * _v1f_ow_D
    qkv = _px_addr(mQKV)
    tok0 = b * _v1f_ow_L
    bar = Int32(2) + h

    qw = []
    for u in cutlass.range_constexpr(4):
        r = (u * 128 + tw) >> 3
        cq = tw & 7
        src = qkv + ((Int64(tok0 + (r >> 3)) * W + (h * _v1f_ow_G + (r & 7)) * _v1f_ow_D + 8 * cq) * 2)
        qw.append(_v1f_ow_ldg16_nc(src))
    jn = tw >> 4
    kind = (tw >> 3) & 1
    c8 = tw & 7
    nwd = _v1f_ow_ldg16_nc(qkv + ((Int64(tok0 + jn) * W + (HQ + kind * HKV + h) * _v1f_ow_D + 8 * c8) * 2))
    loc = _v1f_pp_ldg_i64(_px_addr(mLoc) + Int64(tok0 + jn) * 8)
    sch = scb + h * _v1f_ow_SC_BYTES

    qbase = q_ptr.toint() + h * (_v1f_ow_M * _v1f_ow_D)
    for u in cutlass.range_constexpr(4):
        r = (u * 128 + tw) >> 3
        cq = tw & 7
        _, y = _v1f_ow_norm_rope(qw[u], sch + ((r >> 3) * 32 + 4 * cq) * 8, ROPE)
        _v1f_ow_sts64(qbase + r * _v1f_ow_D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8,
                  _v1f_ow_e4m3x4(y[0], y[1], y[2], y[3]), _v1f_ow_e4m3x4(y[4], y[5], y[6], y[7]))

    # New-row piece: K normalized (and roped), V as is, each divided by its scale.
    xn, yn = _v1f_ow_norm_rope(nwd, sch + (jn * 32 + 4 * c8) * 8, ROPE)
    scale = _v1f_ow_sel_f32(kind, vs, ks)
    rs = _v1f_pp_rcp(scale)
    qn = [_v1f_pp_div(_v1f_ow_sel_f32(kind, xn[i], yn[i]), scale, rs) for i in range(8)]
    nw0 = _v1f_ow_e4m3x4(qn[0], qn[1], qn[2], qn[3])
    nw1 = _v1f_ow_e4m3x4(qn[4], qn[5], qn[6], qn[7])

    _v1f_ow_fence_proxy_async()
    _px_bar_sync(bar, Int32(128))  # sQ is complete
    return nw0, nw1, loc


@cute.jit
def _v1f_ow_consumer(mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, sl2: Float32,
                 tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK: cute.Tensor, sVt: cute.Tensor,
                 sQ: cute.Tensor, kbase: Int32, vbase: Int32, vtbase: Int32, full: Int32, empty: Int32, h: Int32,
                 tw: Int32, b: Int32, split: Int32, seq: Int32, c0: Int32, c1: Int32, ntiles: Int32, nw0: Int32,
                 nw1: Int32, loc: Int64, ctr: Int64, cta: Int32, trc: Int32, WINDOW: cutlass.Constexpr,
                 HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, TRACE: cutlass.Constexpr,
                 TILE0: cutlass.Constexpr, DEPHASE: cutlass.Constexpr = 0):
    NS = _v1f_ow_CFG.NS
    w = tw >> 5
    lane = tw & 31
    g = lane >> 2
    t = lane & 3
    bar = Int32(2) + h
    jn = tw >> 4
    kind = (tw >> 3) & 1
    c8 = tw & 7
    # Only the CTA owning position seq + jn writes the new row to the cache.
    p = seq + jn
    if Int32(p >= c0) & Int32(p < c1):
        cache = _px_addr(mK) + Int64(kind) * (_px_addr(mV) - _px_addr(mK))
        _px_stg_v2(cache + loc * (HKV * _v1f_ow_D) + Int64(h * _v1f_ow_D + 8 * c8), nw0, nw1)

    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_v1f_ow_M, _v1f_ow_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_v1f_ow_M, _v1f_ow_TK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_v1f_ow_M, _v1f_ow_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    alpha = cute.make_rmem_tensor((2,), Float32)
    for i in cutlass.range_constexpr(cute.size(acc_O)):
        acc_O[i] = Float32(0.0)
    for v1 in cutlass.range_constexpr(2):
        mrun[v1] = Float32(_v1f_ow_NEG_INF)

    # V^T of tile t goes to buffer VTB h + (t & 1); bar after tile t's PV wait publishes it
    # to PV(t) and frees buffer t - 1 for tile t + 1.
    vt_head = vtbase + h * (_v1f_ow_VTB * _v1f_ow_VTR * _v1f_ow_TK)
    _px_mbar_wait(full, Int32(0))
    if const_expr(DEPHASE > 0):
        # The groups' exp2 bursts share each sub-partition's MUFU; in lockstep each takes twice as long.
        if Int32(h == 1) & Int32(ntiles >= _v1f_ow_DEPHASE_MIN):
            _v1f_ow_t1_spin(Int32(DEPHASE))
    _v1f_ow_put_new(kbase, vbase, Int32(0), c0, seq, c1, jn, kind, c8, h, nw0, nw1, bar)
    _v1f_ow_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, Int32(0))
    _v1f_ow_transpose(vbase, vt_head, h, w, lane)
    _v1f_ow_fence_proxy_async()
    warpgroup.wait_group(0)
    if lane == 0:
        _px_mbar_arrive(empty)
    if _v1f_ow_need_mask(c0, seq, c1, WINDOW) != 0:
        _v1f_ow_mask(acc_S, c0, t, w, seq, c1, WINDOW)
    _v1f_ow_softmax(acc_S, mrun, alpha, sl2)
    _px_bar_sync(bar, Int32(128))
    _v1f_ow_p_to_a(acc_S, tOrP)
    for it in cutlass.range(1, ntiles, unroll=1):
        s = it % NS
        kt = c0 + it * _v1f_ow_TK
        _px_mbar_wait(full + s * 8, (it // NS) & 1)
        _v1f_ow_put_new(kbase, vbase, s, kt, seq, c1, jn, kind, c8, h, nw0, nw1, bar)
        _v1f_ow_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
        _v1f_ow_transpose(vbase + s * (_v1f_ow_TK * _v1f_ow_ROWB), vt_head + (it & 1) * (_v1f_ow_VTR * _v1f_ow_TK), h, w, lane)
        _v1f_ow_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _v1f_ow_VTB * h + ((it - 1) & 1))
        warpgroup.wait_group(1)
        if lane == 0:  # QK(it) read K(it); this warp transposed its V(it) part
            _px_mbar_arrive(empty + s * 8)
        if _v1f_ow_need_mask(kt, seq, c1, WINDOW) != 0:
            _v1f_ow_mask(acc_S, kt, t, w, seq, c1, WINDOW)
        _v1f_ow_softmax(acc_S, mrun, alpha, sl2)
        warpgroup.wait_group(0)
        _v1f_ow_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))
        if _v1f_ow_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
            _v1f_ow_rescale(acc_O, alpha)
        _v1f_ow_p_to_a(acc_S, tOrP)
    _v1f_ow_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _v1f_ow_VTB * h + ((ntiles - 1) & 1))
    warpgroup.wait_group(0)

    row0 = ((b * HKV + h) * SPLITS + split) * _v1f_ow_M + 16 * w + g
    sc = Float32(_v1f_ow_P_SCALE)
    for v1 in cutlass.range_constexpr(2):
        row = row0 + 8 * v1
        dst = mO.iterator.toint() + Int64(row) * (_v1f_ow_D * 4) + t * 16
        for cp in cutlass.range_constexpr(4):
            e = 2 * v1 + 8 * cp
            _v1f_ow_stg_v4_f32(dst + cp * 64, acc_O[e] * sc, acc_O[e + 4] * sc, acc_O[e + 1] * sc, acc_O[e + 5] * sc)
        if t == 0:
            _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, mrun[v1])
            _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, acc_O[2 * v1 + 32] * sc)


# Lane groups reduce by shuffles; the row's warps meet in smem red, the first warp rescaling
# each warp's sums to the row max. Successive passes alternate red buffers.
@cute.jit
def _v1f_ow_merge_pass(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mOut: cute.Tensor, sg, vs: Float32,
                   b: Int32, grp: Int32, ns: Int32, red: Int32, tid: Int32, PR: cutlass.Constexpr,
                   HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, NT: cutlass.Constexpr):
    SL = NT // 8 // PR
    WPR = SL // 4
    K = (SPLITS + SL - 1) // SL
    M = _v1f_ow_M
    gi = tid >> 3
    dg = tid & 7
    warp = tid >> 5
    lane = tid & 31
    slot = gi % SL
    row = grp * PR + gi // SL
    hq = row % HQ
    j = row // HQ
    r = j * _v1f_ow_G + hq % _v1f_ow_G
    kvh = hq // _v1f_ow_G
    ml0 = ((b * HKV + kvh) * SPLITS + slot) * M + r
    m_base = _px_addr(mM) + Int64(ml0) * 4
    l_base = _px_addr(mL) + Int64(ml0) * 4
    o_base = _px_addr(mO) + (Int64(ml0) * _v1f_ow_D + 4 * dg) * 4
    neg_inf = Float32(_v1f_ow_NEG_INF)
    zero = Float32(0.0)
    ms, ls, os, lives = [], [], [], []
    for k in cutlass.range_constexpr(K):
        live = Int32(slot + k * SL < ns)
        step = Int64(k * SL * M)
        lives.append(live)
        ms.append(_v1f_ow_ldcg_f32_or(m_base + step * 4, live, neg_inf))
        ls.append(_v1f_ow_ldcg_f32_or(l_base + step * 4, live, zero))
        os.append(list(_v1f_cb_ldcg_v4_if(o_base + step * (_v1f_ow_D * 4), live))
                  + list(_v1f_cb_ldcg_v4_if(o_base + step * (_v1f_ow_D * 4) + 128, live)))
    mx = _v1f_cb_max_tree(ms)
    for off in (8, 16):
        mx = _v1f_ow_fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    acc = [zero] * 8
    lsum = zero
    for k in cutlass.range_constexpr(K):
        wk = _v1f_cb_ex2(_v1f_ow_fmax(ms[k] - mx, neg_inf))
        lsum = lsum + wk * _v1f_ow_sel_f32(lives[k], ls[k], zero)
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + wk * _v1f_ow_sel_f32(lives[k], os[k][i], zero)
    for off in (8, 16):
        lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))
    if lane < 8:
        at = red + ((warp * 8 + dg) * 10) * 4
        _px_sts_f32(at, mx)
        _px_sts_f32(at + 4, lsum)
        for i in cutlass.range_constexpr(8):
            _px_sts_f32(at + 8 + 4 * i, acc[i])
    cute.arch.barrier()
    if warp % WPR == 0:
        # Quarter q = lane >> 3 folds warps q, q + 4, ...; two shuffle rounds merge the quarters.
        NQ = WPR // 4
        q = lane >> 3
        mxs = [_px_lds_f32(red + (((warp + q + 4 * v) * 8 + dg) * 10) * 4) for v in range(NQ)]
        mr = _v1f_cb_max_tree(list(mxs))
        mu = _v1f_ow_finite_or_zero(mr)
        lsum = zero
        acc = [zero] * 8
        for v in cutlass.range_constexpr(NQ):
            at = red + (((warp + q + 4 * v) * 8 + dg) * 10) * 4
            wv = _v1f_cb_ex2(_v1f_ow_fmax(mxs[v] - mu, neg_inf))
            lsum = lsum + wv * _px_lds_f32(at + 4)
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + wv * _px_lds_f32(at + 8 + 4 * i)
        for off in (8, 16):
            mr, lsum, acc = _v1f_ow_mla_combine(mr, lsum, acc, _px_shfl_xor_f32(mr, Int32(off)),
                                            _px_shfl_xor_f32(lsum, Int32(off)),
                                            [_px_shfl_xor_f32(acc[i], Int32(off)) for i in range(8)])
        inv = vs * _v1f_cb_rcp(lsum)  # lsum >= 1: the split with the row's max has l >= 1
        o = [_v1f_cb_round_bf16(acc[i] * inv) for i in range(8)]
        ss = o[0] * o[0]
        for i in cutlass.range_constexpr(1, 8):
            ss = cute.math.fma(o[i], o[i], ss)
        for off in (4, 2, 1):
            ss = ss + _px_shfl_xor_f32(ss, Int32(off))
        rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _v1f_ow_D, _v1f_ow_EPS))
        y = [(o[i] * rstd) * sg[i] for i in range(8)]
        if lane < 8:
            dst = _px_addr(mOut) + ((Int64(b) * (_v1f_ow_L * HQ) + row) * _v1f_ow_D + 4 * dg) * 2
            _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
            _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))



# Each side is a sum of 2^(score - m) terms; an empty side is (m, l, a) = (-inf, 0, 0).
def _v1f_ow_mla_combine(m, l, a, m2, l2, a2):
    mn = _v1f_ow_fmax(m, m2)
    mu = _v1f_ow_finite_or_zero(mn)
    s = _v1f_cb_ex2(m - mu)
    s2 = _v1f_cb_ex2(m2 - mu)
    return mn, l * s + l2 * s2, [a[i] * s + a2[i] * s2 for i in range(len(a))]

@cute.jit
def _v1f_ow_gate_sigmoid(g01, g23):
    gv = list(_v1f_cb_bf16x2_f32(g01[0])) + list(_v1f_cb_bf16x2_f32(g01[1])) + list(_v1f_cb_bf16x2_f32(g23[0])) \
        + list(_v1f_cb_bf16x2_f32(g23[1]))
    return [_v1f_cb_sigmoid(gv[i]) for i in range(8)]


@cute.jit
def _v1f_ow_gate(qkv: Int64, b: Int32, grp: Int32, tid: Int32, PR: cutlass.Constexpr, HQ: cutlass.Constexpr,
             HKV: cutlass.Constexpr, NT: cutlass.Constexpr):
    row = grp * PR + (tid >> 3) // (NT // 8 // PR)
    W = (2 * HQ + 2 * HKV) * _v1f_ow_D
    gate = qkv + (Int64(b * _v1f_ow_L + row // HQ) * W + (HQ + 2 * HKV) * _v1f_ow_D + (row % HQ) * _v1f_ow_D + 4 * (tid & 7)) * 2
    return _v1f_ol_ldg_v2(gate), _v1f_ol_ldg_v2(gate + 64)


@cute.kernel
def _v1f_ow_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, chunk: Int32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
               sK_layout: cute.ComposedLayout, sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout,
               WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr,
               SPLITS: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               HPC: cutlass.Constexpr):
    C = _v1f_ow_CFG
    ROPE = WINDOW > 0
    TRACE = PLANT in ("trace", "tracekv")
    NT = _v1f_ow_threads(HPC)
    PR = _v1f_ow_rows_per_pass(SPLITS * (2 // HPC), HPC)
    NG = _v1f_ow_ROWS // PR
    tid, _, _ = cute.arch.thread_idx()
    split, b, z = cute.arch.block_idx()
    nsplit, nb, nz = cute.arch.grid_dim()
    cta = b * nsplit + split
    rc = z * nsplit + split  # index among the request's CTAs: hosts are rc < NG
    trc = Int32(tid == 128) & Int32(z == 0)
    ctr = _px_addr(mCtr)
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _v1f_ow_TK * _v1f_ow_ROWB, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _v1f_ow_TK * _v1f_ow_ROWB, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=2 * _v1f_ow_VTB * _v1f_ow_VTR * _v1f_ow_TK, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=2 * _v1f_ow_M * _v1f_ow_D, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=C.RB * _v1f_ow_TK, byte_alignment=16).toint()
    bars = smem.allocate_array(Int64, num_elems=2 * C.NS, byte_alignment=8).toint()
    scb = smem.allocate_array(Uint8, num_elems=2 * _v1f_ow_SC_BYTES, byte_alignment=16).toint()
    red = smem.allocate_array(Float32, num_elems=_v1f_ow_RED_FLOATS, byte_alignment=16).toint()
    full = bars
    empty = bars + C.NS * 8
    vtbase = vt_ptr.toint()
    wg = cute.arch.make_warp_uniform(tid // 128)

    n = _v1f_ol_ldg_i32(_px_addr(mLen) + Int64(b) * 4)
    ks = _v1f_pp_ldg_f32(_px_addr(mKs))
    vs = _v1f_pp_ldg_f32(_px_addr(mVs))
    g01, g23 = _v1f_ow_gate(_px_addr(mQKV), b, cutlass.min(rc, Int32(NG - 1)), tid, PR, HQ, HKV, NT)
    width = mPT.shape[1]
    pt_row = _px_addr(mPT) + Int64(b) * Int64(width) * 4
    if const_expr(not ROPE):
        if wg == 0:  # c0 = split chunk needs no load: entries go out early
            c0f = split * chunk
            limf = cutlass.min(c0f + chunk, width * P)
            for u in cutlass.range_constexpr(C.LA):
                _v1f_ow_entries(ring, pt_row, Int32(u), c0f, limf, tid, P)
    if tid == 0:
        for s in cutlass.range_constexpr(C.NS):
            _px_mbar_init(full + s * 8, Int32(128))
            _px_mbar_init(empty + s * 8, Int32(4 * HPC))  # one arrival per consumer warp
        _v1f_ow_fence_mbar_init()
    if tid < 128:  # rows 64-71 = 1: PV columns 64-71 are row sums
        per = 8 * _v1f_ow_TK // 16
        for k in cutlass.range_constexpr(-(-2 * _v1f_ow_VTB * per // 128)):
            i = k * 128 + tid
            if i < 2 * _v1f_ow_VTB * per:
                _v1f_ow_sts128(vtbase + (i // per) * (_v1f_ow_VTR * _v1f_ow_TK) + 64 * _v1f_ow_TK + (i % per) * 16, Int32(_v1f_ow_ONES))
        _v1f_ow_fence_proxy_async()
    cute.arch.sync_threads()
    h = z
    if const_expr(HPC == 2):
        h = wg - 1
    nw0 = Int32(0)
    nw1 = Int32(0)
    loc = Int64(0)
    if wg != 0:
        nw0, nw1, loc = _v1f_ow_prep(mQKV, mPos, mLoc, theta, ks, vs, q_ptr, scb, h, tid - 128 * wg, b, ctr, cta, trc,
                                 WINDOW, HQ, HKV, TRACE)

    seq = n - _v1f_ow_L
    lo0 = Int32(0)
    c0 = lo0 + split * chunk
    c1 = cutlass.min(n, c0 + chunk)
    ntiles = (cutlass.max(c1 - c0, Int32(0)) + _v1f_ow_TK - 1) // _v1f_ow_TK
    ns = (n - lo0 + chunk - 1) // chunk
    if c0 < n:
        if wg == 0:
            _v1f_ow_producer(mK, mV, ring, pt_row, k_ptr.toint(), v_ptr.toint(), full, empty, tid, z, c0, seq, c1, ntiles,
                         HKV, P, WINDOW, HPC)
        else:
            sK = cute.make_tensor(cute.recast_ptr(k_ptr, sK_layout.inner, dtype=_v1f_ow_FP8), sK_layout.outer)
            sVt = cute.make_tensor(cute.recast_ptr(vt_ptr, sVt_layout.inner, dtype=_v1f_ow_FP8), sVt_layout.outer)
            sQ = cute.make_tensor(cute.recast_ptr(q_ptr, sQ_layout.inner, dtype=_v1f_ow_FP8), sQ_layout.outer)
            _v1f_ow_consumer(mK, mV, mO, mM, mL, scale_log2 * ks, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ,
                         k_ptr.toint(), v_ptr.toint(), vtbase, full, empty, h, tid - 128 * wg, b, split, seq, c0, c1,
                         ntiles, nw0, nw1, loc, ctr, cta, trc, WINDOW, HKV, SPLITS, TRACE, PLANT == "trace",
                         _v1f_ow_DEPHASE if HPC == 2 and WINDOW == 0 else 0)

    # Each CTA adds to the request counter with release after its partial stores; hosts spin with
    # acquire until all arrived, then merge. CTA (0, 0)'s flip add makes the grid's adds sum to 2^31.
    if const_expr(PLANT != "early"):
        cute.arch.sync_threads()  # all partial stores precede thread 32's release
    is_host = Int32(rc < NG)
    # Thread 32 arrives: warp 1 has no merge epilogue, so the others compute gate sigmoids meanwhile.
    if tid == 32:
        add = _v1f_ow_sel_i32(Int32(rc == 0) & Int32(b == 0), _v1f_ol_flip_add(nsplit * nb * nz), Int32(1))
        if is_host != 0:
            old = _v1f_ol_atom_add_release(ctr, add)
            if const_expr(PLANT != "nowait"):
                _v1f_ol_spin_acquire(ctr, old)
        else:
            _v1f_ol_red_add_release(ctr, add)
    sg = _v1f_ow_gate_sigmoid(g01, g23)
    cute.arch.sync_threads()
    if is_host != 0:
        _v1f_ow_merge_pass(mO, mM, mL, mOut, sg, vs, b, rc, ns, red, tid, PR, HQ, HKV, SPLITS, NT)
        buf = Int32(1)
        for grp in cutlass.range(rc + nsplit * nz, NG, nsplit * nz, unroll=1):
            h01, h23 = _v1f_ow_gate(_px_addr(mQKV), b, grp, tid, PR, HQ, HKV, NT)
            _v1f_ow_merge_pass(mO, mM, mL, mOut, _v1f_ow_gate_sigmoid(h01, h23), vs, b, grp, ns,
                           red + buf * (_v1f_ow_RED_FLOATS * 2), tid, PR, HQ, HKV, SPLITS, NT)
            buf = 1 - buf


def _v1f_ow_smem_bytes():
    C = _v1f_ow_CFG
    return (2 * C.NS * _v1f_ow_TK * _v1f_ow_ROWB + 2 * _v1f_ow_VTB * _v1f_ow_VTR * _v1f_ow_TK + 2 * _v1f_ow_M * _v1f_ow_D + C.RB * _v1f_ow_TK * 4
            + 2 * C.NS * 8 + 2 * _v1f_ow_SC_BYTES + _v1f_ow_RED_FLOATS * 4 + 1024 + 64)


@cute.jit
def _v1f_ow_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mO: cute.Tensor,
               mM: cute.Tensor, mL: cute.Tensor, mCtr: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32,
               theta: Float32, stream, L: cutlass.Constexpr, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr,
               MERGE: cutlass.Constexpr, PREFETCH: cutlass.Constexpr, PLANT: cutlass.Constexpr,
               HPC: cutlass.Constexpr):
    C = _v1f_ow_CFG
    K = cute.nvgpu.OperandMajorMode.K
    rmem = warpgroup.OperandSource.RMEM
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_v1f_ow_FP8, _v1f_ow_FP8, K, K, Float32, (1, 1, 1), (_v1f_ow_M, _v1f_ow_TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(_v1f_ow_FP8, _v1f_ow_FP8, K, K, Float32, (1, 1, 1), (_v1f_ow_M, _v1f_ow_VTR),
                                                     a_source=rmem)
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _v1f_ow_FP8),
                                   (_v1f_ow_TK, _v1f_ow_ROWB, C.NS), (0, 1, 2))
    sVt_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _v1f_ow_FP8),
                                    (_v1f_ow_VTR, _v1f_ow_TK, 2 * _v1f_ow_VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _v1f_ow_FP8), (_v1f_ow_M, _v1f_ow_D, 2),
                                   (0, 1, 2))
    span = mPT.shape[1] * P
    chunk = cutlass.max((span + (SPLITS - 1)) // SPLITS, Int32(_v1f_ow_TK))
    grid = (span + chunk - 1) // chunk
    _v1f_ow_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mO, mM, mL, mCtr, mOut, scale_log2, theta, chunk,
               tiled_mma_qk, tiled_mma_pv, sK_layout, sVt_layout, sQ_layout, WINDOW, P, HQ, HKV, SPLITS, PREFETCH,
               PLANT, HPC).launch(grid=(grid, mLen.shape[0], 2 // HPC), block=(_v1f_ow_threads(HPC), 1, 1),
                                  smem=_v1f_ow_smem_bytes(),
                             stream=stream, min_blocks_per_mp=1, preferred_smem_carveout=100)


_v1f_ow_compiled = {}


def _v1f_ow_fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _v1f_ow_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE=None, PREFETCH=1, PLANT=None, HPC=1):
    MERGE = MERGE or _v1f_ow_HOST
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, _v1f_ow_KIND, HPC)
    if key not in _v1f_ow_compiled:
        assert L == _v1f_ow_L and HQ == _v1f_ow_HQ and HKV == 2 and WINDOW in (0, 2048) and P >= 1, key
        assert MERGE == _v1f_ow_HOST and PREFETCH in (0, 1) and PLANT in _v1f_ow_PLANTS and HPC in (1, 2), key
        # Host CTAs spin on the request's arrival counter, so the grid must be resident in one wave.
        assert SPLITS * (2 // HPC) <= _v1f_ow_SM, (key, "the grid must fit in one wave")
        assert _v1f_ow_smem_bytes() + 2048 <= 228 * 1024, (key, _v1f_ow_smem_bytes())
        M, D = L * _v1f_ow_G, _v1f_ow_D
        tokens, rows, batch, width, nctr = (cute.sym_int() for _ in range(5))
        W = (2 * HQ + 2 * HKV) * D
        part = (batch, HKV, SPLITS, M, D)
        _v1f_ow_compiled[key] = cute.compile(
            _v1f_ow_launch,
            _v1f_ow_fake(BFloat16, (tokens, W), (W, 1)),
            _v1f_ow_fake(Int64, (tokens,), (1,)),
            _v1f_ow_fake(Int64, (tokens,), (1,)),
            _v1f_ow_fake(Int32, (batch,), (1,)),
            _v1f_ow_fake(Int32, (batch, width), (width, 1)),
            _v1f_ow_fake(Float32, (1,), (1,)),
            _v1f_ow_fake(Float32, (1,), (1,)),
            _v1f_ow_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _v1f_ow_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _v1f_ow_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _v1f_ow_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _v1f_ow_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _v1f_ow_fake(Int32, (nctr,), (1,), align=4),
            _v1f_ow_fake(BFloat16, (batch, L, HQ * D), (L * HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MERGE, PREFETCH, PLANT, HPC, options="--enable-tvm-ffi")
        _v1f_ol_slot(key)
    return _v1f_ow_compiled[key], key


@dsl_user_op
def _v1f_ow_t1_spin(clocks: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(clocks, Int32)],
            "{\n\t.reg .u64 t0, t1, n;\n\t.reg .pred p;\n\tcvt.u64.u32 n, $0;\n\tmov.u64 t0, %clock64;\n\tSPIN1:\n\t"
            "mov.u64 t1, %clock64;\n\tsub.u64 t1, t1, t0;\n\tsetp.lt.u64 p, t1, n;\n\t@p bra SPIN1;\n\t}", "r",
            side_effects=True)


_v1f_ow_CELLS = {
    (8, 0): (128, 1280, 2, None),
}
_v1f_ow_TABLE = {cell: _v1f_ow_get(cell[0], cell[1], 1, _v1f_ow_HQ, 2, splits, chunk, merge, HPC=hpc)
             for cell, (splits, chunk, hpc, merge) in _v1f_ow_CELLS.items()}


def _v1f_ow_plan(data):
    cfg = data["config"]
    inst = _v1f_ow_TABLE.get((cfg["q_len"], cfg["window"])) if cfg["batch"] == 1 else None
    if inst is None or not _v1f_ol_covers(data, inst[1]):
        return _fb_attention(data)
    return _v1f_ol_step(data, inst, *_v1f_ol_buffers(data, inst[1][5]))


_v1f_ce_HEADS = (16, 2, 64)


def _v1f_ce_ow(L, window, cfg, width):
    assert cfg["batch"] == 1 and (L, window) in _v1f_ow_TABLE, ("no wgmma one-launch instance", L, window, cfg["batch"])
    return _v1f_ow_plan


_v1f_ROW = (8, 0, 1, 80008)


def _v1f_build():
    q_len, window, batch, width = _v1f_ROW
    hq, hkv, d = _v1f_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _v1f_ce_ow(q_len, window, cfg, width)


_v1f_PLAN = _v1f_build()

# ==== module cell_v16s (df8dd6ca5cf8) ====

# prefix: _v16s_
"""Scored cell v16s (q_len 8, sliding, batch 16): its own copy of v19's vo path, from work/w14/gen_cells.py.
_v16s_xx_name is v19's _xx_name in work/v19src (pp prep.py, av attn_verify.py, cb combine.py, vo verify_onestep.py, ce
cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import collections
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup
import math
import cutlass.utils


_v16s_pp_EPS = 1e-5


# Volatile: program order, so all loads go out first.
@dsl_user_op
def _v16s_pp_ldg16(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v16s_pp_ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64)], "ld.global.nc.s64 $0, [$1];", "=l,l", side_effects=True))


@dsl_user_op
def _v16s_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v16s_pp_f32_s64(v: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Int64)], "cvt.rn.f32.s64 $0, $1;", "=f,l"))


def _v16s_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_v16s_pp_mul = _v16s_pp_binop("mul")
_v16s_pp_add = _v16s_pp_binop("add")
_v16s_pp_sub = _v16s_pp_binop("sub")


@dsl_user_op
def _v16s_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _v16s_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v16s_pp_shfl_idx_f32(v: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32), _px_ir(src, Int32)],
                           "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", side_effects=True))


@dsl_user_op
def _v16s_pp_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(lo, Float32), _px_ir(hi, Float32)], "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _v16s_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


# Bit-exact libdevice sincosf, finite |a| < 2^32.
@dsl_user_op
def _v16s_pp_sincos(a: Float32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(a, Float32)], """{
	.reg .pred %pp_slow, %pp_any, %pp_neg, %pp_flip, %pp_odd, %pp_s2, %pp_c2;
	.reg .b32 %pp_a, %pp_j, %pp_js, %pp_e, %pp_m, %pp_w, %pp_c, %pp_p4, %pp_p5, %pp_p6, %pp_sh, %pp_hi, %pp_lo;
	.reg .b32 %pp_q, %pp_t, %pp_y, %pp_s;
	.reg .f32 %pp_fj, %pp_r, %pp_rs, %pp_z, %pp_cp, %pp_t3, %pp_sp, %pp_a1, %pp_a2;
	.reg .b64 %pp_v;
	.reg .f64 %pp_d;
	mul.rn.f32 %pp_z, $2, 0f3F22F983;
	cvt.rni.s32.f32 %pp_j, %pp_z;
	cvt.rn.f32.s32 %pp_fj, %pp_j;
	fma.rn.f32 %pp_r, %pp_fj, 0fBFC90FDA, $2;
	fma.rn.f32 %pp_r, %pp_fj, 0fB3A22168, %pp_r;
	fma.rn.f32 %pp_r, %pp_fj, 0fA7C234C5, %pp_r;
	abs.f32 %pp_z, $2;
	setp.ge.f32 %pp_slow, %pp_z, 0f47CE4780;
	vote.sync.any.pred %pp_any, %pp_slow, 0xffffffff;
	@!%pp_any bra.uni pp_sincos_poly;
	mov.b32 %pp_a, $2;
	shr.u32 %pp_e, %pp_a, 23;
	shl.b32 %pp_m, %pp_a, 8;
	or.b32 %pp_m, %pp_m, 0x80000000;
	mov.b32 %pp_w, 0x3C439041;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, 0;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xDB629599;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xF534DDC0;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xFC2757D1;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0x4E441529;
	mad.lo.cc.u32 %pp_p4, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xA2F9836E;
	mad.lo.cc.u32 %pp_p5, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_p6, %pp_w, %pp_m, 0;
	and.b32 %pp_sh, %pp_e, 31;
	shf.l.wrap.b32 %pp_hi, %pp_p5, %pp_p6, %pp_sh;
	shf.l.wrap.b32 %pp_lo, %pp_p4, %pp_p5, %pp_sh;
	shr.u32 %pp_q, %pp_hi, 30;
	shf.l.wrap.b32 %pp_y, %pp_lo, %pp_hi, 2;
	shl.b32 %pp_lo, %pp_lo, 2;
	shr.u32 %pp_t, %pp_y, 31;
	add.s32 %pp_q, %pp_t, %pp_q;
	neg.s32 %pp_t, %pp_q;
	setp.lt.s32 %pp_neg, %pp_a, 0;
	selp.b32 %pp_js, %pp_t, %pp_q, %pp_neg;
	xor.b32 %pp_t, %pp_y, %pp_a;
	shr.s32 %pp_s, %pp_y, 31;
	xor.b32 %pp_y, %pp_s, %pp_y;
	xor.b32 %pp_lo, %pp_s, %pp_lo;
	mov.b64 %pp_v, {%pp_lo, %pp_y};
	cvt.rn.f64.s64 %pp_d, %pp_v;
	mul.rn.f64 %pp_d, %pp_d, 0d3BF921FB54442D19;
	cvt.rn.f32.f64 %pp_rs, %pp_d;
	neg.f32 %pp_z, %pp_rs;
	setp.lt.s32 %pp_flip, %pp_t, 0;
	selp.f32 %pp_rs, %pp_z, %pp_rs, %pp_flip;
	selp.f32 %pp_r, %pp_rs, %pp_r, %pp_slow;
	selp.b32 %pp_j, %pp_js, %pp_j, %pp_slow;
pp_sincos_poly:
	mul.rn.f32 %pp_z, %pp_r, %pp_r;
	fma.rn.f32 %pp_cp, %pp_z, 0f37CBAC00, 0fBAB607ED;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3D2AAABB;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0fBEFFFFFF;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3F800000;
	fma.rn.f32 %pp_t3, %pp_z, %pp_r, 0f00000000;
	fma.rn.f32 %pp_sp, %pp_z, 0fB94D4153, 0f3C0885E4;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_z, 0fBE2AAAA8;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_t3, %pp_r;
	and.b32 %pp_t, %pp_j, 1;
	setp.ne.b32 %pp_odd, %pp_t, 0;
	selp.f32 %pp_a1, %pp_cp, %pp_sp, %pp_odd;
	selp.f32 %pp_a2, %pp_sp, %pp_cp, %pp_odd;
	and.b32 %pp_t, %pp_j, 2;
	setp.eq.b32 %pp_s2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a1;
	selp.f32 $0, %pp_a1, %pp_z, %pp_s2;
	add.s32 %pp_t, %pp_j, 1;
	and.b32 %pp_t, %pp_t, 2;
	setp.eq.b32 %pp_c2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a2;
	selp.f32 $1, %pp_a2, %pp_z, %pp_c2;
	}""", "=f,=f,f")
    return _px_unpack(st, Float32, 2)


_v16s_av_D = 64
_v16s_av_G = 8
_v16s_av_L = 8
_v16s_av_M = _v16s_av_L * _v16s_av_G
_v16s_av_ROWB = 128  # bytes/key: 2 kv heads x 64 e4m3
_v16s_av_VTR = 72  # 64 dims + 8 rows of ones
_v16s_av_TK = 64
_v16s_av_VTB = 2
_v16s_av_THREADS = 384
# LA: entries fetched LA tiles ahead. RB: entry ring, in tiles. LREG: 65536 / (OCC 384), down to 8.
_v16s_av_Cfg = collections.namedtuple("_v16s_av_Cfg", "NS LA RB OCC PREG CREG LREG")
_v16s_av_FULL = _v16s_av_Cfg(NS=4, LA=3, RB=8, OCC=2, PREG=32, CREG=104, LREG=80)
_v16s_av_SLIDING = _v16s_av_Cfg(NS=8, LA=2, RB=16, OCC=1, PREG=40, CREG=232, LREG=168)
_v16s_av_FP8 = cutlass.Float8E4M3FN
_v16s_av_ONES = 0x38383838  # four e4m3 1.0


_v16s_av_NEG_INF = float("-inf")


assert _v16s_av_TK in (64, 128)
for _v16s_av_c in (_v16s_av_FULL, _v16s_av_SLIDING):
    assert _v16s_av_c.PREG * 128 + _v16s_av_c.CREG * 256 == _v16s_av_c.LREG * _v16s_av_THREADS, ("setmaxnreg budget", _v16s_av_c)
    assert _v16s_av_c.LREG * _v16s_av_THREADS * _v16s_av_c.OCC <= 65536, ("registers break the occupancy", _v16s_av_c)
    assert _v16s_av_c.LA < _v16s_av_c.NS and _v16s_av_c.RB >= 2 * _v16s_av_c.LA, ("producer ring distances", _v16s_av_c)
    assert _v16s_av_c.RB & (_v16s_av_c.RB - 1) == 0, _v16s_av_c


# Tile j's dkey slot is rewritten only once tile j + RB - LA - 1 - NS >= j is freed.
assert _v16s_av_FULL.RB >= _v16s_av_FULL.LA + 1 + _v16s_av_FULL.NS, "dynamic key ring distance"


@dsl_user_op
def _v16s_av_ldg_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.cg.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _v16s_av_sts64(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Int32), _px_ir(b, Int32)], "st.shared.v2.b32 [$0], {$1, $2};",
            "r,r,r", side_effects=True)


@dsl_user_op
def _v16s_av_cp_async4(dst: Int32, src: Int64, size: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32)],
            "cp.async.ca.shared.global [$0], [$1], 4, $2;", "r,l,r", side_effects=True)


def _v16s_av_cp_async_wait_all():
    cute.arch.inline_ptx("cp.async.wait_all;")


def _v16s_av_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _v16s_av_fence_mbar_init():
    cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")


@dsl_user_op
def _v16s_av_sts128(addr: Int32, v: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int32)], "st.shared.v4.b32 [$0], {$1, $1, $1, $1};", "r,r",
            side_effects=True)


@dsl_user_op
def _v16s_av_ldsm4t(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int32)],
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v16s_av_stsm4(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Int32) for v in (a, b, c, d)],
            "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", side_effects=True)


@dsl_user_op
def _v16s_av_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _v16s_av_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _v16s_av_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _v16s_av_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _v16s_av_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v16s_av_exp2_fma(s: Float32, c: Float32, bias: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (s, c, bias)],
                           "{\n\t.reg .f32 a;\n\tfma.rn.f32 a, $1, $2, $3;\n\tex2.approx.ftz.f32 $0, a;\n\t}",
                           "=f,f,f,f"))


@dsl_user_op
def _v16s_av_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _v16s_av_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _v16s_av_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _v16s_av_f16x4_e4m3x4(x: Int32, y: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32), _px_ir(y, Int32)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f16x2 lo, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f16x2 hi, $2;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,r,r"))


@cute.jit
def _v16s_av_vt_swizzle(n: Int32) -> Int32:
    sw = n & 7
    if const_expr(_v16s_av_TK == 64):
        sw = (n >> 1) & 3
    return sw


@cute.jit
def _v16s_av_transpose(vst: Int32, vt: Int32, h: Int32, warp: Int32, lane: Int32):
    m = lane >> 3
    n = 16 * warp + (lane & 7) + 8 * (m & 1)
    sw = _v16s_av_vt_swizzle(n)
    src = vst + lane * _v16s_av_ROWB + (((h * 4 + warp) ^ (lane & 7)) << 4)
    r = [_v16s_av_ldsm4t(src + kq * 32 * _v16s_av_ROWB) for kq in range(_v16s_av_TK // 32)]
    for kq in cutlass.range_constexpr(_v16s_av_TK // 32):
        a = _v16s_av_prmt(r[kq][0], r[kq][1], 0x6420)
        b = _v16s_av_prmt(r[kq][0], r[kq][1], 0x7531)
        c = _v16s_av_prmt(r[kq][2], r[kq][3], 0x6420)
        d = _v16s_av_prmt(r[kq][2], r[kq][3], 0x7531)
        _v16s_av_stsm4(vt + n * _v16s_av_TK + (((2 * kq + (m >> 1)) ^ sw) << 4), a, b, c, d)


@cute.jit
def _v16s_av_softmax(acc: cute.Tensor, mrun: cute.Tensor, alpha: cute.Tensor, c: Float32):
    for v1 in cutlass.range_constexpr(2):
        part = [acc[2 * v1 + v0 + 4 * k] for v0 in range(2) for k in range(2)]
        for cc in cutlass.range_constexpr(2, _v16s_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                q = v0 * 2 + (cc & 1)
                part[q] = _v16s_av_fmax(part[q], acc[2 * v1 + v0 + 4 * cc])
        mx = _v16s_av_fmax(_v16s_av_fmax(part[0], part[1]), _v16s_av_fmax(part[2], part[3]))
        mx = _v16s_av_fmax(mx, _px_shfl_xor_f32(mx, Int32(1)))
        mx = _v16s_av_fmax(mx, _px_shfl_xor_f32(mx, Int32(2)))
        m_old = mrun[v1]
        m_new = _v16s_av_fmax(m_old, mx * c)
        m_use = _v16s_av_finite_or_zero(m_new)
        alpha[v1] = _v16s_av_ex2(m_old - m_use)
        mrun[v1] = m_new
        bias = Float32(8.0) - m_use
        for cc in cutlass.range_constexpr(_v16s_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                i = 2 * v1 + v0 + 4 * cc
                acc[i] = _v16s_av_exp2_fma(acc[i], c, bias)


@cute.jit
def _v16s_av_p_to_a(acc: cute.Tensor, tOrP: cute.Tensor):
    p32 = cute.recast_tensor(tOrP, Int32)
    for kb in cutlass.range_constexpr(_v16s_av_TK // 32):
        for v1 in cutlass.range_constexpr(2):
            for hh in cutlass.range_constexpr(2):
                i = 16 * kb + 2 * v1 + 8 * hh
                p32[4 * kb + v1 + 2 * hh] = _v16s_av_e4m3x4(acc[i], acc[i + 1], acc[i + 4], acc[i + 5])


@cute.jit
def _v16s_av_rescale(acc_O: cute.Tensor, alpha: cute.Tensor):
    for c in cutlass.range_constexpr(_v16s_av_VTR // 8):
        for v1 in cutlass.range_constexpr(2):
            for v0 in cutlass.range_constexpr(2):
                i = v0 + 2 * v1 + 4 * c
                acc_O[i] = acc_O[i] * alpha[v1]


@cute.jit
def _v16s_av_qk(tiled_mma_qk: cute.TiledMma, acc_S: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, h: Int32,
           s: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_qk.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in cutlass.range_constexpr(2):
        cute.gemm(atom, acc_S, tSrQ[None, None, kq, h], tSrK[None, None, 2 * h + kq, s], acc_S)
        atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _v16s_av_pv(tiled_mma_pv: cute.TiledMma, acc_O: cute.Tensor, tOrP: cute.Tensor, tOrVt: cute.Tensor, buf: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_pv.op)
    atom.set(warpgroup.Field.ACCUMULATE, True)
    for k in cutlass.range_constexpr(_v16s_av_TK // 32):
        cute.gemm(atom, acc_O, tOrP[None, None, k], tOrVt[None, None, k, buf], acc_O)
    warpgroup.commit_group()


@cute.jit
def _v16s_av_w_mask(acc: cute.Tensor, kt: Int32, t: Int32, w: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr):
    for v1 in cutlass.range_constexpr(2):
        j = 2 * w + v1
        hi = cutlass.min(c1 - 1, seq + j)
        lo = Int32(0)
        if const_expr(WINDOW > 0):
            lo = seq + j - (WINDOW - 1)
        for c in cutlass.range_constexpr(_v16s_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                key = kt + 2 * t + v0 + 8 * c
                i = v0 + 2 * v1 + 4 * c
                acc[i] = _v16s_av_keep_or_ninf(Int32(key <= hi) & Int32(key >= lo), acc[i])


@cute.jit
def _v16s_av_w_need_mask(kt: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr) -> Int32:
    need = Int32(kt + _v16s_av_TK > cutlass.min(c1, seq + 1))
    if const_expr(WINDOW > 0):
        need = need | Int32(kt < seq + (_v16s_av_L - 1) - (WINDOW - 1))
    return need


def _v16s_av_fake(dtype, shape, stride):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


_v16s_cb_EPS = 1e-5


@dsl_user_op
def _v16s_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v16s_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v16s_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _v16s_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _v16s_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


_v16s_vo_CFG = {1: _v16s_av_SLIDING, 2: _v16s_av_Cfg(NS=8, LA=2, RB=16, OCC=1, PREG=32, CREG=112, LREG=96)}
_v16s_vo_C = _v16s_vo_CFG[1]


_v16s_vo_ROWS = _v16s_av_L * 16
_v16s_vo_MAX_SPLITS = 8
_v16s_vo_QBAR = 2  # + h: head h's two consumers (Q tile, pair merge)
_v16s_vo_TILEBAR = 4  # + 2 h + p: one consumer's V^T buffers
_v16s_vo_PATCHBAR = 8  # + p: parity p's two consumers after a new-key patch
_v16s_vo_GATEBAR = 10  # all consumers: every gate is in shared memory
_v16s_vo_PPBAR = 11  # + h: head h's turn at the softmax (NP 1)
# Clusters resident at once by size on the H200 (132 SMs, one CTA per SM).
_v16s_vo_CAP_H200 = {2: 66, 3: 39, 4: 30, 5: 22, 6: 17, 7: 15, 8: 15}


_v16s_vo_compiled = {}


# SPLITS 1 keeps one consumer: two need 234624 B of smem, over the per-CTA opt-in limit.
def _v16s_vo_np(splits):
    return 1


def _v16s_vo_threads(np_):
    return 128 * (1 + 2 * np_)


assert all((C.NS, C.LA, C.RB, C.OCC) == (_v16s_vo_C.NS, _v16s_vo_C.LA, _v16s_vo_C.RB, 1)
           and C.PREG * 128 + C.CREG * 256 * np_ == C.LREG * _v16s_vo_threads(np_) for np_, C in _v16s_vo_CFG.items())


def _v16s_vo_rpc(splits):
    return -(-_v16s_vo_ROWS // splits)


def _v16s_vo_smem_bytes(splits):
    C = _v16s_vo_C
    rpc = _v16s_vo_rpc(splits)
    return (2 * C.NS * _v16s_av_TK * _v16s_av_ROWB + 2 * _v16s_vo_np(splits) * _v16s_av_VTB * _v16s_av_VTR * _v16s_av_TK + 2 * _v16s_av_M * _v16s_av_D
            + C.RB * _v16s_av_TK * 4
            + 2 * C.NS * 8 + splits * rpc * (_v16s_av_D + 2) * 4 + rpc * _v16s_av_D * 2 + 4096)


def _v16s_vo_launch_config(cfg):
    clusters = cfg["batch"] * (cfg["num_kv_heads"] // 2)
    tiles = -(-(cfg["window"] + _v16s_av_L - 1) // _v16s_av_TK)
    splits = 1
    for s in range(2, min(_v16s_vo_MAX_SPLITS, tiles) + 1):
        if clusters <= _v16s_vo_CAP_H200[s]:
            splits = s
    return splits, (splits, cfg["batch"], cfg["num_kv_heads"] // 2)


@cute.jit
def _v16s_vo_range(n: Int32, split: Int32, WINDOW: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    seq = n - _v16s_av_L
    lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    tiles = (n - lo0 + _v16s_av_TK - 1) // _v16s_av_TK
    q = tiles // SPLITS
    r = tiles - q * SPLITS
    t0 = split * q + cutlass.min(split, r)
    ntiles = q + Int32(split < r)
    c0 = lo0 + t0 * _v16s_av_TK
    c1 = cutlass.min(n, c0 + ntiles * _v16s_av_TK)
    return seq, lo0, c0, c1, ntiles, cutlass.min(tiles, Int32(SPLITS))


@dsl_user_op
def _v16s_vo_mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32), _px_ir(rank, Int32)], "mapa.shared::cluster.u32 $0, $1, $2;",
                         "=r,r,r"))


@dsl_user_op
def _v16s_vo_st_cluster_v4(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Float32), _px_ir(b, Float32), _px_ir(c, Float32),
                   _px_ir(d, Float32)], "st.shared::cluster.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f",
            side_effects=True)


@dsl_user_op
def _v16s_vo_st_cluster_v2(addr: Int32, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
            "st.shared::cluster.v2.f32 [$0], {$1, $2};", "r,f,f", side_effects=True)


def _v16s_vo_cluster_arrive_relaxed():
    cute.arch.inline_ptx("barrier.cluster.arrive.relaxed.aligned;")


def _v16s_vo_cluster_arrive():
    cute.arch.inline_ptx("barrier.cluster.arrive.release.aligned;")


def _v16s_vo_cluster_wait():
    cute.arch.inline_ptx("barrier.cluster.wait.acquire.aligned;")


@dsl_user_op
def _v16s_vo_lds_v2_f32(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(addr, Int32)],
                 "ld.shared.v2.f32 {$0, $1}, [$2];", "=f,=f,r", side_effects=True)
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v16s_vo_lds_v4_f32(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int32)],
                 "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


@cute.jit
def _v16s_vo_norm_rope(w, sn: Float32, cs: Float32, c: Int32):
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _v16s_pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    r = _px_rsqrt(_v16s_pp_add(ss * Float32(1.0 / _v16s_av_D), Float32(_v16s_pp_EPS)))
    n = [_v16s_pp_mul(v, r) for v in x]
    y = []
    for j in cutlass.range_constexpr(4):
        s = _v16s_pp_shfl_idx_f32(sn, c * 4 + j)
        co = _v16s_pp_shfl_idx_f32(cs, c * 4 + j)
        e, o = n[2 * j], n[2 * j + 1]
        y += [_v16s_pp_sub(_v16s_pp_mul(e, co), _v16s_pp_mul(o, s)), _v16s_pp_add(_v16s_pp_mul(e, s), _v16s_pp_mul(o, co))]
    return x, y


@cute.jit
def _v16s_vo_new_row_loads(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, tok: Int32, lane: Int32,
                      HQ: cutlass.Constexpr, HKV: cutlass.Constexpr):
    width = (2 * HQ + 2 * HKV) * _v16s_av_D
    w = _v16s_pp_ldg16(mQKV.iterator.toint() + (Int64(tok) * width + HQ * _v16s_av_D + lane * 8) * 2)
    pos = _v16s_pp_ldg_i64(mPos.iterator.toint() + Int64(tok) * 8)
    loc = _v16s_pp_ldg_i64(mLoc.iterator.toint() + Int64(tok) * 8)
    return w, pos, loc


# e4m3 RNE satfinite, bit-matching _pp_kernel's cache rows.
@cute.jit
def _v16s_vo_new_row(w, pos: Int64, loc: Int64, mK: cute.Tensor, mV: cute.Tensor, ks: Float32, vs: Float32,
                inv_freq: Float32, lane: Int32, store: Int32, HKV: cutlass.Constexpr):
    sn, cs = _v16s_pp_sincos(_v16s_pp_mul(_v16s_pp_f32_s64(pos), inv_freq))
    x, y = _v16s_vo_norm_rope(w, sn, cs, lane & 7)
    is_k = lane < 16
    sc = Float32(cutlass.select_(is_k, ks, vs))
    rs = _v16s_pp_rcp(sc)
    q = [_v16s_pp_div(Float32(cutlass.select_(is_k, y[i], x[i])), sc, rs) for i in range(8)]
    lo = _v16s_pp_e4m3x4(q[0], q[1], q[2], q[3])
    hi = _v16s_pp_e4m3x4(q[4], q[5], q[6], q[7])
    kc = mK.iterator.toint()
    base = mV.iterator.toint() + Int64(Int32(is_k)) * (kc - mV.iterator.toint())
    if store != 0:
        _px_stg_v2(base + loc * (HKV * _v16s_av_D) + Int64((lane & 15) * 8), lo, hi)
    return lo, hi


@cute.jit
def _v16s_vo_query_loads(mQKV: cute.Tensor, mPos: cute.Tensor, b: Int32, kvh: Int32, tw: Int32, HQ: cutlass.Constexpr,
                    HKV: cutlass.Constexpr, NP: cutlass.Constexpr):
    width = (2 * HQ + 2 * HKV) * _v16s_av_D
    ws, ps = [], []
    for u in cutlass.range_constexpr(_v16s_av_M * _v16s_av_D // 8 // (128 * NP)):
        i = u * (128 * NP) + tw
        r = i >> 3
        tok = b * _v16s_av_L + (r >> 3)
        ws.append(_v16s_pp_ldg16(mQKV.iterator.toint() + (Int64(tok) * width + (kvh * _v16s_av_G + (r & 7)) * _v16s_av_D
                                                     + 8 * (i & 7)) * 2))
        ps.append(_v16s_pp_ldg_i64(mPos.iterator.toint() + Int64(tok) * 8))
    return ws, ps


# Rounded to f16, then e4m3, exactly as attn_verify rounds qf.
@cute.jit
def _v16s_vo_queries(ws, ps, qbase: Int32, inv_freq: Float32, tw: Int32, NP: cutlass.Constexpr):
    for u in cutlass.range_constexpr(_v16s_av_M * _v16s_av_D // 8 // (128 * NP)):
        i = u * (128 * NP) + tw
        r = i >> 3
        cq = i & 7
        sn, cs = _v16s_pp_sincos(_v16s_pp_mul(_v16s_pp_f32_s64(ps[u]), inv_freq))
        _, y = _v16s_vo_norm_rope(ws[u], sn, cs, cq)
        _v16s_av_sts64(qbase + r * _v16s_av_D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8,
                  _v16s_av_f16x4_e4m3x4(_v16s_pp_f16x2(y[0], y[1]), _v16s_pp_f16x2(y[2], y[3])),
                  _v16s_av_f16x4_e4m3x4(_v16s_pp_f16x2(y[4], y[5]), _v16s_pp_f16x2(y[6], y[7])))


@cute.jit
def _v16s_vo_gate_loads(mQKV: cute.Tensor, gate: Int32, b: Int32, split: Int32, tw: Int32, HQ: cutlass.Constexpr,
                   HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    rpc = _v16s_vo_rpc(SPLITS)
    width = (2 * HQ + 2 * HKV) * _v16s_av_D
    nc = 256 * _v16s_vo_np(SPLITS)
    for k in cutlass.range_constexpr(-(-rpc * 8 // nc)):
        c = k * nc + tw
        rl = c >> 3
        row = split * rpc + rl
        if (Int32(rl < rpc) & Int32(row < _v16s_vo_ROWS)) != 0:
            src = (Int64(b * _v16s_av_L + row // HQ) * width + (HQ + 2 * HKV) * _v16s_av_D + (row % HQ) * _v16s_av_D
                   + (c & 7) * 8) * 2
            _px_cp_async16(gate + c * 16, mQKV.iterator.toint() + src, Int32(16))


@cute.jit
def _v16s_vo_push(acc_O: cute.Tensor, mrun: cute.Tensor, stage: Int32, mls: Int32, split: Int32, h: Int32, w: Int32,
             g: Int32, t: Int32, SPLITS: cutlass.Constexpr):
    rpc = _v16s_vo_rpc(SPLITS)
    for v1 in cutlass.range_constexpr(2):
        row = (2 * w + v1) * 16 + 8 * h + g
        o = row // rpc
        rs = split * rpc + row - o * rpc
        dst = _v16s_vo_mapa(stage + rs * (_v16s_av_D * 4) + t * 16, o)
        for cp in cutlass.range_constexpr(4):
            e = 2 * v1 + 8 * cp
            _v16s_vo_st_cluster_v4(dst + cp * 64, acc_O[e], acc_O[e + 4], acc_O[e + 1], acc_O[e + 5])
        if t == 0:
            _v16s_vo_st_cluster_v2(_v16s_vo_mapa(mls + rs * 8, o), mrun[v1], acc_O[2 * v1 + 32])


# 8 lanes a row, 32 NP rows a pass
def _v16s_vo_live_warp(tw: Int32, pss: int, SPLITS: int):
    return (tw >> 5) * 4 + pss * 32 * _v16s_vo_np(SPLITS) < _v16s_vo_rpc(SPLITS)


@cute.jit
def _v16s_vo_gate_sigmoids(sg: cute.Tensor, gate: Int32, tw: Int32, SPLITS: cutlass.Constexpr):
    rpc = _v16s_vo_rpc(SPLITS)
    per = 32 * _v16s_vo_np(SPLITS)
    dg = tw & 7
    for pss in cutlass.range_constexpr(-(-rpc // per)):
        if _v16s_vo_live_warp(tw, pss, SPLITS):
            rl = cutlass.min(pss * per + (tw >> 3), rpc - 1)
            g01 = _px_lds64(gate + rl * (_v16s_av_D * 2) + dg * 8)
            g23 = _px_lds64(gate + rl * (_v16s_av_D * 2) + 64 + dg * 8)
            gv = list(_v16s_cb_bf16x2_f32(g01[0])) + list(_v16s_cb_bf16x2_f32(g01[1])) + list(_v16s_cb_bf16x2_f32(g23[0])) \
                + list(_v16s_cb_bf16x2_f32(g23[1]))
            for i in cutlass.range_constexpr(8):
                sg[pss * 8 + i] = _v16s_cb_sigmoid(gv[i])


# A split past ns holds no rows: its max reads as -inf.
@cute.jit
def _v16s_vo_merge(stage: Int32, mls: Int32, sg: cute.Tensor, mOut: cute.Tensor, vs: Float32, b: Int32, split: Int32,
              ns: Int32, tw: Int32, SPLITS: cutlass.Constexpr):
    rpc = _v16s_vo_rpc(SPLITS)
    grp = tw >> 3
    dg = tw & 7
    neg_inf = Float32(_v16s_av_NEG_INF)
    zero = Float32(0.0)
    per = 32 * _v16s_vo_np(SPLITS)
    for pss in cutlass.range_constexpr(-(-rpc // per)):
        if _v16s_vo_live_warp(tw, pss, SPLITS):
            rl = pss * per + grp
            row = split * rpc + rl
            live = Int32(rl < rpc) & Int32(row < _v16s_vo_ROWS)
            rl = cutlass.min(rl, rpc - 1)  # dead row groups use a real slot: shuffles need 32 lanes
            mls_s, o_s = [], []
            for sp in cutlass.range_constexpr(SPLITS):
                rs = sp * rpc + rl
                mls_s.append(list(_v16s_vo_lds_v2_f32(mls + rs * 8)))
                oa = stage + rs * (_v16s_av_D * 4) + dg * 16
                o_s.append(list(_v16s_vo_lds_v4_f32(oa)) + list(_v16s_vo_lds_v4_f32(oa + 128)))
            ms = [Float32(cutlass.select_(ns > sp, mls_s[sp][0], neg_inf)) for sp in range(SPLITS)]
            mx = ms[0]
            for sp in cutlass.range_constexpr(1, SPLITS):
                mx = cute.arch.fmax(mx, ms[sp])
            acc = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(8):
                acc[i] = zero
            lsum = zero
            for sp in cutlass.range_constexpr(SPLITS):
                ok = ms[sp] > neg_inf
                wk = _v16s_cb_ex2(cute.arch.fmax(ms[sp] - mx, neg_inf))
                lsum = lsum + wk * Float32(cutlass.select_(ok, mls_s[sp][1], zero))
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + wk * Float32(cutlass.select_(ok, o_s[sp][i], zero))
            inv = vs * _v16s_cb_rcp(lsum)  # lsum >= 2^8: the max's split has l >= 1, times P's 2^8
            o = [_v16s_cb_round_bf16(acc[i] * inv) for i in range(8)]
            ss = o[0] * o[0]
            for i in cutlass.range_constexpr(1, 8):
                ss = cute.math.fma(o[i], o[i], ss)
            for off in (4, 2, 1):
                ss = ss + _px_shfl_xor_f32(ss, Int32(off))
            rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _v16s_av_D, _v16s_cb_EPS))
            y = [(o[i] * rstd) * sg[pss * 8 + i] for i in range(8)]
            if live != 0:
                dst = mOut.iterator.toint() + ((Int64(b) * _v16s_vo_ROWS + row) * _v16s_av_D + 4 * dg) * 2
                _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
                _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


@cute.jit
def _v16s_vo_entries(ring: Int32, pt_row: Int64, tile: Int32, c0: Int32, c1: Int32, tid: Int32, P: cutlass.Constexpr):
    if tid < _v16s_av_TK:
        key = c0 + tile * _v16s_av_TK + tid
        ok = Int32(key < c1)
        idx = key
        _v16s_av_cp_async4(ring + ((tile & (_v16s_vo_C.RB - 1)) * _v16s_av_TK + tid) * 4, pt_row + Int64(idx * ok) * 4, ok * 4)


# Zero-fills keys from cend on, the step's new keys included (the consumers patch them).
@cute.jit
def _v16s_vo_gather(kbase: Int32, vbase: Int32, ring: Int32, kc: Int64, vc: Int64, tile: Int32, c0: Int32, cend: Int32,
               tid: Int32, pair: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr):
    ch = tid & 7
    kk0 = tid >> 3
    C = _v16s_vo_C
    off = (tile % C.NS) * (_v16s_av_TK * _v16s_av_ROWB) + kk0 * _v16s_av_ROWB + ((ch ^ (kk0 & 7)) << 4)
    slot = ring + (tile & (C.RB - 1)) * (_v16s_av_TK * 4)
    rows = [_px_lds32(slot + (kk0 + 16 * u) * 4) for u in range(_v16s_av_TK // 16)]
    for u in cutlass.range_constexpr(_v16s_av_TK // 16):
        kk = kk0 + 16 * u
        key = c0 + tile * _v16s_av_TK + kk
        row = rows[u]
        ok = Int32(key < cend)
        src = Int64(row * ok) * (HKV * _v16s_av_D) + pair * _v16s_av_ROWB + ch * 16
        _px_cp_async16(kbase + off + u * 16 * _v16s_av_ROWB, kc + src, ok * 16)
        _px_cp_async16(vbase + off + u * 16 * _v16s_av_ROWB, vc + src, ok * 16)


# Its cluster barrier part: the start phase's wait, then the merge phase's arrival.
@cute.jit
def _v16s_vo_producer(mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, ring: Int32, kbase: Int32, vbase: Int32,
                 full: Int32, empty: Int32, tid: Int32, b: Int32, pair: Int32, split: Int32, n: Int32,
                 HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr,
                 SPLITS: cutlass.Constexpr):
    C = _v16s_vo_C
    seq, _, c0, c1, ntiles, _ = _v16s_vo_range(n, split, WINDOW, SPLITS)
    cend = cutlass.min(c1, seq)
    pt_row = mPT.iterator.toint() + Int64(b) * Int64(mPT.shape[1]) * 4
    for u in cutlass.range_constexpr(C.LA):
        if u < ntiles:
            _v16s_vo_entries(ring, pt_row, Int32(u), c0, c1, tid, P)
    _v16s_av_cp_async_wait_all()
    _px_bar_sync(Int32(1), Int32(128))  # entries of the first LA tiles visible to all
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _v16s_vo_entries(ring, pt_row, i + C.LA, c0, c1, tid, P)
        if i >= C.LA:
            _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _v16s_vo_gather(kbase, vbase, ring, kc, vc, i, c0, cend, tid, pair, HKV, P)
        _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)
    _v16s_vo_cluster_wait()
    _v16s_vo_cluster_arrive()


# New K/V bytes over the zero fill if the tile holds key seq + jj; the barrier publishes them.
@cute.jit
def _v16s_vo_patch(kst: Int32, vst: Int32, kt: Int32, seq: Int32, c1: Int32, jj: Int32, lane: Int32, lo: Int32,
              hi: Int32, p: Int32):
    key = seq + jj
    rr = key - kt
    if (Int32(rr >= 0) & Int32(rr < _v16s_av_TK) & Int32(key < c1)) != 0:
        lq = lane & 15
        base = _v16s_av_sel_i32(Int32(lane < 16), kst, vst)
        _v16s_av_sts64(base + rr * _v16s_av_ROWB + (((lq >> 1) ^ (rr & 7)) << 4) + (lq & 1) * 8, lo, hi)
    _v16s_av_fence_proxy_async()
    _px_bar_sync(Int32(_v16s_vo_PATCHBAR) + p, Int32(256))


@cute.jit
def _v16s_vo_bar_arrive(barrier_id: Int32, count: Int32):
    cute.arch.inline_ptx("bar.arrive {$r0}, {$r1};", read_only_args=[barrier_id, count])


# NP 1: the two heads' softmaxes alternate, head 0 first: head h waits on PPBAR + h before each softmax and then lets
# the other head go, so one head's exponentials run while the other waits on its QK and max.
@cute.jit
def _v16s_vo_tiles(tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, acc_S: cute.Tensor, acc_O: cute.Tensor,
              mrun: cute.Tensor, alpha: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, tOrP: cute.Tensor,
              tOrVt: cute.Tensor, kbase: Int32, vbase: Int32, vtbase: Int32, full: Int32, empty: Int32, h: Int32,
              p: Int32, w: Int32, lane: Int32, t: Int32, seq: Int32, c0: Int32, c1: Int32, own: Int32,
              c: Float32, jj: Int32, lo: Int32, hi: Int32, WINDOW: cutlass.Constexpr, NP: cutlass.Constexpr):
    NS = _v16s_vo_C.NS
    stage_b = _v16s_av_TK * _v16s_av_ROWB
    vb = _v16s_av_VTB * (NP * h + p)
    vt_own = vtbase + vb * (_v16s_av_VTR * _v16s_av_TK)
    bar = Int32(_v16s_vo_TILEBAR) + 2 * h + p
    s = p % NS
    kt = c0 + p * _v16s_av_TK
    if const_expr(NP == 1):
        if h == 1:
            _v16s_vo_bar_arrive(Int32(_v16s_vo_PPBAR), Int32(256))  # head 0 goes first
    _px_mbar_wait(full + s * 8, (p // NS) & 1)
    if kt + _v16s_av_TK > seq:
        _v16s_vo_patch(kbase + s * stage_b, vbase + s * stage_b, kt, seq, c1, jj, lane, lo, hi, p)
    _v16s_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
    _v16s_av_transpose(vbase + s * stage_b, vt_own, h, w, lane)
    _v16s_av_fence_proxy_async()
    warpgroup.wait_group(0)
    if lane == 0:
        _px_mbar_arrive(empty + s * 8)
    if _v16s_av_w_need_mask(kt, seq, c1, WINDOW) != 0:
        _v16s_av_w_mask(acc_S, kt, t, w, seq, c1, WINDOW)
    if const_expr(NP == 1):
        _px_bar_sync(Int32(_v16s_vo_PPBAR) + h, Int32(256))
    _v16s_av_softmax(acc_S, mrun, alpha, c)
    if const_expr(NP == 1):
        if (Int32(h == 0) | Int32(own > 1)) != 0:  # head 1's last softmax lets nobody go
            _v16s_vo_bar_arrive(Int32(_v16s_vo_PPBAR + 1) - h, Int32(256))
    _px_bar_sync(bar, Int32(128))
    _v16s_av_p_to_a(acc_S, tOrP)
    for k in cutlass.range(1, own, unroll=1):
        it = p + NP * k
        s = it % NS
        kt = c0 + it * _v16s_av_TK
        _px_mbar_wait(full + s * 8, (it // NS) & 1)
        if kt + _v16s_av_TK > seq:
            _v16s_vo_patch(kbase + s * stage_b, vbase + s * stage_b, kt, seq, c1, jj, lane, lo, hi, p)
        _v16s_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
        _v16s_av_transpose(vbase + s * stage_b, vt_own + (k & 1) * (_v16s_av_VTR * _v16s_av_TK), h, w, lane)
        _v16s_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, vb + ((k - 1) & 1))
        warpgroup.wait_group(1)
        if lane == 0:
            _px_mbar_arrive(empty + s * 8)
        if _v16s_av_w_need_mask(kt, seq, c1, WINDOW) != 0:
            _v16s_av_w_mask(acc_S, kt, t, w, seq, c1, WINDOW)
        if const_expr(NP == 1):
            _px_bar_sync(Int32(_v16s_vo_PPBAR) + h, Int32(256))
        _v16s_av_softmax(acc_S, mrun, alpha, c)
        if const_expr(NP == 1):
            if (Int32(h == 0) | Int32(k < own - 1)) != 0:
                _v16s_vo_bar_arrive(Int32(_v16s_vo_PPBAR + 1) - h, Int32(256))
        warpgroup.wait_group(0)
        _v16s_av_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))
        if _v16s_av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
            _v16s_av_rescale(acc_O, alpha)
        _v16s_av_p_to_a(acc_S, tOrP)
    _v16s_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, vb + ((own - 1) & 1))
    warpgroup.wait_group(0)


@cute.jit
def _v16s_vo_consumer(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mKs: cute.Tensor, mVs: cute.Tensor,
                 mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32, theta: Float32,
                 tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK: cute.Tensor, sVt: cute.Tensor,
                 sQ: cute.Tensor, kbase: Int32, vbase: Int32, vtbase: Int32, full: Int32, empty: Int32,
                 stage: Int32, mls: Int32, gate: Int32, tid: Int32, cw: Int32, b: Int32, pair: Int32, split: Int32,
                 n: Int32, WINDOW: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr,
                 SPLITS: cutlass.Constexpr):
    NP = _v16s_vo_np(SPLITS)
    h = cw & 1
    p = cw >> 1
    ct = tid - 128  # among the 256 NP consumer threads
    tw = ct & 127
    w = tw >> 5
    lane = tw & 31
    t = lane & 3
    kvh = pair * 2 + h
    jj = 4 * h + w
    tq = p * 128 + tw  # among head h's 128 NP consumer threads
    ws, ps = _v16s_vo_query_loads(mQKV, mPos, b, kvh, tq, HQ, HKV, NP)
    nw, npos, nloc = _v16s_vo_new_row_loads(mQKV, mPos, mLoc, b * _v16s_av_L + jj, lane, HQ, HKV)
    _v16s_vo_gate_loads(mQKV, gate, b, split, ct, HQ, HKV, SPLITS)
    ks = _px_ldg_cg_f32(mKs.iterator.toint())
    vs = _px_ldg_cg_f32(mVs.iterator.toint())
    c = scale_log2 * ks
    # rcp.rn of powf, bit-matching _pp_kernel's inv_freq
    inv_freq = _v16s_pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _v16s_av_D)))
    seq, _, c0, c1, ntiles, ns = _v16s_vo_range(n, split, WINDOW, SPLITS)
    own = (ntiles - p + NP - 1) // NP

    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_v16s_av_M, _v16s_av_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_v16s_av_M, _v16s_av_TK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_v16s_av_M, _v16s_av_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    alpha = cute.make_rmem_tensor((2,), Float32)

    qbar = Int32(_v16s_vo_QBAR) + h
    _v16s_vo_queries(ws, ps, sQ.iterator.toint() + h * (_v16s_av_M * _v16s_av_D), inv_freq, tq, NP)
    _v16s_av_fence_proxy_async()
    lo = Int32(0)
    hi = Int32(0)
    if (Int32(c0 <= seq + jj) & Int32(seq + jj < c1)) != 0:  # every parity patches its tiles; parity 0 stores
        lo, hi = _v16s_vo_new_row(nw, npos, nloc, mK, mV, ks, vs, inv_freq, lane, Int32(p == 0), HKV)
    _px_bar_sync(qbar, Int32(128 * NP))  # the head's Q tile is complete
    for i in cutlass.range_constexpr(cute.size(acc_O)):
        acc_O[i] = Float32(0.0)
    for v1 in cutlass.range_constexpr(2):
        mrun[v1] = Float32(_v16s_av_NEG_INF)

    if own > 0:
        _v16s_vo_tiles(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, mrun, alpha, tSrQ, tSrK, tOrP, tOrVt, kbase, vbase,
                  vtbase, full, empty, h, p, w, lane, t, seq, c0, c1, own, c, jj, lo, hi, WINDOW, NP)
    _v16s_vo_cluster_wait()  # start phase: every cluster CTA runs before DSMEM stores
    if (Int32(ntiles > 0) & Int32(p == 0)) != 0:
        _v16s_vo_push(acc_O, mrun, stage, mls, split, h, w, lane >> 2, t, SPLITS)
    _v16s_av_cp_async_wait_all()
    _v16s_vo_cluster_arrive()
    _px_bar_sync(Int32(_v16s_vo_GATEBAR), Int32(256 * NP))  # every consumer's gates are in
    sg = cute.make_rmem_tensor((8 * -(-_v16s_vo_rpc(SPLITS) // (32 * NP)),), Float32)
    _v16s_vo_gate_sigmoids(sg, gate, ct, SPLITS)
    _v16s_vo_cluster_wait()  # acquire: every split's rows are in this CTA's staging
    _v16s_vo_merge(stage, mls, sg, mOut, vs, b, split, ns, ct, SPLITS)


@cute.kernel
def _v16s_vo_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
               scale_log2: Float32, theta: Float32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
               sK_layout: cute.ComposedLayout, sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout,
               WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr,
               SPLITS: cutlass.Constexpr):
    NP = _v16s_vo_np(SPLITS)
    C = _v16s_vo_CFG[NP]
    rpc = _v16s_vo_rpc(SPLITS)
    tid, _, _ = cute.arch.thread_idx()
    split, b, pair = cute.arch.block_idx()  # split is the CTA's rank in its cluster
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _v16s_av_TK * _v16s_av_ROWB, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _v16s_av_TK * _v16s_av_ROWB, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=2 * NP * _v16s_av_VTB * _v16s_av_VTR * _v16s_av_TK, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=2 * _v16s_av_M * _v16s_av_D, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=C.RB * _v16s_av_TK, byte_alignment=16).toint()
    bars = smem.allocate_array(cutlass.Int64, num_elems=2 * C.NS, byte_alignment=8).toint()
    stage = smem.allocate_array(Float32, num_elems=SPLITS * rpc * _v16s_av_D, byte_alignment=16).toint()
    mls = smem.allocate_array(Float32, num_elems=SPLITS * rpc * 2, byte_alignment=16).toint()
    gate = smem.allocate_array(Uint8, num_elems=rpc * _v16s_av_D * 2, byte_alignment=16).toint()
    n = _v16s_av_ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)  # keys visible to the block's last token
    full = bars
    empty = bars + C.NS * 8
    vtbase = vt_ptr.toint()
    if tid == 0:
        for s in cutlass.range_constexpr(C.NS):
            _px_mbar_init(full + s * 8, Int32(128))
            _px_mbar_init(empty + s * 8, Int32(8))
        _v16s_av_fence_mbar_init()
    if tid < 128:  # rows 64-71 = 1: PV columns 64-71 are row sums
        per = 8 * _v16s_av_TK // 16
        for k in cutlass.range_constexpr(-(-2 * NP * _v16s_av_VTB * per // 128)):
            i = k * 128 + tid
            if i < 2 * NP * _v16s_av_VTB * per:
                _v16s_av_sts128(vtbase + (i // per) * (_v16s_av_VTR * _v16s_av_TK) + 64 * _v16s_av_TK + (i % per) * 16, Int32(_v16s_av_ONES))
        _v16s_av_fence_proxy_async()
    cute.arch.sync_threads()
    _v16s_vo_cluster_arrive_relaxed()  # start phase, waited on before the first DSMEM store
    sK = cute.make_tensor(cute.recast_ptr(k_ptr, sK_layout.inner, dtype=_v16s_av_FP8), sK_layout.outer)
    sVt = cute.make_tensor(cute.recast_ptr(vt_ptr, sVt_layout.inner, dtype=_v16s_av_FP8), sVt_layout.outer)
    sQ = cute.make_tensor(cute.recast_ptr(q_ptr, sQ_layout.inner, dtype=_v16s_av_FP8), sQ_layout.outer)
    wg = cute.arch.make_warp_uniform(tid // 128)
    if wg == 0:
        cute.arch.setmaxregister_decrease(C.PREG)
        _v16s_vo_producer(mK, mV, mPT, ring, k_ptr.toint(), v_ptr.toint(), full, empty, tid, b, pair, split, n, HKV, P,
                     WINDOW, SPLITS)
    else:
        cute.arch.setmaxregister_increase(C.CREG)
        _v16s_vo_consumer(mQKV, mPos, mLoc, mKs, mVs, mK, mV, mOut, scale_log2, theta, tiled_mma_qk, tiled_mma_pv, sK,
                     sVt, sQ, k_ptr.toint(), v_ptr.toint(), vtbase, full, empty, stage, mls, gate, tid, wg - 1, b,
                     pair, split, n, WINDOW, HQ, HKV, SPLITS)


@cute.jit
def _v16s_vo_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
               scale_log2: Float32, theta: Float32, stream, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    C = _v16s_vo_C
    K = cute.nvgpu.OperandMajorMode.K
    rmem = warpgroup.OperandSource.RMEM
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_v16s_av_FP8, _v16s_av_FP8, K, K, Float32, (1, 1, 1), (_v16s_av_M, _v16s_av_TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(_v16s_av_FP8, _v16s_av_FP8, K, K, Float32, (1, 1, 1), (_v16s_av_M, _v16s_av_VTR),
                                                     a_source=rmem)
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _v16s_av_FP8),
                                   (_v16s_av_TK, _v16s_av_ROWB, C.NS), (0, 1, 2))
    vt_kind = kinds.K_SW64
    sVt_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(vt_kind, _v16s_av_FP8),
                                    (_v16s_av_VTR, _v16s_av_TK, 2 * _v16s_vo_np(SPLITS) * _v16s_av_VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _v16s_av_FP8), (_v16s_av_M, _v16s_av_D, 2),
                                   (0, 1, 2))
    _v16s_vo_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mOut, scale_log2, theta, tiled_mma_qk, tiled_mma_pv,
               sK_layout, sVt_layout, sQ_layout, WINDOW, P, HQ, HKV, SPLITS).launch(
        grid=(SPLITS, mLen.shape[0], HKV // 2), block=(_v16s_vo_threads(_v16s_vo_np(SPLITS)), 1, 1), cluster=(SPLITS, 1, 1),
        smem=_v16s_vo_smem_bytes(SPLITS), stream=stream, min_blocks_per_mp=C.OCC, preferred_smem_carveout=100)


def _v16s_vo_get(WINDOW, P, HQ, HKV, SPLITS):
    key = (WINDOW, P, HQ, HKV, SPLITS)
    fn = _v16s_vo_compiled.get(key)
    if fn is None:
        assert WINDOW > 0 and HQ == _v16s_av_G * HKV and HKV == 2 and 1 <= SPLITS <= _v16s_vo_MAX_SPLITS, key
        assert _v16s_vo_rpc(SPLITS) <= 4 * 32 and _v16s_vo_smem_bytes(SPLITS) + 1024 <= 228 * 1024, key
        D = _v16s_av_D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        cols = (2 * HQ + 2 * HKV) * D
        fn = cute.compile(
            _v16s_vo_launch,
            _v16s_av_fake(cutlass.BFloat16, (tokens, cols), (cols, 1)),
            _v16s_av_fake(Int64, (tokens,), (1,)),
            _v16s_av_fake(Int64, (tokens,), (1,)),
            _v16s_av_fake(Int32, (batch,), (1,)),
            _v16s_av_fake(Int32, (batch, width), (width, 1)),
            _v16s_av_fake(Float32, (1,), (1,)),
            _v16s_av_fake(Float32, (1,), (1,)),
            _v16s_av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _v16s_av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _v16s_av_fake(cutlass.BFloat16, (batch, _v16s_av_L, HQ * D), (_v16s_av_L * HQ * D, HQ * D, 1)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            WINDOW, P, HQ, HKV, SPLITS, options="--enable-tvm-ffi")
        _v16s_vo_compiled[key] = fn
    return fn


_v16s_vo_HEADS = (16, 2, 64)
_v16s_vo_LOG2E = math.log2(math.e)


def _v16s_vo_covers(data, window):
    cfg = data["config"]
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == _v16s_vo_HEADS and cfg["page_size"] == 1
            and cfg["q_len"] == _v16s_av_L and cfg["window"] == window and bool(cfg["rope_theta"]))


def _v16s_vo_out(data):
    hq, _, d = _v16s_vo_HEADS
    return torch.empty((data["config"]["batch"], _v16s_av_L, hq * d), dtype=torch.bfloat16, device=data["qkv"].device)


def _v16s_vo_step(data, fn, out):
    cfg = data["config"]
    hkv, d = cfg["num_kv_heads"], cfg["head_dim"]
    fn(data["qkv"].contiguous().view(cfg["batch"] * _v16s_av_L, -1), data["positions"], data["cache_loc"],
       data["cache_seqlens"], data["page_table"], data["k_scale"].view(1), data["v_scale"].view(1),
       data["k_cache"].view(torch.uint8).view(-1, hkv * d), data["v_cache"].view(torch.uint8).view(-1, hkv * d), out,
       cfg["sm_scale"] * cfg["qk_scale_factor"] * _v16s_vo_LOG2E, float(cfg["rope_theta"]))
    return out


# A larger batch runs the top's instance, which is correct at any batch.
def _v16s_vo_plan_for(window, cfg):
    hq, hkv, _ = _v16s_vo_HEADS
    fns = [_v16s_vo_get(window, 1, hq, hkv, _v16s_vo_launch_config(dict(cfg, batch=b))[0]) for b in range(1, cfg["batch"] + 1)]

    def plan(data):
        if not _v16s_vo_covers(data, window):
            return _fb_attention(data)
        return _v16s_vo_step(data, fns[min(data["config"]["batch"], len(fns)) - 1], _v16s_vo_out(data))

    return plan


_v16s_ce_HEADS = (16, 2, 64)


def _v16s_ce_vo(L, window, cfg, width):
    assert L == 8 and window, ("verify_onestep serves sliding verify blocks", L, window)
    return _v16s_vo_plan_for(window, cfg)


_v16s_ROW = (8, 2048, 16, 86008)


def _v16s_build():
    q_len, window, batch, width = _v16s_ROW
    hq, hkv, d = _v16s_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _v16s_ce_vo(q_len, window, cfg, width)


_v16s_PLAN = _v16s_build()

# ==== module cell_v32s (d69acdc53066) ====

# prefix: _v32s_
"""Scored cell v32s (q_len 8, sliding, batch 32): its own copy of v19's vo path, from work/w14/gen_cells.py.
_v32s_xx_name is v19's _xx_name in work/v19src (pp prep.py, av attn_verify.py, cb combine.py, vo verify_onestep.py, ce
cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import collections
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup
import math
import cutlass.utils


_v32s_pp_EPS = 1e-5


# Volatile: program order, so all loads go out first.
@dsl_user_op
def _v32s_pp_ldg16(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v32s_pp_ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64)], "ld.global.nc.s64 $0, [$1];", "=l,l", side_effects=True))


@dsl_user_op
def _v32s_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v32s_pp_f32_s64(v: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Int64)], "cvt.rn.f32.s64 $0, $1;", "=f,l"))


def _v32s_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_v32s_pp_mul = _v32s_pp_binop("mul")
_v32s_pp_add = _v32s_pp_binop("add")
_v32s_pp_sub = _v32s_pp_binop("sub")


@dsl_user_op
def _v32s_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _v32s_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v32s_pp_shfl_idx_f32(v: Float32, src: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32), _px_ir(src, Int32)],
                           "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", side_effects=True))


@dsl_user_op
def _v32s_pp_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(lo, Float32), _px_ir(hi, Float32)], "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _v32s_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


# Bit-exact libdevice sincosf, finite |a| < 2^32.
@dsl_user_op
def _v32s_pp_sincos(a: Float32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(a, Float32)], """{
	.reg .pred %pp_slow, %pp_any, %pp_neg, %pp_flip, %pp_odd, %pp_s2, %pp_c2;
	.reg .b32 %pp_a, %pp_j, %pp_js, %pp_e, %pp_m, %pp_w, %pp_c, %pp_p4, %pp_p5, %pp_p6, %pp_sh, %pp_hi, %pp_lo;
	.reg .b32 %pp_q, %pp_t, %pp_y, %pp_s;
	.reg .f32 %pp_fj, %pp_r, %pp_rs, %pp_z, %pp_cp, %pp_t3, %pp_sp, %pp_a1, %pp_a2;
	.reg .b64 %pp_v;
	.reg .f64 %pp_d;
	mul.rn.f32 %pp_z, $2, 0f3F22F983;
	cvt.rni.s32.f32 %pp_j, %pp_z;
	cvt.rn.f32.s32 %pp_fj, %pp_j;
	fma.rn.f32 %pp_r, %pp_fj, 0fBFC90FDA, $2;
	fma.rn.f32 %pp_r, %pp_fj, 0fB3A22168, %pp_r;
	fma.rn.f32 %pp_r, %pp_fj, 0fA7C234C5, %pp_r;
	abs.f32 %pp_z, $2;
	setp.ge.f32 %pp_slow, %pp_z, 0f47CE4780;
	vote.sync.any.pred %pp_any, %pp_slow, 0xffffffff;
	@!%pp_any bra.uni pp_sincos_poly;
	mov.b32 %pp_a, $2;
	shr.u32 %pp_e, %pp_a, 23;
	shl.b32 %pp_m, %pp_a, 8;
	or.b32 %pp_m, %pp_m, 0x80000000;
	mov.b32 %pp_w, 0x3C439041;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, 0;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xDB629599;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xF534DDC0;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xFC2757D1;
	mad.lo.cc.u32 %pp_t, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0x4E441529;
	mad.lo.cc.u32 %pp_p4, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_c, %pp_w, %pp_m, 0;
	mov.b32 %pp_w, 0xA2F9836E;
	mad.lo.cc.u32 %pp_p5, %pp_w, %pp_m, %pp_c;
	madc.hi.u32 %pp_p6, %pp_w, %pp_m, 0;
	and.b32 %pp_sh, %pp_e, 31;
	shf.l.wrap.b32 %pp_hi, %pp_p5, %pp_p6, %pp_sh;
	shf.l.wrap.b32 %pp_lo, %pp_p4, %pp_p5, %pp_sh;
	shr.u32 %pp_q, %pp_hi, 30;
	shf.l.wrap.b32 %pp_y, %pp_lo, %pp_hi, 2;
	shl.b32 %pp_lo, %pp_lo, 2;
	shr.u32 %pp_t, %pp_y, 31;
	add.s32 %pp_q, %pp_t, %pp_q;
	neg.s32 %pp_t, %pp_q;
	setp.lt.s32 %pp_neg, %pp_a, 0;
	selp.b32 %pp_js, %pp_t, %pp_q, %pp_neg;
	xor.b32 %pp_t, %pp_y, %pp_a;
	shr.s32 %pp_s, %pp_y, 31;
	xor.b32 %pp_y, %pp_s, %pp_y;
	xor.b32 %pp_lo, %pp_s, %pp_lo;
	mov.b64 %pp_v, {%pp_lo, %pp_y};
	cvt.rn.f64.s64 %pp_d, %pp_v;
	mul.rn.f64 %pp_d, %pp_d, 0d3BF921FB54442D19;
	cvt.rn.f32.f64 %pp_rs, %pp_d;
	neg.f32 %pp_z, %pp_rs;
	setp.lt.s32 %pp_flip, %pp_t, 0;
	selp.f32 %pp_rs, %pp_z, %pp_rs, %pp_flip;
	selp.f32 %pp_r, %pp_rs, %pp_r, %pp_slow;
	selp.b32 %pp_j, %pp_js, %pp_j, %pp_slow;
pp_sincos_poly:
	mul.rn.f32 %pp_z, %pp_r, %pp_r;
	fma.rn.f32 %pp_cp, %pp_z, 0f37CBAC00, 0fBAB607ED;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3D2AAABB;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0fBEFFFFFF;
	fma.rn.f32 %pp_cp, %pp_cp, %pp_z, 0f3F800000;
	fma.rn.f32 %pp_t3, %pp_z, %pp_r, 0f00000000;
	fma.rn.f32 %pp_sp, %pp_z, 0fB94D4153, 0f3C0885E4;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_z, 0fBE2AAAA8;
	fma.rn.f32 %pp_sp, %pp_sp, %pp_t3, %pp_r;
	and.b32 %pp_t, %pp_j, 1;
	setp.ne.b32 %pp_odd, %pp_t, 0;
	selp.f32 %pp_a1, %pp_cp, %pp_sp, %pp_odd;
	selp.f32 %pp_a2, %pp_sp, %pp_cp, %pp_odd;
	and.b32 %pp_t, %pp_j, 2;
	setp.eq.b32 %pp_s2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a1;
	selp.f32 $0, %pp_a1, %pp_z, %pp_s2;
	add.s32 %pp_t, %pp_j, 1;
	and.b32 %pp_t, %pp_t, 2;
	setp.eq.b32 %pp_c2, %pp_t, 0;
	neg.f32 %pp_z, %pp_a2;
	selp.f32 $1, %pp_a2, %pp_z, %pp_c2;
	}""", "=f,=f,f")
    return _px_unpack(st, Float32, 2)


_v32s_av_D = 64
_v32s_av_G = 8
_v32s_av_L = 8
_v32s_av_M = _v32s_av_L * _v32s_av_G
_v32s_av_ROWB = 128  # bytes/key: 2 kv heads x 64 e4m3
_v32s_av_VTR = 72  # 64 dims + 8 rows of ones
_v32s_av_TK = 64
_v32s_av_VTB = 2
_v32s_av_THREADS = 384
# LA: entries fetched LA tiles ahead. RB: entry ring, in tiles. LREG: 65536 / (OCC 384), down to 8.
_v32s_av_Cfg = collections.namedtuple("_v32s_av_Cfg", "NS LA RB OCC PREG CREG LREG")
_v32s_av_FULL = _v32s_av_Cfg(NS=4, LA=3, RB=8, OCC=2, PREG=32, CREG=104, LREG=80)
_v32s_av_SLIDING = _v32s_av_Cfg(NS=8, LA=2, RB=16, OCC=1, PREG=40, CREG=232, LREG=168)
_v32s_av_FP8 = cutlass.Float8E4M3FN
_v32s_av_ONES = 0x38383838  # four e4m3 1.0


_v32s_av_NEG_INF = float("-inf")


assert _v32s_av_TK in (64, 128)
for _v32s_av_c in (_v32s_av_FULL, _v32s_av_SLIDING):
    assert _v32s_av_c.PREG * 128 + _v32s_av_c.CREG * 256 == _v32s_av_c.LREG * _v32s_av_THREADS, ("setmaxnreg budget", _v32s_av_c)
    assert _v32s_av_c.LREG * _v32s_av_THREADS * _v32s_av_c.OCC <= 65536, ("registers break the occupancy", _v32s_av_c)
    assert _v32s_av_c.LA < _v32s_av_c.NS and _v32s_av_c.RB >= 2 * _v32s_av_c.LA, ("producer ring distances", _v32s_av_c)
    assert _v32s_av_c.RB & (_v32s_av_c.RB - 1) == 0, _v32s_av_c


# Tile j's dkey slot is rewritten only once tile j + RB - LA - 1 - NS >= j is freed.
assert _v32s_av_FULL.RB >= _v32s_av_FULL.LA + 1 + _v32s_av_FULL.NS, "dynamic key ring distance"


@dsl_user_op
def _v32s_av_ldg_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.cg.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _v32s_av_sts64(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Int32), _px_ir(b, Int32)], "st.shared.v2.b32 [$0], {$1, $2};",
            "r,r,r", side_effects=True)


@dsl_user_op
def _v32s_av_cp_async4(dst: Int32, src: Int64, size: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32)],
            "cp.async.ca.shared.global [$0], [$1], 4, $2;", "r,l,r", side_effects=True)


def _v32s_av_cp_async_wait_all():
    cute.arch.inline_ptx("cp.async.wait_all;")


def _v32s_av_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _v32s_av_fence_mbar_init():
    cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")


@dsl_user_op
def _v32s_av_sts128(addr: Int32, v: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int32)], "st.shared.v4.b32 [$0], {$1, $1, $1, $1};", "r,r",
            side_effects=True)


@dsl_user_op
def _v32s_av_ldsm4t(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int32)],
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v32s_av_stsm4(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Int32) for v in (a, b, c, d)],
            "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", side_effects=True)


@dsl_user_op
def _v32s_av_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _v32s_av_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _v32s_av_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _v32s_av_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _v32s_av_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v32s_av_exp2_fma(s: Float32, c: Float32, bias: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (s, c, bias)],
                           "{\n\t.reg .f32 a;\n\tfma.rn.f32 a, $1, $2, $3;\n\tex2.approx.ftz.f32 $0, a;\n\t}",
                           "=f,f,f,f"))


@dsl_user_op
def _v32s_av_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _v32s_av_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _v32s_av_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _v32s_av_f16x4_e4m3x4(x: Int32, y: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32), _px_ir(y, Int32)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f16x2 lo, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f16x2 hi, $2;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,r,r"))


@cute.jit
def _v32s_av_vt_swizzle(n: Int32) -> Int32:
    sw = n & 7
    if const_expr(_v32s_av_TK == 64):
        sw = (n >> 1) & 3
    return sw


@cute.jit
def _v32s_av_transpose(vst: Int32, vt: Int32, h: Int32, warp: Int32, lane: Int32):
    m = lane >> 3
    n = 16 * warp + (lane & 7) + 8 * (m & 1)
    sw = _v32s_av_vt_swizzle(n)
    src = vst + lane * _v32s_av_ROWB + (((h * 4 + warp) ^ (lane & 7)) << 4)
    r = [_v32s_av_ldsm4t(src + kq * 32 * _v32s_av_ROWB) for kq in range(_v32s_av_TK // 32)]
    for kq in cutlass.range_constexpr(_v32s_av_TK // 32):
        a = _v32s_av_prmt(r[kq][0], r[kq][1], 0x6420)
        b = _v32s_av_prmt(r[kq][0], r[kq][1], 0x7531)
        c = _v32s_av_prmt(r[kq][2], r[kq][3], 0x6420)
        d = _v32s_av_prmt(r[kq][2], r[kq][3], 0x7531)
        _v32s_av_stsm4(vt + n * _v32s_av_TK + (((2 * kq + (m >> 1)) ^ sw) << 4), a, b, c, d)


@cute.jit
def _v32s_av_softmax(acc: cute.Tensor, mrun: cute.Tensor, alpha: cute.Tensor, c: Float32):
    for v1 in cutlass.range_constexpr(2):
        part = [acc[2 * v1 + v0 + 4 * k] for v0 in range(2) for k in range(2)]
        for cc in cutlass.range_constexpr(2, _v32s_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                q = v0 * 2 + (cc & 1)
                part[q] = _v32s_av_fmax(part[q], acc[2 * v1 + v0 + 4 * cc])
        mx = _v32s_av_fmax(_v32s_av_fmax(part[0], part[1]), _v32s_av_fmax(part[2], part[3]))
        mx = _v32s_av_fmax(mx, _px_shfl_xor_f32(mx, Int32(1)))
        mx = _v32s_av_fmax(mx, _px_shfl_xor_f32(mx, Int32(2)))
        m_old = mrun[v1]
        m_new = _v32s_av_fmax(m_old, mx * c)
        m_use = _v32s_av_finite_or_zero(m_new)
        alpha[v1] = _v32s_av_ex2(m_old - m_use)
        mrun[v1] = m_new
        bias = Float32(8.0) - m_use
        for cc in cutlass.range_constexpr(_v32s_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                i = 2 * v1 + v0 + 4 * cc
                acc[i] = _v32s_av_exp2_fma(acc[i], c, bias)


@cute.jit
def _v32s_av_p_to_a(acc: cute.Tensor, tOrP: cute.Tensor):
    p32 = cute.recast_tensor(tOrP, Int32)
    for kb in cutlass.range_constexpr(_v32s_av_TK // 32):
        for v1 in cutlass.range_constexpr(2):
            for hh in cutlass.range_constexpr(2):
                i = 16 * kb + 2 * v1 + 8 * hh
                p32[4 * kb + v1 + 2 * hh] = _v32s_av_e4m3x4(acc[i], acc[i + 1], acc[i + 4], acc[i + 5])


@cute.jit
def _v32s_av_rescale(acc_O: cute.Tensor, alpha: cute.Tensor):
    for c in cutlass.range_constexpr(_v32s_av_VTR // 8):
        for v1 in cutlass.range_constexpr(2):
            for v0 in cutlass.range_constexpr(2):
                i = v0 + 2 * v1 + 4 * c
                acc_O[i] = acc_O[i] * alpha[v1]


@cute.jit
def _v32s_av_qk(tiled_mma_qk: cute.TiledMma, acc_S: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, h: Int32,
           s: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_qk.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in cutlass.range_constexpr(2):
        cute.gemm(atom, acc_S, tSrQ[None, None, kq, h], tSrK[None, None, 2 * h + kq, s], acc_S)
        atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _v32s_av_pv(tiled_mma_pv: cute.TiledMma, acc_O: cute.Tensor, tOrP: cute.Tensor, tOrVt: cute.Tensor, buf: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_pv.op)
    atom.set(warpgroup.Field.ACCUMULATE, True)
    for k in cutlass.range_constexpr(_v32s_av_TK // 32):
        cute.gemm(atom, acc_O, tOrP[None, None, k], tOrVt[None, None, k, buf], acc_O)
    warpgroup.commit_group()


@cute.jit
def _v32s_av_w_mask(acc: cute.Tensor, kt: Int32, t: Int32, w: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr):
    for v1 in cutlass.range_constexpr(2):
        j = 2 * w + v1
        hi = cutlass.min(c1 - 1, seq + j)
        lo = Int32(0)
        if const_expr(WINDOW > 0):
            lo = seq + j - (WINDOW - 1)
        for c in cutlass.range_constexpr(_v32s_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                key = kt + 2 * t + v0 + 8 * c
                i = v0 + 2 * v1 + 4 * c
                acc[i] = _v32s_av_keep_or_ninf(Int32(key <= hi) & Int32(key >= lo), acc[i])


@cute.jit
def _v32s_av_w_need_mask(kt: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr) -> Int32:
    need = Int32(kt + _v32s_av_TK > cutlass.min(c1, seq + 1))
    if const_expr(WINDOW > 0):
        need = need | Int32(kt < seq + (_v32s_av_L - 1) - (WINDOW - 1))
    return need


def _v32s_av_fake(dtype, shape, stride):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


_v32s_cb_EPS = 1e-5


@dsl_user_op
def _v32s_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v32s_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v32s_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _v32s_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _v32s_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


_v32s_vo_CFG = {1: _v32s_av_SLIDING, 2: _v32s_av_Cfg(NS=8, LA=2, RB=16, OCC=1, PREG=32, CREG=112, LREG=96)}
_v32s_vo_C = _v32s_vo_CFG[1]
_v32s_vo_NP2_SPLITS = 3  # the most SPLITS whose heads get two consumers
_v32s_vo_ROWS = _v32s_av_L * 16
_v32s_vo_MAX_SPLITS = 8
_v32s_vo_QBAR = 2  # + h: head h's two consumers (Q tile, pair merge)
_v32s_vo_TILEBAR = 4  # + 2 h + p: one consumer's V^T buffers
_v32s_vo_PATCHBAR = 8  # + p: parity p's two consumers after a new-key patch
_v32s_vo_GATEBAR = 10  # all consumers: every gate is in shared memory
_v32s_vo_PPBAR = 11  # + h: head h's turn at the softmax (NP 1)
# Clusters resident at once by size on the H200 (132 SMs, one CTA per SM).
_v32s_vo_CAP_H200 = {2: 66, 3: 39, 4: 30, 5: 22, 6: 17, 7: 15, 8: 15}
_v32s_vo_SMS = 132
# Batches whose splits merge through global memory instead of a cluster: (splits) by batch. Their CTAs, one per SM,
# all fit the H200 at once, which the split barrier's spin needs.
_v32s_vo_GLOBAL = {b: 4 for b in (31, 32, 33)}
_v32s_vo_SPIN_LIMIT = 1 << 22
_v32s_vo_NUM_COUNTERS = 64


_v32s_vo_compiled = {}
_v32s_vo_COUNTERS = None


# The split barriers' counters, one per request: zeroed once, and back at 0 after every launch.
def _v32s_vo_counters():
    global _v32s_vo_COUNTERS
    if _v32s_vo_COUNTERS is None:
        _v32s_vo_COUNTERS = torch.zeros(_v32s_vo_NUM_COUNTERS, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _v32s_vo_COUNTERS


# SPLITS 1 keeps one consumer: two need 234624 B of smem, over the per-CTA opt-in limit.
def _v32s_vo_np(splits):
    return 2 if 2 <= splits <= _v32s_vo_NP2_SPLITS else 1


def _v32s_vo_threads(np_):
    return 128 * (1 + 2 * np_)


assert all((C.NS, C.LA, C.RB, C.OCC) == (_v32s_vo_C.NS, _v32s_vo_C.LA, _v32s_vo_C.RB, 1)
           and C.PREG * 128 + C.CREG * 256 * np_ == C.LREG * _v32s_vo_threads(np_) for np_, C in _v32s_vo_CFG.items())


def _v32s_vo_rpc(splits):
    return -(-_v32s_vo_ROWS // splits)


def _v32s_vo_smem_bytes(splits):
    C = _v32s_vo_C
    rpc = _v32s_vo_rpc(splits)
    return (2 * C.NS * _v32s_av_TK * _v32s_av_ROWB + 2 * _v32s_vo_np(splits) * _v32s_av_VTB * _v32s_av_VTR * _v32s_av_TK + 2 * _v32s_av_M * _v32s_av_D
            + C.RB * _v32s_av_TK * 4
            + 2 * C.NS * 8 + splits * rpc * (_v32s_av_D + 2) * 4 + rpc * _v32s_av_D * 2 + 4096)


def _v32s_vo_launch_config(cfg):
    """(SPLITS, GLOBAL): the batch's entry of _vo_GLOBAL, or the most splits whose clusters fit the GPU at once."""
    clusters = cfg["batch"] * (cfg["num_kv_heads"] // 2)
    if cfg["batch"] in _v32s_vo_GLOBAL:
        splits = _v32s_vo_GLOBAL[cfg["batch"]]
        assert clusters * splits <= _v32s_vo_SMS, (cfg, "the split barrier needs every CTA resident")
        return splits, True
    tiles = -(-(cfg["window"] + _v32s_av_L - 1) // _v32s_av_TK)
    splits = 1
    for s in range(2, min(_v32s_vo_MAX_SPLITS, tiles) + 1):
        if clusters <= _v32s_vo_CAP_H200[s]:
            splits = s
    return splits, False


@cute.jit
def _v32s_vo_range(n: Int32, split: Int32, WINDOW: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    seq = n - _v32s_av_L
    lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    tiles = (n - lo0 + _v32s_av_TK - 1) // _v32s_av_TK
    q = tiles // SPLITS
    r = tiles - q * SPLITS
    t0 = split * q + cutlass.min(split, r)
    ntiles = q + Int32(split < r)
    c0 = lo0 + t0 * _v32s_av_TK
    c1 = cutlass.min(n, c0 + ntiles * _v32s_av_TK)
    return seq, lo0, c0, c1, ntiles, cutlass.min(tiles, Int32(SPLITS))


@dsl_user_op
def _v32s_vo_mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int32), _px_ir(rank, Int32)], "mapa.shared::cluster.u32 $0, $1, $2;",
                         "=r,r,r"))


@dsl_user_op
def _v32s_vo_st_cluster_v4(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Float32), _px_ir(b, Float32), _px_ir(c, Float32),
                   _px_ir(d, Float32)], "st.shared::cluster.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f",
            side_effects=True)


@dsl_user_op
def _v32s_vo_st_cluster_v2(addr: Int32, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Float32), _px_ir(b, Float32)],
            "st.shared::cluster.v2.f32 [$0], {$1, $2};", "r,f,f", side_effects=True)


def _v32s_vo_cluster_arrive_relaxed():
    cute.arch.inline_ptx("barrier.cluster.arrive.relaxed.aligned;")


def _v32s_vo_cluster_arrive():
    cute.arch.inline_ptx("barrier.cluster.arrive.release.aligned;")


def _v32s_vo_cluster_wait():
    cute.arch.inline_ptx("barrier.cluster.wait.acquire.aligned;")


@dsl_user_op
def _v32s_vo_lds_v2_f32(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(addr, Int32)],
                 "ld.shared.v2.f32 {$0, $1}, [$2];", "=f,=f,r", side_effects=True)
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v32s_vo_lds_v4_f32(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int32)],
                 "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _v32s_vo_sel_i64(p: Int32, a: Int64, b: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(p, Int32), _px_ir(a, Int64), _px_ir(b, Int64)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b64 $0, $2, $3, q;\n\t}", "=l,r,l,l"))


@dsl_user_op
def _v32s_vo_generic(saddr: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(saddr, Int32)],
                         "{\n\t.reg .u64 a;\n\tcvt.u64.u32 a, $1;\n\tcvta.shared.u64 $0, a;\n\t}", "=l,r"))


@dsl_user_op
def _v32s_vo_st_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64), _px_ir(a, Float32), _px_ir(b, Float32), _px_ir(c, Float32),
                   _px_ir(d, Float32)], "st.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", side_effects=True)


@dsl_user_op
def _v32s_vo_st_v2_f32(addr: Int64, a: Float32, b: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64), _px_ir(a, Float32), _px_ir(b, Float32)], "st.v2.f32 [$0], {$1, $2};",
            "l,f,f", side_effects=True)


@dsl_user_op
def _v32s_vo_ld_v2_f32(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(addr, Int64)],
                 "ld.relaxed.gpu.v2.f32 {$0, $1}, [$2];", "=f,=f,l", side_effects=True)
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v32s_vo_ld_v4_f32(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64)],
                 "ld.relaxed.gpu.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _px_unpack(st, Float32, 4)


# The request's split barrier: one counter per request, back at 0 after every launch. Split 0 adds
# 2^31 - (SPLITS - 1) and the others 1, so bit 31 turns on with the last arrival; each CTA adds the same again once
# it has seen bit 31, which turns it off only after the last departure, at 0.
def _v32s_vo_red_add_fn(sem):
    @dsl_user_op
    def f(addr: Int64, v: Int32, *, loc=None, ip=None):
        _px_asm(None, [_px_ir(addr, Int64), _px_ir(v, Int32)], f"red.{sem}.gpu.global.add.u32 [$0], $1;", "l,r",
                side_effects=True)
    return f


_v32s_vo_red_add_release = _v32s_vo_red_add_fn("release")
_v32s_vo_red_add_relaxed = _v32s_vo_red_add_fn("relaxed")


@dsl_user_op
def _v32s_vo_spin_bit31(addr: Int64, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)],
            "{\n\t.reg .pred p;\n\t.reg .b32 v, i;\n\tmov.b32 i, 0;\n"
            "VO_SPIN:\n\tld.acquire.gpu.global.b32 v, [$0];\n\tsetp.lt.s32 p, v, 0;\n\t@p bra.uni VO_DONE;\n\t"
            f"add.s32 i, i, 1;\n\tsetp.lt.s32 p, i, {_v32s_vo_SPIN_LIMIT};\n\t@p bra.uni VO_SPIN;\n\ttrap;\n"
            "VO_DONE:\n\t}", "l", side_effects=True)


@cute.jit
def _v32s_vo_norm_rope(w, sn: Float32, cs: Float32, c: Int32):
    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _v32s_pp_bf16x2(w[i])
        x += [lo, hi]
    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(4 >> m))
    r = _px_rsqrt(_v32s_pp_add(ss * Float32(1.0 / _v32s_av_D), Float32(_v32s_pp_EPS)))
    n = [_v32s_pp_mul(v, r) for v in x]
    y = []
    for j in cutlass.range_constexpr(4):
        s = _v32s_pp_shfl_idx_f32(sn, c * 4 + j)
        co = _v32s_pp_shfl_idx_f32(cs, c * 4 + j)
        e, o = n[2 * j], n[2 * j + 1]
        y += [_v32s_pp_sub(_v32s_pp_mul(e, co), _v32s_pp_mul(o, s)), _v32s_pp_add(_v32s_pp_mul(e, s), _v32s_pp_mul(o, co))]
    return x, y


@cute.jit
def _v32s_vo_new_row_loads(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, tok: Int32, lane: Int32,
                      HQ: cutlass.Constexpr, HKV: cutlass.Constexpr):
    width = (2 * HQ + 2 * HKV) * _v32s_av_D
    w = _v32s_pp_ldg16(mQKV.iterator.toint() + (Int64(tok) * width + HQ * _v32s_av_D + lane * 8) * 2)
    pos = _v32s_pp_ldg_i64(mPos.iterator.toint() + Int64(tok) * 8)
    loc = _v32s_pp_ldg_i64(mLoc.iterator.toint() + Int64(tok) * 8)
    return w, pos, loc


# e4m3 RNE satfinite, bit-matching _pp_kernel's cache rows.
@cute.jit
def _v32s_vo_new_row(w, pos: Int64, loc: Int64, mK: cute.Tensor, mV: cute.Tensor, ks: Float32, vs: Float32,
                inv_freq: Float32, lane: Int32, store: Int32, HKV: cutlass.Constexpr):
    sn, cs = _v32s_pp_sincos(_v32s_pp_mul(_v32s_pp_f32_s64(pos), inv_freq))
    x, y = _v32s_vo_norm_rope(w, sn, cs, lane & 7)
    is_k = lane < 16
    sc = Float32(cutlass.select_(is_k, ks, vs))
    rs = _v32s_pp_rcp(sc)
    q = [_v32s_pp_div(Float32(cutlass.select_(is_k, y[i], x[i])), sc, rs) for i in range(8)]
    lo = _v32s_pp_e4m3x4(q[0], q[1], q[2], q[3])
    hi = _v32s_pp_e4m3x4(q[4], q[5], q[6], q[7])
    kc = mK.iterator.toint()
    base = mV.iterator.toint() + Int64(Int32(is_k)) * (kc - mV.iterator.toint())
    if store != 0:
        _px_stg_v2(base + loc * (HKV * _v32s_av_D) + Int64((lane & 15) * 8), lo, hi)
    return lo, hi


@cute.jit
def _v32s_vo_query_loads(mQKV: cute.Tensor, mPos: cute.Tensor, b: Int32, kvh: Int32, tw: Int32, HQ: cutlass.Constexpr,
                    HKV: cutlass.Constexpr, NP: cutlass.Constexpr):
    width = (2 * HQ + 2 * HKV) * _v32s_av_D
    ws, ps = [], []
    for u in cutlass.range_constexpr(_v32s_av_M * _v32s_av_D // 8 // (128 * NP)):
        i = u * (128 * NP) + tw
        r = i >> 3
        tok = b * _v32s_av_L + (r >> 3)
        ws.append(_v32s_pp_ldg16(mQKV.iterator.toint() + (Int64(tok) * width + (kvh * _v32s_av_G + (r & 7)) * _v32s_av_D
                                                     + 8 * (i & 7)) * 2))
        ps.append(_v32s_pp_ldg_i64(mPos.iterator.toint() + Int64(tok) * 8))
    return ws, ps


# Rounded to f16, then e4m3, exactly as attn_verify rounds qf.
@cute.jit
def _v32s_vo_queries(ws, ps, qbase: Int32, inv_freq: Float32, tw: Int32, NP: cutlass.Constexpr):
    for u in cutlass.range_constexpr(_v32s_av_M * _v32s_av_D // 8 // (128 * NP)):
        i = u * (128 * NP) + tw
        r = i >> 3
        cq = i & 7
        sn, cs = _v32s_pp_sincos(_v32s_pp_mul(_v32s_pp_f32_s64(ps[u]), inv_freq))
        _, y = _v32s_vo_norm_rope(ws[u], sn, cs, cq)
        _v32s_av_sts64(qbase + r * _v32s_av_D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8,
                  _v32s_av_f16x4_e4m3x4(_v32s_pp_f16x2(y[0], y[1]), _v32s_pp_f16x2(y[2], y[3])),
                  _v32s_av_f16x4_e4m3x4(_v32s_pp_f16x2(y[4], y[5]), _v32s_pp_f16x2(y[6], y[7])))


@cute.jit
def _v32s_vo_gate_loads(mQKV: cute.Tensor, gate: Int32, b: Int32, split: Int32, tw: Int32, HQ: cutlass.Constexpr,
                   HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    rpc = _v32s_vo_rpc(SPLITS)
    width = (2 * HQ + 2 * HKV) * _v32s_av_D
    nc = 256 * _v32s_vo_np(SPLITS)
    for k in cutlass.range_constexpr(-(-rpc * 8 // nc)):
        c = k * nc + tw
        rl = c >> 3
        row = split * rpc + rl
        if (Int32(rl < rpc) & Int32(row < _v32s_vo_ROWS)) != 0:
            src = (Int64(b * _v32s_av_L + row // HQ) * width + (HQ + 2 * HKV) * _v32s_av_D + (row % HQ) * _v32s_av_D
                   + (c & 7) * 8) * 2
            _px_cp_async16(gate + c * 16, mQKV.iterator.toint() + src, Int32(16))


# Word i at scr + 4 (128 i + tw): the 32 O values (i < 32), row sums (32, 33), maxes (34, 35).
@cute.jit
def _v32s_vo_pair_put(acc_O: cute.Tensor, mrun: cute.Tensor, scr: Int32, tw: Int32):
    for i in cutlass.range_constexpr(32):
        _px_sts_f32(scr + (i * 128 + tw) * 4, acc_O[i])
    for v1 in cutlass.range_constexpr(2):
        _px_sts_f32(scr + ((32 + v1) * 128 + tw) * 4, acc_O[32 + 2 * v1])
        _px_sts_f32(scr + ((34 + v1) * 128 + tw) * 4, mrun[v1])


@cute.jit
def _v32s_vo_pair_merge(acc_O: cute.Tensor, mrun: cute.Tensor, scr: Int32, tw: Int32):
    for v1 in cutlass.range_constexpr(2):
        m1 = _px_lds_f32(scr + ((34 + v1) * 128 + tw) * 4)
        m0 = mrun[v1]
        mn = _v32s_av_fmax(m0, m1)
        mu = _v32s_av_finite_or_zero(mn)
        a0 = _v32s_av_ex2(m0 - mu)
        a1 = _v32s_av_ex2(m1 - mu)
        mrun[v1] = mn
        for cc in cutlass.range_constexpr(8):
            for v0 in cutlass.range_constexpr(2):
                e = v0 + 2 * v1 + 4 * cc
                acc_O[e] = cute.math.fma(acc_O[e], a0, _px_lds_f32(scr + (e * 128 + tw) * 4) * a1)
        e = 32 + 2 * v1
        acc_O[e] = cute.math.fma(acc_O[e], a0, _px_lds_f32(scr + ((32 + v1) * 128 + tw) * 4) * a1)


# Row rs of owner o's staging: in o's shared memory (a cluster), or (GLOBAL) at gO / gML + o's block, laid out the
# same, except a CTA's own rows, which stay in its shared memory.
@cute.jit
def _v32s_vo_push(acc_O: cute.Tensor, mrun: cute.Tensor, stage: Int32, mls: Int32, gO: Int64, gML: Int64, split: Int32,
             h: Int32, w: Int32, g: Int32, t: Int32, SPLITS: cutlass.Constexpr, GLOBAL: cutlass.Constexpr):
    rpc = _v32s_vo_rpc(SPLITS)
    for v1 in cutlass.range_constexpr(2):
        row = (2 * w + v1) * 16 + 8 * h + g
        o = row // rpc
        rs = split * rpc + row - o * rpc
        if const_expr(GLOBAL):
            blk = Int64(o * (SPLITS * rpc) + rs)
            mine = Int32(o == split)
            dst = _v32s_vo_sel_i64(mine, _v32s_vo_generic(stage + rs * (_v32s_av_D * 4) + t * 16),
                                gO + blk * (_v32s_av_D * 4) + t * 16)
            for cp in cutlass.range_constexpr(4):
                e = 2 * v1 + 8 * cp
                _v32s_vo_st_v4_f32(dst + cp * 64, acc_O[e], acc_O[e + 4], acc_O[e + 1], acc_O[e + 5])
            if t == 0:
                _v32s_vo_st_v2_f32(_v32s_vo_sel_i64(mine, _v32s_vo_generic(mls + rs * 8), gML + blk * 8), mrun[v1],
                                acc_O[2 * v1 + 32])
        else:
            dst = _v32s_vo_mapa(stage + rs * (_v32s_av_D * 4) + t * 16, o)
            for cp in cutlass.range_constexpr(4):
                e = 2 * v1 + 8 * cp
                _v32s_vo_st_cluster_v4(dst + cp * 64, acc_O[e], acc_O[e + 4], acc_O[e + 1], acc_O[e + 5])
            if t == 0:
                _v32s_vo_st_cluster_v2(_v32s_vo_mapa(mls + rs * 8, o), mrun[v1], acc_O[2 * v1 + 32])


# 8 lanes a row, 32 NP rows a pass
def _v32s_vo_live_warp(tw: Int32, pss: int, SPLITS: int):
    return (tw >> 5) * 4 + pss * 32 * _v32s_vo_np(SPLITS) < _v32s_vo_rpc(SPLITS)


@cute.jit
def _v32s_vo_gate_sigmoids(sg: cute.Tensor, gate: Int32, tw: Int32, SPLITS: cutlass.Constexpr):
    rpc = _v32s_vo_rpc(SPLITS)
    per = 32 * _v32s_vo_np(SPLITS)
    dg = tw & 7
    for pss in cutlass.range_constexpr(-(-rpc // per)):
        if _v32s_vo_live_warp(tw, pss, SPLITS):
            rl = cutlass.min(pss * per + (tw >> 3), rpc - 1)
            g01 = _px_lds64(gate + rl * (_v32s_av_D * 2) + dg * 8)
            g23 = _px_lds64(gate + rl * (_v32s_av_D * 2) + 64 + dg * 8)
            gv = list(_v32s_cb_bf16x2_f32(g01[0])) + list(_v32s_cb_bf16x2_f32(g01[1])) + list(_v32s_cb_bf16x2_f32(g23[0])) \
                + list(_v32s_cb_bf16x2_f32(g23[1]))
            for i in cutlass.range_constexpr(8):
                sg[pss * 8 + i] = _v32s_cb_sigmoid(gv[i])


# A split past ns holds no rows: its max reads as -inf.
@cute.jit
def _v32s_vo_merge(stage: Int32, mls: Int32, gO: Int64, gML: Int64, sg: cute.Tensor, mOut: cute.Tensor, vs: Float32,
              b: Int32, split: Int32, ns: Int32, tw: Int32, SPLITS: cutlass.Constexpr, GLOBAL: cutlass.Constexpr):
    rpc = _v32s_vo_rpc(SPLITS)
    own = Int64(split * (SPLITS * rpc))
    grp = tw >> 3
    dg = tw & 7
    neg_inf = Float32(_v32s_av_NEG_INF)
    zero = Float32(0.0)
    per = 32 * _v32s_vo_np(SPLITS)
    for pss in cutlass.range_constexpr(-(-rpc // per)):
        if _v32s_vo_live_warp(tw, pss, SPLITS):
            rl = pss * per + grp
            row = split * rpc + rl
            live = Int32(rl < rpc) & Int32(row < _v32s_vo_ROWS)
            rl = cutlass.min(rl, rpc - 1)  # dead row groups use a real slot: shuffles need 32 lanes
            mls_s, o_s = [], []
            for sp in cutlass.range_constexpr(SPLITS):
                rs = sp * rpc + rl
                if const_expr(GLOBAL):
                    mine = Int32(sp == split)
                    mls_s.append(list(_v32s_vo_ld_v2_f32(_v32s_vo_sel_i64(mine, _v32s_vo_generic(mls + rs * 8),
                                                                    gML + (own + rs) * 8))))
                    ga = _v32s_vo_sel_i64(mine, _v32s_vo_generic(stage + rs * (_v32s_av_D * 4) + dg * 16),
                                       gO + (own + rs) * (_v32s_av_D * 4) + dg * 16)
                    o_s.append(list(_v32s_vo_ld_v4_f32(ga)) + list(_v32s_vo_ld_v4_f32(ga + 128)))
                else:
                    mls_s.append(list(_v32s_vo_lds_v2_f32(mls + rs * 8)))
                    oa = stage + rs * (_v32s_av_D * 4) + dg * 16
                    o_s.append(list(_v32s_vo_lds_v4_f32(oa)) + list(_v32s_vo_lds_v4_f32(oa + 128)))
            ms = [Float32(cutlass.select_(ns > sp, mls_s[sp][0], neg_inf)) for sp in range(SPLITS)]
            mx = ms[0]
            for sp in cutlass.range_constexpr(1, SPLITS):
                mx = cute.arch.fmax(mx, ms[sp])
            acc = cute.make_rmem_tensor((8,), Float32)
            for i in cutlass.range_constexpr(8):
                acc[i] = zero
            lsum = zero
            for sp in cutlass.range_constexpr(SPLITS):
                ok = ms[sp] > neg_inf
                wk = _v32s_cb_ex2(cute.arch.fmax(ms[sp] - mx, neg_inf))
                lsum = lsum + wk * Float32(cutlass.select_(ok, mls_s[sp][1], zero))
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + wk * Float32(cutlass.select_(ok, o_s[sp][i], zero))
            inv = vs * _v32s_cb_rcp(lsum)  # lsum >= 2^8: the max's split has l >= 1, times P's 2^8
            o = [_v32s_cb_round_bf16(acc[i] * inv) for i in range(8)]
            ss = o[0] * o[0]
            for i in cutlass.range_constexpr(1, 8):
                ss = cute.math.fma(o[i], o[i], ss)
            for off in (4, 2, 1):
                ss = ss + _px_shfl_xor_f32(ss, Int32(off))
            rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _v32s_av_D, _v32s_cb_EPS))
            y = [(o[i] * rstd) * sg[pss * 8 + i] for i in range(8)]
            if live != 0:
                dst = mOut.iterator.toint() + ((Int64(b) * _v32s_vo_ROWS + row) * _v32s_av_D + 4 * dg) * 2
                _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
                _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


@cute.jit
def _v32s_vo_entries(ring: Int32, pt_row: Int64, tile: Int32, c0: Int32, c1: Int32, tid: Int32, P: cutlass.Constexpr):
    if tid < _v32s_av_TK:
        key = c0 + tile * _v32s_av_TK + tid
        ok = Int32(key < c1)
        idx = key
        _v32s_av_cp_async4(ring + ((tile & (_v32s_vo_C.RB - 1)) * _v32s_av_TK + tid) * 4, pt_row + Int64(idx * ok) * 4, ok * 4)


@dsl_user_op
def _v32s_vo_ldg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.nc.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


# The gather of a tile whose entries are already in registers: r<u> is key kk0 + 16 u's cache row.
@cute.jit
def _v32s_vo_gather_rows(kbase: Int32, vbase: Int32, r0: Int32, r1: Int32, r2: Int32, r3: Int32, kc: Int64, vc: Int64,
                    tile: Int32, c0: Int32, cend: Int32, tid: Int32, pair: Int32, HKV: cutlass.Constexpr):
    ch = tid & 7
    kk0 = tid >> 3
    C = _v32s_vo_C
    off = (tile % C.NS) * (_v32s_av_TK * _v32s_av_ROWB) + kk0 * _v32s_av_ROWB + ((ch ^ (kk0 & 7)) << 4)
    rows = [r0, r1, r2, r3]
    for u in cutlass.range_constexpr(_v32s_av_TK // 16):
        kk = kk0 + 16 * u
        key = c0 + tile * _v32s_av_TK + kk
        ok = Int32(key < cend)
        src = Int64(rows[u] * ok) * (HKV * _v32s_av_D) + pair * _v32s_av_ROWB + ch * 16
        _px_cp_async16(kbase + off + u * 16 * _v32s_av_ROWB, kc + src, ok * 16)
        _px_cp_async16(vbase + off + u * 16 * _v32s_av_ROWB, vc + src, ok * 16)


# Zero-fills keys from cend on, the step's new keys included (the consumers patch them).
@cute.jit
def _v32s_vo_gather(kbase: Int32, vbase: Int32, ring: Int32, kc: Int64, vc: Int64, tile: Int32, c0: Int32, cend: Int32,
               tid: Int32, pair: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr):
    ch = tid & 7
    kk0 = tid >> 3
    C = _v32s_vo_C
    off = (tile % C.NS) * (_v32s_av_TK * _v32s_av_ROWB) + kk0 * _v32s_av_ROWB + ((ch ^ (kk0 & 7)) << 4)
    slot = ring + (tile & (C.RB - 1)) * (_v32s_av_TK * 4)
    rows = [_px_lds32(slot + (kk0 + 16 * u) * 4) for u in range(_v32s_av_TK // 16)]
    for u in cutlass.range_constexpr(_v32s_av_TK // 16):
        kk = kk0 + 16 * u
        key = c0 + tile * _v32s_av_TK + kk
        row = rows[u]
        ok = Int32(key < cend)
        src = Int64(row * ok) * (HKV * _v32s_av_D) + pair * _v32s_av_ROWB + ch * 16
        _px_cp_async16(kbase + off + u * 16 * _v32s_av_ROWB, kc + src, ok * 16)
        _px_cp_async16(vbase + off + u * 16 * _v32s_av_ROWB, vc + src, ok * 16)


# Its cluster barrier part: the start phase's wait, then the merge phase's arrival.
@cute.jit
def _v32s_vo_producer(mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, ring: Int32, kbase: Int32, vbase: Int32,
                 full: Int32, empty: Int32, tid: Int32, b: Int32, pair: Int32, split: Int32, n: Int32,
                 HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr,
                 SPLITS: cutlass.Constexpr, GLOBAL: cutlass.Constexpr):
    C = _v32s_vo_C
    seq, _, c0, c1, ntiles, _ = _v32s_vo_range(n, split, WINDOW, SPLITS)
    cend = cutlass.min(c1, seq)
    pt_row = mPT.iterator.toint() + Int64(b) * Int64(mPT.shape[1]) * 4
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    # The first LA tiles' entries straight into registers, one hop and no ring, wait_all or barrier; later tiles'
    # entries come through the ring, issued LA tiles ahead and published by tile i - LA's full barrier.
    assert _v32s_av_TK // 16 == 4 and C.LA <= C.NS
    pre = []
    for i in cutlass.range_constexpr(C.LA):
        for u in cutlass.range_constexpr(4):
            key = c0 + i * _v32s_av_TK + (tid >> 3) + 16 * u
            pre.append(_v32s_vo_ldg_i32_or(pt_row + Int64(key) * 4, Int32(key < c1), Int32(0)))
    for i in cutlass.range_constexpr(C.LA):
        if i < ntiles:
            if i + C.LA < ntiles:
                _v32s_vo_entries(ring, pt_row, Int32(i + C.LA), c0, c1, tid, P)
            _v32s_vo_gather_rows(kbase, vbase, pre[4 * i], pre[4 * i + 1], pre[4 * i + 2], pre[4 * i + 3], kc, vc,
                            Int32(i), c0, cend, tid, pair, HKV)
            _px_cp_async_mbar_arrive(full + i * 8)
    for i in cutlass.range(C.LA, ntiles, unroll=1):
        if i + C.LA < ntiles:
            _v32s_vo_entries(ring, pt_row, i + C.LA, c0, c1, tid, P)
        if i >= C.LA:
            _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _v32s_vo_gather(kbase, vbase, ring, kc, vc, i, c0, cend, tid, pair, HKV, P)
        _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)
    if const_expr(GLOBAL):
        _v32s_av_cp_async_wait_all()  # no copy outlives its thread
    else:
        _v32s_vo_cluster_wait()
        _v32s_vo_cluster_arrive()


# New K/V bytes over the zero fill if the tile holds key seq + jj; the barrier publishes them.
@cute.jit
def _v32s_vo_patch(kst: Int32, vst: Int32, kt: Int32, seq: Int32, c1: Int32, jj: Int32, lane: Int32, lo: Int32,
              hi: Int32, p: Int32):
    key = seq + jj
    rr = key - kt
    if (Int32(rr >= 0) & Int32(rr < _v32s_av_TK) & Int32(key < c1)) != 0:
        lq = lane & 15
        base = _v32s_av_sel_i32(Int32(lane < 16), kst, vst)
        _v32s_av_sts64(base + rr * _v32s_av_ROWB + (((lq >> 1) ^ (rr & 7)) << 4) + (lq & 1) * 8, lo, hi)
    _v32s_av_fence_proxy_async()
    _px_bar_sync(Int32(_v32s_vo_PATCHBAR) + p, Int32(256))


@cute.jit
def _v32s_vo_bar_arrive(barrier_id: Int32, count: Int32):
    cute.arch.inline_ptx("bar.arrive {$r0}, {$r1};", read_only_args=[barrier_id, count])


# NP 1: the two heads' softmaxes alternate, head 0 first: head h waits on PPBAR + h before each softmax and then lets
# the other head go, so one head's exponentials run while the other waits on its QK and max.
@cute.jit
def _v32s_vo_tiles(tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, acc_S: cute.Tensor, acc_O: cute.Tensor,
              mrun: cute.Tensor, alpha: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, tOrP: cute.Tensor,
              tOrVt: cute.Tensor, kbase: Int32, vbase: Int32, vtbase: Int32, full: Int32, empty: Int32, h: Int32,
              p: Int32, w: Int32, lane: Int32, t: Int32, seq: Int32, c0: Int32, c1: Int32, own: Int32,
              c: Float32, jj: Int32, lo: Int32, hi: Int32, WINDOW: cutlass.Constexpr, NP: cutlass.Constexpr):
    NS = _v32s_vo_C.NS
    stage_b = _v32s_av_TK * _v32s_av_ROWB
    vb = _v32s_av_VTB * (NP * h + p)
    vt_own = vtbase + vb * (_v32s_av_VTR * _v32s_av_TK)
    bar = Int32(_v32s_vo_TILEBAR) + 2 * h + p
    s = p % NS
    kt = c0 + p * _v32s_av_TK
    if const_expr(NP == 1):
        if h == 1:
            _v32s_vo_bar_arrive(Int32(_v32s_vo_PPBAR), Int32(256))  # head 0 goes first
    _px_mbar_wait(full + s * 8, (p // NS) & 1)
    if kt + _v32s_av_TK > seq:
        _v32s_vo_patch(kbase + s * stage_b, vbase + s * stage_b, kt, seq, c1, jj, lane, lo, hi, p)
    _v32s_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
    _v32s_av_transpose(vbase + s * stage_b, vt_own, h, w, lane)
    _v32s_av_fence_proxy_async()
    warpgroup.wait_group(0)
    if lane == 0:
        _px_mbar_arrive(empty + s * 8)
    if _v32s_av_w_need_mask(kt, seq, c1, WINDOW) != 0:
        _v32s_av_w_mask(acc_S, kt, t, w, seq, c1, WINDOW)
    if const_expr(NP == 1):
        _px_bar_sync(Int32(_v32s_vo_PPBAR) + h, Int32(256))
    _v32s_av_softmax(acc_S, mrun, alpha, c)
    if const_expr(NP == 1):
        if (Int32(h == 0) | Int32(own > 1)) != 0:  # head 1's last softmax lets nobody go
            _v32s_vo_bar_arrive(Int32(_v32s_vo_PPBAR + 1) - h, Int32(256))
    _px_bar_sync(bar, Int32(128))
    _v32s_av_p_to_a(acc_S, tOrP)
    for k in cutlass.range(1, own, unroll=1):
        it = p + NP * k
        s = it % NS
        kt = c0 + it * _v32s_av_TK
        _px_mbar_wait(full + s * 8, (it // NS) & 1)
        if kt + _v32s_av_TK > seq:
            _v32s_vo_patch(kbase + s * stage_b, vbase + s * stage_b, kt, seq, c1, jj, lane, lo, hi, p)
        _v32s_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
        _v32s_av_transpose(vbase + s * stage_b, vt_own + (k & 1) * (_v32s_av_VTR * _v32s_av_TK), h, w, lane)
        _v32s_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, vb + ((k - 1) & 1))
        warpgroup.wait_group(1)
        if lane == 0:
            _px_mbar_arrive(empty + s * 8)
        if _v32s_av_w_need_mask(kt, seq, c1, WINDOW) != 0:
            _v32s_av_w_mask(acc_S, kt, t, w, seq, c1, WINDOW)
        if const_expr(NP == 1):
            _px_bar_sync(Int32(_v32s_vo_PPBAR) + h, Int32(256))
        _v32s_av_softmax(acc_S, mrun, alpha, c)
        if const_expr(NP == 1):
            if (Int32(h == 0) | Int32(k < own - 1)) != 0:
                _v32s_vo_bar_arrive(Int32(_v32s_vo_PPBAR + 1) - h, Int32(256))
        warpgroup.wait_group(0)
        _v32s_av_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))
        if _v32s_av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
            _v32s_av_rescale(acc_O, alpha)
        _v32s_av_p_to_a(acc_S, tOrP)
    _v32s_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, vb + ((own - 1) & 1))
    warpgroup.wait_group(0)


@cute.jit
def _v32s_vo_consumer(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mKs: cute.Tensor, mVs: cute.Tensor,
                 mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor, scale_log2: Float32, theta: Float32,
                 tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK: cute.Tensor, sVt: cute.Tensor,
                 sQ: cute.Tensor, kbase: Int32, vbase: Int32, vtbase: Int32, full: Int32, empty: Int32,
                 stage: Int32, mls: Int32, gate: Int32, mCtr: cute.Tensor, mPart: cute.Tensor, tid: Int32, cw: Int32,
                 b: Int32, pair: Int32, split: Int32, n: Int32, WINDOW: cutlass.Constexpr, HQ: cutlass.Constexpr,
                 HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, GLOBAL: cutlass.Constexpr):
    NP = _v32s_vo_np(SPLITS)
    h = cw & 1
    p = cw >> 1
    ct = tid - 128  # among the 256 NP consumer threads
    tw = ct & 127
    w = tw >> 5
    lane = tw & 31
    t = lane & 3
    kvh = pair * 2 + h
    jj = 4 * h + w
    tq = p * 128 + tw  # among head h's 128 NP consumer threads
    ws, ps = _v32s_vo_query_loads(mQKV, mPos, b, kvh, tq, HQ, HKV, NP)
    nw, npos, nloc = _v32s_vo_new_row_loads(mQKV, mPos, mLoc, b * _v32s_av_L + jj, lane, HQ, HKV)
    _v32s_vo_gate_loads(mQKV, gate, b, split, ct, HQ, HKV, SPLITS)
    ks = _px_ldg_cg_f32(mKs.iterator.toint())
    vs = _px_ldg_cg_f32(mVs.iterator.toint())
    c = scale_log2 * ks
    # rcp.rn of powf, bit-matching _pp_kernel's inv_freq
    inv_freq = _v32s_pp_rcp(cute.math.pow(theta, Float32(2 * lane) * Float32(1.0 / _v32s_av_D)))
    seq, _, c0, c1, ntiles, ns = _v32s_vo_range(n, split, WINDOW, SPLITS)
    own = (ntiles - p + NP - 1) // NP

    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_v32s_av_M, _v32s_av_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_v32s_av_M, _v32s_av_TK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_v32s_av_M, _v32s_av_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    alpha = cute.make_rmem_tensor((2,), Float32)

    qbar = Int32(_v32s_vo_QBAR) + h
    _v32s_vo_queries(ws, ps, sQ.iterator.toint() + h * (_v32s_av_M * _v32s_av_D), inv_freq, tq, NP)
    _v32s_av_fence_proxy_async()
    lo = Int32(0)
    hi = Int32(0)
    if (Int32(c0 <= seq + jj) & Int32(seq + jj < c1)) != 0:  # every parity patches its tiles; parity 0 stores
        lo, hi = _v32s_vo_new_row(nw, npos, nloc, mK, mV, ks, vs, inv_freq, lane, Int32(p == 0), HKV)
    _px_bar_sync(qbar, Int32(128 * NP))  # the head's Q tile is complete
    for i in cutlass.range_constexpr(cute.size(acc_O)):
        acc_O[i] = Float32(0.0)
    for v1 in cutlass.range_constexpr(2):
        mrun[v1] = Float32(_v32s_av_NEG_INF)

    if own > 0:
        _v32s_vo_tiles(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, mrun, alpha, tSrQ, tSrK, tOrP, tOrVt, kbase, vbase,
                  vtbase, full, empty, h, p, w, lane, t, seq, c0, c1, own, c, jj, lo, hi, WINDOW, NP)
    if const_expr(NP == 2):
        if ntiles > 0:
            # Pair merge scratch: head h's four V^T buffers (36 words x 128 threads), dead once both loops end.
            scr = vtbase + h * (2 * _v32s_av_VTB * _v32s_av_VTR * _v32s_av_TK)
            _px_bar_sync(qbar, Int32(256))
            if p == 1:
                _v32s_vo_pair_put(acc_O, mrun, scr, tw)
            _px_bar_sync(qbar, Int32(256))
            if p == 0:
                _v32s_vo_pair_merge(acc_O, mrun, scr, tw)
    # GLOBAL: request b's staging, SPLITS owner blocks of SPLITS * rpc rows (O, then m and l)
    rows_b = SPLITS * SPLITS * _v32s_vo_rpc(SPLITS)
    gO = mPart.iterator.toint() + Int64(b) * (rows_b * _v32s_av_D * 4)
    gML = mPart.iterator.toint() + Int64(mOut.shape[0]) * (rows_b * _v32s_av_D * 4) + Int64(b) * (rows_b * 8)
    ctr = mCtr.iterator.toint() + Int64(b) * 4
    add = Int32(1)
    if split == 0:
        add = Int32(0x7FFFFFFF - (SPLITS - 2))
    if const_expr(not GLOBAL):
        _v32s_vo_cluster_wait()  # start phase: every cluster CTA runs before DSMEM stores
    if (Int32(ntiles > 0) & Int32(p == 0)) != 0:
        _v32s_vo_push(acc_O, mrun, stage, mls, gO, gML, split, h, w, lane >> 2, t, SPLITS, GLOBAL)
    _v32s_av_cp_async_wait_all()
    if const_expr(not GLOBAL):
        _v32s_vo_cluster_arrive()
    _px_bar_sync(Int32(_v32s_vo_GATEBAR), Int32(256 * NP))  # every consumer's gates are in (and rows stored)
    if const_expr(GLOBAL):
        if ct == 0:
            _v32s_vo_red_add_release(ctr, add)
    sg = cute.make_rmem_tensor((8 * -(-_v32s_vo_rpc(SPLITS) // (32 * NP)),), Float32)
    _v32s_vo_gate_sigmoids(sg, gate, ct, SPLITS)
    if const_expr(GLOBAL):
        if ct == 0:
            _v32s_vo_spin_bit31(ctr)  # acquire: every split's rows are in this request's staging
            _v32s_vo_red_add_relaxed(ctr, add)
        _px_bar_sync(Int32(_v32s_vo_GATEBAR), Int32(256 * NP))
    else:
        _v32s_vo_cluster_wait()  # acquire: every split's rows are in this CTA's staging
    _v32s_vo_merge(stage, mls, gO, gML, sg, mOut, vs, b, split, ns, ct, SPLITS, GLOBAL)


@cute.kernel
def _v32s_vo_kernel(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
               mCtr: cute.Tensor, mPart: cute.Tensor, scale_log2: Float32, theta: Float32,
               tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK_layout: cute.ComposedLayout,
               sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout, WINDOW: cutlass.Constexpr,
               P: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr,
               GLOBAL: cutlass.Constexpr):
    NP = _v32s_vo_np(SPLITS)
    C = _v32s_vo_CFG[NP]
    rpc = _v32s_vo_rpc(SPLITS)
    tid, _, _ = cute.arch.thread_idx()
    split, b, pair = cute.arch.block_idx()  # split is the CTA's rank in its cluster
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _v32s_av_TK * _v32s_av_ROWB, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _v32s_av_TK * _v32s_av_ROWB, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=2 * NP * _v32s_av_VTB * _v32s_av_VTR * _v32s_av_TK, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=2 * _v32s_av_M * _v32s_av_D, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=C.RB * _v32s_av_TK, byte_alignment=16).toint()
    bars = smem.allocate_array(cutlass.Int64, num_elems=2 * C.NS, byte_alignment=8).toint()
    stage = smem.allocate_array(Float32, num_elems=SPLITS * rpc * _v32s_av_D, byte_alignment=16).toint()
    mls = smem.allocate_array(Float32, num_elems=SPLITS * rpc * 2, byte_alignment=16).toint()
    gate = smem.allocate_array(Uint8, num_elems=rpc * _v32s_av_D * 2, byte_alignment=16).toint()
    n = _v32s_av_ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)  # keys visible to the block's last token
    full = bars
    empty = bars + C.NS * 8
    vtbase = vt_ptr.toint()
    if tid == 0:
        for s in cutlass.range_constexpr(C.NS):
            _px_mbar_init(full + s * 8, Int32(128))
            _px_mbar_init(empty + s * 8, Int32(8))
        _v32s_av_fence_mbar_init()
    if tid < 128:  # rows 64-71 = 1: PV columns 64-71 are row sums
        per = 8 * _v32s_av_TK // 16
        for k in cutlass.range_constexpr(-(-2 * NP * _v32s_av_VTB * per // 128)):
            i = k * 128 + tid
            if i < 2 * NP * _v32s_av_VTB * per:
                _v32s_av_sts128(vtbase + (i // per) * (_v32s_av_VTR * _v32s_av_TK) + 64 * _v32s_av_TK + (i % per) * 16, Int32(_v32s_av_ONES))
        _v32s_av_fence_proxy_async()
    cute.arch.sync_threads()
    if const_expr(not GLOBAL):
        _v32s_vo_cluster_arrive_relaxed()  # start phase, waited on before the first DSMEM store
    sK = cute.make_tensor(cute.recast_ptr(k_ptr, sK_layout.inner, dtype=_v32s_av_FP8), sK_layout.outer)
    sVt = cute.make_tensor(cute.recast_ptr(vt_ptr, sVt_layout.inner, dtype=_v32s_av_FP8), sVt_layout.outer)
    sQ = cute.make_tensor(cute.recast_ptr(q_ptr, sQ_layout.inner, dtype=_v32s_av_FP8), sQ_layout.outer)
    wg = cute.arch.make_warp_uniform(tid // 128)
    if wg == 0:
        cute.arch.setmaxregister_decrease(C.PREG)
        _v32s_vo_producer(mK, mV, mPT, ring, k_ptr.toint(), v_ptr.toint(), full, empty, tid, b, pair, split, n, HKV, P,
                     WINDOW, SPLITS, GLOBAL)
    else:
        cute.arch.setmaxregister_increase(C.CREG)
        _v32s_vo_consumer(mQKV, mPos, mLoc, mKs, mVs, mK, mV, mOut, scale_log2, theta, tiled_mma_qk, tiled_mma_pv, sK,
                     sVt, sQ, k_ptr.toint(), v_ptr.toint(), vtbase, full, empty, stage, mls, gate, mCtr, mPart, tid,
                     wg - 1, b, pair, split, n, WINDOW, HQ, HKV, SPLITS, GLOBAL)


@cute.jit
def _v32s_vo_launch(mQKV: cute.Tensor, mPos: cute.Tensor, mLoc: cute.Tensor, mLen: cute.Tensor, mPT: cute.Tensor,
               mKs: cute.Tensor, mVs: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mOut: cute.Tensor,
               mCtr: cute.Tensor, mPart: cute.Tensor, scale_log2: Float32, theta: Float32, stream,
               WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr,
               SPLITS: cutlass.Constexpr, GLOBAL: cutlass.Constexpr):
    C = _v32s_vo_C
    K = cute.nvgpu.OperandMajorMode.K
    rmem = warpgroup.OperandSource.RMEM
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_v32s_av_FP8, _v32s_av_FP8, K, K, Float32, (1, 1, 1), (_v32s_av_M, _v32s_av_TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(_v32s_av_FP8, _v32s_av_FP8, K, K, Float32, (1, 1, 1), (_v32s_av_M, _v32s_av_VTR),
                                                     a_source=rmem)
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _v32s_av_FP8),
                                   (_v32s_av_TK, _v32s_av_ROWB, C.NS), (0, 1, 2))
    vt_kind = kinds.K_SW64
    sVt_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(vt_kind, _v32s_av_FP8),
                                    (_v32s_av_VTR, _v32s_av_TK, 2 * _v32s_vo_np(SPLITS) * _v32s_av_VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _v32s_av_FP8), (_v32s_av_M, _v32s_av_D, 2),
                                   (0, 1, 2))
    cluster = {} if const_expr(GLOBAL) else {"cluster": (SPLITS, 1, 1)}
    _v32s_vo_kernel(mQKV, mPos, mLoc, mLen, mPT, mKs, mVs, mK, mV, mOut, mCtr, mPart, scale_log2, theta, tiled_mma_qk,
               tiled_mma_pv, sK_layout, sVt_layout, sQ_layout, WINDOW, P, HQ, HKV, SPLITS, GLOBAL).launch(
        grid=(SPLITS, mLen.shape[0], HKV // 2), block=(_v32s_vo_threads(_v32s_vo_np(SPLITS)), 1, 1),
        smem=_v32s_vo_smem_bytes(SPLITS), stream=stream, min_blocks_per_mp=C.OCC, preferred_smem_carveout=100,
        **cluster)


def _v32s_vo_get(WINDOW, P, HQ, HKV, SPLITS, GLOBAL):
    key = (WINDOW, P, HQ, HKV, SPLITS, GLOBAL)
    fn = _v32s_vo_compiled.get(key)
    if fn is None:
        assert WINDOW > 0 and HQ == _v32s_av_G * HKV and HKV == 2 and 1 <= SPLITS <= _v32s_vo_MAX_SPLITS, key
        assert _v32s_vo_rpc(SPLITS) <= 4 * 32 and _v32s_vo_smem_bytes(SPLITS) + 1024 <= 228 * 1024, key
        D = _v32s_av_D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        nctr, npart = cute.sym_int(), cute.sym_int()
        cols = (2 * HQ + 2 * HKV) * D
        fn = cute.compile(
            _v32s_vo_launch,
            _v32s_av_fake(cutlass.BFloat16, (tokens, cols), (cols, 1)),
            _v32s_av_fake(Int64, (tokens,), (1,)),
            _v32s_av_fake(Int64, (tokens,), (1,)),
            _v32s_av_fake(Int32, (batch,), (1,)),
            _v32s_av_fake(Int32, (batch, width), (width, 1)),
            _v32s_av_fake(Float32, (1,), (1,)),
            _v32s_av_fake(Float32, (1,), (1,)),
            _v32s_av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _v32s_av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _v32s_av_fake(cutlass.BFloat16, (batch, _v32s_av_L, HQ * D), (_v32s_av_L * HQ * D, HQ * D, 1)),
            _v32s_av_fake(Int32, (nctr,), (1,)),
            _v32s_av_fake(Float32, (npart,), (1,)),
            Float32(0.0), Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            WINDOW, P, HQ, HKV, SPLITS, GLOBAL, options="--enable-tvm-ffi")
        _v32s_vo_compiled[key] = fn
    return fn


_v32s_vo_HEADS = (16, 2, 64)
_v32s_vo_LOG2E = math.log2(math.e)


def _v32s_vo_covers(data, window):
    cfg = data["config"]
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == _v32s_vo_HEADS and cfg["page_size"] == 1
            and cfg["q_len"] == _v32s_av_L and cfg["window"] == window and bool(cfg["rope_theta"]))


def _v32s_vo_out(data):
    hq, _, d = _v32s_vo_HEADS
    return torch.empty((data["config"]["batch"], _v32s_av_L, hq * d), dtype=torch.bfloat16, device=data["qkv"].device)


# GLOBAL: the splits' staging, per request SPLITS owner blocks of SPLITS * rpc rows of O, then their m and l.
def _v32s_vo_part(data, splits, glob):
    rows = data["config"]["batch"] * splits * splits * _v32s_vo_rpc(splits) if glob else 0
    return torch.empty((max(rows, 1) * (_v32s_av_D + 2),), dtype=torch.float32, device=data["qkv"].device)


def _v32s_vo_step(data, fn, out, part):
    cfg = data["config"]
    hkv, d = cfg["num_kv_heads"], cfg["head_dim"]
    fn(data["qkv"].contiguous().view(cfg["batch"] * _v32s_av_L, -1), data["positions"], data["cache_loc"],
       data["cache_seqlens"], data["page_table"], data["k_scale"].view(1), data["v_scale"].view(1),
       data["k_cache"].view(torch.uint8).view(-1, hkv * d), data["v_cache"].view(torch.uint8).view(-1, hkv * d), out,
       _v32s_vo_counters(), part, cfg["sm_scale"] * cfg["qk_scale_factor"] * _v32s_vo_LOG2E, float(cfg["rope_theta"]))
    return out


# A larger batch runs the top's instance, which is correct at any batch.
def _v32s_vo_plan_for(window, cfg):
    hq, hkv, _ = _v32s_vo_HEADS
    confs = [_v32s_vo_launch_config(dict(cfg, batch=b)) for b in range(1, cfg["batch"] + 1)]
    fns = [_v32s_vo_get(window, 1, hq, hkv, splits, glob) for splits, glob in confs]

    def plan(data):
        if not _v32s_vo_covers(data, window):
            return _fb_attention(data)
        i = min(data["config"]["batch"], len(fns)) - 1
        splits, glob = confs[i]
        assert not glob or data["config"]["batch"] * splits <= _v32s_vo_SMS, "the split barrier needs every CTA resident"
        return _v32s_vo_step(data, fns[i], _v32s_vo_out(data), _v32s_vo_part(data, splits, glob))

    return plan


_v32s_ce_HEADS = (16, 2, 64)


def _v32s_ce_vo(L, window, cfg, width):
    assert L == 8 and window, ("verify_onestep serves sliding verify blocks", L, window)
    return _v32s_vo_plan_for(window, cfg)


_v32s_ROW = (8, 2048, 32, 86008)


def _v32s_build():
    q_len, window, batch, width = _v32s_ROW
    hq, hkv, d = _v32s_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _v32s_ce_vo(q_len, window, cfg, width)


_v32s_PLAN = _v32s_build()


if torch.cuda.is_available():
    _v32s_vo_counters()

# ==== module cell_d16f (57578b13eafe) ====

# prefix: _d16f_
"""Scored cell d16f (q_len 1, full, batch 16): its own copy of v19's ad path, from work/w14/gen_cells.py.
_d16f_xx_name is v19's _xx_name in work/v19src (pp prep.py, ad attn_decode.py, cb combine.py, ce cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Float16, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import math
import cutlass.utils


_d16f_pp_D = 64
_d16f_pp_VEC = 8  # one 16-byte load
_d16f_pp_LANES = _d16f_pp_D // _d16f_pp_VEC
_d16f_pp_EPS = 1e-5


# Volatile: program order, so all loads go out first.
@dsl_user_op
def _d16f_pp_ldg16(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _d16f_pp_ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64)], "ld.global.nc.s64 $0, [$1];", "=l,l", side_effects=True))


@dsl_user_op
def _d16f_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


def _d16f_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_d16f_pp_mul = _d16f_pp_binop("mul")
_d16f_pp_add = _d16f_pp_binop("add")


@dsl_user_op
def _d16f_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _d16f_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d16f_pp_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(lo, Float32), _px_ir(hi, Float32)], "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _d16f_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


_d16f_ad_SM = 132
_d16f_ad_D = 64
_d16f_ad_G = 8
_d16f_ad_TK = 64
_d16f_ad_ROWB = 128  # bytes/key: 2 kv heads x 64 e4m3
_d16f_ad_TILE = _d16f_ad_TK * _d16f_ad_ROWB  # one stage: 8 KB of K, then 8 KB of V
_d16f_ad_THREADS = 128
# Passed as .minnctapersm: with .reqntid alone ptxas capped at 80 registers and spilled.
_d16f_ad_OCCUPANCY = {1: 3, 8: 2}
_d16f_ad_SMEM_PER_SM = 228 * 1024  # H200
_d16f_ad_SMEM_PER_CTA_FIXED = 2048  # per CTA: 1 KB the SM reserves, 1 KB static DSL smem


_d16f_ad_ONES = 0x3C003C00  # f16x2 (1.0, 1.0)


_d16f_ad_NEG_INF = float("-inf")
_d16f_ad_compiled = {}
_d16f_ad_BAL_OCC = 3
_d16f_ad_BAL_STAGES = 3
_d16f_ad_BAL_SPREAD = 1.2  # longest request / mean kept balanced at a low batch
_d16f_ad_BAL_MIN_TILES = 2  # W floor in tiles (CHUNK = 64 x it)
_d16f_ad_XO = 2 * 20 * 32 * 4  # hand-over scratch: 20 words per lane per head


# Full decode keeps 2 stages so 3 CTAs with long splits fit an SM.
def _d16f_ad_stages(L, WINDOW):
    return 2 if (L == 1 and WINDOW == 0) else 4


def _d16f_ad_smem_bytes(L, WINDOW, CHUNK):
    return _d16f_ad_stages(L, WINDOW) * 2 * _d16f_ad_TILE + (CHUNK + (_d16f_ad_TK if WINDOW > 0 else 0)) * 4 + 128


def _d16f_ad_balanced(L, WINDOW, P):
    return L == 1 and WINDOW == 0 and P == 1


def _d16f_ad_bal_smem_bytes():
    return _d16f_ad_BAL_STAGES * (2 * _d16f_ad_TILE + _d16f_ad_TK * 4 + 4) + _d16f_ad_XO + 256 + 256


def _d16f_ad_absorbs(L, WINDOW, SPLITS, CHUNK):
    return WINDOW > 0 and SPLITS * CHUNK < WINDOW + L - 1


def _d16f_ad_covers(L, WINDOW, SPLITS, CHUNK, span):
    if _d16f_ad_balanced(L, WINDOW, 1):
        return True
    return SPLITS * CHUNK >= span or (_d16f_ad_absorbs(L, WINDOW, SPLITS, CHUNK) and span <= WINDOW + L - 1)


def _d16f_ad_launch_config(cfg, page_table_width):
    L, window, page = cfg["q_len"], cfg["window"], cfg["page_size"]
    batch, kv_ctas = cfg["batch"], cfg["num_kv_heads"] // 2
    # SPLITS caps a request's pieces (the kernel raises W to keep it); CHUNK is W's floor in keys.
    ctas = _d16f_ad_SM * _d16f_ad_BAL_OCC
    splits = min(ctas, max(2, -(-int(_d16f_ad_BAL_SPREAD * ctas) // batch) + 2))
    return splits, _d16f_ad_BAL_MIN_TILES * _d16f_ad_TK, (ctas, 1, 1)


@dsl_user_op
def _d16f_ad_ldg_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.cg.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _d16f_ad_ldg_cg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.cg.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


@dsl_user_op
def _d16f_ad_stg_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", side_effects=True)


@dsl_user_op
def _d16f_ad_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _d16f_ad_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _d16f_ad_opaque(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=r,r"))


@dsl_user_op
def _d16f_ad_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d16f_ad_fmin(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "min.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d16f_ad_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d16f_ad_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _d16f_ad_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _d16f_ad_e4m3x4_f16x2(x: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(x, Int32)],
                 "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.rn.f16x2.e4m3x2 $0, l;\n\t"
                 "cvt.rn.f16x2.e4m3x2 $1, h;\n\t}", "=r,=r,r")
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _d16f_ad_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _d16f_ad_mma_f16(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4),
                 [_px_ir(v, Int32) for v in a] + [_px_ir(b0, Int32), _px_ir(b1, Int32)] + [_px_ir(v, Float32) for v in c],
                 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
                 "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _px_unpack(st, Float32, 4)


# 4 B needs cp.async.ca (.cg takes only 16 B); size 0 zero-fills.
@cute.jit
def _d16f_ad_cp_async4(dst: Int32, src: Int64, size: Int32):
    cute.arch.inline_ptx("cp.async.ca.shared.global [{$r0}], [{$r1}], 4, {$r2};", read_only_args=[dst, src, size])


@dsl_user_op
def _d16f_ad_movt(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;", "=r,r",
                         side_effects=True))


@dsl_user_op
def _d16f_ad_p2_f16x2(s0: Float32, s1: Float32, sl2: Float32, nm0: Float32, nm1: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (s0, s1, sl2, nm0, nm1)],
                         "{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $5;\n\t"
                         "ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}",
                         "=r,f,f,f,f,f"))


# One warp's 32 keys of one kv head, transposed: S^T = K Q^T has the keys as M (two 16-key groups kg) and the 8 query
# heads as N, and O^T = V^T P^T has the 64 dims as M, so no MMA row is padding. Lane (g, t) holds keys 16 kg + g and
# + 8 of heads 2t, 2t + 1 in S^T; P^T's 8 x 8 halves become B fragments by movmatrix. o[4 j + e]: dim block
# j = 2 dg + ep, e = 2 r + c for dim d(dg, g) + ep + 2 r (d = (2 dg + g / 4) 16 + (g % 4) 4) of head 2t + c.
# mrun, ol: heads 2t, 2t + 1 (log2 units; ol is the ones-MMA column sum of the f16 P).
@cute.jit
def _d16f_ad_block(ks: Int32, vs: Int32, key_off: Int32, kabs: Int32, qa: cute.Tensor, o: cute.Tensor, ol: cute.Tensor,
              mrun: cute.Tensor, sl2: Float32, lane: Int32, h: Int32, seq: Int32, c1: Int32):
    g = lane >> 2
    t = lane & 3
    t2 = 2 * t
    sc = cute.make_rmem_tensor((8,), Float32)
    krow = ks + (key_off + (lane & 7)) * _d16f_ad_ROWB + (((h * 4 + (lane >> 3)) ^ (lane & 7)) << 4)
    for kg in cutlass.range_constexpr(2):
        k0 = _px_ldsm4(krow + (2 * kg) * 8 * _d16f_ad_ROWB)
        k1 = _px_ldsm4(krow + (2 * kg + 1) * 8 * _d16f_ad_ROWB)
        c = [Float32(0.0)] * 4
        for m in cutlass.range_constexpr(4):
            lo0, hi0 = _d16f_ad_e4m3x4_f16x2(k0[m])
            lo1, hi1 = _d16f_ad_e4m3x4_f16x2(k1[m])
            c = _d16f_ad_mma_f16([lo0, lo1, hi0, hi1], qa[m * 4], qa[m * 4 + 2], c)
        for e in cutlass.range_constexpr(4):
            sc[kg * 4 + e] = c[e]

    need = Int32(kabs + 32 > cutlass.min(c1, seq + 1))
    # A 0-or-1-trip loop, not an if (ptxas if-converts it); _d16f_ad_opaque stops LLVM folding it back.
    for _ in cutlass.range(_d16f_ad_opaque(need), unroll=1):
        hi = cutlass.min(c1 - 1, seq)
        for kg in cutlass.range_constexpr(2):
            for e in cutlass.range_constexpr(4):
                key = kabs + 16 * kg + 8 * (e >> 1) + g
                sc[kg * 4 + e] = _d16f_ad_keep_or_ninf(Int32(key <= hi), sc[kg * 4 + e])

    alpha = []
    nm = []
    amin = Float32(1.0)
    for c in cutlass.range_constexpr(2):
        mx = _d16f_ad_fmax(_d16f_ad_fmax(sc[c], sc[2 + c]), _d16f_ad_fmax(sc[4 + c], sc[6 + c]))
        for x in (4, 8, 16):
            mx = _d16f_ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(x)))
        m_old = mrun[c]
        m_new = _d16f_ad_fmax(m_old, mx * sl2)
        m_use = _d16f_ad_finite_or_zero(m_new)
        a_r = _d16f_ad_ex2(m_old - m_use)
        mrun[c] = m_new
        alpha.append(a_r)
        amin = _d16f_ad_fmin(amin, a_r)
        nm.append(Float32(0.0) - m_use)
    pb = []
    for kg in cutlass.range_constexpr(2):
        pb.append([_d16f_ad_movt(_d16f_ad_p2_f16x2(sc[kg * 4 + 2 * r], sc[kg * 4 + 2 * r + 1], sl2, nm[0], nm[1]))
                   for r in range(2)])
    if _d16f_ad_any_below_one(amin) != 0:
        for c in cutlass.range_constexpr(2):
            ol[c] = ol[c] * alpha[c]
            for j in cutlass.range_constexpr(4):
                for r in cutlass.range_constexpr(2):
                    o[4 * j + 2 * r + c] = o[4 * j + 2 * r + c] * alpha[c]

    for kg in cutlass.range_constexpr(2):
        d = _d16f_ad_mma_f16([Int32(_d16f_ad_ONES)] * 4, pb[kg][0], pb[kg][1], [ol[0], ol[1], ol[0], ol[1]])
        ol[0] = d[0]
        ol[1] = d[1]
        vrow = vs + (key_off + 16 * kg + t2) * _d16f_ad_ROWB + (g & 3) * 4
        for dg in cutlass.range_constexpr(2):
            chunk = h * 4 + dg * 2 + (g >> 2)
            w = []
            for q in cutlass.range_constexpr(4):
                dk = (q & 1) + 8 * (q >> 1)
                w.append(_px_lds32(vrow + dk * _d16f_ad_ROWB + ((chunk ^ (t2 + (q & 1))) << 4)))
            t0 = _d16f_ad_prmt(w[0], w[1], 0x5140)
            t1 = _d16f_ad_prmt(w[0], w[1], 0x7362)
            t3 = _d16f_ad_prmt(w[2], w[3], 0x5140)
            t4 = _d16f_ad_prmt(w[2], w[3], 0x7362)
            x = [_d16f_ad_prmt(t0, t3, 0x5410), _d16f_ad_prmt(t0, t3, 0x7632), _d16f_ad_prmt(t1, t4, 0x5410),
                 _d16f_ad_prmt(t1, t4, 0x7632)]
            v = [_d16f_ad_e4m3x4_f16x2(x[e]) for e in range(4)]
            for ep in cutlass.range_constexpr(2):
                j = dg * 2 + ep
                d = _d16f_ad_mma_f16([v[ep][0], v[ep + 2][0], v[ep][1], v[ep + 2][1]], pb[kg][0], pb[kg][1],
                                [o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]])
                for e in cutlass.range_constexpr(4):
                    o[4 * j + e] = d[e]


@cute.jit
def _d16f_ad_store_ml(mM: cute.Tensor, mL: cute.Tensor, row: Int32, m: Float32, l: Float32):
    _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, m)
    _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, l)


# Lane (g, t) stores heads 2t, 2t + 1: per dim group dg the 4 dims from d(dg, g) (see _d16f_ad_block).
@cute.jit
def _d16f_ad_store(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor,
              row0: Int32, lane: Int32):
    g = lane >> 2
    t = lane & 3
    for c in cutlass.range_constexpr(2):
        row = row0 + 2 * t + c
        for dg in cutlass.range_constexpr(2):
            dst = mO.iterator.toint() + Int64(row) * (_d16f_ad_D * 4) + ((dg * 2 + (g >> 2)) * 16 + (g & 3) * 4) * 4
            _d16f_ad_stg_v4_f32(dst, o[4 * (2 * dg) + c], o[4 * (2 * dg + 1) + c], o[4 * (2 * dg) + 2 + c],
                           o[4 * (2 * dg + 1) + 2 + c])
        if g == 0:
            _d16f_ad_store_ml(mM, mL, row, mrun[c], ol[c])


@cute.jit
def _d16f_ad_hand_over(o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor, xo: Int32):
    for k in cutlass.range_constexpr(16):
        _px_sts_f32(xo + k * 128, o[k])
    for c in cutlass.range_constexpr(2):
        _px_sts_f32(xo + (16 + c) * 128, mrun[c])
        _px_sts_f32(xo + (18 + c) * 128, ol[c])


@cute.jit
def _d16f_ad_take_over(o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor, xo: Int32):
    for c in cutlass.range_constexpr(2):
        m2 = _px_lds_f32(xo + (16 + c) * 128)
        l2 = _px_lds_f32(xo + (18 + c) * 128)
        m_all = _d16f_ad_fmax(mrun[c], m2)
        m_use = _d16f_ad_finite_or_zero(m_all)
        a1 = _d16f_ad_ex2(mrun[c] - m_use)
        a2 = _d16f_ad_ex2(m2 - m_use)
        for j in cutlass.range_constexpr(4):
            for r in cutlass.range_constexpr(2):
                k = 4 * j + 2 * r + c
                o[k] = o[k] * a1 + _px_lds_f32(xo + k * 128) * a2
        ol[c] = ol[c] * a1 + l2 * a2
        mrun[c] = m_all


@dsl_user_op
def _d16f_ad_ldg_nc_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.nc.v2.b32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@cute.jit
def _d16f_ad_sts_v2(addr: Int32, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


@dsl_user_op
def _d16f_ad_ldg16_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\tmov.b32 $2, 0;\n\t"
                 "mov.b32 $3, 0;\n\t@p ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}",
                 "=r,=r,=r,=r,l,r", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _d16f_ad_ldg_i64_if(addr: Int64, ok: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b64 $0, 0;\n\t@p ld.global.nc.s64 $0, [$1];\n\t}",
                         "=l,l,r", side_effects=True))


# Prep folded in, at the start of request b's piece. Every lane: b's query, RMS-normed from qkv into f16 A fragments
# with prep's arithmetic. Lane (g, t) holds head g's columns 16m + 4t .. + 3; prep's 8-column partial sums pair lanes
# t, t ^ 1, and its butterfly over 8-column chunks (xor 4, 2, 1) is m ^ 2, m ^ 1 in the lane, then lane t ^ 2, so the
# sum is bit for bit prep's. With nrow != 0 (warp 0 of the CTA holding b's last tile): b's new cache entries as prep
# makes them (lanes 0-15 the K row, 16-31 the V row, 8 columns each), stored to row cache_loc[b] and to nr + 8 lane
# for the smem patch of b's last tile, whose cp.async reads the row before this store is ordered with it. All loads
# go out before either computation waits on one.
@cute.jit
def _d16f_ad_piece_load(ld: cute.Tensor, rowt: cute.Tensor, qkv: Int64, width: Int32, b: Int32, kvh: Int32,
                   g: Int32, t: Int32, nrow: Int32, loc: Int64, lane: Int32, HQ: cutlass.Constexpr):
    src = qkv + (Int64(b) * Int64(width) + Int64((kvh * _d16f_ad_G + g) * _d16f_ad_D + 4 * t)) * 2
    qw = []
    for m in cutlass.range_constexpr(4):
        w0, w1 = _d16f_ad_ldg_nc_v2(src + 32 * m)
        qw += [w0, w1]
    isv = lane >> 4
    hh = (lane >> 3) & 1
    c = lane & 7
    w = _d16f_ad_ldg16_if(qkv + (Int64(b) * Int64(width) + Int64((HQ + 2 * isv + hh) * _d16f_pp_D + c * _d16f_pp_VEC)) * 2,
                     nrow)
    row = _d16f_ad_ldg_i64_if(loc + Int64(b) * 8, nrow) * (2 * _d16f_pp_D)
    for k in cutlass.range_constexpr(8):
        ld[k] = qw[k]
    for k in cutlass.range_constexpr(4):
        ld[8 + k] = w[k]
    rowt[0] = row


@cute.jit
def _d16f_ad_piece_math(qa: cute.Tensor, ld: cute.Tensor, rowt: cute.Tensor, nrow: Int32, g: Int32, t: Int32,
                   kc: Int64, vc: Int64, kscale: Float32, vscale: Float32, lane: Int32, nr: Int32):
    qw = [ld[k] for k in range(8)]
    w = [ld[8 + k] for k in range(4)]
    row = rowt[0]
    isv = lane >> 4
    hh = (lane >> 3) & 1
    c = lane & 7

    x = []
    for m in cutlass.range_constexpr(4):
        a0, a1 = _d16f_pp_bf16x2(qw[2 * m])
        a2, a3 = _d16f_pp_bf16x2(qw[2 * m + 1])
        x.append([a0, a1, a2, a3])
    s = []
    for m in cutlass.range_constexpr(4):
        p = (x[m][0] * x[m][0] + x[m][1] * x[m][1]) + (x[m][2] * x[m][2] + x[m][3] * x[m][3])
        s.append(p + _px_shfl_xor_f32(p, Int32(1)))
    v = (s[0] + s[2]) + (s[1] + s[3])
    ss = v + _px_shfl_xor_f32(v, Int32(2))
    r = _px_rsqrt(_d16f_pp_add(ss * Float32(1.0 / _d16f_pp_D), Float32(_d16f_pp_EPS)))
    for m in cutlass.range_constexpr(4):
        n = [_d16f_pp_mul(e, r) for e in x[m]]
        qa[m * 4] = _d16f_pp_f16x2(n[0], n[1])
        qa[m * 4 + 2] = _d16f_pp_f16x2(n[2], n[3])
        qa[m * 4 + 1] = Int32(0)
        qa[m * 4 + 3] = Int32(0)

    if nrow != 0:
        y = []
        for i in cutlass.range_constexpr(4):
            lo, hi = _d16f_pp_bf16x2(w[i])
            y += [lo, hi]
        sk = (y[0] * y[0] + y[1] * y[1]) + (y[2] * y[2] + y[3] * y[3]) + ((y[4] * y[4] + y[5] * y[5]) +
                                                                           (y[6] * y[6] + y[7] * y[7]))
        for m in cutlass.range_constexpr(3):
            sk = sk + _px_shfl_xor_f32(sk, Int32(_d16f_pp_LANES >> (m + 1)))
        rk = _px_rsqrt(_d16f_pp_add(sk * Float32(1.0 / _d16f_pp_D), Float32(_d16f_pp_EPS)))
        isv_p = isv != 0
        sc = Float32(cutlass.select_(isv_p, vscale, kscale))
        rs = _d16f_pp_rcp(sc)
        q = [_d16f_pp_div(Float32(cutlass.select_(isv_p, e, _d16f_pp_mul(e, rk))), sc, rs) for e in y]
        lo = _d16f_pp_e4m3x4(q[0], q[1], q[2], q[3])
        hi = _d16f_pp_e4m3x4(q[4], q[5], q[6], q[7])
        _px_stg_v2(cutlass.select_(isv_p, vc, kc) + row + Int64(hh * _d16f_pp_D + c * _d16f_pp_VEC), lo, hi)
        _d16f_ad_sts_v2(nr + lane * 8, lo, hi)


# Both halves at once (a piece switch): the loads, then the math.
@cute.jit
def _d16f_ad_piece_start(qa: cute.Tensor, qkv: Int64, width: Int32, b: Int32, kvh: Int32, g: Int32, t: Int32,
                    nrow: Int32, loc: Int64, kc: Int64, vc: Int64, kscale: Float32, vscale: Float32, lane: Int32,
                    nr: Int32, HQ: cutlass.Constexpr):
    ld = cute.make_rmem_tensor((12,), Int32)
    rowt = cute.make_rmem_tensor((1,), Int64)
    _d16f_ad_piece_load(ld, rowt, qkv, width, b, kvh, g, t, nrow, loc, lane, HQ)
    _d16f_ad_piece_math(qa, ld, rowt, nrow, g, t, kc, vc, kscale, vscale, lane, nr)


# Request bb's query (this warp's kv head: 8 lines), new-row (4 lines) and cache_loc lines to L2, ahead of its piece.
@cute.jit
def _d16f_ad_piece_prefetch(qkv: Int64, width: Int32, bb: Int32, kvh: Int32, loc: Int64, lane: Int32,
                            HQ: cutlass.Constexpr):
    base = qkv + Int64(bb) * Int64(width) * 2
    a = base + Int64((kvh * _d16f_ad_G + lane) * _d16f_ad_D) * 2
    a = cutlass.select_(lane >= 8, base + Int64((HQ + lane - 8) * _d16f_ad_D) * 2, a)
    a = cutlass.select_(lane == 12, loc + Int64(bb) * 8, a)
    if lane < 13:
        cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[a])


# The request's last tile: warp 0 overwrites key kk's K and V bytes (cp.async brought the cache's old row) with nr's.
@cute.jit
def _d16f_ad_patch_row(st: Int32, kk: Int32, lane: Int32, nr: Int32):
    lo, hi = _px_lds64(nr + lane * 8)
    ch = ((lane >> 3) & 1) * 4 + ((lane & 7) >> 1)
    _d16f_ad_sts_v2(st + (lane >> 4) * _d16f_ad_TILE + kk * _d16f_ad_ROWB + ((ch ^ (kk & 7)) << 4) + (lane & 1) * 8, lo, hi)


# 4-byte cp.async: a page-table row is only 4-byte aligned.
@cute.jit
def _d16f_ad_bal_pt(pts: Int32, ptv: Int32, pt0: Int64, width: Int32, b: Int32, key0: Int32, n: Int32, tid: Int32):
    if tid == 0:
        _px_sts32(ptv, n - key0)
    if tid < _d16f_ad_TK:
        _d16f_ad_cp_async4(pts + tid * 4, pt0 + (Int64(b) * Int64(width) + Int64(cutlass.min(key0 + tid, n - 1))) * 4,
                      _d16f_ad_sel_i32(Int32(key0 + tid < n), Int32(4), Int32(0)))


# K/V rows are read once: L2 evict-first, so the stream does not push the partials (read by the combine) out of L2.
@dsl_user_op
def _d16f_ad_pol_ef(*, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", side_effects=True))


@cute.jit
def _d16f_ad_cp_async16_ef(dst: Int32, src: Int64, size: Int32, pol: Int64):
    cute.arch.inline_ptx("cp.async.cg.shared.global.L2::cache_hint [{$r0}], [{$r1}], 16, {$r2}, {$r3};",
                         read_only_args=[dst, src, size, pol])


@cute.jit
def _d16f_ad_bal_rows(st: Int32, pts: Int32, valid: Int32, kc: Int64, vc: Int64, tid: Int32, pol: Int64):
    ch = tid & 7
    kk0 = tid >> 3
    dst0 = st + kk0 * _d16f_ad_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        row = _px_lds32(pts + (kk0 + 16 * i) * 4)
        size = _d16f_ad_sel_i32(Int32(kk0 + 16 * i < valid), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * (2 * _d16f_ad_D) + ch * 16
        _d16f_ad_cp_async16_ef(dst0 + 16 * i * _d16f_ad_ROWB, kc + src, size, pol)
        _d16f_ad_cp_async16_ef(dst0 + 16 * i * _d16f_ad_ROWB + _d16f_ad_TILE, vc + src, size, pol)


# W = max(ceil(total / CTAs), CHUNK / 64, ceil(longest / (SPLITS - 1))).
# Tile t's entries ride cp.async group t - STAGES + 1, ahead of its rows.
@cute.kernel
def _d16f_ad_bal_kernel(mQKV: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
                   mKs: cute.Tensor, mVs: cute.Tensor, mLoc: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor,
                   mL: cute.Tensor, scale_log2: Float32, HQ: cutlass.Constexpr, SPLITS: cutlass.Constexpr,
                   CHUNK: cutlass.Constexpr, MAXP: cutlass.Constexpr):
    STAGES = _d16f_ad_BAL_STAGES
    tid, _, _ = cute.arch.thread_idx()
    c, _, _ = cute.arch.block_idx()
    ncta, _, _ = cute.arch.grid_dim()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    ring = smem.allocate_array(Uint8, num_elems=STAGES * 2 * _d16f_ad_TILE, byte_alignment=128).toint()
    ptr = smem.allocate_array(Int32, num_elems=STAGES * _d16f_ad_TK, byte_alignment=16).toint()
    ptv = smem.allocate_array(Int32, num_elems=STAGES, byte_alignment=16).toint()
    xs = smem.allocate_array(Uint8, num_elems=_d16f_ad_XO, byte_alignment=16).toint()
    nr = smem.allocate_array(Uint8, num_elems=256, byte_alignment=16).toint()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    h = warp & 1
    sub = warp >> 1

    # One read of the lengths (nb <= 32 MAXP, the plan's guard): lane l of pass p keeps request 32 p + l's keys, so
    # finding g0's request below needs no second read.
    nb = mLen.shape[0]
    lens = mLen.iterator.toint()
    total = Int32(0)
    longest = Int32(0)
    nl = []
    for p in cutlass.range_constexpr(MAXP):
        nl.append(_d16f_ad_ldg_cg_i32_or(lens + Int64(p * 32 + lane) * 4, Int32(p * 32 + lane < nb), Int32(0)))
    for p in cutlass.range_constexpr(MAXP):
        tl = (nl[p] + (_d16f_ad_TK - 1)) // _d16f_ad_TK
        s_ = tl
        m_ = tl
        for k in cutlass.range_constexpr(5):
            s_ = s_ + _px_shfl_xor(s_, Int32(1 << k))
            m_ = cutlass.max(m_, _px_shfl_xor(m_, Int32(1 << k)))
        total = total + s_
        longest = cutlass.max(longest, m_)
    w = cutlass.max((total + ncta - 1) // ncta, Int32(CHUNK // _d16f_ad_TK))
    w = cutlass.max(w, (longest + (SPLITS - 2)) // (SPLITS - 1))
    g0 = c * w
    g1 = cutlass.min(g0 + w, total)
    if g0 < g1:
        b = Int32(0)
        tb = Int32(0)
        cb = Int32(0)
        for p in cutlass.range_constexpr(MAXP):
            tl = (nl[p] + (_d16f_ad_TK - 1)) // _d16f_ad_TK
            inc = tl
            for k in cutlass.range_constexpr(5):
                up = _px_shfl_up(inc, Int32(1 << k))
                inc = inc + _d16f_ad_sel_i32(Int32(lane >= (1 << k)), up, Int32(0))
            done = _px_popc(_px_ballot(Int32(cb + inc <= g0) & Int32(p * 32 + lane < nb)))
            end_before = cb + _px_shfl_idx(inc, cutlass.max(done - 1, Int32(0)))
            tb = _d16f_ad_sel_i32(Int32(done > 0), end_before, tb)
            b = b + done
            cb = cb + _px_shfl_idx(inc, Int32(31))
        n = Int32(0)
        for p in cutlass.range_constexpr(MAXP):
            n = _d16f_ad_sel_i32(Int32((b >> 5) == p), _px_shfl_idx(nl[p], b & 31), n)
        kscale = _px_ldg_cg_f32(mKs.iterator.toint())
        sl2 = scale_log2 * kscale
        qkv = mQKV.iterator.toint()
        qw = mQKV.shape[1]
        width = mPT.shape[1]
        pt0 = mPT.iterator.toint()
        kc = mK.iterator.toint()
        vc = mV.iterator.toint()
        ntiles = g1 - g0
        # The first piece's loads go out with tiles 0-1's entries; the math waits until the rows are out.
        kvh = h
        loc = mLoc.iterator.toint()
        vscale = _px_ldg_cg_f32(mVs.iterator.toint())
        nrow0 = Int32(warp == 0) & Int32(tb + (n + _d16f_ad_TK - 1) // _d16f_ad_TK <= g1)
        ld0 = cute.make_rmem_tensor((12,), Int32)
        rowt0 = cute.make_rmem_tensor((1,), Int64)
        _d16f_ad_piece_load(ld0, rowt0, qkv, qw, b, kvh, g, t, nrow0, loc, lane, HQ)
        pol = _d16f_ad_pol_ef()

        bp = b
        tbp = tb
        np_ = n
        for s in cutlass.range_constexpr(STAGES - 1):
            if s < ntiles:
                if g0 + s >= tbp + (np_ + _d16f_ad_TK - 1) // _d16f_ad_TK:
                    tbp = tbp + (np_ + _d16f_ad_TK - 1) // _d16f_ad_TK
                    bp = bp + 1
                    np_ = Int32(0)
                    for p in cutlass.range_constexpr(MAXP):
                        np_ = _d16f_ad_sel_i32(Int32((bp >> 5) == p), _px_shfl_idx(nl[p], bp & 31), np_)
                    _d16f_ad_piece_prefetch(qkv, qw, bp, h, mLoc.iterator.toint(), lane, HQ)
                _d16f_ad_bal_pt(ptr + s * (_d16f_ad_TK * 4), ptv + s * 4, pt0, width, bp, (g0 + s - tbp) * _d16f_ad_TK, np_, tid)
        _px_cp_async_commit()
        _px_cp_async_wait(0)
        cute.arch.barrier()  # entries of tiles 0 .. STAGES - 2 visible to every thread
        for s in cutlass.range_constexpr(STAGES - 1):
            if s < ntiles:
                _d16f_ad_bal_rows(ring + s * (2 * _d16f_ad_TILE), ptr + s * (_d16f_ad_TK * 4), _px_lds32(ptv + s * 4), kc, vc, tid,
                             pol)
            pe = s + STAGES - 1
            if pe < ntiles:
                if g0 + pe >= tbp + (np_ + _d16f_ad_TK - 1) // _d16f_ad_TK:
                    tbp = tbp + (np_ + _d16f_ad_TK - 1) // _d16f_ad_TK
                    bp = bp + 1
                    np_ = Int32(0)
                    for p in cutlass.range_constexpr(MAXP):
                        np_ = _d16f_ad_sel_i32(Int32((bp >> 5) == p), _px_shfl_idx(nl[p], bp & 31), np_)
                    _d16f_ad_piece_prefetch(qkv, qw, bp, h, mLoc.iterator.toint(), lane, HQ)
                _d16f_ad_bal_pt(ptr + (pe % STAGES) * (_d16f_ad_TK * 4), ptv + (pe % STAGES) * 4, pt0, width, bp,
                           (g0 + pe - tbp) * _d16f_ad_TK, np_, tid)
            _px_cp_async_commit()

        qa = cute.make_rmem_tensor((16,), Int32)
        _d16f_ad_piece_math(qa, ld0, rowt0, nrow0, g, t, kc, vc, kscale, vscale, lane, nr)
        o = cute.make_rmem_tensor((16,), Float32)
        ol = cute.make_rmem_tensor((2,), Float32)
        mrun = cute.make_rmem_tensor((2,), Float32)
        for k in cutlass.range_constexpr(16):
            o[k] = Float32(0.0)
        for hd in cutlass.range_constexpr(2):
            ol[hd] = Float32(0.0)
            mrun[hd] = Float32(_d16f_ad_NEG_INF)
        tn = (n + _d16f_ad_TK - 1) // _d16f_ad_TK
        xo = xs + h * (20 * 32 * 4) + lane * 4
        for it in cutlass.range(ntiles, unroll=1):
            _px_cp_async_wait(STAGES - 2)
            cute.arch.barrier()  # tile it landed for all; the stage refilled next is free
            nxt = it + STAGES - 1
            if nxt < ntiles:
                _d16f_ad_bal_rows(ring + (nxt % STAGES) * (2 * _d16f_ad_TILE), ptr + (nxt % STAGES) * (_d16f_ad_TK * 4),
                             _px_lds32(ptv + (nxt % STAGES) * 4), kc, vc, tid, pol)
            pe = nxt + STAGES - 1
            if pe < ntiles:
                if g0 + pe >= tbp + (np_ + _d16f_ad_TK - 1) // _d16f_ad_TK:
                    tbp = tbp + (np_ + _d16f_ad_TK - 1) // _d16f_ad_TK
                    bp = bp + 1
                    np_ = Int32(0)
                    for p in cutlass.range_constexpr(MAXP):
                        np_ = _d16f_ad_sel_i32(Int32((bp >> 5) == p), _px_shfl_idx(nl[p], bp & 31), np_)
                    _d16f_ad_piece_prefetch(qkv, qw, bp, h, mLoc.iterator.toint(), lane, HQ)
                _d16f_ad_bal_pt(ptr + (pe % STAGES) * (_d16f_ad_TK * 4), ptv + (pe % STAGES) * 4, pt0, width, bp,
                           (g0 + pe - tbp) * _d16f_ad_TK, np_, tid)
            _px_cp_async_commit()
            ks = ring + (it % STAGES) * (2 * _d16f_ad_TILE)
            kt = (g0 + it - tb) * _d16f_ad_TK
            if g0 + it + 1 == tb + tn:
                # The request's last tile: its new key's row, from nr, before any warp reads the tile.
                if warp == 0:
                    _d16f_ad_patch_row(ks, n - 1 - kt, lane, nr)
                cute.arch.barrier()
            if kt + sub * 32 < n:
                _d16f_ad_block(ks, ks + _d16f_ad_TILE, sub * 32, kt + sub * 32, qa, o, ol, mrun, sl2, lane, h, n - 1, n)
            if g0 + it + 1 == cutlass.min(g1, tb + tn):
                # Piece end: sub 1 hands its state to sub 0 through xo; sub 0 stores.
                split = c - tb // w
                if sub == 1:
                    _d16f_ad_hand_over(o, mrun, ol, xo)
                cute.arch.barrier()
                if sub == 0:
                    _d16f_ad_take_over(o, mrun, ol, xo)
                    _d16f_ad_store(mO, mM, mL, o, mrun, ol, ((b * 2 + kvh) * SPLITS + split) * _d16f_ad_G, lane)
                if tb + tn <= g1:
                    # Empty slots: m -inf only. The combine weighs a slot by exp(m - max) and selects zero for a dead
                    # slot's O and l, so their bytes are never read into the sums.
                    last = (tb + tn - 1) // w - tb // w
                    for i in cutlass.range(tid, (SPLITS - 1 - last) * 2 * _d16f_ad_G, _d16f_ad_THREADS, unroll=1):
                        e = i >> 3
                        row = ((b * 2 + (e & 1)) * SPLITS + last + 1 + (e >> 1)) * _d16f_ad_G + (i & 7)
                        _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, Float32(_d16f_ad_NEG_INF))
                if g0 + it + 1 < g1:
                    tb = tb + tn
                    b = b + 1
                    n = Int32(0)
                    for p in cutlass.range_constexpr(MAXP):
                        n = _d16f_ad_sel_i32(Int32((b >> 5) == p), _px_shfl_idx(nl[p], b & 31), n)
                    tn = (n + _d16f_ad_TK - 1) // _d16f_ad_TK
                    _d16f_ad_piece_start(qa, qkv, qw, b, kvh, g, t, Int32(warp == 0) & Int32(tb + tn <= g1), loc, kc, vc,
                                    kscale, vscale, lane, nr, HQ)
                    for k in cutlass.range_constexpr(16):
                        o[k] = Float32(0.0)
                    for hd in cutlass.range_constexpr(2):
                        ol[hd] = Float32(0.0)
                        mrun[hd] = Float32(_d16f_ad_NEG_INF)
        _px_cp_async_wait(0)


@cute.jit
def _d16f_ad_bal_launch(mQKV: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
                   mKs: cute.Tensor, mVs: cute.Tensor, mLoc: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor,
                   mL: cute.Tensor, scale_log2: Float32, stream, HQ: cutlass.Constexpr, SPLITS: cutlass.Constexpr,
                   CHUNK: cutlass.Constexpr, MAXP: cutlass.Constexpr):
    # The graph's first kernel: no PDL wait (the cache's new rows are this kernel's own).
    _d16f_ad_bal_kernel(mQKV, mK, mV, mPT, mLen, mKs, mVs, mLoc, mO, mM, mL, scale_log2, HQ, SPLITS, CHUNK, MAXP).launch(
        grid=(_d16f_ad_SM * _d16f_ad_BAL_OCC, 1, 1), block=(_d16f_ad_THREADS, 1, 1), smem=_d16f_ad_bal_smem_bytes(), stream=stream,
        min_blocks_per_mp=_d16f_ad_BAL_OCC, preferred_smem_carveout=100)


def _d16f_ad_fake(dtype, shape, stride):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


def _d16f_ad_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MAXP):
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MAXP)
    fn = _d16f_ad_compiled.get(key)
    if fn is None:
        assert L in (1, 8) and HQ == _d16f_ad_G * HKV and HKV % 2 == 0 and CHUNK % _d16f_ad_TK == 0, key
        assert not _d16f_ad_absorbs(L, WINDOW, SPLITS, CHUNK) or WINDOW + L - 1 - SPLITS * CHUNK <= _d16f_ad_TK, (
            key, "the last split's remainder overflows its rows")
        occ = _d16f_ad_OCCUPANCY[L]
        assert _d16f_ad_balanced(L, WINDOW, P) or occ * (_d16f_ad_smem_bytes(L, WINDOW, CHUNK) + _d16f_ad_SMEM_PER_CTA_FIXED) <= (
            _d16f_ad_SMEM_PER_SM), (key, "smem breaks the stated occupancy")
        M, D = L * _d16f_ad_G, _d16f_ad_D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        part = (batch, HKV, SPLITS, M, D)
        bal = _d16f_ad_balanced(L, WINDOW, P)
        if bal:
            assert HKV == 2 and SPLITS >= 2, key
            assert _d16f_ad_BAL_OCC * (_d16f_ad_bal_smem_bytes() + _d16f_ad_SMEM_PER_CTA_FIXED) <= _d16f_ad_SMEM_PER_SM, key
        qkv_width = (2 * HQ + 2 * HKV) * D
        fn = cute.compile(
            _d16f_ad_bal_launch,
            _d16f_ad_fake(BFloat16, (tokens, qkv_width), (qkv_width, 1)),
            _d16f_ad_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d16f_ad_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d16f_ad_fake(Int32, (batch, width), (width, 1)),
            _d16f_ad_fake(Int32, (batch,), (1,)),
            _d16f_ad_fake(Float32, (), ()),
            _d16f_ad_fake(Float32, (), ()),
            _d16f_ad_fake(Int64, (tokens,), (1,)),
            _d16f_ad_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _d16f_ad_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _d16f_ad_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            *((HQ, SPLITS, CHUNK, MAXP)), options="--enable-tvm-ffi")
        _d16f_ad_compiled[key] = fn
    return fn


_d16f_cb_D = 64
_d16f_cb_EPS = 1e-5
_d16f_cb_NEG_INF = float("-inf")
# 16 lifts ptxas's register cap from 64 to 128, so loads stay ahead of the reduction.
_d16f_cb_ONE_WARP_CTAS = 16


@dsl_user_op
def _d16f_cb_ldcg_v4(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _d16f_cb_ldcg_v4_if(addr: Int64, take: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64), _px_ir(take, Int32)],
                 "{\n\t.reg .pred q;\n\tsetp.ne.b32 q, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@q ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}",
                 "=f,=f,=f,=f,l,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


# Weak load: ptxas sinks ld.global.nc below griddepcontrol.wait.
@dsl_user_op
def _d16f_cb_ldg_early_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.L1::no_allocate.v2.b32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _d16f_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d16f_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d16f_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _d16f_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _d16f_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _d16f_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


# E: passes loaded before part_m is known.
def _d16f_cb_config(SPLITS):
    per_thread = 9
    SL = 1
    while SL < 32 and SL * per_thread < SPLITS:
        SL *= 2
    K = (SPLITS + SL - 1) // SL
    return SL, 1, K


@cute.kernel
def _d16f_cb_kernel(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    G = HQ // HKV
    M = L * G
    W = (2 * HQ + 2 * HKV) * _d16f_cb_D
    RPC = 4 * NW // SL
    K = (SPLITS + SL - 1) // SL
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grp = tidx >> 3
    dg = tidx & 7
    slot = grp % SL
    row = bidx * RPC + grp // SL
    hq = row % HQ
    t = row // HQ
    b = t // L
    r = (t % L) * G + hq % G
    kvh = hq // G

    gate = _px_addr(qkv) + (Int64(t) * W + (HQ + 2 * HKV) * _d16f_cb_D + hq * _d16f_cb_D + 4 * dg) * 2
    g01 = _d16f_cb_ldg_early_v2(gate)
    g23 = _d16f_cb_ldg_early_v2(gate + 64)
    vs = _px_ldg_f32(_px_addr(v_scale))
    cute.arch.griddepcontrol_wait()

    ml0 = ((b * HKV + kvh) * SPLITS + slot) * M + r
    m_base = _px_addr(part_m) + Int64(ml0) * 4
    l_base = _px_addr(part_l) + Int64(ml0) * 4
    o_base = _px_addr(part_o) + (Int64(ml0) * _d16f_cb_D + 4 * dg) * 4
    neg_inf = Float32(_d16f_cb_NEG_INF)
    ms, ls, os, steps = [], [], [], []
    for k in cutlass.range_constexpr(K):
        full = const_expr((k + 1) * SL <= SPLITS)
        in_range = slot + k * SL < SPLITS
        step = Int32(k * SL * M)
        steps.append(step)
        mk = _px_ldg_cg_f32(m_base + step * 4)
        ms.append(mk)
        ls.append(_px_ldg_cg_f32(l_base + step * 4))
        if const_expr(k < E):
            os.append(list(_d16f_cb_ldcg_v4(o_base + step * (_d16f_cb_D * 4))) + list(_d16f_cb_ldcg_v4(o_base + step * (_d16f_cb_D * 4) + 128)))
    for k in cutlass.range_constexpr(E, K):
        take = Int32(cutlass.select_(ms[k] > neg_inf, Int32(1), Int32(0)))
        os.append(list(_d16f_cb_ldcg_v4_if(o_base + steps[k] * (_d16f_cb_D * 4), take))
                  + list(_d16f_cb_ldcg_v4_if(o_base + steps[k] * (_d16f_cb_D * 4) + 128, take)))

    mx = _d16f_cb_max_tree(ms)
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    warp = tidx >> 5
    lane = tidx & 31

    acc = [Float32(0.0)] * 8
    lsum = Float32(0.0)
    zero = Float32(0.0)
    for k in cutlass.range_constexpr(K):
        live = ms[k] > neg_inf
        w = _d16f_cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + w * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + w * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))

    inv = vs * _d16f_cb_rcp(lsum)  # lsum >= 1: the max split has l >= 1
    o = [_d16f_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _d16f_cb_D, _d16f_cb_EPS))
    g = list(_d16f_cb_bf16x2_f32(g01[0])) + list(_d16f_cb_bf16x2_f32(g01[1])) + list(_d16f_cb_bf16x2_f32(g23[0])) \
        + list(_d16f_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _d16f_cb_sigmoid(g[i]) for i in range(8)]
    stores = slot == 0
    if stores:
        dst = _px_addr(out) + (Int64(row) * _d16f_cb_D + 4 * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


@cute.jit
def _d16f_cb_launch(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, stream, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    rpc = 4 * NW // SL
    smem = (NW + NW * 72) * 4 + 32 if const_expr(SL > 4) else 0
    bound = dict(min_blocks_per_mp=_d16f_cb_ONE_WARP_CTAS, preferred_smem_carveout=100)
    _d16f_cb_kernel(part_o, part_m, part_l, qkv, v_scale, out, SPLITS, L, HQ, HKV, SL, NW, E).launch(
        grid=(out.shape[0] * (L * HQ // rpc), 1, 1), block=(32 * NW, 1, 1), smem=smem, stream=stream, use_pdl=True,
        **bound)


_d16f_cb_compiled = {}


def _d16f_cb_get(SPLITS, L, HQ, HKV, cfg=None):
    SL, NW, E = cfg or _d16f_cb_config(SPLITS)
    assert SL & (SL - 1) == 0 and (SL <= 4 or SL == 4 * NW) and (4 * NW // SL) <= HQ and HQ % (4 * NW // SL) == 0, \
        (SL, NW, HQ)
    key = (SPLITS, L, HQ, HKV, SL, NW, E)
    if key not in _d16f_cb_compiled:
        G = HQ // HKV
        B = cute.sym_int()
        po = cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G, _d16f_cb_D),
                                           stride=(HKV * SPLITS * L * G * _d16f_cb_D, SPLITS * L * G * _d16f_cb_D,
                                                   L * G * _d16f_cb_D, _d16f_cb_D, 1), assumed_align=16)
        ml = [cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G),
                                            stride=(HKV * SPLITS * L * G, SPLITS * L * G, L * G, 1), assumed_align=16)
              for _ in range(2)]
        width = (2 * HQ + 2 * HKV) * _d16f_cb_D
        qkv = cute.runtime.make_fake_tensor(BFloat16, (cute.sym_int(), width), stride=(width, 1), assumed_align=16)
        vs = cute.runtime.make_fake_tensor(Float32, (), stride=(), assumed_align=4)
        out = cute.runtime.make_fake_tensor(BFloat16, (B, L, HQ * _d16f_cb_D), stride=(L * HQ * _d16f_cb_D, HQ * _d16f_cb_D, 1),
                                            assumed_align=16)
        _d16f_cb_compiled[key] = cute.compile(_d16f_cb_launch, po, ml[0], ml[1], qkv, vs, out,
                                         cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                                         SPLITS, L, HQ, HKV, SL, NW, E, options="--enable-tvm-ffi")
    return _d16f_cb_compiled[key]


_d16f_ce_FULL_TOPS = (1, 8, 24, 64)


# SPLITS sized at a bucket's lowest batch; narrow buckets keep unused splits few.
_d16f_ce_DECODE_FULL_TOPS = (1, 3, 7, 11, 15, 23, 31, 47, 63, 95, 127)


def _d16f_ce_tops(sliding, q_len):
    return _d16f_ce_DECODE_FULL_TOPS if q_len == 1 else _d16f_ce_FULL_TOPS


def _d16f_ce_bucket_low(batch, sliding, q_len):
    lo = 1
    for top in _d16f_ce_tops(sliding, q_len):
        if batch <= top:
            return lo
        lo = top + 1
    return lo


_d16f_ce_HEADS = (16, 2, 64)
_d16f_ce_LOG2E = math.log2(math.e)


def _d16f_ce_chain(L, window, splits, chunk, attend, covers, maxb):
    hq, hkv, d = _d16f_ce_HEADS
    combine = _d16f_cb_get(splits, L, hq, hkv)

    def plan(data):
        cfg = data["config"]
        span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
        if ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) != _d16f_ce_HEADS or cfg["page_size"] != 1
                or cfg["window"] != window or bool(cfg["rope_theta"]) != bool(window) or not covers(span)
                or cfg["batch"] > maxb):
            return _fb_attention(data)
        batch = cfg["batch"]
        tokens = batch * L
        qkv = data["qkv"].contiguous().view(tokens, -1)
        k_cache = data["k_cache"].view(torch.uint8).view(-1, hkv * d)
        v_cache = data["v_cache"].view(torch.uint8).view(-1, hkv * d)
        part_o = torch.empty((batch, hkv, splits, L * hq // hkv, d), dtype=torch.float32, device=qkv.device)
        part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        attend(qkv, k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"], data["v_scale"],
               data["cache_loc"], part_o, part_m, part_l, cfg["sm_scale"] * cfg["qk_scale_factor"] * _d16f_ce_LOG2E)
        out = torch.empty((batch, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
        combine(part_o, part_m, part_l, qkv, data["v_scale"], out)
        return out

    return plan


def _d16f_ce_ad(L, window, cfg, width):
    hq, hkv, _ = _d16f_ce_HEADS
    # The kernel reads the lengths once into MAXP passes of 32 lanes, enough for the bucket's top batch.
    top = next(t for t in _d16f_ce_DECODE_FULL_TOPS if cfg["batch"] <= t)
    maxp = -(-top // 32)
    cfg = dict(cfg, batch=_d16f_ce_bucket_low(cfg["batch"], False, L))
    splits, chunk, _ = _d16f_ad_launch_config(cfg, width)
    return _d16f_ce_chain(L, window, splits, chunk, _d16f_ad_get(L, window, 1, hq, hkv, splits, chunk, maxp),
                     lambda span: _d16f_ad_covers(L, window, splits, chunk, span), 32 * maxp)


_d16f_ROW = (1, 0, 16, 86001)


def _d16f_build():
    q_len, window, batch, width = _d16f_ROW
    hq, hkv, d = _d16f_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _d16f_ce_ad(q_len, window, cfg, width)


_d16f_PLAN = _d16f_build()

# ==== module cell_d32f (ca3c83842837) ====

# prefix: _d32f_
"""Scored cell d32f (q_len 1, full, batch 32): its own copy of v19's ad path, from work/w14/gen_cells.py.
_d32f_xx_name is v19's _xx_name in work/v19src (pp prep.py, ad attn_decode.py, cb combine.py, ce cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Float16, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import math
import cutlass.utils


_d32f_pp_D = 64
_d32f_pp_VEC = 8  # one 16-byte load
_d32f_pp_LANES = _d32f_pp_D // _d32f_pp_VEC
_d32f_pp_EPS = 1e-5


# Volatile: program order, so all loads go out first.
@dsl_user_op
def _d32f_pp_ldg16(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _d32f_pp_ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64)], "ld.global.nc.s64 $0, [$1];", "=l,l", side_effects=True))


@dsl_user_op
def _d32f_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


def _d32f_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_d32f_pp_mul = _d32f_pp_binop("mul")
_d32f_pp_add = _d32f_pp_binop("add")


@dsl_user_op
def _d32f_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _d32f_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d32f_pp_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(lo, Float32), _px_ir(hi, Float32)], "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _d32f_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


_d32f_ad_SM = 132
_d32f_ad_D = 64
_d32f_ad_G = 8
_d32f_ad_TK = 64
_d32f_ad_ROWB = 128  # bytes/key: 2 kv heads x 64 e4m3
_d32f_ad_TILE = _d32f_ad_TK * _d32f_ad_ROWB  # one stage: 8 KB of K, then 8 KB of V
_d32f_ad_THREADS = 128
# Passed as .minnctapersm: with .reqntid alone ptxas capped at 80 registers and spilled.
_d32f_ad_OCCUPANCY = {1: 3, 8: 2}
_d32f_ad_SMEM_PER_SM = 228 * 1024  # H200
_d32f_ad_SMEM_PER_CTA_FIXED = 2048  # per CTA: 1 KB the SM reserves, 1 KB static DSL smem


_d32f_ad_ONES = 0x3C003C00  # f16x2 (1.0, 1.0)


_d32f_ad_NEG_INF = float("-inf")
_d32f_ad_compiled = {}
_d32f_ad_BAL_OCC = 3
_d32f_ad_BAL_STAGES = 3
_d32f_ad_BAL_SPREAD = 1.2  # longest request / mean kept balanced at a low batch
_d32f_ad_BAL_MIN_TILES = 2  # W floor in tiles (CHUNK = 64 x it)
_d32f_ad_XO = 2 * 20 * 32 * 4  # hand-over scratch: 20 words per lane per head


# Full decode keeps 2 stages so 3 CTAs with long splits fit an SM.
def _d32f_ad_stages(L, WINDOW):
    return 2 if (L == 1 and WINDOW == 0) else 4


def _d32f_ad_smem_bytes(L, WINDOW, CHUNK):
    return _d32f_ad_stages(L, WINDOW) * 2 * _d32f_ad_TILE + (CHUNK + (_d32f_ad_TK if WINDOW > 0 else 0)) * 4 + 128


def _d32f_ad_balanced(L, WINDOW, P):
    return L == 1 and WINDOW == 0 and P == 1


def _d32f_ad_bal_smem_bytes():
    return _d32f_ad_BAL_STAGES * (2 * _d32f_ad_TILE + _d32f_ad_TK * 4 + 4) + _d32f_ad_XO + 256 + 256


def _d32f_ad_absorbs(L, WINDOW, SPLITS, CHUNK):
    return WINDOW > 0 and SPLITS * CHUNK < WINDOW + L - 1


def _d32f_ad_covers(L, WINDOW, SPLITS, CHUNK, span):
    if _d32f_ad_balanced(L, WINDOW, 1):
        return True
    return SPLITS * CHUNK >= span or (_d32f_ad_absorbs(L, WINDOW, SPLITS, CHUNK) and span <= WINDOW + L - 1)


def _d32f_ad_launch_config(cfg, page_table_width):
    L, window, page = cfg["q_len"], cfg["window"], cfg["page_size"]
    batch, kv_ctas = cfg["batch"], cfg["num_kv_heads"] // 2
    # SPLITS caps a request's pieces (the kernel raises W to keep it); CHUNK is W's floor in keys.
    ctas = _d32f_ad_SM * _d32f_ad_BAL_OCC
    splits = min(ctas, max(2, -(-int(_d32f_ad_BAL_SPREAD * ctas) // batch) + 2))
    return splits, _d32f_ad_BAL_MIN_TILES * _d32f_ad_TK, (ctas, 1, 1)


@dsl_user_op
def _d32f_ad_ldg_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.cg.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _d32f_ad_ldg_cg_i32_or(addr: Int64, ok: Int32, other: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64), _px_ir(ok, Int32), _px_ir(other, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b32 $0, $3;\n\t"
                         "@p ld.global.cg.b32 $0, [$1];\n\t}", "=r,l,r,r", side_effects=True))


@dsl_user_op
def _d32f_ad_stg_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", side_effects=True)


@dsl_user_op
def _d32f_ad_sel_i32(p: Int32, a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(p, Int32), _px_ir(a, Int32), _px_ir(b, Int32)],
                         "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.b32 $0, $2, $3, q;\n\t}", "=r,r,r,r"))


@dsl_user_op
def _d32f_ad_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _d32f_ad_opaque(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "mov.b32 $0, $1;", "=r,r"))


@dsl_user_op
def _d32f_ad_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d32f_ad_fmin(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "min.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _d32f_ad_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d32f_ad_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _d32f_ad_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _d32f_ad_e4m3x4_f16x2(x: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(x, Int32)],
                 "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $2;\n\tcvt.rn.f16x2.e4m3x2 $0, l;\n\t"
                 "cvt.rn.f16x2.e4m3x2 $1, h;\n\t}", "=r,=r,r")
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _d32f_ad_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _d32f_ad_mma_f16(a, b0: Int32, b1: Int32, c, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4),
                 [_px_ir(v, Int32) for v in a] + [_px_ir(b0, Int32), _px_ir(b1, Int32)] + [_px_ir(v, Float32) for v in c],
                 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, "
                 "{$10, $11, $12, $13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f")
    return _px_unpack(st, Float32, 4)


# 4 B needs cp.async.ca (.cg takes only 16 B); size 0 zero-fills.
@cute.jit
def _d32f_ad_cp_async4(dst: Int32, src: Int64, size: Int32):
    cute.arch.inline_ptx("cp.async.ca.shared.global [{$r0}], [{$r1}], 4, {$r2};", read_only_args=[dst, src, size])


@dsl_user_op
def _d32f_ad_movt(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32)], "movmatrix.sync.aligned.m8n8.trans.b16 $0, $1;", "=r,r",
                         side_effects=True))


@dsl_user_op
def _d32f_ad_p2_f16x2(s0: Float32, s1: Float32, sl2: Float32, nm0: Float32, nm1: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (s0, s1, sl2, nm0, nm1)],
                         "{\n\t.reg .f32 a, b;\n\tfma.rn.f32 a, $1, $3, $4;\n\tfma.rn.f32 b, $2, $3, $5;\n\t"
                         "ex2.approx.ftz.f32 a, a;\n\tex2.approx.ftz.f32 b, b;\n\tcvt.rn.f16x2.f32 $0, b, a;\n\t}",
                         "=r,f,f,f,f,f"))


# One warp's 32 keys of one kv head, transposed: S^T = K Q^T has the keys as M (two 16-key groups kg) and the 8 query
# heads as N, and O^T = V^T P^T has the 64 dims as M, so no MMA row is padding. Lane (g, t) holds keys 16 kg + g and
# + 8 of heads 2t, 2t + 1 in S^T; P^T's 8 x 8 halves become B fragments by movmatrix. o[4 j + e]: dim block
# j = 2 dg + ep, e = 2 r + c for dim d(dg, g) + ep + 2 r (d = (2 dg + g / 4) 16 + (g % 4) 4) of head 2t + c.
# mrun, ol: heads 2t, 2t + 1 (log2 units; ol is the ones-MMA column sum of the f16 P).
@cute.jit
def _d32f_ad_block(ks: Int32, vs: Int32, key_off: Int32, kabs: Int32, qa: cute.Tensor, o: cute.Tensor, ol: cute.Tensor,
              mrun: cute.Tensor, sl2: Float32, lane: Int32, h: Int32, seq: Int32, c1: Int32):
    g = lane >> 2
    t = lane & 3
    t2 = 2 * t
    sc = cute.make_rmem_tensor((8,), Float32)
    krow = ks + (key_off + (lane & 7)) * _d32f_ad_ROWB + (((h * 4 + (lane >> 3)) ^ (lane & 7)) << 4)
    for kg in cutlass.range_constexpr(2):
        k0 = _px_ldsm4(krow + (2 * kg) * 8 * _d32f_ad_ROWB)
        k1 = _px_ldsm4(krow + (2 * kg + 1) * 8 * _d32f_ad_ROWB)
        c = [Float32(0.0)] * 4
        for m in cutlass.range_constexpr(4):
            lo0, hi0 = _d32f_ad_e4m3x4_f16x2(k0[m])
            lo1, hi1 = _d32f_ad_e4m3x4_f16x2(k1[m])
            c = _d32f_ad_mma_f16([lo0, lo1, hi0, hi1], qa[m * 4], qa[m * 4 + 2], c)
        for e in cutlass.range_constexpr(4):
            sc[kg * 4 + e] = c[e]

    need = Int32(kabs + 32 > cutlass.min(c1, seq + 1))
    # A 0-or-1-trip loop, not an if (ptxas if-converts it); _d32f_ad_opaque stops LLVM folding it back.
    for _ in cutlass.range(_d32f_ad_opaque(need), unroll=1):
        hi = cutlass.min(c1 - 1, seq)
        for kg in cutlass.range_constexpr(2):
            for e in cutlass.range_constexpr(4):
                key = kabs + 16 * kg + 8 * (e >> 1) + g
                sc[kg * 4 + e] = _d32f_ad_keep_or_ninf(Int32(key <= hi), sc[kg * 4 + e])

    alpha = []
    nm = []
    amin = Float32(1.0)
    for c in cutlass.range_constexpr(2):
        mx = _d32f_ad_fmax(_d32f_ad_fmax(sc[c], sc[2 + c]), _d32f_ad_fmax(sc[4 + c], sc[6 + c]))
        for x in (4, 8, 16):
            mx = _d32f_ad_fmax(mx, _px_shfl_xor_f32(mx, Int32(x)))
        m_old = mrun[c]
        m_new = _d32f_ad_fmax(m_old, mx * sl2)
        m_use = _d32f_ad_finite_or_zero(m_new)
        a_r = _d32f_ad_ex2(m_old - m_use)
        mrun[c] = m_new
        alpha.append(a_r)
        amin = _d32f_ad_fmin(amin, a_r)
        nm.append(Float32(0.0) - m_use)
    pb = []
    for kg in cutlass.range_constexpr(2):
        pb.append([_d32f_ad_movt(_d32f_ad_p2_f16x2(sc[kg * 4 + 2 * r], sc[kg * 4 + 2 * r + 1], sl2, nm[0], nm[1]))
                   for r in range(2)])
    if _d32f_ad_any_below_one(amin) != 0:
        for c in cutlass.range_constexpr(2):
            ol[c] = ol[c] * alpha[c]
            for j in cutlass.range_constexpr(4):
                for r in cutlass.range_constexpr(2):
                    o[4 * j + 2 * r + c] = o[4 * j + 2 * r + c] * alpha[c]

    for kg in cutlass.range_constexpr(2):
        d = _d32f_ad_mma_f16([Int32(_d32f_ad_ONES)] * 4, pb[kg][0], pb[kg][1], [ol[0], ol[1], ol[0], ol[1]])
        ol[0] = d[0]
        ol[1] = d[1]
        vrow = vs + (key_off + 16 * kg + t2) * _d32f_ad_ROWB + (g & 3) * 4
        for dg in cutlass.range_constexpr(2):
            chunk = h * 4 + dg * 2 + (g >> 2)
            w = []
            for q in cutlass.range_constexpr(4):
                dk = (q & 1) + 8 * (q >> 1)
                w.append(_px_lds32(vrow + dk * _d32f_ad_ROWB + ((chunk ^ (t2 + (q & 1))) << 4)))
            t0 = _d32f_ad_prmt(w[0], w[1], 0x5140)
            t1 = _d32f_ad_prmt(w[0], w[1], 0x7362)
            t3 = _d32f_ad_prmt(w[2], w[3], 0x5140)
            t4 = _d32f_ad_prmt(w[2], w[3], 0x7362)
            x = [_d32f_ad_prmt(t0, t3, 0x5410), _d32f_ad_prmt(t0, t3, 0x7632), _d32f_ad_prmt(t1, t4, 0x5410),
                 _d32f_ad_prmt(t1, t4, 0x7632)]
            v = [_d32f_ad_e4m3x4_f16x2(x[e]) for e in range(4)]
            for ep in cutlass.range_constexpr(2):
                j = dg * 2 + ep
                d = _d32f_ad_mma_f16([v[ep][0], v[ep + 2][0], v[ep][1], v[ep + 2][1]], pb[kg][0], pb[kg][1],
                                [o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]])
                for e in cutlass.range_constexpr(4):
                    o[4 * j + e] = d[e]


@cute.jit
def _d32f_ad_store_ml(mM: cute.Tensor, mL: cute.Tensor, row: Int32, m: Float32, l: Float32):
    _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, m)
    _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, l)


# Lane (g, t) stores heads 2t, 2t + 1: per dim group dg the 4 dims from d(dg, g) (see _d32f_ad_block).
@cute.jit
def _d32f_ad_store(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor,
              row0: Int32, lane: Int32):
    g = lane >> 2
    t = lane & 3
    for c in cutlass.range_constexpr(2):
        row = row0 + 2 * t + c
        for dg in cutlass.range_constexpr(2):
            dst = mO.iterator.toint() + Int64(row) * (_d32f_ad_D * 4) + ((dg * 2 + (g >> 2)) * 16 + (g & 3) * 4) * 4
            _d32f_ad_stg_v4_f32(dst, o[4 * (2 * dg) + c], o[4 * (2 * dg + 1) + c], o[4 * (2 * dg) + 2 + c],
                           o[4 * (2 * dg + 1) + 2 + c])
        if g == 0:
            _d32f_ad_store_ml(mM, mL, row, mrun[c], ol[c])


@cute.jit
def _d32f_ad_hand_over(o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor, xo: Int32):
    for k in cutlass.range_constexpr(16):
        _px_sts_f32(xo + k * 128, o[k])
    for c in cutlass.range_constexpr(2):
        _px_sts_f32(xo + (16 + c) * 128, mrun[c])
        _px_sts_f32(xo + (18 + c) * 128, ol[c])


@cute.jit
def _d32f_ad_take_over(o: cute.Tensor, mrun: cute.Tensor, ol: cute.Tensor, xo: Int32):
    for c in cutlass.range_constexpr(2):
        m2 = _px_lds_f32(xo + (16 + c) * 128)
        l2 = _px_lds_f32(xo + (18 + c) * 128)
        m_all = _d32f_ad_fmax(mrun[c], m2)
        m_use = _d32f_ad_finite_or_zero(m_all)
        a1 = _d32f_ad_ex2(mrun[c] - m_use)
        a2 = _d32f_ad_ex2(m2 - m_use)
        for j in cutlass.range_constexpr(4):
            for r in cutlass.range_constexpr(2):
                k = 4 * j + 2 * r + c
                o[k] = o[k] * a1 + _px_lds_f32(xo + k * 128) * a2
        ol[c] = ol[c] * a1 + l2 * a2
        mrun[c] = m_all


@dsl_user_op
def _d32f_ad_ldg_nc_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.nc.v2.b32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@cute.jit
def _d32f_ad_sts_v2(addr: Int32, a: Int32, b: Int32):
    cute.arch.inline_ptx("st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b])


@dsl_user_op
def _d32f_ad_ldg16_if(addr: Int64, ok: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                 "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\tmov.b32 $2, 0;\n\t"
                 "mov.b32 $3, 0;\n\t@p ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}",
                 "=r,=r,=r,=r,l,r", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _d32f_ad_ldg_i64_if(addr: Int64, ok: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64), _px_ir(ok, Int32)],
                         "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.b64 $0, 0;\n\t@p ld.global.nc.s64 $0, [$1];\n\t}",
                         "=l,l,r", side_effects=True))


# Prep folded in, at the start of request b's piece. Every lane: b's query, RMS-normed from qkv into f16 A fragments
# with prep's arithmetic. Lane (g, t) holds head g's columns 16m + 4t .. + 3; prep's 8-column partial sums pair lanes
# t, t ^ 1, and its butterfly over 8-column chunks (xor 4, 2, 1) is m ^ 2, m ^ 1 in the lane, then lane t ^ 2, so the
# sum is bit for bit prep's. With nrow != 0 (warp 0 of the CTA holding b's last tile): b's new cache entries as prep
# makes them (lanes 0-15 the K row, 16-31 the V row, 8 columns each), stored to row cache_loc[b] and to nr + 8 lane
# for the smem patch of b's last tile, whose cp.async reads the row before this store is ordered with it. All loads
# go out before either computation waits on one.
@cute.jit
def _d32f_ad_piece_load(ld: cute.Tensor, rowt: cute.Tensor, qkv: Int64, width: Int32, b: Int32, kvh: Int32,
                   g: Int32, t: Int32, nrow: Int32, loc: Int64, lane: Int32, HQ: cutlass.Constexpr):
    src = qkv + (Int64(b) * Int64(width) + Int64((kvh * _d32f_ad_G + g) * _d32f_ad_D + 4 * t)) * 2
    qw = []
    for m in cutlass.range_constexpr(4):
        w0, w1 = _d32f_ad_ldg_nc_v2(src + 32 * m)
        qw += [w0, w1]
    isv = lane >> 4
    hh = (lane >> 3) & 1
    c = lane & 7
    w = _d32f_ad_ldg16_if(qkv + (Int64(b) * Int64(width) + Int64((HQ + 2 * isv + hh) * _d32f_pp_D + c * _d32f_pp_VEC)) * 2,
                     nrow)
    row = _d32f_ad_ldg_i64_if(loc + Int64(b) * 8, nrow) * (2 * _d32f_pp_D)
    for k in cutlass.range_constexpr(8):
        ld[k] = qw[k]
    for k in cutlass.range_constexpr(4):
        ld[8 + k] = w[k]
    rowt[0] = row


@cute.jit
def _d32f_ad_piece_math(qa: cute.Tensor, ld: cute.Tensor, rowt: cute.Tensor, nrow: Int32, g: Int32, t: Int32,
                   kc: Int64, vc: Int64, kscale: Float32, vscale: Float32, lane: Int32, nr: Int32):
    qw = [ld[k] for k in range(8)]
    w = [ld[8 + k] for k in range(4)]
    row = rowt[0]
    isv = lane >> 4
    hh = (lane >> 3) & 1
    c = lane & 7

    x = []
    for m in cutlass.range_constexpr(4):
        a0, a1 = _d32f_pp_bf16x2(qw[2 * m])
        a2, a3 = _d32f_pp_bf16x2(qw[2 * m + 1])
        x.append([a0, a1, a2, a3])
    s = []
    for m in cutlass.range_constexpr(4):
        p = (x[m][0] * x[m][0] + x[m][1] * x[m][1]) + (x[m][2] * x[m][2] + x[m][3] * x[m][3])
        s.append(p + _px_shfl_xor_f32(p, Int32(1)))
    v = (s[0] + s[2]) + (s[1] + s[3])
    ss = v + _px_shfl_xor_f32(v, Int32(2))
    r = _px_rsqrt(_d32f_pp_add(ss * Float32(1.0 / _d32f_pp_D), Float32(_d32f_pp_EPS)))
    for m in cutlass.range_constexpr(4):
        n = [_d32f_pp_mul(e, r) for e in x[m]]
        qa[m * 4] = _d32f_pp_f16x2(n[0], n[1])
        qa[m * 4 + 2] = _d32f_pp_f16x2(n[2], n[3])
        qa[m * 4 + 1] = Int32(0)
        qa[m * 4 + 3] = Int32(0)

    if nrow != 0:
        y = []
        for i in cutlass.range_constexpr(4):
            lo, hi = _d32f_pp_bf16x2(w[i])
            y += [lo, hi]
        sk = (y[0] * y[0] + y[1] * y[1]) + (y[2] * y[2] + y[3] * y[3]) + ((y[4] * y[4] + y[5] * y[5]) +
                                                                           (y[6] * y[6] + y[7] * y[7]))
        for m in cutlass.range_constexpr(3):
            sk = sk + _px_shfl_xor_f32(sk, Int32(_d32f_pp_LANES >> (m + 1)))
        rk = _px_rsqrt(_d32f_pp_add(sk * Float32(1.0 / _d32f_pp_D), Float32(_d32f_pp_EPS)))
        isv_p = isv != 0
        sc = Float32(cutlass.select_(isv_p, vscale, kscale))
        rs = _d32f_pp_rcp(sc)
        q = [_d32f_pp_div(Float32(cutlass.select_(isv_p, e, _d32f_pp_mul(e, rk))), sc, rs) for e in y]
        lo = _d32f_pp_e4m3x4(q[0], q[1], q[2], q[3])
        hi = _d32f_pp_e4m3x4(q[4], q[5], q[6], q[7])
        _px_stg_v2(cutlass.select_(isv_p, vc, kc) + row + Int64(hh * _d32f_pp_D + c * _d32f_pp_VEC), lo, hi)
        _d32f_ad_sts_v2(nr + lane * 8, lo, hi)


# Both halves at once (a piece switch): the loads, then the math.
@cute.jit
def _d32f_ad_piece_start(qa: cute.Tensor, qkv: Int64, width: Int32, b: Int32, kvh: Int32, g: Int32, t: Int32,
                    nrow: Int32, loc: Int64, kc: Int64, vc: Int64, kscale: Float32, vscale: Float32, lane: Int32,
                    nr: Int32, HQ: cutlass.Constexpr):
    ld = cute.make_rmem_tensor((12,), Int32)
    rowt = cute.make_rmem_tensor((1,), Int64)
    _d32f_ad_piece_load(ld, rowt, qkv, width, b, kvh, g, t, nrow, loc, lane, HQ)
    _d32f_ad_piece_math(qa, ld, rowt, nrow, g, t, kc, vc, kscale, vscale, lane, nr)


# Request bb's query (this warp's kv head: 8 lines), new-row (4 lines) and cache_loc lines to L2, ahead of its piece.
@cute.jit
def _d32f_ad_piece_prefetch(qkv: Int64, width: Int32, bb: Int32, kvh: Int32, loc: Int64, lane: Int32,
                            HQ: cutlass.Constexpr):
    base = qkv + Int64(bb) * Int64(width) * 2
    a = base + Int64((kvh * _d32f_ad_G + lane) * _d32f_ad_D) * 2
    a = cutlass.select_(lane >= 8, base + Int64((HQ + lane - 8) * _d32f_ad_D) * 2, a)
    a = cutlass.select_(lane == 12, loc + Int64(bb) * 8, a)
    if lane < 13:
        cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[a])


# The request's last tile: warp 0 overwrites key kk's K and V bytes (cp.async brought the cache's old row) with nr's.
@cute.jit
def _d32f_ad_patch_row(st: Int32, kk: Int32, lane: Int32, nr: Int32):
    lo, hi = _px_lds64(nr + lane * 8)
    ch = ((lane >> 3) & 1) * 4 + ((lane & 7) >> 1)
    _d32f_ad_sts_v2(st + (lane >> 4) * _d32f_ad_TILE + kk * _d32f_ad_ROWB + ((ch ^ (kk & 7)) << 4) + (lane & 1) * 8, lo, hi)


# 4-byte cp.async: a page-table row is only 4-byte aligned.
@cute.jit
def _d32f_ad_bal_pt(pts: Int32, ptv: Int32, pt0: Int64, width: Int32, b: Int32, key0: Int32, n: Int32, tid: Int32):
    if tid == 0:
        _px_sts32(ptv, n - key0)
    if tid < _d32f_ad_TK:
        _d32f_ad_cp_async4(pts + tid * 4, pt0 + (Int64(b) * Int64(width) + Int64(cutlass.min(key0 + tid, n - 1))) * 4,
                      _d32f_ad_sel_i32(Int32(key0 + tid < n), Int32(4), Int32(0)))


# K/V rows are read once: L2 evict-first, so the stream does not push the partials (read by the combine) out of L2.
@dsl_user_op
def _d32f_ad_pol_ef(*, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", side_effects=True))


@cute.jit
def _d32f_ad_cp_async16_ef(dst: Int32, src: Int64, size: Int32, pol: Int64):
    cute.arch.inline_ptx("cp.async.cg.shared.global.L2::cache_hint [{$r0}], [{$r1}], 16, {$r2}, {$r3};",
                         read_only_args=[dst, src, size, pol])


@cute.jit
def _d32f_ad_bal_rows(st: Int32, pts: Int32, valid: Int32, kc: Int64, vc: Int64, tid: Int32, pol: Int64):
    ch = tid & 7
    kk0 = tid >> 3
    dst0 = st + kk0 * _d32f_ad_ROWB + ((ch ^ (kk0 & 7)) << 4)
    for i in cutlass.range_constexpr(4):
        row = _px_lds32(pts + (kk0 + 16 * i) * 4)
        size = _d32f_ad_sel_i32(Int32(kk0 + 16 * i < valid), Int32(16), Int32(0))
        src = Int64(cutlass.max(row, Int32(0))) * (2 * _d32f_ad_D) + ch * 16
        _d32f_ad_cp_async16_ef(dst0 + 16 * i * _d32f_ad_ROWB, kc + src, size, pol)
        _d32f_ad_cp_async16_ef(dst0 + 16 * i * _d32f_ad_ROWB + _d32f_ad_TILE, vc + src, size, pol)


# W = max(ceil(total / CTAs), CHUNK / 64, ceil(longest / (SPLITS - 1))).
# Tile t's entries ride cp.async group t - STAGES + 1, ahead of its rows.
@cute.kernel
def _d32f_ad_bal_kernel(mQKV: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
                   mKs: cute.Tensor, mVs: cute.Tensor, mLoc: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor,
                   mL: cute.Tensor, scale_log2: Float32, HQ: cutlass.Constexpr, SPLITS: cutlass.Constexpr,
                   CHUNK: cutlass.Constexpr, MAXP: cutlass.Constexpr):
    STAGES = _d32f_ad_BAL_STAGES
    tid, _, _ = cute.arch.thread_idx()
    c, _, _ = cute.arch.block_idx()
    ncta, _, _ = cute.arch.grid_dim()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    ring = smem.allocate_array(Uint8, num_elems=STAGES * 2 * _d32f_ad_TILE, byte_alignment=128).toint()
    ptr = smem.allocate_array(Int32, num_elems=STAGES * _d32f_ad_TK, byte_alignment=16).toint()
    ptv = smem.allocate_array(Int32, num_elems=STAGES, byte_alignment=16).toint()
    xs = smem.allocate_array(Uint8, num_elems=_d32f_ad_XO, byte_alignment=16).toint()
    nr = smem.allocate_array(Uint8, num_elems=256, byte_alignment=16).toint()
    warp = tid >> 5
    lane = tid & 31
    g = lane >> 2
    t = lane & 3
    h = warp & 1
    sub = warp >> 1

    # One read of the lengths (nb <= 32 MAXP, the plan's guard): lane l of pass p keeps request 32 p + l's keys, so
    # finding g0's request below needs no second read.
    nb = mLen.shape[0]
    lens = mLen.iterator.toint()
    total = Int32(0)
    longest = Int32(0)
    nl = []
    for p in cutlass.range_constexpr(MAXP):
        nl.append(_d32f_ad_ldg_cg_i32_or(lens + Int64(p * 32 + lane) * 4, Int32(p * 32 + lane < nb), Int32(0)))
    for p in cutlass.range_constexpr(MAXP):
        tl = (nl[p] + (_d32f_ad_TK - 1)) // _d32f_ad_TK
        s_ = tl
        m_ = tl
        for k in cutlass.range_constexpr(5):
            s_ = s_ + _px_shfl_xor(s_, Int32(1 << k))
            m_ = cutlass.max(m_, _px_shfl_xor(m_, Int32(1 << k)))
        total = total + s_
        longest = cutlass.max(longest, m_)
    w = cutlass.max((total + ncta - 1) // ncta, Int32(CHUNK // _d32f_ad_TK))
    w = cutlass.max(w, (longest + (SPLITS - 2)) // (SPLITS - 1))
    g0 = c * w
    g1 = cutlass.min(g0 + w, total)
    if g0 < g1:
        b = Int32(0)
        tb = Int32(0)
        cb = Int32(0)
        for p in cutlass.range_constexpr(MAXP):
            tl = (nl[p] + (_d32f_ad_TK - 1)) // _d32f_ad_TK
            inc = tl
            for k in cutlass.range_constexpr(5):
                up = _px_shfl_up(inc, Int32(1 << k))
                inc = inc + _d32f_ad_sel_i32(Int32(lane >= (1 << k)), up, Int32(0))
            done = _px_popc(_px_ballot(Int32(cb + inc <= g0) & Int32(p * 32 + lane < nb)))
            end_before = cb + _px_shfl_idx(inc, cutlass.max(done - 1, Int32(0)))
            tb = _d32f_ad_sel_i32(Int32(done > 0), end_before, tb)
            b = b + done
            cb = cb + _px_shfl_idx(inc, Int32(31))
        n = Int32(0)
        for p in cutlass.range_constexpr(MAXP):
            n = _d32f_ad_sel_i32(Int32((b >> 5) == p), _px_shfl_idx(nl[p], b & 31), n)
        kscale = _px_ldg_cg_f32(mKs.iterator.toint())
        sl2 = scale_log2 * kscale
        qkv = mQKV.iterator.toint()
        qw = mQKV.shape[1]
        width = mPT.shape[1]
        pt0 = mPT.iterator.toint()
        kc = mK.iterator.toint()
        vc = mV.iterator.toint()
        ntiles = g1 - g0
        # The first piece's loads go out with tiles 0-1's entries; the math waits until the rows are out.
        kvh = h
        loc = mLoc.iterator.toint()
        vscale = _px_ldg_cg_f32(mVs.iterator.toint())
        nrow0 = Int32(warp == 0) & Int32(tb + (n + _d32f_ad_TK - 1) // _d32f_ad_TK <= g1)
        ld0 = cute.make_rmem_tensor((12,), Int32)
        rowt0 = cute.make_rmem_tensor((1,), Int64)
        _d32f_ad_piece_load(ld0, rowt0, qkv, qw, b, kvh, g, t, nrow0, loc, lane, HQ)
        pol = _d32f_ad_pol_ef()

        bp = b
        tbp = tb
        np_ = n
        for s in cutlass.range_constexpr(STAGES - 1):
            if s < ntiles:
                if g0 + s >= tbp + (np_ + _d32f_ad_TK - 1) // _d32f_ad_TK:
                    tbp = tbp + (np_ + _d32f_ad_TK - 1) // _d32f_ad_TK
                    bp = bp + 1
                    np_ = Int32(0)
                    for p in cutlass.range_constexpr(MAXP):
                        np_ = _d32f_ad_sel_i32(Int32((bp >> 5) == p), _px_shfl_idx(nl[p], bp & 31), np_)
                    _d32f_ad_piece_prefetch(qkv, qw, bp, h, mLoc.iterator.toint(), lane, HQ)
                _d32f_ad_bal_pt(ptr + s * (_d32f_ad_TK * 4), ptv + s * 4, pt0, width, bp, (g0 + s - tbp) * _d32f_ad_TK, np_, tid)
        _px_cp_async_commit()
        _px_cp_async_wait(0)
        cute.arch.barrier()  # entries of tiles 0 .. STAGES - 2 visible to every thread
        for s in cutlass.range_constexpr(STAGES - 1):
            if s < ntiles:
                _d32f_ad_bal_rows(ring + s * (2 * _d32f_ad_TILE), ptr + s * (_d32f_ad_TK * 4), _px_lds32(ptv + s * 4), kc, vc, tid,
                             pol)
            pe = s + STAGES - 1
            if pe < ntiles:
                if g0 + pe >= tbp + (np_ + _d32f_ad_TK - 1) // _d32f_ad_TK:
                    tbp = tbp + (np_ + _d32f_ad_TK - 1) // _d32f_ad_TK
                    bp = bp + 1
                    np_ = Int32(0)
                    for p in cutlass.range_constexpr(MAXP):
                        np_ = _d32f_ad_sel_i32(Int32((bp >> 5) == p), _px_shfl_idx(nl[p], bp & 31), np_)
                    _d32f_ad_piece_prefetch(qkv, qw, bp, h, mLoc.iterator.toint(), lane, HQ)
                _d32f_ad_bal_pt(ptr + (pe % STAGES) * (_d32f_ad_TK * 4), ptv + (pe % STAGES) * 4, pt0, width, bp,
                           (g0 + pe - tbp) * _d32f_ad_TK, np_, tid)
            _px_cp_async_commit()

        qa = cute.make_rmem_tensor((16,), Int32)
        _d32f_ad_piece_math(qa, ld0, rowt0, nrow0, g, t, kc, vc, kscale, vscale, lane, nr)
        o = cute.make_rmem_tensor((16,), Float32)
        ol = cute.make_rmem_tensor((2,), Float32)
        mrun = cute.make_rmem_tensor((2,), Float32)
        for k in cutlass.range_constexpr(16):
            o[k] = Float32(0.0)
        for hd in cutlass.range_constexpr(2):
            ol[hd] = Float32(0.0)
            mrun[hd] = Float32(_d32f_ad_NEG_INF)
        tn = (n + _d32f_ad_TK - 1) // _d32f_ad_TK
        xo = xs + h * (20 * 32 * 4) + lane * 4
        for it in cutlass.range(ntiles, unroll=1):
            _px_cp_async_wait(STAGES - 2)
            cute.arch.barrier()  # tile it landed for all; the stage refilled next is free
            nxt = it + STAGES - 1
            if nxt < ntiles:
                _d32f_ad_bal_rows(ring + (nxt % STAGES) * (2 * _d32f_ad_TILE), ptr + (nxt % STAGES) * (_d32f_ad_TK * 4),
                             _px_lds32(ptv + (nxt % STAGES) * 4), kc, vc, tid, pol)
            pe = nxt + STAGES - 1
            if pe < ntiles:
                if g0 + pe >= tbp + (np_ + _d32f_ad_TK - 1) // _d32f_ad_TK:
                    tbp = tbp + (np_ + _d32f_ad_TK - 1) // _d32f_ad_TK
                    bp = bp + 1
                    np_ = Int32(0)
                    for p in cutlass.range_constexpr(MAXP):
                        np_ = _d32f_ad_sel_i32(Int32((bp >> 5) == p), _px_shfl_idx(nl[p], bp & 31), np_)
                    _d32f_ad_piece_prefetch(qkv, qw, bp, h, mLoc.iterator.toint(), lane, HQ)
                _d32f_ad_bal_pt(ptr + (pe % STAGES) * (_d32f_ad_TK * 4), ptv + (pe % STAGES) * 4, pt0, width, bp,
                           (g0 + pe - tbp) * _d32f_ad_TK, np_, tid)
            _px_cp_async_commit()
            ks = ring + (it % STAGES) * (2 * _d32f_ad_TILE)
            kt = (g0 + it - tb) * _d32f_ad_TK
            if g0 + it + 1 == tb + tn:
                # The request's last tile: its new key's row, from nr, before any warp reads the tile.
                if warp == 0:
                    _d32f_ad_patch_row(ks, n - 1 - kt, lane, nr)
                cute.arch.barrier()
            if kt + sub * 32 < n:
                _d32f_ad_block(ks, ks + _d32f_ad_TILE, sub * 32, kt + sub * 32, qa, o, ol, mrun, sl2, lane, h, n - 1, n)
            if g0 + it + 1 == cutlass.min(g1, tb + tn):
                # Piece end: sub 1 hands its state to sub 0 through xo; sub 0 stores.
                split = c - tb // w
                if sub == 1:
                    _d32f_ad_hand_over(o, mrun, ol, xo)
                cute.arch.barrier()
                if sub == 0:
                    _d32f_ad_take_over(o, mrun, ol, xo)
                    _d32f_ad_store(mO, mM, mL, o, mrun, ol, ((b * 2 + kvh) * SPLITS + split) * _d32f_ad_G, lane)
                if tb + tn <= g1:
                    # Empty slots: m -inf only. The combine weighs a slot by exp(m - max) and selects zero for a dead
                    # slot's O and l, so their bytes are never read into the sums.
                    last = (tb + tn - 1) // w - tb // w
                    for i in cutlass.range(tid, (SPLITS - 1 - last) * 2 * _d32f_ad_G, _d32f_ad_THREADS, unroll=1):
                        e = i >> 3
                        row = ((b * 2 + (e & 1)) * SPLITS + last + 1 + (e >> 1)) * _d32f_ad_G + (i & 7)
                        _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, Float32(_d32f_ad_NEG_INF))
                if g0 + it + 1 < g1:
                    tb = tb + tn
                    b = b + 1
                    n = Int32(0)
                    for p in cutlass.range_constexpr(MAXP):
                        n = _d32f_ad_sel_i32(Int32((b >> 5) == p), _px_shfl_idx(nl[p], b & 31), n)
                    tn = (n + _d32f_ad_TK - 1) // _d32f_ad_TK
                    _d32f_ad_piece_start(qa, qkv, qw, b, kvh, g, t, Int32(warp == 0) & Int32(tb + tn <= g1), loc, kc, vc,
                                    kscale, vscale, lane, nr, HQ)
                    for k in cutlass.range_constexpr(16):
                        o[k] = Float32(0.0)
                    for hd in cutlass.range_constexpr(2):
                        ol[hd] = Float32(0.0)
                        mrun[hd] = Float32(_d32f_ad_NEG_INF)
        _px_cp_async_wait(0)


@cute.jit
def _d32f_ad_bal_launch(mQKV: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
                   mKs: cute.Tensor, mVs: cute.Tensor, mLoc: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor,
                   mL: cute.Tensor, scale_log2: Float32, stream, HQ: cutlass.Constexpr, SPLITS: cutlass.Constexpr,
                   CHUNK: cutlass.Constexpr, MAXP: cutlass.Constexpr):
    # The graph's first kernel: no PDL wait (the cache's new rows are this kernel's own).
    _d32f_ad_bal_kernel(mQKV, mK, mV, mPT, mLen, mKs, mVs, mLoc, mO, mM, mL, scale_log2, HQ, SPLITS, CHUNK, MAXP).launch(
        grid=(_d32f_ad_SM * _d32f_ad_BAL_OCC, 1, 1), block=(_d32f_ad_THREADS, 1, 1), smem=_d32f_ad_bal_smem_bytes(), stream=stream,
        min_blocks_per_mp=_d32f_ad_BAL_OCC, preferred_smem_carveout=100)


def _d32f_ad_fake(dtype, shape, stride):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


def _d32f_ad_get(L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MAXP):
    key = (L, WINDOW, P, HQ, HKV, SPLITS, CHUNK, MAXP)
    fn = _d32f_ad_compiled.get(key)
    if fn is None:
        assert L in (1, 8) and HQ == _d32f_ad_G * HKV and HKV % 2 == 0 and CHUNK % _d32f_ad_TK == 0, key
        assert not _d32f_ad_absorbs(L, WINDOW, SPLITS, CHUNK) or WINDOW + L - 1 - SPLITS * CHUNK <= _d32f_ad_TK, (
            key, "the last split's remainder overflows its rows")
        occ = _d32f_ad_OCCUPANCY[L]
        assert _d32f_ad_balanced(L, WINDOW, P) or occ * (_d32f_ad_smem_bytes(L, WINDOW, CHUNK) + _d32f_ad_SMEM_PER_CTA_FIXED) <= (
            _d32f_ad_SMEM_PER_SM), (key, "smem breaks the stated occupancy")
        M, D = L * _d32f_ad_G, _d32f_ad_D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        part = (batch, HKV, SPLITS, M, D)
        bal = _d32f_ad_balanced(L, WINDOW, P)
        if bal:
            assert HKV == 2 and SPLITS >= 2, key
            assert _d32f_ad_BAL_OCC * (_d32f_ad_bal_smem_bytes() + _d32f_ad_SMEM_PER_CTA_FIXED) <= _d32f_ad_SMEM_PER_SM, key
        qkv_width = (2 * HQ + 2 * HKV) * D
        fn = cute.compile(
            _d32f_ad_bal_launch,
            _d32f_ad_fake(BFloat16, (tokens, qkv_width), (qkv_width, 1)),
            _d32f_ad_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d32f_ad_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
            _d32f_ad_fake(Int32, (batch, width), (width, 1)),
            _d32f_ad_fake(Int32, (batch,), (1,)),
            _d32f_ad_fake(Float32, (), ()),
            _d32f_ad_fake(Float32, (), ()),
            _d32f_ad_fake(Int64, (tokens,), (1,)),
            _d32f_ad_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _d32f_ad_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            _d32f_ad_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
            Float32(0.0), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            *((HQ, SPLITS, CHUNK, MAXP)), options="--enable-tvm-ffi")
        _d32f_ad_compiled[key] = fn
    return fn


_d32f_cb_D = 64
_d32f_cb_EPS = 1e-5
_d32f_cb_NEG_INF = float("-inf")
# 16 lifts ptxas's register cap from 64 to 128, so loads stay ahead of the reduction.
_d32f_cb_ONE_WARP_CTAS = 16


@dsl_user_op
def _d32f_cb_ldcg_v4(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _d32f_cb_ldcg_v4_if(addr: Int64, take: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64), _px_ir(take, Int32)],
                 "{\n\t.reg .pred q;\n\tsetp.ne.b32 q, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@q ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}",
                 "=f,=f,=f,=f,l,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


# Weak load: ptxas sinks ld.global.nc below griddepcontrol.wait.
@dsl_user_op
def _d32f_cb_ldg_early_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.L1::no_allocate.v2.b32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _d32f_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _d32f_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _d32f_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _d32f_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _d32f_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _d32f_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) if i + 1 < len(vals) else vals[i] for i in range(0, len(vals), 2)]
    return vals[0]


# E: passes loaded before part_m is known.
def _d32f_cb_config(SPLITS):
    per_thread = 9
    SL = 1
    while SL < 32 and SL * per_thread < SPLITS:
        SL *= 2
    K = (SPLITS + SL - 1) // SL
    return SL, 1, K


@cute.kernel
def _d32f_cb_kernel(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    G = HQ // HKV
    M = L * G
    W = (2 * HQ + 2 * HKV) * _d32f_cb_D
    RPC = 4 * NW // SL
    K = (SPLITS + SL - 1) // SL
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grp = tidx >> 3
    dg = tidx & 7
    slot = grp % SL
    row = bidx * RPC + grp // SL
    hq = row % HQ
    t = row // HQ
    b = t // L
    r = (t % L) * G + hq % G
    kvh = hq // G

    gate = _px_addr(qkv) + (Int64(t) * W + (HQ + 2 * HKV) * _d32f_cb_D + hq * _d32f_cb_D + 4 * dg) * 2
    g01 = _d32f_cb_ldg_early_v2(gate)
    g23 = _d32f_cb_ldg_early_v2(gate + 64)
    vs = _px_ldg_f32(_px_addr(v_scale))
    cute.arch.griddepcontrol_wait()

    ml0 = ((b * HKV + kvh) * SPLITS + slot) * M + r
    m_base = _px_addr(part_m) + Int64(ml0) * 4
    l_base = _px_addr(part_l) + Int64(ml0) * 4
    o_base = _px_addr(part_o) + (Int64(ml0) * _d32f_cb_D + 4 * dg) * 4
    neg_inf = Float32(_d32f_cb_NEG_INF)
    ms, ls, os, steps = [], [], [], []
    for k in cutlass.range_constexpr(K):
        full = const_expr((k + 1) * SL <= SPLITS)
        in_range = slot + k * SL < SPLITS
        step = Int32(k * SL * M) if full else Int32(cutlass.select_(in_range, Int32(k * SL * M), Int32(0)))
        steps.append(step)
        mk = _px_ldg_cg_f32(m_base + step * 4)
        ms.append(mk if full else Float32(cutlass.select_(in_range, mk, neg_inf)))
        ls.append(_px_ldg_cg_f32(l_base + step * 4))
        if const_expr(k < E):
            os.append(list(_d32f_cb_ldcg_v4(o_base + step * (_d32f_cb_D * 4))) + list(_d32f_cb_ldcg_v4(o_base + step * (_d32f_cb_D * 4) + 128)))
    for k in cutlass.range_constexpr(E, K):
        take = Int32(cutlass.select_(ms[k] > neg_inf, Int32(1), Int32(0)))
        os.append(list(_d32f_cb_ldcg_v4_if(o_base + steps[k] * (_d32f_cb_D * 4), take))
                  + list(_d32f_cb_ldcg_v4_if(o_base + steps[k] * (_d32f_cb_D * 4) + 128, take)))

    mx = _d32f_cb_max_tree(ms)
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    warp = tidx >> 5
    lane = tidx & 31

    acc = [Float32(0.0)] * 8
    lsum = Float32(0.0)
    zero = Float32(0.0)
    for k in cutlass.range_constexpr(K):
        live = ms[k] > neg_inf
        w = _d32f_cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + w * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + w * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))

    inv = vs * _d32f_cb_rcp(lsum)  # lsum >= 1: the max split has l >= 1
    o = [_d32f_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _d32f_cb_D, _d32f_cb_EPS))
    g = list(_d32f_cb_bf16x2_f32(g01[0])) + list(_d32f_cb_bf16x2_f32(g01[1])) + list(_d32f_cb_bf16x2_f32(g23[0])) \
        + list(_d32f_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _d32f_cb_sigmoid(g[i]) for i in range(8)]
    stores = slot == 0
    if stores:
        dst = _px_addr(out) + (Int64(row) * _d32f_cb_D + 4 * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


@cute.jit
def _d32f_cb_launch(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, stream, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    rpc = 4 * NW // SL
    smem = (NW + NW * 72) * 4 + 32 if const_expr(SL > 4) else 0
    bound = dict(min_blocks_per_mp=_d32f_cb_ONE_WARP_CTAS, preferred_smem_carveout=100)
    _d32f_cb_kernel(part_o, part_m, part_l, qkv, v_scale, out, SPLITS, L, HQ, HKV, SL, NW, E).launch(
        grid=(out.shape[0] * (L * HQ // rpc), 1, 1), block=(32 * NW, 1, 1), smem=smem, stream=stream, use_pdl=True,
        **bound)


_d32f_cb_compiled = {}


def _d32f_cb_get(SPLITS, L, HQ, HKV, cfg=None):
    SL, NW, E = cfg or _d32f_cb_config(SPLITS)
    assert SL & (SL - 1) == 0 and (SL <= 4 or SL == 4 * NW) and (4 * NW // SL) <= HQ and HQ % (4 * NW // SL) == 0, \
        (SL, NW, HQ)
    key = (SPLITS, L, HQ, HKV, SL, NW, E)
    if key not in _d32f_cb_compiled:
        G = HQ // HKV
        B = cute.sym_int()
        po = cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G, _d32f_cb_D),
                                           stride=(HKV * SPLITS * L * G * _d32f_cb_D, SPLITS * L * G * _d32f_cb_D,
                                                   L * G * _d32f_cb_D, _d32f_cb_D, 1), assumed_align=16)
        ml = [cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G),
                                            stride=(HKV * SPLITS * L * G, SPLITS * L * G, L * G, 1), assumed_align=16)
              for _ in range(2)]
        width = (2 * HQ + 2 * HKV) * _d32f_cb_D
        qkv = cute.runtime.make_fake_tensor(BFloat16, (cute.sym_int(), width), stride=(width, 1), assumed_align=16)
        vs = cute.runtime.make_fake_tensor(Float32, (), stride=(), assumed_align=4)
        out = cute.runtime.make_fake_tensor(BFloat16, (B, L, HQ * _d32f_cb_D), stride=(L * HQ * _d32f_cb_D, HQ * _d32f_cb_D, 1),
                                            assumed_align=16)
        _d32f_cb_compiled[key] = cute.compile(_d32f_cb_launch, po, ml[0], ml[1], qkv, vs, out,
                                         cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                                         SPLITS, L, HQ, HKV, SL, NW, E, options="--enable-tvm-ffi")
    return _d32f_cb_compiled[key]


_d32f_ce_FULL_TOPS = (1, 8, 24, 64)


# SPLITS sized at a bucket's lowest batch; narrow buckets keep unused splits few.
_d32f_ce_DECODE_FULL_TOPS = (1, 3, 7, 11, 15, 23, 31, 47, 63, 95, 127)


def _d32f_ce_tops(sliding, q_len):
    return _d32f_ce_DECODE_FULL_TOPS if q_len == 1 else _d32f_ce_FULL_TOPS


def _d32f_ce_bucket_low(batch, sliding, q_len):
    lo = 1
    for top in _d32f_ce_tops(sliding, q_len):
        if batch <= top:
            return lo
        lo = top + 1
    return lo


_d32f_ce_HEADS = (16, 2, 64)
_d32f_ce_LOG2E = math.log2(math.e)


def _d32f_ce_chain(L, window, splits, chunk, attend, covers, maxb):
    hq, hkv, d = _d32f_ce_HEADS
    combine = _d32f_cb_get(splits, L, hq, hkv)

    def plan(data):
        cfg = data["config"]
        span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
        if ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) != _d32f_ce_HEADS or cfg["page_size"] != 1
                or cfg["window"] != window or bool(cfg["rope_theta"]) != bool(window) or not covers(span)
                or cfg["batch"] > maxb):
            return _fb_attention(data)
        batch = cfg["batch"]
        tokens = batch * L
        qkv = data["qkv"].contiguous().view(tokens, -1)
        k_cache = data["k_cache"].view(torch.uint8).view(-1, hkv * d)
        v_cache = data["v_cache"].view(torch.uint8).view(-1, hkv * d)
        part_o = torch.empty((batch, hkv, splits, L * hq // hkv, d), dtype=torch.float32, device=qkv.device)
        part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        attend(qkv, k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"], data["v_scale"],
               data["cache_loc"], part_o, part_m, part_l, cfg["sm_scale"] * cfg["qk_scale_factor"] * _d32f_ce_LOG2E)
        out = torch.empty((batch, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
        combine(part_o, part_m, part_l, qkv, data["v_scale"], out)
        return out

    return plan


def _d32f_ce_ad(L, window, cfg, width):
    hq, hkv, _ = _d32f_ce_HEADS
    # The kernel reads the lengths once into MAXP passes of 32 lanes, enough for the bucket's top batch.
    top = next(t for t in _d32f_ce_DECODE_FULL_TOPS if cfg["batch"] <= t)
    maxp = -(-top // 32)
    cfg = dict(cfg, batch=_d32f_ce_bucket_low(cfg["batch"], False, L))
    splits, chunk, _ = _d32f_ad_launch_config(cfg, width)
    return _d32f_ce_chain(L, window, splits, chunk, _d32f_ad_get(L, window, 1, hq, hkv, splits, chunk, maxp),
                     lambda span: _d32f_ad_covers(L, window, splits, chunk, span), 32 * maxp)


_d32f_ROW = (1, 0, 32, 86001)


def _d32f_build():
    q_len, window, batch, width = _d32f_ROW
    hq, hkv, d = _d32f_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _d32f_ce_ad(q_len, window, cfg, width)


_d32f_PLAN = _d32f_build()

# ==== module cell_v16f (91ed6097369e) ====

# prefix: _v16f_
"""Scored cell v16f (q_len 8, full, batch 16): its own copy of v19's av path, from work/w14/gen_cells.py.
_v16f_xx_name is v19's _xx_name in work/v19src (pp prep.py, av attn_verify.py, cb combine.py, ce cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Float16, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import collections
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup
import math
import cutlass.utils


_v16f_pp_D = 64
_v16f_pp_VEC = 8  # one 16-byte load
_v16f_pp_LANES = _v16f_pp_D // _v16f_pp_VEC
_v16f_pp_EPS = 1e-5
_v16f_pp_PLANTS = (None, "key_norope")


# Volatile: program order, so all loads go out first.
@dsl_user_op
def _v16f_pp_ldg16(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v16f_pp_ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64)], "ld.global.nc.s64 $0, [$1];", "=l,l", side_effects=True))


@dsl_user_op
def _v16f_pp_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.nc.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _v16f_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


def _v16f_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_v16f_pp_mul = _v16f_pp_binop("mul")
_v16f_pp_add = _v16f_pp_binop("add")


@dsl_user_op
def _v16f_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _v16f_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v16f_pp_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(lo, Float32), _px_ir(hi, Float32)], "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _v16f_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@cute.jit
def _v16f_pp_stg_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32):
    cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d])


@cute.kernel
def _v16f_pp_kernel(qkv: cute.Tensor, positions: cute.Tensor, cache_loc: cute.Tensor, k_scale: cute.Tensor,
               v_scale: cute.Tensor, k_cache: cute.Tensor, v_cache: cute.Tensor, qf: cute.Tensor, lens: cute.Tensor,
               theta: Float32, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, ROPE: cutlass.Constexpr,
               PLANT: cutlass.Constexpr):
    tidx, _, _ = cute.arch.thread_idx()
    tok, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    # The attend kernel's schedule reads the lengths first: they land in L2 while prep runs.
    if tok == 0:
        if tidx == 0:
            _v16f_pp_prefetch_l2(_px_addr(lens), Int32((lens.shape[0] * 4 + 15) // 16 * 16))
    width = (2 * HQ + 2 * HKV) * _v16f_pp_D
    lane = tidx % 32
    hd = tidx // _v16f_pp_LANES
    c = tidx % _v16f_pp_LANES
    tok64 = Int64(tok)

    w = _v16f_pp_ldg16(_px_addr(qkv) + (tok64 * width + Int64(tidx * _v16f_pp_VEC)) * 2)
    row = _v16f_pp_ldg_i64(_px_addr(cache_loc) + tok64 * 8) * (HKV * _v16f_pp_D)
    ks = _v16f_pp_ldg_f32(_px_addr(k_scale))
    vs = _v16f_pp_ldg_f32(_px_addr(v_scale))


    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _v16f_pp_bf16x2(w[i])
        x += [lo, hi]

    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(_v16f_pp_LANES >> (m + 1)))
    r = _px_rsqrt(_v16f_pp_add(ss * Float32(1.0 / _v16f_pp_D), Float32(_v16f_pp_EPS)))
    n = [_v16f_pp_mul(v, r) for v in x]

    y = n
    keys = n if cutlass.const_expr(PLANT == "key_norope") else y

    if hd < HQ:
        _v16f_pp_stg_v4(_px_addr(qf) + (tok64 * (HQ * _v16f_pp_D) + Int64(tidx * _v16f_pp_VEC)) * 2,
                   _v16f_pp_f16x2(y[0], y[1]), _v16f_pp_f16x2(y[2], y[3]), _v16f_pp_f16x2(y[4], y[5]), _v16f_pp_f16x2(y[6], y[7]))
    else:
        if hd < HQ + HKV:
            rk = _v16f_pp_rcp(ks)
            q = [_v16f_pp_div(v, ks, rk) for v in keys]
            _px_stg_v2(_px_addr(k_cache) + row + Int64((hd - HQ) * _v16f_pp_D + c * _v16f_pp_VEC),
                       _v16f_pp_e4m3x4(q[0], q[1], q[2], q[3]), _v16f_pp_e4m3x4(q[4], q[5], q[6], q[7]))
        else:
            rv = _v16f_pp_rcp(vs)
            q = [_v16f_pp_div(v, vs, rv) for v in x]
            _px_stg_v2(_px_addr(v_cache) + row + Int64((hd - HQ - HKV) * _v16f_pp_D + c * _v16f_pp_VEC),
                       _v16f_pp_e4m3x4(q[0], q[1], q[2], q[3]), _v16f_pp_e4m3x4(q[4], q[5], q[6], q[7]))


@dsl_user_op
def _v16f_pp_prefetch_l2(addr: Int64, nbytes: Int32, *, loc=None, ip=None):
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[addr, nbytes])


@cute.jit
def _v16f_pp_launch(qkv: cute.Tensor, positions: cute.Tensor, cache_loc: cute.Tensor, k_scale: cute.Tensor,
               v_scale: cute.Tensor, k_cache: cute.Tensor, v_cache: cute.Tensor, qf: cute.Tensor, lens: cute.Tensor,
               theta: Float32, stream, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, ROPE: cutlass.Constexpr,
               PLANT: cutlass.Constexpr):
    _v16f_pp_kernel(qkv, positions, cache_loc, k_scale, v_scale, k_cache, v_cache, qf, lens, theta, HQ, HKV, ROPE,
               PLANT).launch(grid=(qkv.shape[0], 1, 1), block=((HQ + 2 * HKV) * _v16f_pp_LANES, 1, 1), stream=stream)


_v16f_pp_COMPILED = {}


def _v16f_pp_get(HQ, HKV, ROPE, PLANT=None):
    key = (HQ, HKV, ROPE, PLANT)
    if key not in _v16f_pp_COMPILED:
        threads = (HQ + 2 * HKV) * _v16f_pp_LANES
        assert threads % 32 == 0 and threads <= 1024, key
        assert ROPE in (0, 1) and PLANT in _v16f_pp_PLANTS, key
        t, rows = cute.sym_int(), cute.sym_int()
        width = (2 * HQ + 2 * HKV) * _v16f_pp_D

        def fake(dtype, shape, stride):
            return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)

        _v16f_pp_COMPILED[key] = cute.compile(
            _v16f_pp_launch, fake(BFloat16, (t, width), (width, 1)), fake(Int64, (t,), (1,)), fake(Int64, (t,), (1,)),
            fake(Float32, (1,), (1,)), fake(Float32, (1,), (1,)), fake(Uint8, (rows, HKV * _v16f_pp_D), (HKV * _v16f_pp_D, 1)),
            fake(Uint8, (rows, HKV * _v16f_pp_D), (HKV * _v16f_pp_D, 1)),
            fake(Float16, (t, HQ, _v16f_pp_D), (HQ * _v16f_pp_D, _v16f_pp_D, 1)), fake(Int32, (cute.sym_int(),), (1,)), Float32(0.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), HQ, HKV, ROPE, PLANT,
            options="--enable-tvm-ffi")
    return _v16f_pp_COMPILED[key]


_v16f_av_SM = 132
_v16f_av_D = 64
_v16f_av_G = 8
_v16f_av_L = 8
_v16f_av_M = _v16f_av_L * _v16f_av_G
_v16f_av_ROWB = 128  # bytes/key: 2 kv heads x 64 e4m3
_v16f_av_VTR = 72  # 64 dims + 8 rows of ones
_v16f_av_TK = 64
_v16f_av_VTB = 2
_v16f_av_THREADS = 384
# LA: entries fetched LA tiles ahead. RB: entry ring, in tiles. LREG: 65536 / (OCC 384), down to 8.
_v16f_av_Cfg = collections.namedtuple("_v16f_av_Cfg", "NS LA RB OCC PREG CREG LREG")
_v16f_av_FULL = _v16f_av_Cfg(NS=4, LA=3, RB=8, OCC=2, PREG=32, CREG=104, LREG=80)
_v16f_av_SLIDING = _v16f_av_Cfg(NS=8, LA=7, RB=16, OCC=1, PREG=40, CREG=232, LREG=168)
_v16f_av_FP8 = cutlass.Float8E4M3FN
_v16f_av_ONES = 0x38383838  # four e4m3 1.0
_v16f_av_P_SCALE = 1.0 / 256  # P carries 2^8; O and l are stored without it
_v16f_av_NEG_INF = float("-inf")
_v16f_av_MAX_KEYS = 1 << 24
# Record words: request, first key, length, static bound, static tiles, slot; last request's
# dynamic tiles, dynamic key, claimers, request, length; the call's D.
_v16f_av_REC = 12
_v16f_av_SEGW = 4  # warp state words: request, tile, key, slot
# Each request's last D tiles are claimed one at a time (an atomic per request) by the shares
# ending in it, which hold its open partial. DYN_PER 7: tiles per claimer, measured best.
_v16f_av_DYN_PER = 7
_v16f_av_CLAIM_CAP = 1024
_v16f_av_CLAIMS = None
# B*: the balanced CTA's threads, setmaxnreg of producer and consumers, ptxas registers at 768.
_v16f_av_VC = _v16f_av_FULL.OCC
_v16f_av_BTHREADS = 384 * _v16f_av_VC
_v16f_av_BPREG, _v16f_av_BCREG, _v16f_av_BLREG = 32, 104, 80
_v16f_av_compiled = {}

assert _v16f_av_TK in (64, 128)
for _v16f_av_c in (_v16f_av_FULL, _v16f_av_SLIDING):
    assert _v16f_av_c.PREG * 128 + _v16f_av_c.CREG * 256 == _v16f_av_c.LREG * _v16f_av_THREADS, ("setmaxnreg budget", _v16f_av_c)
    assert _v16f_av_c.LREG * _v16f_av_THREADS * _v16f_av_c.OCC <= 65536, ("registers break the occupancy", _v16f_av_c)
    assert _v16f_av_c.LA < _v16f_av_c.NS and _v16f_av_c.RB >= 2 * _v16f_av_c.LA, ("producer ring distances", _v16f_av_c)
    assert _v16f_av_c.RB & (_v16f_av_c.RB - 1) == 0, _v16f_av_c
assert (_v16f_av_BPREG * 128 + _v16f_av_BCREG * 256) * _v16f_av_VC == _v16f_av_BLREG * _v16f_av_BTHREADS <= 65536, "balanced setmaxnreg budget"
assert _v16f_av_VC == 2, "_v16f_av_schedule computes two virtual CTAs"
# Tile j's dkey slot is rewritten only once tile j + RB - LA - 1 - NS >= j is freed.
assert _v16f_av_FULL.RB >= _v16f_av_FULL.LA + 1 + _v16f_av_FULL.NS, "dynamic key ring distance"


def _v16f_av_cfg(window):
    return _v16f_av_FULL


def _v16f_av_smem_bytes(C):
    return _v16f_av_VC * (2 * C.NS * _v16f_av_TK * _v16f_av_ROWB + 2 * _v16f_av_VTB * _v16f_av_VTR * _v16f_av_TK + 2 * _v16f_av_M * _v16f_av_D
                     + C.RB * _v16f_av_TK * 4 + 2 * C.NS * 8 + _v16f_av_REC * 4 + 8 * _v16f_av_SEGW * 4 + C.RB * 4) + 1024


# Slots = ceil(1.1 splits) + 1: a request 10% over the mean fits, plus one starting inside a share.
def _v16f_av_launch_config(cfg, page_table_width):
    window = cfg["window"]
    batch, kv_ctas = cfg["batch"], cfg["num_kv_heads"] // 2
    ctas = _v16f_av_SM * _v16f_av_cfg(window).OCC // kv_ctas
    splits = max(1, ctas // batch)
    slots = (11 * splits + 9) // 10 + 1
    return slots, -(-(-(-_v16f_av_MAX_KEYS // slots)) // _v16f_av_TK) * _v16f_av_TK, (ctas, 1, kv_ctas)


def _v16f_av_balanced(window, splits, chunk):
    return window == 0 and splits * chunk >= _v16f_av_MAX_KEYS


@dsl_user_op
def _v16f_av_ldg_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.cg.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _v16f_av_ldg_cg_v4(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v16f_av_sts64(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Int32), _px_ir(b, Int32)], "st.shared.v2.b32 [$0], {$1, $2};",
            "r,r,r", side_effects=True)


@dsl_user_op
def _v16f_av_stg_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", side_effects=True)


@dsl_user_op
def _v16f_av_cp_async4(dst: Int32, src: Int64, size: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32)],
            "cp.async.ca.shared.global [$0], [$1], 4, $2;", "r,l,r", side_effects=True)


def _v16f_av_cp_async_wait_all():
    cute.arch.inline_ptx("cp.async.wait_all;")


def _v16f_av_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _v16f_av_fence_mbar_init():
    cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")


# Earlier cp.asyncs arrive once landed, pending count raised by one: the own arrive is the arrival.
@cute.jit
def _v16f_av_cp_async_mbar_arrive_inc(addr: Int32):
    cute.arch.inline_ptx("cp.async.mbarrier.arrive.shared::cta.b64 [{$r0}];", read_only_args=[addr])


@dsl_user_op
def _v16f_av_sts128(addr: Int32, v: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int32)], "st.shared.v4.b32 [$0], {$1, $1, $1, $1};", "r,r",
            side_effects=True)


@dsl_user_op
def _v16f_av_ldsm4t(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int32)],
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v16f_av_stsm4(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Int32) for v in (a, b, c, d)],
            "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", side_effects=True)


@dsl_user_op
def _v16f_av_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _v16f_av_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _v16f_av_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _v16f_av_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v16f_av_exp2_fma(s: Float32, c: Float32, bias: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (s, c, bias)],
                           "{\n\t.reg .f32 a;\n\tfma.rn.f32 a, $1, $2, $3;\n\tex2.approx.ftz.f32 $0, a;\n\t}",
                           "=f,f,f,f"))


@dsl_user_op
def _v16f_av_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _v16f_av_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _v16f_av_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _v16f_av_f16x4_e4m3x4(x: Int32, y: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32), _px_ir(y, Int32)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f16x2 lo, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f16x2 hi, $2;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,r,r"))


# Volatile %tid.x: never merged or hoisted, so derived values are not live across the tile loop.
@dsl_user_op
def _v16f_av_tid(*, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [], "mov.u32 $0, %tid.x;", "=r", side_effects=True))


@cute.jit
def _v16f_av_entries(ring: Int32, pt_row: Int64, i: Int32, key0: Int32, n: Int32, tid: Int32, P: cutlass.Constexpr,
                WINDOW: cutlass.Constexpr):
    if tid < _v16f_av_TK:
        key = key0 + tid
        ok = Int32(key < n)
        idx = key
        _v16f_av_cp_async4(ring + ((i & (_v16f_av_cfg(WINDOW).RB - 1)) * _v16f_av_TK + tid) * 4, pt_row + Int64(idx * ok) * 4,
                      ok * 4)


# K/V rows are read once: L2 evict-first, so the stream does not push the split partials (the combine's input)
# out of L2.
@dsl_user_op
def _v16f_av_pol_ef(*, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", side_effects=True))


@cute.jit
def _v16f_av_cp_async16_ef(dst: Int32, src: Int64, size: Int32, pol: Int64):
    cute.arch.inline_ptx("cp.async.cg.shared.global.L2::cache_hint [{$r0}], [{$r1}], 16, {$r2}, {$r3};",
                         read_only_args=[dst, src, size, pol])


@cute.jit
def _v16f_av_gather(kbase: Int32, vbase: Int32, ring: Int32, kc: Int64, vc: Int64, i: Int32, key0: Int32, n: Int32,
               tid: Int32, pair: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr):
    ch = tid & 7
    kk0 = tid >> 3
    C = _v16f_av_cfg(WINDOW)
    off = (i % C.NS) * (_v16f_av_TK * _v16f_av_ROWB) + kk0 * _v16f_av_ROWB + ((ch ^ (kk0 & 7)) << 4)
    pol = _v16f_av_pol_ef()
    slot = ring + (i & (C.RB - 1)) * (_v16f_av_TK * 4)
    rows = [_px_lds32(slot + (kk0 + 16 * u) * 4) for u in range(_v16f_av_TK // 16)]
    for u in cutlass.range_constexpr(_v16f_av_TK // 16):
        kk = kk0 + 16 * u
        key = key0 + kk
        row = rows[u]
        ok = Int32(key < n)
        src = Int64(row * ok) * (HKV * _v16f_av_D) + pair * _v16f_av_ROWB + ch * 16
        _v16f_av_cp_async16_ef(kbase + off + u * 16 * _v16f_av_ROWB, kc + src, ok * 16, pol)
        _v16f_av_cp_async16_ef(vbase + off + u * 16 * _v16f_av_ROWB, vc + src, ok * 16, pol)


@cute.jit
def _v16f_av_static_bound(n: Int32, d: Int32) -> Int32:
    sb = n
    if d > 0:
        sb = ((n + _v16f_av_TK - 1) // _v16f_av_TK - d) * _v16f_av_TK
    return sb


@cute.jit
def _v16f_av_next(mLen: cute.Tensor, b: Int32, k: Int32, n: Int32, dpool: Int32, WINDOW: cutlass.Constexpr):
    k = k + _v16f_av_TK
    if const_expr(WINDOW == 0):
        if k >= n:
            b = b + 1
            k = Int32(0)
            n = _v16f_av_static_bound(_v16f_av_ldg_cg_i32(mLen.iterator.toint() + Int64(cutlass.min(b, mLen.shape[0] - 1)) * 4),
                                 dpool)
    return b, k, n


@cute.jit
def _v16f_av_vt_swizzle(n: Int32) -> Int32:
    sw = n & 7
    if const_expr(_v16f_av_TK == 64):
        sw = (n >> 1) & 3
    return sw


@cute.jit
def _v16f_av_transpose(vst: Int32, vt: Int32, h: Int32, warp: Int32, lane: Int32):
    m = lane >> 3
    n = 16 * warp + (lane & 7) + 8 * (m & 1)
    sw = _v16f_av_vt_swizzle(n)
    src = vst + lane * _v16f_av_ROWB + (((h * 4 + warp) ^ (lane & 7)) << 4)
    r = [_v16f_av_ldsm4t(src + kq * 32 * _v16f_av_ROWB) for kq in range(_v16f_av_TK // 32)]
    for kq in cutlass.range_constexpr(_v16f_av_TK // 32):
        a = _v16f_av_prmt(r[kq][0], r[kq][1], 0x6420)
        b = _v16f_av_prmt(r[kq][0], r[kq][1], 0x7531)
        c = _v16f_av_prmt(r[kq][2], r[kq][3], 0x6420)
        d = _v16f_av_prmt(r[kq][2], r[kq][3], 0x7531)
        _v16f_av_stsm4(vt + n * _v16f_av_TK + (((2 * kq + (m >> 1)) ^ sw) << 4), a, b, c, d)


# Thread 0 uses the claim issued a tile earlier (pend; -1 claims now); key or -1 goes to dkey j.
# Each of ncl claimers stops at its first empty claim: the one returning dyn + ncl - 1 zeroes it.
@cute.jit
def _v16f_av_claim(mClaim: cute.Tensor, dk: Int32, j: Int32, live: Int32, pend: Int32, dyn: Int32, key0: Int32,
              ncl: Int32, bl: Int32, tid: Int32, bar: Int32):
    slot = dk + (j & (_v16f_av_FULL.RB - 1)) * 4
    if tid == 0:
        key = Int32(-1)
        if live != 0:
            ctr = mClaim.iterator.toint() + Int64(bl) * 4
            k = pend
            if k < 0:
                k = _px_atom_add_global(ctr, Int32(1))
            pend = Int32(-1)
            if k < dyn:
                key = key0 + k * _v16f_av_TK
                pend = _px_atom_add_global(ctr, Int32(1))
            if k == dyn + ncl - 1:
                _px_stg_b32(ctr, Int32(0))
        _px_sts32(slot, key)
    _px_bar_sync(bar, Int32(128))
    return _px_lds32(slot), pend


@cute.jit
def _v16f_av_producer(mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor, mClaim: cute.Tensor,
                 ring: Int32, kbase: Int32, vbase: Int32, full: Int32, empty: Int32, dk: Int32, tid: Int32, pair: Int32,
                 b0: Int32, k0: Int32, n0: Int32, ntiles: Int32, dyn: Int32, key0d: Int32, ncl: Int32, bl: Int32,
                 nl: Int32, dpool: Int32, bar: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr,
                 WINDOW: cutlass.Constexpr):
    C = _v16f_av_cfg(WINDOW)
    pt = mPT.iterator.toint()
    width = Int64(mPT.shape[1]) * 4
    be, ke, ne = b0, k0, n0
    # page_table is a call input: its first entries are requested before the griddepcontrol wait.
    for u in cutlass.range_constexpr(C.LA):
        if u < ntiles:
            _v16f_av_entries(ring, pt + Int64(be) * width, Int32(u), ke, ne, tid, P, WINDOW)
            be, ke, ne = _v16f_av_next(mLen, be, ke, ne, dpool, WINDOW)
    cute.arch.griddepcontrol_wait()  # the step's cache rows come from prep
    # Claims follow the wait: earlier kernels are done, so the counters hold the previous call's zeros.
    ptl = pt + Int64(bl) * width
    live = dyn
    pend = Int32(-1)
    for u in cutlass.range_constexpr(C.LA):
        if dyn != 0:
            if u >= ntiles:
                key, pend = _v16f_av_claim(mClaim, dk, Int32(u), live, pend, dyn, key0d, ncl, bl, tid, bar)
                live = Int32(key >= 0)
                if key >= 0:
                    _v16f_av_entries(ring, ptl, Int32(u), key, nl, tid, P, WINDOW)
    _v16f_av_cp_async_wait_all()
    _px_bar_sync(Int32(1), Int32(128 * _v16f_av_VC))  # every producer's first LA entries are visible
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    bg, kg, ng = b0, k0, n0
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _v16f_av_entries(ring, pt + Int64(be) * width, i + C.LA, ke, ne, tid, P, WINDOW)
            be, ke, ne = _v16f_av_next(mLen, be, ke, ne, dpool, WINDOW)
        elif dyn != 0:
            key, pend = _v16f_av_claim(mClaim, dk, i + C.LA, live, pend, dyn, key0d, ncl, bl, tid, bar)
            live = Int32(key >= 0)
            if key >= 0:
                _v16f_av_entries(ring, ptl, i + C.LA, key, nl, tid, P, WINDOW)
        if i >= C.LA:
            # Tile i's entries landed with tile i - LA. Its stage is not reused before tile i - LA + NS > i,
            # so this waits on that tile's phase. RB >= 2 LA: every producer arrived for tile i - LA,
            # so none still reads the ring slot just rewritten.
            _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _v16f_av_gather(kbase, vbase, ring, kc, vc, i, kg, ng, tid, pair, HKV, P, WINDOW)
        _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)
        bg, kg, ng = _v16f_av_next(mLen, bg, kg, ng, dpool, WINDOW)
    if dyn != 0:
        # Thread 0 arrives (release) after its dkey stores, so a waiting consumer reads the key;
        # its cp.asyncs still gate the phase via the counted arrival.
        i = ntiles
        key = _px_lds32(dk + (i & (C.RB - 1)) * 4)
        while key >= 0:
            nxt, pend = _v16f_av_claim(mClaim, dk, i + C.LA, live, pend, dyn, key0d, ncl, bl, tid, bar)
            live = Int32(nxt >= 0)
            if nxt >= 0:
                _v16f_av_entries(ring, ptl, i + C.LA, nxt, nl, tid, P, WINDOW)
            if i >= C.LA:
                _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
            if i >= C.NS:
                _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
            _v16f_av_gather(kbase, vbase, ring, kc, vc, i, key, nl, tid, pair, HKV, P, WINDOW)
            if tid == 0:
                _v16f_av_cp_async_mbar_arrive_inc(full + (i % C.NS) * 8)
                _px_mbar_arrive(full + (i % C.NS) * 8)
            else:
                _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)
            i = i + 1
            key = _px_lds32(dk + (i & (C.RB - 1)) * 4)
        # The end: stage i carries no tile, its dkey slot -1; its previous use is released first.
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _px_mbar_arrive(full + (i % C.NS) * 8)


@cute.jit
def _v16f_av_mask(acc: cute.Tensor, kt: Int32, t: Int32, w: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr):
    for v1 in cutlass.range_constexpr(2):
        j = 2 * w + v1
        hi = seq + j
        lo = Int32(0)
        for c in cutlass.range_constexpr(_v16f_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                key = kt + 2 * t + v0 + 8 * c
                i = v0 + 2 * v1 + 4 * c
                acc[i] = _v16f_av_keep_or_ninf(Int32(key <= hi) & Int32(key >= lo), acc[i])


@cute.jit
def _v16f_av_softmax(acc: cute.Tensor, mrun: cute.Tensor, alpha: cute.Tensor, c: Float32):
    for v1 in cutlass.range_constexpr(2):
        part = [acc[2 * v1 + v0 + 4 * k] for v0 in range(2) for k in range(2)]
        for cc in cutlass.range_constexpr(2, _v16f_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                q = v0 * 2 + (cc & 1)
                part[q] = _v16f_av_fmax(part[q], acc[2 * v1 + v0 + 4 * cc])
        mx = _v16f_av_fmax(_v16f_av_fmax(part[0], part[1]), _v16f_av_fmax(part[2], part[3]))
        mx = _v16f_av_fmax(mx, _px_shfl_xor_f32(mx, Int32(1)))
        mx = _v16f_av_fmax(mx, _px_shfl_xor_f32(mx, Int32(2)))
        m_old = mrun[v1]
        m_new = _v16f_av_fmax(m_old, mx * c)
        m_use = _v16f_av_finite_or_zero(m_new)
        alpha[v1] = _v16f_av_ex2(m_old - m_use)
        mrun[v1] = m_new
        bias = Float32(8.0) - m_use
        for cc in cutlass.range_constexpr(_v16f_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                i = 2 * v1 + v0 + 4 * cc
                acc[i] = _v16f_av_exp2_fma(acc[i], c, bias)


@cute.jit
def _v16f_av_p_to_a(acc: cute.Tensor, tOrP: cute.Tensor):
    p32 = cute.recast_tensor(tOrP, Int32)
    for kb in cutlass.range_constexpr(_v16f_av_TK // 32):
        for v1 in cutlass.range_constexpr(2):
            for hh in cutlass.range_constexpr(2):
                i = 16 * kb + 2 * v1 + 8 * hh
                p32[4 * kb + v1 + 2 * hh] = _v16f_av_e4m3x4(acc[i], acc[i + 1], acc[i + 4], acc[i + 5])


@cute.jit
def _v16f_av_rescale(acc_O: cute.Tensor, alpha: cute.Tensor):
    for c in cutlass.range_constexpr(_v16f_av_VTR // 8):
        for v1 in cutlass.range_constexpr(2):
            for v0 in cutlass.range_constexpr(2):
                i = v0 + 2 * v1 + 4 * c
                acc_O[i] = acc_O[i] * alpha[v1]


@cute.jit
def _v16f_av_qk(tiled_mma_qk: cute.TiledMma, acc_S: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, h: Int32,
           s: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_qk.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in cutlass.range_constexpr(2):
        cute.gemm(atom, acc_S, tSrQ[None, None, kq, h], tSrK[None, None, 2 * h + kq, s], acc_S)
        atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _v16f_av_pv(tiled_mma_pv: cute.TiledMma, acc_O: cute.Tensor, tOrP: cute.Tensor, tOrVt: cute.Tensor, buf: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_pv.op)
    atom.set(warpgroup.Field.ACCUMULATE, True)
    for k in cutlass.range_constexpr(_v16f_av_TK // 32):
        cute.gemm(atom, acc_O, tOrP[None, None, k], tOrVt[None, None, k, buf], acc_O)
    warpgroup.commit_group()


@cute.jit
def _v16f_av_need_mask(kt: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr) -> Int32:
    need = Int32(kt + _v16f_av_TK > seq + 1)
    return need


@cute.jit
def _v16f_av_step(tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, acc_S: cute.Tensor, acc_O: cute.Tensor,
             tOrP: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, tOrVt: cute.Tensor, mrun: cute.Tensor,
             alpha: cute.Tensor, c: Float32, vbase: Int32, vt_head: Int32, full: Int32, empty: Int32, bar: Int32,
             h: Int32, w: Int32, lane: Int32, t: Int32, g: Int32, kt: Int32, seq: Int32, kend: Int32,
             MASK: cutlass.Constexpr, WINDOW: cutlass.Constexpr):
    C = _v16f_av_cfg(WINDOW)
    s = g % C.NS
    _px_mbar_wait(full + s * 8, (g // C.NS) & 1)
    _v16f_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
    _v16f_av_transpose(vbase + s * (_v16f_av_TK * _v16f_av_ROWB), vt_head + (g & 1) * (_v16f_av_VTR * _v16f_av_TK), h, w, lane)
    _v16f_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _v16f_av_VTB * h + ((g - 1) & 1))
    warpgroup.wait_group(1)
    if lane == 0:  # QK(g) read K(g); this warp's V(g) transpose is done
        _px_mbar_arrive(empty + s * 8)
    if const_expr(MASK):
        if _v16f_av_need_mask(kt, seq, kend, WINDOW) != 0:
            _v16f_av_mask(acc_S, kt, t, w, seq, kend, WINDOW)
    _v16f_av_softmax(acc_S, mrun, alpha, c)
    warpgroup.wait_group(0)
    _v16f_av_fence_proxy_async()  # V^T(g) stores ordered before the publishing barrier
    _px_bar_sync(bar, Int32(128))
    if _v16f_av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
        _v16f_av_rescale(acc_O, alpha)
    _v16f_av_p_to_a(acc_S, tOrP)


@cute.jit
def _v16f_av_tiles(tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, acc_S: cute.Tensor, acc_O: cute.Tensor,
              tOrP: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, tOrVt: cute.Tensor, mrun: cute.Tensor,
              alpha: cute.Tensor, c: Float32, vbase: Int32, vt_head: Int32, full: Int32, empty: Int32, bar: Int32,
              h: Int32, w: Int32, lane: Int32, t: Int32, gi0: Int32, ntiles: Int32, kt0: Int32, seq: Int32,
              kend: Int32, dyn: Int32, dk: Int32, WINDOW: cutlass.Constexpr):
    # V^T of tile g goes to buffer VTB h + (g & 1); bar after tile g's PV wait publishes it to PV(g)
    # and frees buffer g - 1 for tile g + 1.
    C = _v16f_av_cfg(WINDOW)
    s0 = gi0 % C.NS
    _px_mbar_wait(full + s0 * 8, (gi0 // C.NS) & 1)
    _v16f_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s0)
    _v16f_av_transpose(vbase + s0 * (_v16f_av_TK * _v16f_av_ROWB), vt_head + (gi0 & 1) * (_v16f_av_VTR * _v16f_av_TK), h, w, lane)
    _v16f_av_fence_proxy_async()
    warpgroup.wait_group(0)
    if lane == 0:
        _px_mbar_arrive(empty + s0 * 8)
    if _v16f_av_need_mask(kt0, seq, kend, WINDOW) != 0:
        _v16f_av_mask(acc_S, kt0, t, w, seq, kend, WINDOW)
    _v16f_av_softmax(acc_S, mrun, alpha, c)
    _px_bar_sync(bar, Int32(128))
    _v16f_av_p_to_a(acc_S, tOrP)
    kt = kt0
    # Tile j of the segment needs no mask while kt0 + TK (j + 1) <= seq + 1: those run with no mask code.
    nomask = cutlass.min(cutlass.max((cutlass.max(seq + 1 - _v16f_av_TK - kt0, Int32(-_v16f_av_TK)) + _v16f_av_TK)
                                     // _v16f_av_TK - 1, Int32(0)), ntiles - 1)
    for g in cutlass.range(gi0 + 1, gi0 + 1 + nomask, unroll=1):
        kt = kt + _v16f_av_TK
        _v16f_av_step(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase,
                      vt_head, full, empty, bar, h, w, lane, t, g, kt, seq, kend, False, WINDOW)
    for g in cutlass.range(gi0 + 1 + nomask, gi0 + ntiles, unroll=1):
        kt = kt + _v16f_av_TK
        _v16f_av_step(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase,
                      vt_head, full, empty, bar, h, w, lane, t, g, kt, seq, kend, True, WINDOW)
    gl = gi0 + ntiles - 1
    if dyn != 0:
        g = gi0 + ntiles
        _px_mbar_wait(full + (g % C.NS) * 8, (g // C.NS) & 1)
        kt = _px_lds32(dk + (g & (C.RB - 1)) * 4)
        while kt >= 0:
            s = g % C.NS
            _v16f_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
            _v16f_av_transpose(vbase + s * (_v16f_av_TK * _v16f_av_ROWB), vt_head + (g & 1) * (_v16f_av_VTR * _v16f_av_TK), h, w, lane)
            _v16f_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _v16f_av_VTB * h + ((g - 1) & 1))
            warpgroup.wait_group(1)
            if lane == 0:
                _px_mbar_arrive(empty + s * 8)
            if _v16f_av_need_mask(kt, seq, kend, WINDOW) != 0:
                _v16f_av_mask(acc_S, kt, t, w, seq, kend, WINDOW)
            _v16f_av_softmax(acc_S, mrun, alpha, c)
            warpgroup.wait_group(0)
            _v16f_av_fence_proxy_async()
            _px_bar_sync(bar, Int32(128))
            if _v16f_av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
                _v16f_av_rescale(acc_O, alpha)
            _v16f_av_p_to_a(acc_S, tOrP)
            g = g + 1
            _px_mbar_wait(full + (g % C.NS) * 8, (g // C.NS) & 1)
            kt = _px_lds32(dk + (g & (C.RB - 1)) * 4)
        gl = g - 1
    _v16f_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _v16f_av_VTB * h + (gl & 1))
    warpgroup.wait_group(0)


@cute.jit
def _v16f_av_store(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, acc_O: cute.Tensor, mrun: cute.Tensor, b: Int32,
              kvh: Int32, slot: Int32, w: Int32, g: Int32, t: Int32, HKV: cutlass.Constexpr,
              SPLITS: cutlass.Constexpr):
    row0 = ((b * HKV + kvh) * SPLITS + slot) * _v16f_av_M + 16 * w + g
    sc = Float32(_v16f_av_P_SCALE)
    for v1 in cutlass.range_constexpr(2):
        row = row0 + 8 * v1
        dst = mO.iterator.toint() + Int64(row) * (_v16f_av_D * 4) + t * 16
        for cp in cutlass.range_constexpr(4):
            e = 2 * v1 + 8 * cp
            _v16f_av_stg_v4_f32(dst + cp * 64, acc_O[e] * sc, acc_O[e + 4] * sc, acc_O[e + 1] * sc, acc_O[e + 5] * sc)
        if t == 0:
            _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, mrun[v1])
            _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, acc_O[2 * v1 + 32] * sc)


@cute.jit
def _v16f_av_fill_empty(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, b: Int32, pair: Int32, slot: Int32, tid: Int32,
                   HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    # m = -inf only: the combine selects zero for a dead slot's O and l (W15's es on ad).
    row0 = ((b * HKV + pair * 2) * SPLITS + slot) * _v16f_av_M
    for k in cutlass.range_constexpr(2 * _v16f_av_M // 32):
        t = tid + 32 * k
        row = row0 + (t >> 6) * (SPLITS * _v16f_av_M) + (t & (_v16f_av_M - 1))
        _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, Float32(_v16f_av_NEG_INF))


# Between segments the state lives in the warp's SEGW words at seg; all lanes write the same values.
@cute.jit
def _v16f_av_consumer(mQ: cute.Tensor, mLen: cute.Tensor, mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor,
                 mL: cute.Tensor, scale_log2: Float32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
                 sK: cute.Tensor, sVt: cute.Tensor, sQ: cute.Tensor, vbase: Int32, vtbase: Int32, full: Int32,
                 empty: Int32, rec: Int32, seg: Int32, dk: Int32, tid: Int32, h: Int32, v: Int32, pair: Int32,
                 WINDOW: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    tw = tid - 128 * (h + 1)
    kvh = pair * 2 + h
    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_v16f_av_M, _v16f_av_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_v16f_av_M, _v16f_av_TK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_v16f_av_M, _v16f_av_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    alpha = cute.make_rmem_tensor((2,), Float32)
    c = scale_log2 * _px_ldg_cg_f32(mKs.iterator.toint())
    cute.arch.griddepcontrol_wait()  # qf comes from prep
    bar = Int32(2) + 2 * v + h
    qbase = sQ.iterator.toint() + h * (_v16f_av_M * _v16f_av_D)
    vt_head = vtbase + h * (_v16f_av_VTB * _v16f_av_VTR * _v16f_av_TK)
    _px_sts32(seg, _px_lds32(rec))
    _px_sts32(seg + 4, Int32(0))
    _px_sts32(seg + 8, _px_lds32(rec + 4))
    _px_sts32(seg + 12, _px_lds32(rec + 20))
    while _px_lds32(seg + 4) < _px_lds32(rec + 16):
        b = _px_lds32(seg)
        gi = _px_lds32(seg + 4)
        kt = _px_lds32(seg + 8)
        n = _px_lds32(rec + 8)
        kend = _px_lds32(rec + 12)
        nt = _px_lds32(rec + 16)
        if const_expr(WINDOW == 0):
            n = _v16f_av_ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)
            kend = n
            sb = _v16f_av_static_bound(n, _px_lds32(rec + 44))
            nt = cutlass.min(nt - gi, (sb + _v16f_av_TK - 1) // _v16f_av_TK - kt // _v16f_av_TK)
        _px_sts32(seg + 4, gi + nt)
        twq = _v16f_av_tid() & 127
        # The previous segment's last QK (Q's last reader) has completed.
        for u in cutlass.range_constexpr(_v16f_av_M * _v16f_av_D // 8 // 128):
            i = u * 128 + twq
            r = i >> 3
            cq = i & 7
            src = mQ.iterator.toint() + ((Int64(b * _v16f_av_L + (r >> 3)) * HQ + kvh * _v16f_av_G + (r & 7)) * _v16f_av_D
                                         + 8 * cq) * 2
            x0, x1, x2, x3 = _v16f_av_ldg_cg_v4(src)
            _v16f_av_sts64(qbase + r * _v16f_av_D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8,
                      _v16f_av_f16x4_e4m3x4(x0, x1), _v16f_av_f16x4_e4m3x4(x2, x3))
        _v16f_av_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))
        for i in cutlass.range_constexpr(cute.size(acc_O)):
            acc_O[i] = Float32(0.0)
        for v1 in cutlass.range_constexpr(2):
            mrun[v1] = Float32(_v16f_av_NEG_INF)
        twt = _v16f_av_tid() & 127
        dyn = _px_lds32(rec + 24) * Int32(gi + nt >= _px_lds32(rec + 16))
        _v16f_av_tiles(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase, vt_head,
                  full, empty, bar, h, twt >> 5, twt & 31, twt & 3, gi, nt, kt, n - _v16f_av_L, kend, dyn, dk, WINDOW)
        b = _px_lds32(seg)
        tws = _v16f_av_tid() & 127
        _v16f_av_store(mO, mM, mL, acc_O, mrun, b, kvh, _px_lds32(seg + 12), tws >> 5, (tws >> 2) & 7, tws & 3, HKV,
                  SPLITS)
        _px_sts32(seg, b + 1)
        _px_sts32(seg + 8, Int32(0))
        _px_sts32(seg + 12, Int32(0))


# W = max(ceil(static / CTAS), ceil(max request static / (SPLITS - 1))): a request spans <= SPLITS.
@cute.jit
def _v16f_av_schedule(mLen: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, cta0: Int32, tid: Int32,
                 pair: Int32, CTAS: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr,
                 NV: cutlass.Constexpr):
    B = mLen.shape[0]
    base = mLen.iterator.toint()
    lane = tid & 31
    rounds = (B + 31) // 32
    ln0 = _v16f_av_ldg_cg_i32(base + Int64(cutlass.min(lane, B - 1)) * 4)
    total, tmax, tmin = Int32(0), Int32(0), Int32(1 << 30)
    for r in cutlass.range(rounds, unroll=1):
        i = r * 32 + lane
        ln = ln0
        if r > 0:
            ln = _v16f_av_ldg_cg_i32(base + Int64(cutlass.min(i, B - 1)) * 4)
        tl = (ln + _v16f_av_TK - 1) // _v16f_av_TK * Int32(i < B)
        tm = tl
        tn = tl + Int32(1 << 30) * Int32(i >= B)
        for d in cutlass.range_constexpr(5):
            tl = tl + _px_shfl_xor(tl, Int32(1 << d))
            tm = cutlass.max(tm, _px_shfl_xor(tm, Int32(1 << d)))
            tn = cutlass.min(tn, _px_shfl_xor(tn, Int32(1 << d)))
        total = total + tl
        tmax = cutlass.max(tmax, tm)
        tmin = cutlass.min(tmin, tn)
    den = max(SPLITS - 1, 1)
    W0 = cutlass.max((total + CTAS - 1) // CTAS, (tmax + den - 1) // den)
    # One D for all, only if the shortest keeps W0 static tiles: W <= W0, so a share ends in each request.
    D = Int32(_v16f_av_DYN_PER * CTAS) // B
    D = D * Int32(B <= _v16f_av_CLAIM_CAP) * Int32(tmin - D >= W0)
    W = cutlass.max((total - B * D + CTAS - 1) // CTAS, (tmax - D + den - 1) // den)
    stot = total - B * D
    g0a = cta0 * W
    g0b = g0a + W
    nta = cutlass.max(cutlass.min(g0a + W, stot) - g0a, Int32(0))
    ntb = cutlass.max(cutlass.min(g0b + W, stot) - g0b, Int32(0))
    ea = g0a + nta - 1
    eb = g0b + ntb - 1
    b0a, f0a, na, b0b, f0b, nb, run = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    bla, dla, kla, cla, nla = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    blb, dlb, klb, clb, nlb = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    for r in cutlass.range(rounds, unroll=1):
        i = r * 32 + lane
        ln = ln0
        if r > 0:
            ln = _v16f_av_ldg_cg_i32(base + Int64(cutlass.min(i, B - 1)) * 4)
        tl = (ln + _v16f_av_TK - 1) // _v16f_av_TK * Int32(i < B)
        dl = D * Int32(i < B)
        st = tl - dl
        incl = st
        for d in cutlass.range_constexpr(5):
            incl = incl + _px_shfl_up(incl, Int32(1 << d)) * Int32(lane >= (1 << d))
        incl = incl + run
        excl = incl - st
        # Only warp 0 finds requests (thread 0 writes the record); all warps scan: the fills take all threads.
        if tid < 32:
            ncl = incl // W - excl // W + Int32(incl == stot) * Int32(stot % W != 0)
            ha = _px_ballot(Int32(i < B) & Int32(excl <= g0a) & Int32(g0a < incl))
            if ha != 0:
                src = _px_popc((ha & (Int32(0) - ha)) - 1)
                b0a = r * 32 + src
                f0a = _px_shfl_idx(excl, src)
                na = _px_shfl_idx(ln, src)
            if const_expr(NV == 2):
                hb = _px_ballot(Int32(i < B) & Int32(excl <= g0b) & Int32(g0b < incl))
                if hb != 0:
                    src = _px_popc((hb & (Int32(0) - hb)) - 1)
                    b0b = r * 32 + src
                    f0b = _px_shfl_idx(excl, src)
                    nb = _px_shfl_idx(ln, src)
            la = _px_ballot(Int32(i < B) & Int32(nta > 0) & Int32(excl <= ea) & Int32(ea < incl))
            if la != 0:
                src = _px_popc((la & (Int32(0) - la)) - 1)
                bla = r * 32 + src
                dla = _px_shfl_idx(dl, src)
                kla = _px_shfl_idx(st, src) * _v16f_av_TK
                cla = _px_shfl_idx(ncl, src)
                nla = _px_shfl_idx(ln, src)
            if const_expr(NV == 2):
                lb = _px_ballot(Int32(i < B) & Int32(ntb > 0) & Int32(excl <= eb) & Int32(eb < incl))
                if lb != 0:
                    src = _px_popc((lb & (Int32(0) - lb)) - 1)
                    blb = r * 32 + src
                    dlb = _px_shfl_idx(dl, src)
                    klb = _px_shfl_idx(st, src) * _v16f_av_TK
                    clb = _px_shfl_idx(ncl, src)
                    nlb = _px_shfl_idx(ln, src)
        # Slot s > plast of request i is empty; virtual CTA (i SPLITS + s) % CTAS fills it.
        plast = (incl - 1) // W - excl // W
        for v in cutlass.range_constexpr(NV):
            sl = (cta0 + v - (i * SPLITS) % CTAS + CTAS) % CTAS
            fill = _px_ballot(Int32(i < B) & Int32(sl < SPLITS) & Int32(sl > plast))
            while fill != 0:
                src = _px_popc((fill & (Int32(0) - fill)) - 1)
                _v16f_av_fill_empty(mO, mM, mL, r * 32 + src, pair, _px_shfl_idx(sl, src), tid, HKV, SPLITS)
                fill = fill & (fill - 1)
        run = _px_shfl_idx(incl, Int32(31))
    return ((b0a, g0a - f0a, nta, cta0 - f0a // W, na, dla, kla, cla, bla, nla, D),
            (b0b, g0b - f0b, ntb, cta0 + 1 - f0b // W, nb, dlb, klb, clb, blb, nlb, D))


# full mbarriers take 128 producer arrivals; empty ones 8, lane 0 of each consumer warp.
@cute.kernel
def _v16f_av_kernel(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mClaim: cute.Tensor,
               scale_log2: Float32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
               sK_layout: cute.ComposedLayout, sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout,
               WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    assert WINDOW == 0, "the balanced family serves full layers"
    C = _v16f_av_cfg(WINDOW)
    KS = C.NS * _v16f_av_TK * _v16f_av_ROWB
    VTS = 2 * _v16f_av_VTB * _v16f_av_VTR * _v16f_av_TK
    QS = 2 * _v16f_av_M * _v16f_av_D
    BS = 2 * C.NS * 8
    tid, _, _ = cute.arch.thread_idx()
    cta, _, pair = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=_v16f_av_VC * KS, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=_v16f_av_VC * KS, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=_v16f_av_VC * VTS, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=_v16f_av_VC * QS, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=_v16f_av_VC * C.RB * _v16f_av_TK, byte_alignment=16).toint()
    bars = smem.allocate_array(cutlass.Int64, num_elems=_v16f_av_VC * 2 * C.NS, byte_alignment=8).toint()
    rec = smem.allocate_array(Int32, num_elems=_v16f_av_VC * _v16f_av_REC, byte_alignment=16).toint()
    segs = smem.allocate_array(Int32, num_elems=_v16f_av_VC * 8 * _v16f_av_SEGW, byte_alignment=16).toint()
    dks = smem.allocate_array(Int32, num_elems=_v16f_av_VC * C.RB, byte_alignment=16).toint()
    vtbase = vt_ptr.toint()
    # Warps 0 and 1 compute one virtual CTA's schedule each; warps 2-5 set up the barriers and V^T ones meanwhile.
    if tid < 32 * _v16f_av_VC:
        w = cute.arch.make_warp_uniform(tid // 32)
        shares = _v16f_av_schedule(mLen, mO, mM, mL, cta * _v16f_av_VC + w, tid & 31, pair, _v16f_av_SM * C.OCC // (HKV // 2), HKV,
                         SPLITS, 1)
        for v in cutlass.range_constexpr(1):
            b, t0, nt, slot, n, dl, kl, cl, bl, nl, dpool = shares[v]
            # Roles read the record from smem after setmaxnreg: no schedule value stays live across it.
            if tid & 31 == 0:
                r = rec + w * (_v16f_av_REC * 4)
                _px_sts32(r, b)
                _px_sts32(r + 4, t0 * _v16f_av_TK)
                _px_sts32(r + 8, n)
                _px_sts32(r + 12, _v16f_av_static_bound(n, dpool))
                _px_sts32(r + 16, nt)
                _px_sts32(r + 20, slot)
                _px_sts32(r + 24, dl)
                _px_sts32(r + 28, kl)
                _px_sts32(r + 32, cl)
                _px_sts32(r + 36, bl)
                _px_sts32(r + 40, nl)
                _px_sts32(r + 44, dpool)
    else:
        if tid == 64:
            for s in cutlass.range_constexpr(_v16f_av_VC * C.NS):
                _px_mbar_init(bars + (s // C.NS) * BS + (s % C.NS) * 8, Int32(128))
                _px_mbar_init(bars + (s // C.NS) * BS + (C.NS + s % C.NS) * 8, Int32(8))
            _v16f_av_fence_mbar_init()
        if tid < 192:  # rows 64-71 = 1: PV columns 64-71 are row sums
            per = 8 * _v16f_av_TK // 16
            nb = 2 * _v16f_av_VTB * _v16f_av_VC
            for k in cutlass.range_constexpr(-(-nb * per // 128)):
                i = k * 128 + tid - 64
                if i < nb * per:
                    _v16f_av_sts128(vtbase + (i // per) * (_v16f_av_VTR * _v16f_av_TK) + 64 * _v16f_av_TK + (i % per) * 16,
                               Int32(_v16f_av_ONES))
            _v16f_av_fence_proxy_async()
    cute.arch.sync_threads()
    ntiles = _px_lds32(rec + 16) + _px_lds32(rec + _v16f_av_REC * 4 + 16)
    if ntiles > 0:
        wg = cute.arch.make_warp_uniform(tid // 128)
        if wg < _v16f_av_VC:
            cute.arch.setmaxregister_decrease(_v16f_av_BPREG)
            r = rec + wg * (_v16f_av_REC * 4)
            _v16f_av_producer(mK, mV, mPT, mLen, mClaim, ring + wg * (C.RB * _v16f_av_TK * 4), k_ptr.toint() + wg * KS,
                         v_ptr.toint() + wg * KS, bars + wg * BS, bars + wg * BS + C.NS * 8, dks + wg * (C.RB * 4),
                         tid - 128 * wg, pair, _px_lds32(r), _px_lds32(r + 4), _px_lds32(r + 12), _px_lds32(r + 16),
                         _px_lds32(r + 24), _px_lds32(r + 28), _px_lds32(r + 32), _px_lds32(r + 36),
                         _px_lds32(r + 40), _px_lds32(r + 44), Int32(6) + wg, HKV, P, WINDOW)
        else:
            cute.arch.setmaxregister_increase(_v16f_av_BCREG)
            v = (wg - _v16f_av_VC) >> 1
            sK = cute.make_tensor(cute.recast_ptr(k_ptr + cute.assume(v * KS, divby=1024), sK_layout.inner,
                                                  dtype=_v16f_av_FP8), sK_layout.outer)
            sVt = cute.make_tensor(cute.recast_ptr(vt_ptr + cute.assume(v * VTS, divby=1024), sVt_layout.inner,
                                                   dtype=_v16f_av_FP8), sVt_layout.outer)
            sQ = cute.make_tensor(cute.recast_ptr(q_ptr + cute.assume(v * QS, divby=1024), sQ_layout.inner,
                                                  dtype=_v16f_av_FP8), sQ_layout.outer)
            seg = segs + (cute.arch.make_warp_uniform(tid // 32) - 4 * _v16f_av_VC) * (_v16f_av_SEGW * 4)
            _v16f_av_consumer(mQ, mLen, mKs, mO, mM, mL, scale_log2, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ,
                         v_ptr.toint() + v * KS, vtbase + v * VTS, bars + v * BS, bars + v * BS + C.NS * 8,
                         rec + v * (_v16f_av_REC * 4), seg, dks + v * (C.RB * 4), tid - 128 * (_v16f_av_VC - 1 + 2 * v),
                         (wg - _v16f_av_VC) & 1, v, pair, WINDOW, HQ, HKV, SPLITS)


@cute.jit
def _v16f_av_launch(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mClaim: cute.Tensor,
               scale_log2: Float32, stream, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr,
               HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    C = _v16f_av_cfg(WINDOW)
    K = cute.nvgpu.OperandMajorMode.K
    rmem = warpgroup.OperandSource.RMEM
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_v16f_av_FP8, _v16f_av_FP8, K, K, Float32, (1, 1, 1), (_v16f_av_M, _v16f_av_TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(_v16f_av_FP8, _v16f_av_FP8, K, K, Float32, (1, 1, 1), (_v16f_av_M, _v16f_av_VTR),
                                                     a_source=rmem)
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _v16f_av_FP8),
                                   (_v16f_av_TK, _v16f_av_ROWB, C.NS), (0, 1, 2))
    vt_kind = kinds.K_SW64
    sVt_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(vt_kind, _v16f_av_FP8),
                                    (_v16f_av_VTR, _v16f_av_TK, 2 * _v16f_av_VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _v16f_av_FP8), (_v16f_av_M, _v16f_av_D, 2),
                                   (0, 1, 2))
    _v16f_av_kernel(mQ, mK, mV, mPT, mLen, mKs, mO, mM, mL, mClaim, scale_log2, tiled_mma_qk, tiled_mma_pv, sK_layout,
               sVt_layout, sQ_layout, WINDOW, P, HQ, HKV, SPLITS, CHUNK).launch(
        grid=(_v16f_av_SM * C.OCC // (HKV // 2) // _v16f_av_VC, 1, HKV // 2), block=(_v16f_av_BTHREADS, 1, 1),
        smem=_v16f_av_smem_bytes(C), stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)


def _v16f_av_fake(dtype, shape, stride):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


# One counter per request, zeroed once at creation; every call leaves them zero (_v16f_av_claim).
def _v16f_av_claims():
    global _v16f_av_CLAIMS
    if _v16f_av_CLAIMS is None:
        _v16f_av_CLAIMS = torch.zeros(_v16f_av_CLAIM_CAP, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _v16f_av_CLAIMS


def _v16f_av_get(WINDOW, P, HQ, HKV, SPLITS, CHUNK):
    key = (WINDOW, P, HQ, HKV, SPLITS, CHUNK)
    fn = _v16f_av_compiled.get(key)
    if fn is None:
        assert HQ == _v16f_av_G * HKV and HKV % 2 == 0 and CHUNK % _v16f_av_TK == 0, key
        C = _v16f_av_cfg(WINDOW)
        wave = not _v16f_av_balanced(WINDOW, SPLITS, CHUNK)
        smem = (_v16f_av_smem_bytes)(C)
        assert (1) * (smem + 2048) <= 228 * 1024, (key, "smem breaks the stated occupancy")
        assert wave or _v16f_av_SM * C.OCC // (HKV // 2) % _v16f_av_VC == 0, (key, "virtual CTAs per pair")
        assert wave or HKV == 2, (key, "the balanced family's claim counters serve one kv-head pair")
        M, D = _v16f_av_M, _v16f_av_D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        part = (batch, HKV, SPLITS, M, D)
        args = [_v16f_av_fake(Float16, (tokens, HQ, D), (HQ * D, D, 1)),
                _v16f_av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
                _v16f_av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
                _v16f_av_fake(Int32, (batch, width), (width, 1)),
                _v16f_av_fake(Int32, (batch,), (1,)),
                _v16f_av_fake(Float32, (), ()),
                _v16f_av_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
                _v16f_av_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
                _v16f_av_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1))]
        if not wave:
            args.append(_v16f_av_fake(Int32, (_v16f_av_CLAIM_CAP,), (1,)))
        fn = cute.compile(_v16f_av_launch, *args, Float32(0.0),
                          cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), WINDOW, P, HQ, HKV, SPLITS,
                          CHUNK, options="--enable-tvm-ffi --ptxas-options '-O1'")
        if not wave:
            fn = (lambda f: lambda *a: f(*a[:9], _v16f_av_claims(), a[9]))(fn)
        _v16f_av_compiled[key] = fn
    return fn


if torch.cuda.is_available():
    _v16f_av_claims()


_v16f_cb_D = 64
_v16f_cb_EPS = 1e-5
_v16f_cb_NEG_INF = float("-inf")
# 16 lifts ptxas's register cap from 64 to 128, so loads stay ahead of the reduction.
_v16f_cb_ONE_WARP_CTAS = 16


@dsl_user_op
def _v16f_cb_ldcg_v4(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _v16f_cb_ldcg_v4_if(addr: Int64, take: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64), _px_ir(take, Int32)],
                 "{\n\t.reg .pred q;\n\tsetp.ne.b32 q, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@q ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}",
                 "=f,=f,=f,=f,l,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


# Weak load: ptxas sinks ld.global.nc below griddepcontrol.wait.
@dsl_user_op
def _v16f_cb_ldg_early_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.L1::no_allocate.v2.b32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _v16f_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v16f_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v16f_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _v16f_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _v16f_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _v16f_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) if i + 1 < len(vals) else vals[i] for i in range(0, len(vals), 2)]
    return vals[0]


# E: passes loaded before part_m is known.
def _v16f_cb_config(SPLITS):
    per_thread = 10
    SL = 1
    while SL < 32 and SL * per_thread < SPLITS:
        SL *= 2
    K = (SPLITS + SL - 1) // SL
    return SL, 1, K


@cute.kernel
def _v16f_cb_kernel(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    G = HQ // HKV
    M = L * G
    W = (2 * HQ + 2 * HKV) * _v16f_cb_D
    RPC = 4 * NW // SL
    K = (SPLITS + SL - 1) // SL
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grp = tidx >> 3
    dg = tidx & 7
    slot = grp % SL
    row = bidx * RPC + grp // SL
    hq = row % HQ
    t = row // HQ
    b = t // L
    r = (t % L) * G + hq % G
    kvh = hq // G

    gate = _px_addr(qkv) + (Int64(t) * W + (HQ + 2 * HKV) * _v16f_cb_D + hq * _v16f_cb_D + 4 * dg) * 2
    g01 = _v16f_cb_ldg_early_v2(gate)
    g23 = _v16f_cb_ldg_early_v2(gate + 64)
    vs = _px_ldg_f32(_px_addr(v_scale))
    cute.arch.griddepcontrol_wait()

    ml0 = ((b * HKV + kvh) * SPLITS + slot) * M + r
    m_base = _px_addr(part_m) + Int64(ml0) * 4
    l_base = _px_addr(part_l) + Int64(ml0) * 4
    o_base = _px_addr(part_o) + (Int64(ml0) * _v16f_cb_D + 4 * dg) * 4
    neg_inf = Float32(_v16f_cb_NEG_INF)
    ms, ls, os, steps = [], [], [], []
    for k in cutlass.range_constexpr(K):
        full = const_expr((k + 1) * SL <= SPLITS)
        in_range = slot + k * SL < SPLITS
        step = Int32(k * SL * M) if full else Int32(cutlass.select_(in_range, Int32(k * SL * M), Int32(0)))
        steps.append(step)
        mk = _px_ldg_cg_f32(m_base + step * 4)
        ms.append(mk if full else Float32(cutlass.select_(in_range, mk, neg_inf)))
        ls.append(_px_ldg_cg_f32(l_base + step * 4))
        if const_expr(k < E):
            os.append(list(_v16f_cb_ldcg_v4(o_base + step * (_v16f_cb_D * 4))) + list(_v16f_cb_ldcg_v4(o_base + step * (_v16f_cb_D * 4) + 128)))
    for k in cutlass.range_constexpr(E, K):
        take = Int32(cutlass.select_(ms[k] > neg_inf, Int32(1), Int32(0)))
        os.append(list(_v16f_cb_ldcg_v4_if(o_base + steps[k] * (_v16f_cb_D * 4), take))
                  + list(_v16f_cb_ldcg_v4_if(o_base + steps[k] * (_v16f_cb_D * 4) + 128, take)))

    mx = _v16f_cb_max_tree(ms)
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    warp = tidx >> 5
    lane = tidx & 31

    acc = [Float32(0.0)] * 8
    lsum = Float32(0.0)
    zero = Float32(0.0)
    for k in cutlass.range_constexpr(K):
        live = ms[k] > neg_inf
        w = _v16f_cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + w * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + w * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))

    inv = vs * _v16f_cb_rcp(lsum)  # lsum >= 1: the max split has l >= 1
    o = [_v16f_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _v16f_cb_D, _v16f_cb_EPS))
    g = list(_v16f_cb_bf16x2_f32(g01[0])) + list(_v16f_cb_bf16x2_f32(g01[1])) + list(_v16f_cb_bf16x2_f32(g23[0])) \
        + list(_v16f_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _v16f_cb_sigmoid(g[i]) for i in range(8)]
    stores = slot == 0
    if stores:
        dst = _px_addr(out) + (Int64(row) * _v16f_cb_D + 4 * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


@cute.jit
def _v16f_cb_launch(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, stream, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    rpc = 4 * NW // SL
    smem = 0
    bound = dict(min_blocks_per_mp=_v16f_cb_ONE_WARP_CTAS, preferred_smem_carveout=100)
    _v16f_cb_kernel(part_o, part_m, part_l, qkv, v_scale, out, SPLITS, L, HQ, HKV, SL, NW, E).launch(
        grid=(out.shape[0] * (L * HQ // rpc), 1, 1), block=(32 * NW, 1, 1), smem=smem, stream=stream, use_pdl=True,
        **bound)


_v16f_cb_compiled = {}


def _v16f_cb_get(SPLITS, L, HQ, HKV, cfg=None):
    SL, NW, E = cfg or _v16f_cb_config(SPLITS)
    assert SL & (SL - 1) == 0 and (SL <= 4 or SL == 4 * NW) and (4 * NW // SL) <= HQ and HQ % (4 * NW // SL) == 0, \
        (SL, NW, HQ)
    key = (SPLITS, L, HQ, HKV, SL, NW, E)
    if key not in _v16f_cb_compiled:
        G = HQ // HKV
        B = cute.sym_int()
        po = cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G, _v16f_cb_D),
                                           stride=(HKV * SPLITS * L * G * _v16f_cb_D, SPLITS * L * G * _v16f_cb_D,
                                                   L * G * _v16f_cb_D, _v16f_cb_D, 1), assumed_align=16)
        ml = [cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G),
                                            stride=(HKV * SPLITS * L * G, SPLITS * L * G, L * G, 1), assumed_align=16)
              for _ in range(2)]
        width = (2 * HQ + 2 * HKV) * _v16f_cb_D
        qkv = cute.runtime.make_fake_tensor(BFloat16, (cute.sym_int(), width), stride=(width, 1), assumed_align=16)
        vs = cute.runtime.make_fake_tensor(Float32, (), stride=(), assumed_align=4)
        out = cute.runtime.make_fake_tensor(BFloat16, (B, L, HQ * _v16f_cb_D), stride=(L * HQ * _v16f_cb_D, HQ * _v16f_cb_D, 1),
                                            assumed_align=16)
        _v16f_cb_compiled[key] = cute.compile(_v16f_cb_launch, po, ml[0], ml[1], qkv, vs, out,
                                         cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                                         SPLITS, L, HQ, HKV, SL, NW, E, options="--enable-tvm-ffi")
    return _v16f_cb_compiled[key]


_v16f_ce_FULL_TOPS = (1, 8, 24, 64)


# SPLITS sized at a bucket's lowest batch; narrow buckets keep unused splits few.
_v16f_ce_DECODE_FULL_TOPS = (1, 3, 7, 11, 15, 23, 31, 47, 63, 95, 127)


def _v16f_ce_tops(sliding, q_len):
    return _v16f_ce_DECODE_FULL_TOPS if q_len == 1 else _v16f_ce_FULL_TOPS


def _v16f_ce_bucket_low(batch, sliding, q_len):
    lo = 1
    for top in _v16f_ce_tops(sliding, q_len):
        if batch <= top:
            return lo
        lo = top + 1
    return lo


_v16f_ce_HEADS = (16, 2, 64)
_v16f_ce_LOG2E = math.log2(math.e)


def _v16f_ce_chain(L, window, splits, chunk, attend, covers):
    hq, hkv, d = _v16f_ce_HEADS
    prep = _v16f_pp_get(hq, hkv, 0)
    combine = _v16f_cb_get(splits, L, hq, hkv)

    def plan(data):
        cfg = data["config"]
        span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
        if ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) != _v16f_ce_HEADS or cfg["page_size"] != 1
                or cfg["window"] != window or bool(cfg["rope_theta"]) != bool(window) or not covers(span)):
            return _fb_attention(data)
        batch = cfg["batch"]
        tokens = batch * L
        qkv = data["qkv"].contiguous().view(tokens, -1)
        k_cache = data["k_cache"].view(torch.uint8).view(-1, hkv * d)
        v_cache = data["v_cache"].view(torch.uint8).view(-1, hkv * d)
        qf = torch.empty((tokens, hq, d), dtype=torch.float16, device=qkv.device)
        prep(qkv, data["positions"], data["cache_loc"], data["k_scale"].view(1), data["v_scale"].view(1), k_cache,
             v_cache, qf, data["cache_seqlens"], float(cfg["rope_theta"]))
        part_o = torch.empty((batch, hkv, splits, L * hq // hkv, d), dtype=torch.float32, device=qkv.device)
        part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        attend(qf, k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"], part_o, part_m,
               part_l, cfg["sm_scale"] * cfg["qk_scale_factor"] * _v16f_ce_LOG2E)
        out = torch.empty((batch, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
        combine(part_o, part_m, part_l, qkv, data["v_scale"], out)
        return out

    return plan


def _v16f_ce_av(L, window, cfg, width):
    assert L == 8, "attn_verify serves verify blocks only"
    hq, hkv, _ = _v16f_ce_HEADS

    def chain(batch):
        splits, chunk, _ = _v16f_av_launch_config(dict(cfg, batch=batch), width)
        return _v16f_ce_chain(L, window, splits, chunk, _v16f_av_get(window, 1, hq, hkv, splits, chunk),
                         lambda span: splits * chunk >= span)

    top = cfg["batch"]
    low = _v16f_ce_bucket_low(top, False, L)
    sizes = sorted({low, top} | {1 << k for k in range(low.bit_length(), top.bit_length())})
    sized = [(b, chain(b)) for b in sizes]

    def plan(data):
        batch = data["config"]["batch"]
        return [p for b, p in sized if b <= batch or b == sizes[0]][-1](data)

    return plan


_v16f_ROW = (8, 0, 16, 86008)


def _v16f_build():
    q_len, window, batch, width = _v16f_ROW
    hq, hkv, d = _v16f_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _v16f_ce_av(q_len, window, cfg, width)


_v16f_PLAN = _v16f_build()

# ==== module cell_v32f (5eaead5d0b95) ====

# prefix: _v32f_
"""Scored cell v32f (q_len 8, full, batch 32): its own copy of v19's av path, from work/w14/gen_cells.py.
_v32f_xx_name is v19's _xx_name in work/v19src (pp prep.py, av attn_verify.py, cb combine.py, ce cells.py)."""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, Float16, Uint8
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import collections
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import warpgroup
import math
import cutlass.utils


_v32f_pp_D = 64
_v32f_pp_VEC = 8  # one 16-byte load
_v32f_pp_LANES = _v32f_pp_D // _v32f_pp_VEC
_v32f_pp_EPS = 1e-5
_v32f_pp_PLANTS = (None, "key_norope")


# Volatile: program order, so all loads go out first.
@dsl_user_op
def _v32f_pp_ldg16(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v32f_pp_ldg_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [_px_ir(addr, Int64)], "ld.global.nc.s64 $0, [$1];", "=l,l", side_effects=True))


@dsl_user_op
def _v32f_pp_ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(addr, Int64)], "ld.global.nc.f32 $0, [$1];", "=f,l", side_effects=True))


@dsl_user_op
def _v32f_pp_bf16x2(u: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(u, Int32)],
                 "{\n\t.reg .b32 t0, t1;\n\tshl.b32 t0, $2, 16;\n\tand.b32 t1, $2, 0xffff0000;\n\t"
                 "mov.b32 $0, t0;\n\tmov.b32 $1, t1;\n\t}", "=f,=f,r")
    return _px_unpack(st, Float32, 2)


def _v32f_pp_binop(op):
    @dsl_user_op
    def f(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], f"{op}.rn.f32 $0, $1, $2;", "=f,f,f"))
    return f


# Explicit .rn: no FMA contraction, as in torch.
_v32f_pp_mul = _v32f_pp_binop("mul")
_v32f_pp_add = _v32f_pp_binop("add")


@dsl_user_op
def _v32f_pp_div(x: Float32, s: Float32, y: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (x, s, y)],
                           "{\n\t.reg .f32 q, r;\n\tmul.rn.f32 q, $1, $3;\n\tneg.f32 r, q;\n\t"
                           "fma.rn.f32 r, r, $2, $1;\n\tfma.rn.f32 $0, r, $3, q;\n\t}", "=f,f,f,f"))


@dsl_user_op
def _v32f_pp_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.rn.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v32f_pp_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(lo, Float32), _px_ir(hi, Float32)], "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f"))


@dsl_user_op
def _v32f_pp_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@cute.jit
def _v32f_pp_stg_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32):
    cute.arch.inline_ptx("st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", read_only_args=[addr, a, b, c, d])


@cute.kernel
def _v32f_pp_kernel(qkv: cute.Tensor, positions: cute.Tensor, cache_loc: cute.Tensor, k_scale: cute.Tensor,
               v_scale: cute.Tensor, k_cache: cute.Tensor, v_cache: cute.Tensor, qf: cute.Tensor, lens: cute.Tensor,
               theta: Float32, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, ROPE: cutlass.Constexpr,
               PLANT: cutlass.Constexpr):
    tidx, _, _ = cute.arch.thread_idx()
    tok, _, _ = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    # The attend kernel's schedule reads the lengths first: they land in L2 while prep runs.
    if tok == 0:
        if tidx == 0:
            _v32f_pp_prefetch_l2(_px_addr(lens), Int32((lens.shape[0] * 4 + 15) // 16 * 16))
    width = (2 * HQ + 2 * HKV) * _v32f_pp_D
    lane = tidx % 32
    hd = tidx // _v32f_pp_LANES
    c = tidx % _v32f_pp_LANES
    tok64 = Int64(tok)

    w = _v32f_pp_ldg16(_px_addr(qkv) + (tok64 * width + Int64(tidx * _v32f_pp_VEC)) * 2)
    row = _v32f_pp_ldg_i64(_px_addr(cache_loc) + tok64 * 8) * (HKV * _v32f_pp_D)
    ks = _v32f_pp_ldg_f32(_px_addr(k_scale))
    vs = _v32f_pp_ldg_f32(_px_addr(v_scale))


    x = []
    for i in cutlass.range_constexpr(4):
        lo, hi = _v32f_pp_bf16x2(w[i])
        x += [lo, hi]

    ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]) + ((x[4] * x[4] + x[5] * x[5]) +
                                                                       (x[6] * x[6] + x[7] * x[7]))
    for m in cutlass.range_constexpr(3):
        ss = ss + _px_shfl_xor_f32(ss, Int32(_v32f_pp_LANES >> (m + 1)))
    r = _px_rsqrt(_v32f_pp_add(ss * Float32(1.0 / _v32f_pp_D), Float32(_v32f_pp_EPS)))
    n = [_v32f_pp_mul(v, r) for v in x]

    y = n
    keys = n if cutlass.const_expr(PLANT == "key_norope") else y

    if hd < HQ:
        _v32f_pp_stg_v4(_px_addr(qf) + (tok64 * (HQ * _v32f_pp_D) + Int64(tidx * _v32f_pp_VEC)) * 2,
                   _v32f_pp_f16x2(y[0], y[1]), _v32f_pp_f16x2(y[2], y[3]), _v32f_pp_f16x2(y[4], y[5]), _v32f_pp_f16x2(y[6], y[7]))
    else:
        if hd < HQ + HKV:
            rk = _v32f_pp_rcp(ks)
            q = [_v32f_pp_div(v, ks, rk) for v in keys]
            _px_stg_v2(_px_addr(k_cache) + row + Int64((hd - HQ) * _v32f_pp_D + c * _v32f_pp_VEC),
                       _v32f_pp_e4m3x4(q[0], q[1], q[2], q[3]), _v32f_pp_e4m3x4(q[4], q[5], q[6], q[7]))
        else:
            rv = _v32f_pp_rcp(vs)
            q = [_v32f_pp_div(v, vs, rv) for v in x]
            _px_stg_v2(_px_addr(v_cache) + row + Int64((hd - HQ - HKV) * _v32f_pp_D + c * _v32f_pp_VEC),
                       _v32f_pp_e4m3x4(q[0], q[1], q[2], q[3]), _v32f_pp_e4m3x4(q[4], q[5], q[6], q[7]))


@dsl_user_op
def _v32f_pp_prefetch_l2(addr: Int64, nbytes: Int32, *, loc=None, ip=None):
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};", read_only_args=[addr, nbytes])


@cute.jit
def _v32f_pp_launch(qkv: cute.Tensor, positions: cute.Tensor, cache_loc: cute.Tensor, k_scale: cute.Tensor,
               v_scale: cute.Tensor, k_cache: cute.Tensor, v_cache: cute.Tensor, qf: cute.Tensor, lens: cute.Tensor,
               theta: Float32, stream, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, ROPE: cutlass.Constexpr,
               PLANT: cutlass.Constexpr):
    _v32f_pp_kernel(qkv, positions, cache_loc, k_scale, v_scale, k_cache, v_cache, qf, lens, theta, HQ, HKV, ROPE,
               PLANT).launch(grid=(qkv.shape[0], 1, 1), block=((HQ + 2 * HKV) * _v32f_pp_LANES, 1, 1), stream=stream)


_v32f_pp_COMPILED = {}


def _v32f_pp_get(HQ, HKV, ROPE, PLANT=None):
    key = (HQ, HKV, ROPE, PLANT)
    if key not in _v32f_pp_COMPILED:
        threads = (HQ + 2 * HKV) * _v32f_pp_LANES
        assert threads % 32 == 0 and threads <= 1024, key
        assert ROPE in (0, 1) and PLANT in _v32f_pp_PLANTS, key
        t, rows = cute.sym_int(), cute.sym_int()
        width = (2 * HQ + 2 * HKV) * _v32f_pp_D

        def fake(dtype, shape, stride):
            return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)

        _v32f_pp_COMPILED[key] = cute.compile(
            _v32f_pp_launch, fake(BFloat16, (t, width), (width, 1)), fake(Int64, (t,), (1,)), fake(Int64, (t,), (1,)),
            fake(Float32, (1,), (1,)), fake(Float32, (1,), (1,)), fake(Uint8, (rows, HKV * _v32f_pp_D), (HKV * _v32f_pp_D, 1)),
            fake(Uint8, (rows, HKV * _v32f_pp_D), (HKV * _v32f_pp_D, 1)),
            fake(Float16, (t, HQ, _v32f_pp_D), (HQ * _v32f_pp_D, _v32f_pp_D, 1)), fake(Int32, (cute.sym_int(),), (1,)), Float32(0.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), HQ, HKV, ROPE, PLANT,
            options="--enable-tvm-ffi")
    return _v32f_pp_COMPILED[key]


_v32f_av_SM = 132
_v32f_av_D = 64
_v32f_av_G = 8
_v32f_av_L = 8
_v32f_av_M = _v32f_av_L * _v32f_av_G
_v32f_av_ROWB = 128  # bytes/key: 2 kv heads x 64 e4m3
_v32f_av_VTR = 72  # 64 dims + 8 rows of ones
_v32f_av_TK = 64
_v32f_av_VTB = 2
_v32f_av_THREADS = 384
# LA: entries fetched LA tiles ahead. RB: entry ring, in tiles. LREG: 65536 / (OCC 384), down to 8.
_v32f_av_Cfg = collections.namedtuple("_v32f_av_Cfg", "NS LA RB OCC PREG CREG LREG")
_v32f_av_FULL = _v32f_av_Cfg(NS=4, LA=3, RB=8, OCC=2, PREG=32, CREG=104, LREG=80)
_v32f_av_SLIDING = _v32f_av_Cfg(NS=8, LA=7, RB=16, OCC=1, PREG=40, CREG=232, LREG=168)
_v32f_av_FP8 = cutlass.Float8E4M3FN
_v32f_av_ONES = 0x38383838  # four e4m3 1.0
_v32f_av_P_SCALE = 1.0 / 256  # P carries 2^8; O and l are stored without it
_v32f_av_NEG_INF = float("-inf")
_v32f_av_MAX_KEYS = 1 << 24
# Record words: request, first key, length, static bound, static tiles, slot; last request's
# dynamic tiles, dynamic key, claimers, request, length; the call's D.
_v32f_av_REC = 12
_v32f_av_SEGW = 4  # warp state words: request, tile, key, slot
# Each request's last D tiles are claimed one at a time (an atomic per request) by the shares
# ending in it, which hold its open partial. DYN_PER 7: tiles per claimer, measured best.
_v32f_av_DYN_PER = 7
_v32f_av_CLAIM_CAP = 1024
_v32f_av_CLAIMS = None
# B*: the balanced CTA's threads, setmaxnreg of producer and consumers, ptxas registers at 768.
_v32f_av_VC = _v32f_av_FULL.OCC
_v32f_av_BTHREADS = 384 * _v32f_av_VC
_v32f_av_BPREG, _v32f_av_BCREG, _v32f_av_BLREG = 32, 104, 80
_v32f_av_compiled = {}

assert _v32f_av_TK in (64, 128)
for _v32f_av_c in (_v32f_av_FULL, _v32f_av_SLIDING):
    assert _v32f_av_c.PREG * 128 + _v32f_av_c.CREG * 256 == _v32f_av_c.LREG * _v32f_av_THREADS, ("setmaxnreg budget", _v32f_av_c)
    assert _v32f_av_c.LREG * _v32f_av_THREADS * _v32f_av_c.OCC <= 65536, ("registers break the occupancy", _v32f_av_c)
    assert _v32f_av_c.LA < _v32f_av_c.NS and _v32f_av_c.RB >= 2 * _v32f_av_c.LA, ("producer ring distances", _v32f_av_c)
    assert _v32f_av_c.RB & (_v32f_av_c.RB - 1) == 0, _v32f_av_c
assert (_v32f_av_BPREG * 128 + _v32f_av_BCREG * 256) * _v32f_av_VC == _v32f_av_BLREG * _v32f_av_BTHREADS <= 65536, "balanced setmaxnreg budget"
assert _v32f_av_VC == 2, "_v32f_av_schedule computes two virtual CTAs"
# Tile j's dkey slot is rewritten only once tile j + RB - LA - 1 - NS >= j is freed.
assert _v32f_av_FULL.RB >= _v32f_av_FULL.LA + 1 + _v32f_av_FULL.NS, "dynamic key ring distance"


def _v32f_av_cfg(window):
    return _v32f_av_FULL


def _v32f_av_smem_bytes(C):
    return _v32f_av_VC * (2 * C.NS * _v32f_av_TK * _v32f_av_ROWB + 2 * _v32f_av_VTB * _v32f_av_VTR * _v32f_av_TK + 2 * _v32f_av_M * _v32f_av_D
                     + C.RB * _v32f_av_TK * 4 + 2 * C.NS * 8 + _v32f_av_REC * 4 + 8 * _v32f_av_SEGW * 4 + C.RB * 4) + 1024


# Slots = ceil(1.1 splits) + 1: a request 10% over the mean fits, plus one starting inside a share.
def _v32f_av_launch_config(cfg, page_table_width):
    window = cfg["window"]
    batch, kv_ctas = cfg["batch"], cfg["num_kv_heads"] // 2
    ctas = _v32f_av_SM * _v32f_av_cfg(window).OCC // kv_ctas
    splits = max(1, ctas // batch)
    slots = (11 * splits + 9) // 10 + 1
    return slots, -(-(-(-_v32f_av_MAX_KEYS // slots)) // _v32f_av_TK) * _v32f_av_TK, (ctas, 1, kv_ctas)


def _v32f_av_balanced(window, splits, chunk):
    return window == 0 and splits * chunk >= _v32f_av_MAX_KEYS


@dsl_user_op
def _v32f_av_ldg_cg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(addr, Int64)], "ld.global.cg.b32 $0, [$1];", "=r,l", side_effects=True))


@dsl_user_op
def _v32f_av_ldg_cg_v4(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v32f_av_sts64(addr: Int32, a: Int32, b: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(a, Int32), _px_ir(b, Int32)], "st.shared.v2.b32 [$0], {$1, $2};",
            "r,r,r", side_effects=True)


@dsl_user_op
def _v32f_av_stg_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int64)] + [_px_ir(v, Float32) for v in (a, b, c, d)],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", side_effects=True)


@dsl_user_op
def _v32f_av_cp_async4(dst: Int32, src: Int64, size: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(dst, Int32), _px_ir(src, Int64), _px_ir(size, Int32)],
            "cp.async.ca.shared.global [$0], [$1], 4, $2;", "r,l,r", side_effects=True)


def _v32f_av_cp_async_wait_all():
    cute.arch.inline_ptx("cp.async.wait_all;")


def _v32f_av_fence_proxy_async():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _v32f_av_fence_mbar_init():
    cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")


# Earlier cp.asyncs arrive once landed, pending count raised by one: the own arrive is the arrival.
@cute.jit
def _v32f_av_cp_async_mbar_arrive_inc(addr: Int32):
    cute.arch.inline_ptx("cp.async.mbarrier.arrive.shared::cta.b64 [{$r0}];", read_only_args=[addr])


@dsl_user_op
def _v32f_av_sts128(addr: Int32, v: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32), _px_ir(v, Int32)], "st.shared.v4.b32 [$0], {$1, $1, $1, $1};", "r,r",
            side_effects=True)


@dsl_user_op
def _v32f_av_ldsm4t(addr: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 4), [_px_ir(addr, Int32)],
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r",
                 side_effects=True)
    return _px_unpack(st, Int32, 4)


@dsl_user_op
def _v32f_av_stsm4(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None):
    _px_asm(None, [_px_ir(addr, Int32)] + [_px_ir(v, Int32) for v in (a, b, c, d)],
            "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", side_effects=True)


@dsl_user_op
def _v32f_av_prmt(a: Int32, b: Int32, sel: int, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(a, Int32), _px_ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r"))


@dsl_user_op
def _v32f_av_keep_or_ninf(ok: Int32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(ok, Int32), _px_ir(v, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}",
                           "=f,r,f"))


@dsl_user_op
def _v32f_av_fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(a, Float32), _px_ir(b, Float32)], "max.f32 $0, $1, $2;", "=f,f,f"))


@dsl_user_op
def _v32f_av_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v32f_av_exp2_fma(s: Float32, c: Float32, bias: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(v, Float32) for v in (s, c, bias)],
                           "{\n\t.reg .f32 a;\n\tfma.rn.f32 a, $1, $2, $3;\n\tex2.approx.ftz.f32 $0, a;\n\t}",
                           "=f,f,f,f"))


@dsl_user_op
def _v32f_av_finite_or_zero(m: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(m, Float32)],
                           "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}",
                           "=f,f"))


@dsl_user_op
def _v32f_av_any_below_one(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Float32)],
                         "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                         "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", side_effects=True))


@dsl_user_op
def _v32f_av_e4m3x4(a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(v, Float32) for v in (a, b, c, d)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f"))


@dsl_user_op
def _v32f_av_f16x4_e4m3x4(x: Int32, y: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [_px_ir(x, Int32), _px_ir(y, Int32)],
                         "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f16x2 lo, $1;\n\t"
                         "cvt.rn.satfinite.e4m3x2.f16x2 hi, $2;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,r,r"))


# Volatile %tid.x: never merged or hoisted, so derived values are not live across the tile loop.
@dsl_user_op
def _v32f_av_tid(*, loc=None, ip=None) -> Int32:
    return Int32(_px_asm(T.i32(), [], "mov.u32 $0, %tid.x;", "=r", side_effects=True))


@cute.jit
def _v32f_av_entries(ring: Int32, pt_row: Int64, i: Int32, key0: Int32, n: Int32, tid: Int32, P: cutlass.Constexpr,
                WINDOW: cutlass.Constexpr):
    if tid < _v32f_av_TK:
        key = key0 + tid
        ok = Int32(key < n)
        idx = key
        _v32f_av_cp_async4(ring + ((i & (_v32f_av_cfg(WINDOW).RB - 1)) * _v32f_av_TK + tid) * 4, pt_row + Int64(idx * ok) * 4,
                      ok * 4)


# K/V rows are read once: L2 evict-first, so the stream does not push the split partials (the combine's input)
# out of L2.
@dsl_user_op
def _v32f_av_pol_ef(*, loc=None, ip=None) -> Int64:
    return Int64(_px_asm(T.i64(), [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", side_effects=True))


@cute.jit
def _v32f_av_cp_async16_ef(dst: Int32, src: Int64, size: Int32, pol: Int64):
    cute.arch.inline_ptx("cp.async.cg.shared.global.L2::cache_hint [{$r0}], [{$r1}], 16, {$r2}, {$r3};",
                         read_only_args=[dst, src, size, pol])


@cute.jit
def _v32f_av_gather(kbase: Int32, vbase: Int32, ring: Int32, kc: Int64, vc: Int64, i: Int32, key0: Int32, n: Int32,
               tid: Int32, pair: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr, WINDOW: cutlass.Constexpr):
    ch = tid & 7
    kk0 = tid >> 3
    C = _v32f_av_cfg(WINDOW)
    off = (i % C.NS) * (_v32f_av_TK * _v32f_av_ROWB) + kk0 * _v32f_av_ROWB + ((ch ^ (kk0 & 7)) << 4)
    pol = _v32f_av_pol_ef()
    slot = ring + (i & (C.RB - 1)) * (_v32f_av_TK * 4)
    rows = [_px_lds32(slot + (kk0 + 16 * u) * 4) for u in range(_v32f_av_TK // 16)]
    for u in cutlass.range_constexpr(_v32f_av_TK // 16):
        kk = kk0 + 16 * u
        key = key0 + kk
        row = rows[u]
        ok = Int32(key < n)
        src = Int64(row * ok) * (HKV * _v32f_av_D) + pair * _v32f_av_ROWB + ch * 16
        _v32f_av_cp_async16_ef(kbase + off + u * 16 * _v32f_av_ROWB, kc + src, ok * 16, pol)
        _v32f_av_cp_async16_ef(vbase + off + u * 16 * _v32f_av_ROWB, vc + src, ok * 16, pol)


@cute.jit
def _v32f_av_static_bound(n: Int32, d: Int32) -> Int32:
    sb = n
    if d > 0:
        sb = ((n + _v32f_av_TK - 1) // _v32f_av_TK - d) * _v32f_av_TK
    return sb


@cute.jit
def _v32f_av_next(mLen: cute.Tensor, b: Int32, k: Int32, n: Int32, dpool: Int32, WINDOW: cutlass.Constexpr):
    k = k + _v32f_av_TK
    if const_expr(WINDOW == 0):
        if k >= n:
            b = b + 1
            k = Int32(0)
            n = _v32f_av_static_bound(_v32f_av_ldg_cg_i32(mLen.iterator.toint() + Int64(cutlass.min(b, mLen.shape[0] - 1)) * 4),
                                 dpool)
    return b, k, n


@cute.jit
def _v32f_av_vt_swizzle(n: Int32) -> Int32:
    sw = n & 7
    if const_expr(_v32f_av_TK == 64):
        sw = (n >> 1) & 3
    return sw


@cute.jit
def _v32f_av_transpose(vst: Int32, vt: Int32, h: Int32, warp: Int32, lane: Int32):
    m = lane >> 3
    n = 16 * warp + (lane & 7) + 8 * (m & 1)
    sw = _v32f_av_vt_swizzle(n)
    src = vst + lane * _v32f_av_ROWB + (((h * 4 + warp) ^ (lane & 7)) << 4)
    r = [_v32f_av_ldsm4t(src + kq * 32 * _v32f_av_ROWB) for kq in range(_v32f_av_TK // 32)]
    for kq in cutlass.range_constexpr(_v32f_av_TK // 32):
        a = _v32f_av_prmt(r[kq][0], r[kq][1], 0x6420)
        b = _v32f_av_prmt(r[kq][0], r[kq][1], 0x7531)
        c = _v32f_av_prmt(r[kq][2], r[kq][3], 0x6420)
        d = _v32f_av_prmt(r[kq][2], r[kq][3], 0x7531)
        _v32f_av_stsm4(vt + n * _v32f_av_TK + (((2 * kq + (m >> 1)) ^ sw) << 4), a, b, c, d)


# Thread 0 uses the claim issued a tile earlier (pend; -1 claims now); key or -1 goes to dkey j.
# Each of ncl claimers stops at its first empty claim: the one returning dyn + ncl - 1 zeroes it.
@cute.jit
def _v32f_av_claim(mClaim: cute.Tensor, dk: Int32, j: Int32, live: Int32, pend: Int32, dyn: Int32, key0: Int32,
              ncl: Int32, bl: Int32, tid: Int32, bar: Int32):
    slot = dk + (j & (_v32f_av_FULL.RB - 1)) * 4
    if tid == 0:
        key = Int32(-1)
        if live != 0:
            ctr = mClaim.iterator.toint() + Int64(bl) * 4
            k = pend
            if k < 0:
                k = _px_atom_add_global(ctr, Int32(1))
            pend = Int32(-1)
            if k < dyn:
                key = key0 + k * _v32f_av_TK
                pend = _px_atom_add_global(ctr, Int32(1))
            if k == dyn + ncl - 1:
                _px_stg_b32(ctr, Int32(0))
        _px_sts32(slot, key)
    _px_bar_sync(bar, Int32(128))
    return _px_lds32(slot), pend


@cute.jit
def _v32f_av_producer(mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor, mClaim: cute.Tensor,
                 ring: Int32, kbase: Int32, vbase: Int32, full: Int32, empty: Int32, dk: Int32, tid: Int32, pair: Int32,
                 b0: Int32, k0: Int32, n0: Int32, ntiles: Int32, dyn: Int32, key0d: Int32, ncl: Int32, bl: Int32,
                 nl: Int32, dpool: Int32, bar: Int32, HKV: cutlass.Constexpr, P: cutlass.Constexpr,
                 WINDOW: cutlass.Constexpr):
    C = _v32f_av_cfg(WINDOW)
    pt = mPT.iterator.toint()
    width = Int64(mPT.shape[1]) * 4
    be, ke, ne = b0, k0, n0
    # page_table is a call input: its first entries are requested before the griddepcontrol wait.
    for u in cutlass.range_constexpr(C.LA):
        if u < ntiles:
            _v32f_av_entries(ring, pt + Int64(be) * width, Int32(u), ke, ne, tid, P, WINDOW)
            be, ke, ne = _v32f_av_next(mLen, be, ke, ne, dpool, WINDOW)
    cute.arch.griddepcontrol_wait()  # the step's cache rows come from prep
    # Claims follow the wait: earlier kernels are done, so the counters hold the previous call's zeros.
    ptl = pt + Int64(bl) * width
    live = dyn
    pend = Int32(-1)
    for u in cutlass.range_constexpr(C.LA):
        if dyn != 0:
            if u >= ntiles:
                key, pend = _v32f_av_claim(mClaim, dk, Int32(u), live, pend, dyn, key0d, ncl, bl, tid, bar)
                live = Int32(key >= 0)
                if key >= 0:
                    _v32f_av_entries(ring, ptl, Int32(u), key, nl, tid, P, WINDOW)
    _v32f_av_cp_async_wait_all()
    _px_bar_sync(Int32(1), Int32(128 * _v32f_av_VC))  # every producer's first LA entries are visible
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    bg, kg, ng = b0, k0, n0
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _v32f_av_entries(ring, pt + Int64(be) * width, i + C.LA, ke, ne, tid, P, WINDOW)
            be, ke, ne = _v32f_av_next(mLen, be, ke, ne, dpool, WINDOW)
        elif dyn != 0:
            key, pend = _v32f_av_claim(mClaim, dk, i + C.LA, live, pend, dyn, key0d, ncl, bl, tid, bar)
            live = Int32(key >= 0)
            if key >= 0:
                _v32f_av_entries(ring, ptl, i + C.LA, key, nl, tid, P, WINDOW)
        if i >= C.LA:
            # Tile i's entries landed with tile i - LA. Its stage is not reused before tile i - LA + NS > i,
            # so this waits on that tile's phase. RB >= 2 LA: every producer arrived for tile i - LA,
            # so none still reads the ring slot just rewritten.
            _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _v32f_av_gather(kbase, vbase, ring, kc, vc, i, kg, ng, tid, pair, HKV, P, WINDOW)
        _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)
        bg, kg, ng = _v32f_av_next(mLen, bg, kg, ng, dpool, WINDOW)
    if dyn != 0:
        # Thread 0 arrives (release) after its dkey stores, so a waiting consumer reads the key;
        # its cp.asyncs still gate the phase via the counted arrival.
        i = ntiles
        key = _px_lds32(dk + (i & (C.RB - 1)) * 4)
        while key >= 0:
            nxt, pend = _v32f_av_claim(mClaim, dk, i + C.LA, live, pend, dyn, key0d, ncl, bl, tid, bar)
            live = Int32(nxt >= 0)
            if nxt >= 0:
                _v32f_av_entries(ring, ptl, i + C.LA, nxt, nl, tid, P, WINDOW)
            if i >= C.LA:
                _px_mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
            if i >= C.NS:
                _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
            _v32f_av_gather(kbase, vbase, ring, kc, vc, i, key, nl, tid, pair, HKV, P, WINDOW)
            if tid == 0:
                _v32f_av_cp_async_mbar_arrive_inc(full + (i % C.NS) * 8)
                _px_mbar_arrive(full + (i % C.NS) * 8)
            else:
                _px_cp_async_mbar_arrive(full + (i % C.NS) * 8)
            i = i + 1
            key = _px_lds32(dk + (i & (C.RB - 1)) * 4)
        # The end: stage i carries no tile, its dkey slot -1; its previous use is released first.
        if i >= C.NS:
            _px_mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _px_mbar_arrive(full + (i % C.NS) * 8)


@cute.jit
def _v32f_av_mask(acc: cute.Tensor, kt: Int32, t: Int32, w: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr):
    for v1 in cutlass.range_constexpr(2):
        j = 2 * w + v1
        hi = seq + j
        lo = Int32(0)
        for c in cutlass.range_constexpr(_v32f_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                key = kt + 2 * t + v0 + 8 * c
                i = v0 + 2 * v1 + 4 * c
                acc[i] = _v32f_av_keep_or_ninf(Int32(key <= hi) & Int32(key >= lo), acc[i])


@cute.jit
def _v32f_av_softmax(acc: cute.Tensor, mrun: cute.Tensor, alpha: cute.Tensor, c: Float32):
    for v1 in cutlass.range_constexpr(2):
        part = [acc[2 * v1 + v0 + 4 * k] for v0 in range(2) for k in range(2)]
        for cc in cutlass.range_constexpr(2, _v32f_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                q = v0 * 2 + (cc & 1)
                part[q] = _v32f_av_fmax(part[q], acc[2 * v1 + v0 + 4 * cc])
        mx = _v32f_av_fmax(_v32f_av_fmax(part[0], part[1]), _v32f_av_fmax(part[2], part[3]))
        mx = _v32f_av_fmax(mx, _px_shfl_xor_f32(mx, Int32(1)))
        mx = _v32f_av_fmax(mx, _px_shfl_xor_f32(mx, Int32(2)))
        m_old = mrun[v1]
        m_new = _v32f_av_fmax(m_old, mx * c)
        m_use = _v32f_av_finite_or_zero(m_new)
        alpha[v1] = _v32f_av_ex2(m_old - m_use)
        mrun[v1] = m_new
        bias = Float32(8.0) - m_use
        for cc in cutlass.range_constexpr(_v32f_av_TK // 8):
            for v0 in cutlass.range_constexpr(2):
                i = 2 * v1 + v0 + 4 * cc
                acc[i] = _v32f_av_exp2_fma(acc[i], c, bias)


@cute.jit
def _v32f_av_p_to_a(acc: cute.Tensor, tOrP: cute.Tensor):
    p32 = cute.recast_tensor(tOrP, Int32)
    for kb in cutlass.range_constexpr(_v32f_av_TK // 32):
        for v1 in cutlass.range_constexpr(2):
            for hh in cutlass.range_constexpr(2):
                i = 16 * kb + 2 * v1 + 8 * hh
                p32[4 * kb + v1 + 2 * hh] = _v32f_av_e4m3x4(acc[i], acc[i + 1], acc[i + 4], acc[i + 5])


@cute.jit
def _v32f_av_rescale(acc_O: cute.Tensor, alpha: cute.Tensor):
    for c in cutlass.range_constexpr(_v32f_av_VTR // 8):
        for v1 in cutlass.range_constexpr(2):
            for v0 in cutlass.range_constexpr(2):
                i = v0 + 2 * v1 + 4 * c
                acc_O[i] = acc_O[i] * alpha[v1]


@cute.jit
def _v32f_av_qk(tiled_mma_qk: cute.TiledMma, acc_S: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, h: Int32,
           s: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_qk.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in cutlass.range_constexpr(2):
        cute.gemm(atom, acc_S, tSrQ[None, None, kq, h], tSrK[None, None, 2 * h + kq, s], acc_S)
        atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _v32f_av_pv(tiled_mma_pv: cute.TiledMma, acc_O: cute.Tensor, tOrP: cute.Tensor, tOrVt: cute.Tensor, buf: Int32):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_pv.op)
    atom.set(warpgroup.Field.ACCUMULATE, True)
    for k in cutlass.range_constexpr(_v32f_av_TK // 32):
        cute.gemm(atom, acc_O, tOrP[None, None, k], tOrVt[None, None, k, buf], acc_O)
    warpgroup.commit_group()


@cute.jit
def _v32f_av_need_mask(kt: Int32, seq: Int32, c1: Int32, WINDOW: cutlass.Constexpr) -> Int32:
    need = Int32(kt + _v32f_av_TK > seq + 1)
    return need


@cute.jit
def _v32f_av_step(tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, acc_S: cute.Tensor, acc_O: cute.Tensor,
             tOrP: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, tOrVt: cute.Tensor, mrun: cute.Tensor,
             alpha: cute.Tensor, c: Float32, vbase: Int32, vt_head: Int32, full: Int32, empty: Int32, bar: Int32,
             h: Int32, w: Int32, lane: Int32, t: Int32, g: Int32, kt: Int32, seq: Int32, kend: Int32,
             MASK: cutlass.Constexpr, WINDOW: cutlass.Constexpr):
    C = _v32f_av_cfg(WINDOW)
    s = g % C.NS
    _px_mbar_wait(full + s * 8, (g // C.NS) & 1)
    _v32f_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
    _v32f_av_transpose(vbase + s * (_v32f_av_TK * _v32f_av_ROWB), vt_head + (g & 1) * (_v32f_av_VTR * _v32f_av_TK), h, w, lane)
    _v32f_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _v32f_av_VTB * h + ((g - 1) & 1))
    warpgroup.wait_group(1)
    if lane == 0:  # QK(g) read K(g); this warp's V(g) transpose is done
        _px_mbar_arrive(empty + s * 8)
    if const_expr(MASK):
        if _v32f_av_need_mask(kt, seq, kend, WINDOW) != 0:
            _v32f_av_mask(acc_S, kt, t, w, seq, kend, WINDOW)
    _v32f_av_softmax(acc_S, mrun, alpha, c)
    warpgroup.wait_group(0)
    _v32f_av_fence_proxy_async()  # V^T(g) stores ordered before the publishing barrier
    _px_bar_sync(bar, Int32(128))
    if _v32f_av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
        _v32f_av_rescale(acc_O, alpha)
    _v32f_av_p_to_a(acc_S, tOrP)


@cute.jit
def _v32f_av_tiles(tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, acc_S: cute.Tensor, acc_O: cute.Tensor,
              tOrP: cute.Tensor, tSrQ: cute.Tensor, tSrK: cute.Tensor, tOrVt: cute.Tensor, mrun: cute.Tensor,
              alpha: cute.Tensor, c: Float32, vbase: Int32, vt_head: Int32, full: Int32, empty: Int32, bar: Int32,
              h: Int32, w: Int32, lane: Int32, t: Int32, gi0: Int32, ntiles: Int32, kt0: Int32, seq: Int32,
              kend: Int32, dyn: Int32, dk: Int32, WINDOW: cutlass.Constexpr):
    # V^T of tile g goes to buffer VTB h + (g & 1); bar after tile g's PV wait publishes it to PV(g)
    # and frees buffer g - 1 for tile g + 1.
    C = _v32f_av_cfg(WINDOW)
    s0 = gi0 % C.NS
    _px_mbar_wait(full + s0 * 8, (gi0 // C.NS) & 1)
    _v32f_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s0)
    _v32f_av_transpose(vbase + s0 * (_v32f_av_TK * _v32f_av_ROWB), vt_head + (gi0 & 1) * (_v32f_av_VTR * _v32f_av_TK), h, w, lane)
    _v32f_av_fence_proxy_async()
    warpgroup.wait_group(0)
    if lane == 0:
        _px_mbar_arrive(empty + s0 * 8)
    if _v32f_av_need_mask(kt0, seq, kend, WINDOW) != 0:
        _v32f_av_mask(acc_S, kt0, t, w, seq, kend, WINDOW)
    _v32f_av_softmax(acc_S, mrun, alpha, c)
    _px_bar_sync(bar, Int32(128))
    _v32f_av_p_to_a(acc_S, tOrP)
    kt = kt0
    # Tile j of the segment needs no mask while kt0 + TK (j + 1) <= seq + 1: those run with no mask code.
    nomask = cutlass.min(cutlass.max((cutlass.max(seq + 1 - _v32f_av_TK - kt0, Int32(-_v32f_av_TK)) + _v32f_av_TK)
                                     // _v32f_av_TK - 1, Int32(0)), ntiles - 1)
    for g in cutlass.range(gi0 + 1, gi0 + 1 + nomask, unroll=1):
        kt = kt + _v32f_av_TK
        _v32f_av_step(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase,
                      vt_head, full, empty, bar, h, w, lane, t, g, kt, seq, kend, False, WINDOW)
    for g in cutlass.range(gi0 + 1 + nomask, gi0 + ntiles, unroll=1):
        kt = kt + _v32f_av_TK
        _v32f_av_step(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase,
                      vt_head, full, empty, bar, h, w, lane, t, g, kt, seq, kend, True, WINDOW)
    gl = gi0 + ntiles - 1
    if dyn != 0:
        g = gi0 + ntiles
        _px_mbar_wait(full + (g % C.NS) * 8, (g // C.NS) & 1)
        kt = _px_lds32(dk + (g & (C.RB - 1)) * 4)
        while kt >= 0:
            s = g % C.NS
            _v32f_av_qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
            _v32f_av_transpose(vbase + s * (_v32f_av_TK * _v32f_av_ROWB), vt_head + (g & 1) * (_v32f_av_VTR * _v32f_av_TK), h, w, lane)
            _v32f_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _v32f_av_VTB * h + ((g - 1) & 1))
            warpgroup.wait_group(1)
            if lane == 0:
                _px_mbar_arrive(empty + s * 8)
            if _v32f_av_need_mask(kt, seq, kend, WINDOW) != 0:
                _v32f_av_mask(acc_S, kt, t, w, seq, kend, WINDOW)
            _v32f_av_softmax(acc_S, mrun, alpha, c)
            warpgroup.wait_group(0)
            _v32f_av_fence_proxy_async()
            _px_bar_sync(bar, Int32(128))
            if _v32f_av_any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
                _v32f_av_rescale(acc_O, alpha)
            _v32f_av_p_to_a(acc_S, tOrP)
            g = g + 1
            _px_mbar_wait(full + (g % C.NS) * 8, (g // C.NS) & 1)
            kt = _px_lds32(dk + (g & (C.RB - 1)) * 4)
        gl = g - 1
    _v32f_av_pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _v32f_av_VTB * h + (gl & 1))
    warpgroup.wait_group(0)


@cute.jit
def _v32f_av_store(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, acc_O: cute.Tensor, mrun: cute.Tensor, b: Int32,
              kvh: Int32, slot: Int32, w: Int32, g: Int32, t: Int32, HKV: cutlass.Constexpr,
              SPLITS: cutlass.Constexpr):
    row0 = ((b * HKV + kvh) * SPLITS + slot) * _v32f_av_M + 16 * w + g
    sc = Float32(_v32f_av_P_SCALE)
    for v1 in cutlass.range_constexpr(2):
        row = row0 + 8 * v1
        dst = mO.iterator.toint() + Int64(row) * (_v32f_av_D * 4) + t * 16
        for cp in cutlass.range_constexpr(4):
            e = 2 * v1 + 8 * cp
            _v32f_av_stg_v4_f32(dst + cp * 64, acc_O[e] * sc, acc_O[e + 4] * sc, acc_O[e + 1] * sc, acc_O[e + 5] * sc)
        if t == 0:
            _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, mrun[v1])
            _px_stg_f32(mL.iterator.toint() + Int64(row) * 4, acc_O[2 * v1 + 32] * sc)


@cute.jit
def _v32f_av_fill_empty(mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, b: Int32, pair: Int32, slot: Int32, tid: Int32,
                   HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    # m = -inf only: the combine selects zero for a dead slot's O and l (W15's es on ad).
    row0 = ((b * HKV + pair * 2) * SPLITS + slot) * _v32f_av_M
    for k in cutlass.range_constexpr(2 * _v32f_av_M // 32):
        t = tid + 32 * k
        row = row0 + (t >> 6) * (SPLITS * _v32f_av_M) + (t & (_v32f_av_M - 1))
        _px_stg_f32(mM.iterator.toint() + Int64(row) * 4, Float32(_v32f_av_NEG_INF))


# Between segments the state lives in the warp's SEGW words at seg; all lanes write the same values.
@cute.jit
def _v32f_av_consumer(mQ: cute.Tensor, mLen: cute.Tensor, mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor,
                 mL: cute.Tensor, scale_log2: Float32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
                 sK: cute.Tensor, sVt: cute.Tensor, sQ: cute.Tensor, vbase: Int32, vtbase: Int32, full: Int32,
                 empty: Int32, rec: Int32, seg: Int32, dk: Int32, tid: Int32, h: Int32, v: Int32, pair: Int32,
                 WINDOW: cutlass.Constexpr, HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr):
    tw = tid - 128 * (h + 1)
    kvh = pair * 2 + h
    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    tSrK = thr_qk.make_fragment_B(thr_qk.partition_B(sK))
    tSrQ = thr_qk.make_fragment_A(thr_qk.partition_A(sQ))
    tOrVt = thr_pv.make_fragment_B(thr_pv.partition_B(sVt))
    tOrP = thr_pv.make_fragment_A(thr_pv.partition_shape_A((_v32f_av_M, _v32f_av_TK)))
    acc_S = cute.make_rmem_tensor(thr_qk.partition_shape_C((_v32f_av_M, _v32f_av_TK)), Float32)
    acc_O = cute.make_rmem_tensor(thr_pv.partition_shape_C((_v32f_av_M, _v32f_av_VTR)), Float32)
    mrun = cute.make_rmem_tensor((2,), Float32)
    alpha = cute.make_rmem_tensor((2,), Float32)
    c = scale_log2 * _px_ldg_cg_f32(mKs.iterator.toint())
    cute.arch.griddepcontrol_wait()  # qf comes from prep
    bar = Int32(2) + 2 * v + h
    qbase = sQ.iterator.toint() + h * (_v32f_av_M * _v32f_av_D)
    vt_head = vtbase + h * (_v32f_av_VTB * _v32f_av_VTR * _v32f_av_TK)
    _px_sts32(seg, _px_lds32(rec))
    _px_sts32(seg + 4, Int32(0))
    _px_sts32(seg + 8, _px_lds32(rec + 4))
    _px_sts32(seg + 12, _px_lds32(rec + 20))
    while _px_lds32(seg + 4) < _px_lds32(rec + 16):
        b = _px_lds32(seg)
        gi = _px_lds32(seg + 4)
        kt = _px_lds32(seg + 8)
        n = _px_lds32(rec + 8)
        kend = _px_lds32(rec + 12)
        nt = _px_lds32(rec + 16)
        if const_expr(WINDOW == 0):
            n = _v32f_av_ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)
            kend = n
            sb = _v32f_av_static_bound(n, _px_lds32(rec + 44))
            nt = cutlass.min(nt - gi, (sb + _v32f_av_TK - 1) // _v32f_av_TK - kt // _v32f_av_TK)
        _px_sts32(seg + 4, gi + nt)
        twq = _v32f_av_tid() & 127
        # The previous segment's last QK (Q's last reader) has completed.
        for u in cutlass.range_constexpr(_v32f_av_M * _v32f_av_D // 8 // 128):
            i = u * 128 + twq
            r = i >> 3
            cq = i & 7
            src = mQ.iterator.toint() + ((Int64(b * _v32f_av_L + (r >> 3)) * HQ + kvh * _v32f_av_G + (r & 7)) * _v32f_av_D
                                         + 8 * cq) * 2
            x0, x1, x2, x3 = _v32f_av_ldg_cg_v4(src)
            _v32f_av_sts64(qbase + r * _v32f_av_D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8,
                      _v32f_av_f16x4_e4m3x4(x0, x1), _v32f_av_f16x4_e4m3x4(x2, x3))
        _v32f_av_fence_proxy_async()
        _px_bar_sync(bar, Int32(128))
        for i in cutlass.range_constexpr(cute.size(acc_O)):
            acc_O[i] = Float32(0.0)
        for v1 in cutlass.range_constexpr(2):
            mrun[v1] = Float32(_v32f_av_NEG_INF)
        twt = _v32f_av_tid() & 127
        dyn = _px_lds32(rec + 24) * Int32(gi + nt >= _px_lds32(rec + 16))
        _v32f_av_tiles(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase, vt_head,
                  full, empty, bar, h, twt >> 5, twt & 31, twt & 3, gi, nt, kt, n - _v32f_av_L, kend, dyn, dk, WINDOW)
        b = _px_lds32(seg)
        tws = _v32f_av_tid() & 127
        _v32f_av_store(mO, mM, mL, acc_O, mrun, b, kvh, _px_lds32(seg + 12), tws >> 5, (tws >> 2) & 7, tws & 3, HKV,
                  SPLITS)
        _px_sts32(seg, b + 1)
        _px_sts32(seg + 8, Int32(0))
        _px_sts32(seg + 12, Int32(0))


# W = max(ceil(static / CTAS), ceil(max request static / (SPLITS - 1))): a request spans <= SPLITS.
@cute.jit
def _v32f_av_schedule(mLen: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, cta0: Int32, tid: Int32,
                 pair: Int32, CTAS: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr,
                 NV: cutlass.Constexpr):
    B = mLen.shape[0]
    base = mLen.iterator.toint()
    lane = tid & 31
    rounds = (B + 31) // 32
    ln0 = _v32f_av_ldg_cg_i32(base + Int64(cutlass.min(lane, B - 1)) * 4)
    total, tmax, tmin = Int32(0), Int32(0), Int32(1 << 30)
    for r in cutlass.range(rounds, unroll=1):
        i = r * 32 + lane
        ln = ln0
        if r > 0:
            ln = _v32f_av_ldg_cg_i32(base + Int64(cutlass.min(i, B - 1)) * 4)
        tl = (ln + _v32f_av_TK - 1) // _v32f_av_TK * Int32(i < B)
        tm = tl
        tn = tl + Int32(1 << 30) * Int32(i >= B)
        for d in cutlass.range_constexpr(5):
            tl = tl + _px_shfl_xor(tl, Int32(1 << d))
            tm = cutlass.max(tm, _px_shfl_xor(tm, Int32(1 << d)))
            tn = cutlass.min(tn, _px_shfl_xor(tn, Int32(1 << d)))
        total = total + tl
        tmax = cutlass.max(tmax, tm)
        tmin = cutlass.min(tmin, tn)
    den = max(SPLITS - 1, 1)
    W0 = cutlass.max((total + CTAS - 1) // CTAS, (tmax + den - 1) // den)
    # One D for all, only if the shortest keeps W0 static tiles: W <= W0, so a share ends in each request.
    D = Int32(_v32f_av_DYN_PER * CTAS) // B
    D = D * Int32(B <= _v32f_av_CLAIM_CAP) * Int32(tmin - D >= W0)
    W = cutlass.max((total - B * D + CTAS - 1) // CTAS, (tmax - D + den - 1) // den)
    stot = total - B * D
    g0a = cta0 * W
    g0b = g0a + W
    nta = cutlass.max(cutlass.min(g0a + W, stot) - g0a, Int32(0))
    ntb = cutlass.max(cutlass.min(g0b + W, stot) - g0b, Int32(0))
    ea = g0a + nta - 1
    eb = g0b + ntb - 1
    b0a, f0a, na, b0b, f0b, nb, run = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    bla, dla, kla, cla, nla = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    blb, dlb, klb, clb, nlb = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    for r in cutlass.range(rounds, unroll=1):
        i = r * 32 + lane
        ln = ln0
        if r > 0:
            ln = _v32f_av_ldg_cg_i32(base + Int64(cutlass.min(i, B - 1)) * 4)
        tl = (ln + _v32f_av_TK - 1) // _v32f_av_TK * Int32(i < B)
        dl = D * Int32(i < B)
        st = tl - dl
        incl = st
        for d in cutlass.range_constexpr(5):
            incl = incl + _px_shfl_up(incl, Int32(1 << d)) * Int32(lane >= (1 << d))
        incl = incl + run
        excl = incl - st
        # Only warp 0 finds requests (thread 0 writes the record); all warps scan: the fills take all threads.
        if tid < 32:
            ncl = incl // W - excl // W + Int32(incl == stot) * Int32(stot % W != 0)
            ha = _px_ballot(Int32(i < B) & Int32(excl <= g0a) & Int32(g0a < incl))
            if ha != 0:
                src = _px_popc((ha & (Int32(0) - ha)) - 1)
                b0a = r * 32 + src
                f0a = _px_shfl_idx(excl, src)
                na = _px_shfl_idx(ln, src)
            if const_expr(NV == 2):
                hb = _px_ballot(Int32(i < B) & Int32(excl <= g0b) & Int32(g0b < incl))
                if hb != 0:
                    src = _px_popc((hb & (Int32(0) - hb)) - 1)
                    b0b = r * 32 + src
                    f0b = _px_shfl_idx(excl, src)
                    nb = _px_shfl_idx(ln, src)
            la = _px_ballot(Int32(i < B) & Int32(nta > 0) & Int32(excl <= ea) & Int32(ea < incl))
            if la != 0:
                src = _px_popc((la & (Int32(0) - la)) - 1)
                bla = r * 32 + src
                dla = _px_shfl_idx(dl, src)
                kla = _px_shfl_idx(st, src) * _v32f_av_TK
                cla = _px_shfl_idx(ncl, src)
                nla = _px_shfl_idx(ln, src)
            if const_expr(NV == 2):
                lb = _px_ballot(Int32(i < B) & Int32(ntb > 0) & Int32(excl <= eb) & Int32(eb < incl))
                if lb != 0:
                    src = _px_popc((lb & (Int32(0) - lb)) - 1)
                    blb = r * 32 + src
                    dlb = _px_shfl_idx(dl, src)
                    klb = _px_shfl_idx(st, src) * _v32f_av_TK
                    clb = _px_shfl_idx(ncl, src)
                    nlb = _px_shfl_idx(ln, src)
        # Slot s > plast of request i is empty; virtual CTA (i SPLITS + s) % CTAS fills it.
        plast = (incl - 1) // W - excl // W
        for v in cutlass.range_constexpr(NV):
            sl = (cta0 + v - (i * SPLITS) % CTAS + CTAS) % CTAS
            fill = _px_ballot(Int32(i < B) & Int32(sl < SPLITS) & Int32(sl > plast))
            while fill != 0:
                src = _px_popc((fill & (Int32(0) - fill)) - 1)
                _v32f_av_fill_empty(mO, mM, mL, r * 32 + src, pair, _px_shfl_idx(sl, src), tid, HKV, SPLITS)
                fill = fill & (fill - 1)
        run = _px_shfl_idx(incl, Int32(31))
    return ((b0a, g0a - f0a, nta, cta0 - f0a // W, na, dla, kla, cla, bla, nla, D),
            (b0b, g0b - f0b, ntb, cta0 + 1 - f0b // W, nb, dlb, klb, clb, blb, nlb, D))


# full mbarriers take 128 producer arrivals; empty ones 8, lane 0 of each consumer warp.
@cute.kernel
def _v32f_av_kernel(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mClaim: cute.Tensor,
               scale_log2: Float32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
               sK_layout: cute.ComposedLayout, sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout,
               WINDOW: cutlass.Constexpr, P: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    assert WINDOW == 0, "the balanced family serves full layers"
    C = _v32f_av_cfg(WINDOW)
    KS = C.NS * _v32f_av_TK * _v32f_av_ROWB
    VTS = 2 * _v32f_av_VTB * _v32f_av_VTR * _v32f_av_TK
    QS = 2 * _v32f_av_M * _v32f_av_D
    BS = 2 * C.NS * 8
    tid, _, _ = cute.arch.thread_idx()
    cta, _, pair = cute.arch.block_idx()
    cute.arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=_v32f_av_VC * KS, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=_v32f_av_VC * KS, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=_v32f_av_VC * VTS, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=_v32f_av_VC * QS, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=_v32f_av_VC * C.RB * _v32f_av_TK, byte_alignment=16).toint()
    bars = smem.allocate_array(cutlass.Int64, num_elems=_v32f_av_VC * 2 * C.NS, byte_alignment=8).toint()
    rec = smem.allocate_array(Int32, num_elems=_v32f_av_VC * _v32f_av_REC, byte_alignment=16).toint()
    segs = smem.allocate_array(Int32, num_elems=_v32f_av_VC * 8 * _v32f_av_SEGW, byte_alignment=16).toint()
    dks = smem.allocate_array(Int32, num_elems=_v32f_av_VC * C.RB, byte_alignment=16).toint()
    vtbase = vt_ptr.toint()
    # Warps 0 and 1 compute one virtual CTA's schedule each; warps 2-5 set up the barriers and V^T ones meanwhile.
    if tid < 32 * _v32f_av_VC:
        w = cute.arch.make_warp_uniform(tid // 32)
        shares = _v32f_av_schedule(mLen, mO, mM, mL, cta * _v32f_av_VC + w, tid & 31, pair, _v32f_av_SM * C.OCC // (HKV // 2), HKV,
                         SPLITS, 1)
        for v in cutlass.range_constexpr(1):
            b, t0, nt, slot, n, dl, kl, cl, bl, nl, dpool = shares[v]
            # Roles read the record from smem after setmaxnreg: no schedule value stays live across it.
            if tid & 31 == 0:
                r = rec + w * (_v32f_av_REC * 4)
                _px_sts32(r, b)
                _px_sts32(r + 4, t0 * _v32f_av_TK)
                _px_sts32(r + 8, n)
                _px_sts32(r + 12, _v32f_av_static_bound(n, dpool))
                _px_sts32(r + 16, nt)
                _px_sts32(r + 20, slot)
                _px_sts32(r + 24, dl)
                _px_sts32(r + 28, kl)
                _px_sts32(r + 32, cl)
                _px_sts32(r + 36, bl)
                _px_sts32(r + 40, nl)
                _px_sts32(r + 44, dpool)
    else:
        if tid == 64:
            for s in cutlass.range_constexpr(_v32f_av_VC * C.NS):
                _px_mbar_init(bars + (s // C.NS) * BS + (s % C.NS) * 8, Int32(128))
                _px_mbar_init(bars + (s // C.NS) * BS + (C.NS + s % C.NS) * 8, Int32(8))
            _v32f_av_fence_mbar_init()
        if tid < 192:  # rows 64-71 = 1: PV columns 64-71 are row sums
            per = 8 * _v32f_av_TK // 16
            nb = 2 * _v32f_av_VTB * _v32f_av_VC
            for k in cutlass.range_constexpr(-(-nb * per // 128)):
                i = k * 128 + tid - 64
                if i < nb * per:
                    _v32f_av_sts128(vtbase + (i // per) * (_v32f_av_VTR * _v32f_av_TK) + 64 * _v32f_av_TK + (i % per) * 16,
                               Int32(_v32f_av_ONES))
            _v32f_av_fence_proxy_async()
    cute.arch.sync_threads()
    ntiles = _px_lds32(rec + 16) + _px_lds32(rec + _v32f_av_REC * 4 + 16)
    if ntiles > 0:
        wg = cute.arch.make_warp_uniform(tid // 128)
        if wg < _v32f_av_VC:
            cute.arch.setmaxregister_decrease(_v32f_av_BPREG)
            r = rec + wg * (_v32f_av_REC * 4)
            _v32f_av_producer(mK, mV, mPT, mLen, mClaim, ring + wg * (C.RB * _v32f_av_TK * 4), k_ptr.toint() + wg * KS,
                         v_ptr.toint() + wg * KS, bars + wg * BS, bars + wg * BS + C.NS * 8, dks + wg * (C.RB * 4),
                         tid - 128 * wg, pair, _px_lds32(r), _px_lds32(r + 4), _px_lds32(r + 12), _px_lds32(r + 16),
                         _px_lds32(r + 24), _px_lds32(r + 28), _px_lds32(r + 32), _px_lds32(r + 36),
                         _px_lds32(r + 40), _px_lds32(r + 44), Int32(6) + wg, HKV, P, WINDOW)
        else:
            cute.arch.setmaxregister_increase(_v32f_av_BCREG)
            v = (wg - _v32f_av_VC) >> 1
            sK = cute.make_tensor(cute.recast_ptr(k_ptr + cute.assume(v * KS, divby=1024), sK_layout.inner,
                                                  dtype=_v32f_av_FP8), sK_layout.outer)
            sVt = cute.make_tensor(cute.recast_ptr(vt_ptr + cute.assume(v * VTS, divby=1024), sVt_layout.inner,
                                                   dtype=_v32f_av_FP8), sVt_layout.outer)
            sQ = cute.make_tensor(cute.recast_ptr(q_ptr + cute.assume(v * QS, divby=1024), sQ_layout.inner,
                                                  dtype=_v32f_av_FP8), sQ_layout.outer)
            seg = segs + (cute.arch.make_warp_uniform(tid // 32) - 4 * _v32f_av_VC) * (_v32f_av_SEGW * 4)
            _v32f_av_consumer(mQ, mLen, mKs, mO, mM, mL, scale_log2, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ,
                         v_ptr.toint() + v * KS, vtbase + v * VTS, bars + v * BS, bars + v * BS + C.NS * 8,
                         rec + v * (_v32f_av_REC * 4), seg, dks + v * (C.RB * 4), tid - 128 * (_v32f_av_VC - 1 + 2 * v),
                         (wg - _v32f_av_VC) & 1, v, pair, WINDOW, HQ, HKV, SPLITS)


@cute.jit
def _v32f_av_launch(mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor,
               mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, mClaim: cute.Tensor,
               scale_log2: Float32, stream, WINDOW: cutlass.Constexpr, P: cutlass.Constexpr, HQ: cutlass.Constexpr,
               HKV: cutlass.Constexpr, SPLITS: cutlass.Constexpr, CHUNK: cutlass.Constexpr):
    C = _v32f_av_cfg(WINDOW)
    K = cute.nvgpu.OperandMajorMode.K
    rmem = warpgroup.OperandSource.RMEM
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_v32f_av_FP8, _v32f_av_FP8, K, K, Float32, (1, 1, 1), (_v32f_av_M, _v32f_av_TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(_v32f_av_FP8, _v32f_av_FP8, K, K, Float32, (1, 1, 1), (_v32f_av_M, _v32f_av_VTR),
                                                     a_source=rmem)
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _v32f_av_FP8),
                                   (_v32f_av_TK, _v32f_av_ROWB, C.NS), (0, 1, 2))
    vt_kind = kinds.K_SW64
    sVt_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(vt_kind, _v32f_av_FP8),
                                    (_v32f_av_VTR, _v32f_av_TK, 2 * _v32f_av_VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _v32f_av_FP8), (_v32f_av_M, _v32f_av_D, 2),
                                   (0, 1, 2))
    _v32f_av_kernel(mQ, mK, mV, mPT, mLen, mKs, mO, mM, mL, mClaim, scale_log2, tiled_mma_qk, tiled_mma_pv, sK_layout,
               sVt_layout, sQ_layout, WINDOW, P, HQ, HKV, SPLITS, CHUNK).launch(
        grid=(_v32f_av_SM * C.OCC // (HKV // 2) // _v32f_av_VC, 1, HKV // 2), block=(_v32f_av_BTHREADS, 1, 1),
        smem=_v32f_av_smem_bytes(C), stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)


def _v32f_av_fake(dtype, shape, stride):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=16)


# One counter per request, zeroed once at creation; every call leaves them zero (_v32f_av_claim).
def _v32f_av_claims():
    global _v32f_av_CLAIMS
    if _v32f_av_CLAIMS is None:
        _v32f_av_CLAIMS = torch.zeros(_v32f_av_CLAIM_CAP, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
    return _v32f_av_CLAIMS


def _v32f_av_get(WINDOW, P, HQ, HKV, SPLITS, CHUNK):
    key = (WINDOW, P, HQ, HKV, SPLITS, CHUNK)
    fn = _v32f_av_compiled.get(key)
    if fn is None:
        assert HQ == _v32f_av_G * HKV and HKV % 2 == 0 and CHUNK % _v32f_av_TK == 0, key
        C = _v32f_av_cfg(WINDOW)
        wave = not _v32f_av_balanced(WINDOW, SPLITS, CHUNK)
        smem = (_v32f_av_smem_bytes)(C)
        assert (1) * (smem + 2048) <= 228 * 1024, (key, "smem breaks the stated occupancy")
        assert wave or _v32f_av_SM * C.OCC // (HKV // 2) % _v32f_av_VC == 0, (key, "virtual CTAs per pair")
        assert wave or HKV == 2, (key, "the balanced family's claim counters serve one kv-head pair")
        M, D = _v32f_av_M, _v32f_av_D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        part = (batch, HKV, SPLITS, M, D)
        args = [_v32f_av_fake(Float16, (tokens, HQ, D), (HQ * D, D, 1)),
                _v32f_av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
                _v32f_av_fake(Uint8, (rows, HKV * D), (HKV * D, 1)),
                _v32f_av_fake(Int32, (batch, width), (width, 1)),
                _v32f_av_fake(Int32, (batch,), (1,)),
                _v32f_av_fake(Float32, (), ()),
                _v32f_av_fake(Float32, part, (HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
                _v32f_av_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1)),
                _v32f_av_fake(Float32, part[:4], (HKV * SPLITS * M, SPLITS * M, M, 1))]
        if not wave:
            args.append(_v32f_av_fake(Int32, (_v32f_av_CLAIM_CAP,), (1,)))
        fn = cute.compile(_v32f_av_launch, *args, Float32(0.0),
                          cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), WINDOW, P, HQ, HKV, SPLITS,
                          CHUNK, options="--enable-tvm-ffi --ptxas-options '-O1'")
        if not wave:
            fn = (lambda f: lambda *a: f(*a[:9], _v32f_av_claims(), a[9]))(fn)
        _v32f_av_compiled[key] = fn
    return fn


if torch.cuda.is_available():
    _v32f_av_claims()


_v32f_cb_D = 64
_v32f_cb_EPS = 1e-5
_v32f_cb_NEG_INF = float("-inf")
# 16 lifts ptxas's register cap from 64 to 128, so loads stay ahead of the reduction.
_v32f_cb_ONE_WARP_CTAS = 16


@dsl_user_op
def _v32f_cb_ldcg_v4(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64)],
                 "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", side_effects=True)
    return _px_unpack(st, Float32, 4)


@dsl_user_op
def _v32f_cb_ldcg_v4_if(addr: Int64, take: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 4), [_px_ir(addr, Int64), _px_ir(take, Int32)],
                 "{\n\t.reg .pred q;\n\tsetp.ne.b32 q, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                 "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@q ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}",
                 "=f,=f,=f,=f,l,r", side_effects=True)
    return _px_unpack(st, Float32, 4)


# Weak load: ptxas sinks ld.global.nc below griddepcontrol.wait.
@dsl_user_op
def _v32f_cb_ldg_early_v2(addr: Int64, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.i32()] * 2), [_px_ir(addr, Int64)],
                 "ld.global.L1::no_allocate.v2.b32 {$0, $1}, [$2];", "=r,=r,l", side_effects=True)
    return _px_unpack(st, Int32, 2)


@dsl_user_op
def _v32f_cb_rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "rcp.approx.ftz.f32 $0, $1;", "=f,f"))


@dsl_user_op
def _v32f_cb_bf16x2_f32(w: Int32, *, loc=None, ip=None):
    st = _px_asm(llvm.StructType.get_literal([T.f32()] * 2), [_px_ir(w, Int32)],
                 "{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, $2;\n\tcvt.f32.bf16 $0, a;\n\tcvt.f32.bf16 $1, b;\n\t}",
                 "=f,=f,r")
    return _px_unpack(st, Float32, 2)


@dsl_user_op
def _v32f_cb_round_bf16(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)],
                           "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}", "=f,f"))


@dsl_user_op
def _v32f_cb_ex2(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(x, Float32)], "ex2.approx.ftz.f32 $0, $1;", "=f,f"))


# SGLang norm-gate's instructions
@dsl_user_op
def _v32f_cb_sigmoid(g: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_px_asm(T.f32(), [_px_ir(g, Float32)],
                           "{\n\t.reg .f32 e;\n\tmul.f32 e, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, e;\n\t"
                           "add.f32 e, e, 0f3F800000;\n\tdiv.approx.f32 $0, 0f3F800000, e;\n\t}", "=f,f"))


def _v32f_cb_max_tree(vals):
    while len(vals) > 1:
        vals = [cute.arch.fmax(vals[i], vals[i + 1]) if i + 1 < len(vals) else vals[i] for i in range(0, len(vals), 2)]
    return vals[0]


# E: passes loaded before part_m is known.
def _v32f_cb_config(SPLITS):
    per_thread = 10
    SL = 1
    while SL < 32 and SL * per_thread < SPLITS:
        SL *= 2
    K = (SPLITS + SL - 1) // SL
    return SL, 1, K


@cute.kernel
def _v32f_cb_kernel(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    G = HQ // HKV
    M = L * G
    W = (2 * HQ + 2 * HKV) * _v32f_cb_D
    RPC = 4 * NW // SL
    K = (SPLITS + SL - 1) // SL
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grp = tidx >> 3
    dg = tidx & 7
    slot = grp % SL
    row = bidx * RPC + grp // SL
    hq = row % HQ
    t = row // HQ
    b = t // L
    r = (t % L) * G + hq % G
    kvh = hq // G

    gate = _px_addr(qkv) + (Int64(t) * W + (HQ + 2 * HKV) * _v32f_cb_D + hq * _v32f_cb_D + 4 * dg) * 2
    g01 = _v32f_cb_ldg_early_v2(gate)
    g23 = _v32f_cb_ldg_early_v2(gate + 64)
    vs = _px_ldg_f32(_px_addr(v_scale))
    cute.arch.griddepcontrol_wait()

    ml0 = ((b * HKV + kvh) * SPLITS + slot) * M + r
    m_base = _px_addr(part_m) + Int64(ml0) * 4
    l_base = _px_addr(part_l) + Int64(ml0) * 4
    o_base = _px_addr(part_o) + (Int64(ml0) * _v32f_cb_D + 4 * dg) * 4
    neg_inf = Float32(_v32f_cb_NEG_INF)
    ms, ls, os, steps = [], [], [], []
    for k in cutlass.range_constexpr(K):
        full = const_expr((k + 1) * SL <= SPLITS)
        in_range = slot + k * SL < SPLITS
        step = Int32(k * SL * M) if full else Int32(cutlass.select_(in_range, Int32(k * SL * M), Int32(0)))
        steps.append(step)
        mk = _px_ldg_cg_f32(m_base + step * 4)
        ms.append(mk if full else Float32(cutlass.select_(in_range, mk, neg_inf)))
        ls.append(_px_ldg_cg_f32(l_base + step * 4))
        if const_expr(k < E):
            os.append(list(_v32f_cb_ldcg_v4(o_base + step * (_v32f_cb_D * 4))) + list(_v32f_cb_ldcg_v4(o_base + step * (_v32f_cb_D * 4) + 128)))
    for k in cutlass.range_constexpr(E, K):
        take = Int32(cutlass.select_(ms[k] > neg_inf, Int32(1), Int32(0)))
        os.append(list(_v32f_cb_ldcg_v4_if(o_base + steps[k] * (_v32f_cb_D * 4), take))
                  + list(_v32f_cb_ldcg_v4_if(o_base + steps[k] * (_v32f_cb_D * 4) + 128, take)))

    mx = _v32f_cb_max_tree(ms)
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            mx = cute.arch.fmax(mx, _px_shfl_xor_f32(mx, Int32(off)))
    warp = tidx >> 5
    lane = tidx & 31

    acc = [Float32(0.0)] * 8
    lsum = Float32(0.0)
    zero = Float32(0.0)
    for k in cutlass.range_constexpr(K):
        live = ms[k] > neg_inf
        w = _v32f_cb_ex2(cute.arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + w * Float32(cutlass.select_(live, ls[k], zero))
        for i in cutlass.range_constexpr(8):
            acc[i] = acc[i] + w * Float32(cutlass.select_(live, os[k][i], zero))
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            lsum = lsum + _px_shfl_xor_f32(lsum, Int32(off))
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + _px_shfl_xor_f32(acc[i], Int32(off))

    inv = vs * _v32f_cb_rcp(lsum)  # lsum >= 1: the max split has l >= 1
    o = [_v32f_cb_round_bf16(acc[i] * inv) for i in range(8)]
    ss = o[0] * o[0]
    for i in cutlass.range_constexpr(1, 8):
        ss = cute.math.fma(o[i], o[i], ss)
    for off in (4, 2, 1):
        ss = ss + _px_shfl_xor_f32(ss, Int32(off))
    rstd = _px_rsqrt(cute.math.fma(ss, 1.0 / _v32f_cb_D, _v32f_cb_EPS))
    g = list(_v32f_cb_bf16x2_f32(g01[0])) + list(_v32f_cb_bf16x2_f32(g01[1])) + list(_v32f_cb_bf16x2_f32(g23[0])) \
        + list(_v32f_cb_bf16x2_f32(g23[1]))
    y = [(o[i] * rstd) * _v32f_cb_sigmoid(g[i]) for i in range(8)]
    stores = slot == 0
    if stores:
        dst = _px_addr(out) + (Int64(row) * _v32f_cb_D + 4 * dg) * 2
        _px_stg_v2(dst, _px_pack_bf16x2(y[0], y[1]), _px_pack_bf16x2(y[2], y[3]))
        _px_stg_v2(dst + 64, _px_pack_bf16x2(y[4], y[5]), _px_pack_bf16x2(y[6], y[7]))


@cute.jit
def _v32f_cb_launch(part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, qkv: cute.Tensor,
               v_scale: cute.Tensor, out: cute.Tensor, stream, SPLITS: cutlass.Constexpr, L: cutlass.Constexpr,
               HQ: cutlass.Constexpr, HKV: cutlass.Constexpr, SL: cutlass.Constexpr, NW: cutlass.Constexpr,
               E: cutlass.Constexpr):
    rpc = 4 * NW // SL
    smem = 0
    bound = dict(min_blocks_per_mp=_v32f_cb_ONE_WARP_CTAS, preferred_smem_carveout=100)
    _v32f_cb_kernel(part_o, part_m, part_l, qkv, v_scale, out, SPLITS, L, HQ, HKV, SL, NW, E).launch(
        grid=(out.shape[0] * (L * HQ // rpc), 1, 1), block=(32 * NW, 1, 1), smem=smem, stream=stream, use_pdl=True,
        **bound)


_v32f_cb_compiled = {}


def _v32f_cb_get(SPLITS, L, HQ, HKV, cfg=None):
    SL, NW, E = cfg or _v32f_cb_config(SPLITS)
    assert SL & (SL - 1) == 0 and (SL <= 4 or SL == 4 * NW) and (4 * NW // SL) <= HQ and HQ % (4 * NW // SL) == 0, \
        (SL, NW, HQ)
    key = (SPLITS, L, HQ, HKV, SL, NW, E)
    if key not in _v32f_cb_compiled:
        G = HQ // HKV
        B = cute.sym_int()
        po = cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G, _v32f_cb_D),
                                           stride=(HKV * SPLITS * L * G * _v32f_cb_D, SPLITS * L * G * _v32f_cb_D,
                                                   L * G * _v32f_cb_D, _v32f_cb_D, 1), assumed_align=16)
        ml = [cute.runtime.make_fake_tensor(Float32, (B, HKV, SPLITS, L * G),
                                            stride=(HKV * SPLITS * L * G, SPLITS * L * G, L * G, 1), assumed_align=16)
              for _ in range(2)]
        width = (2 * HQ + 2 * HKV) * _v32f_cb_D
        qkv = cute.runtime.make_fake_tensor(BFloat16, (cute.sym_int(), width), stride=(width, 1), assumed_align=16)
        vs = cute.runtime.make_fake_tensor(Float32, (), stride=(), assumed_align=4)
        out = cute.runtime.make_fake_tensor(BFloat16, (B, L, HQ * _v32f_cb_D), stride=(L * HQ * _v32f_cb_D, HQ * _v32f_cb_D, 1),
                                            assumed_align=16)
        _v32f_cb_compiled[key] = cute.compile(_v32f_cb_launch, po, ml[0], ml[1], qkv, vs, out,
                                         cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                                         SPLITS, L, HQ, HKV, SL, NW, E, options="--enable-tvm-ffi")
    return _v32f_cb_compiled[key]


_v32f_ce_FULL_TOPS = (1, 8, 24, 64)


# SPLITS sized at a bucket's lowest batch; narrow buckets keep unused splits few.
_v32f_ce_DECODE_FULL_TOPS = (1, 3, 7, 11, 15, 23, 31, 47, 63, 95, 127)


def _v32f_ce_tops(sliding, q_len):
    return _v32f_ce_DECODE_FULL_TOPS if q_len == 1 else _v32f_ce_FULL_TOPS


def _v32f_ce_bucket_low(batch, sliding, q_len):
    lo = 1
    for top in _v32f_ce_tops(sliding, q_len):
        if batch <= top:
            return lo
        lo = top + 1
    return lo


_v32f_ce_HEADS = (16, 2, 64)
_v32f_ce_LOG2E = math.log2(math.e)


def _v32f_ce_chain(L, window, splits, chunk, attend, covers):
    hq, hkv, d = _v32f_ce_HEADS
    prep = _v32f_pp_get(hq, hkv, 0)
    combine = _v32f_cb_get(splits, L, hq, hkv)

    def plan(data):
        cfg = data["config"]
        span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
        if ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) != _v32f_ce_HEADS or cfg["page_size"] != 1
                or cfg["window"] != window or bool(cfg["rope_theta"]) != bool(window) or not covers(span)):
            return _fb_attention(data)
        batch = cfg["batch"]
        tokens = batch * L
        qkv = data["qkv"].contiguous().view(tokens, -1)
        k_cache = data["k_cache"].view(torch.uint8).view(-1, hkv * d)
        v_cache = data["v_cache"].view(torch.uint8).view(-1, hkv * d)
        qf = torch.empty((tokens, hq, d), dtype=torch.float16, device=qkv.device)
        prep(qkv, data["positions"], data["cache_loc"], data["k_scale"].view(1), data["v_scale"].view(1), k_cache,
             v_cache, qf, data["cache_seqlens"], float(cfg["rope_theta"]))
        part_o = torch.empty((batch, hkv, splits, L * hq // hkv, d), dtype=torch.float32, device=qkv.device)
        part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        attend(qf, k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"], part_o, part_m,
               part_l, cfg["sm_scale"] * cfg["qk_scale_factor"] * _v32f_ce_LOG2E)
        out = torch.empty((batch, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
        combine(part_o, part_m, part_l, qkv, data["v_scale"], out)
        return out

    return plan


def _v32f_ce_av(L, window, cfg, width):
    assert L == 8, "attn_verify serves verify blocks only"
    hq, hkv, _ = _v32f_ce_HEADS

    def chain(batch):
        splits, chunk, _ = _v32f_av_launch_config(dict(cfg, batch=batch), width)
        return _v32f_ce_chain(L, window, splits, chunk, _v32f_av_get(window, 1, hq, hkv, splits, chunk),
                         lambda span: splits * chunk >= span)

    top = cfg["batch"]
    low = _v32f_ce_bucket_low(top, False, L)
    sizes = sorted({low, top} | {1 << k for k in range(low.bit_length(), top.bit_length())})
    sized = [(b, chain(b)) for b in sizes]

    def plan(data):
        batch = data["config"]["batch"]
        return [p for b, p in sized if b <= batch or b == sizes[0]][-1](data)

    return plan


_v32f_ROW = (8, 0, 32, 86008)


def _v32f_build():
    q_len, window, batch, width = _v32f_ROW
    hq, hkv, d = _v32f_ce_HEADS
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
    return _v32f_ce_av(q_len, window, cfg, width)


_v32f_PLAN = _v32f_build()

# ==== module cells (f28fb97d225b) ====

# prefix: _ce_
# v19's cells.py with the 12 scored rows on their cell modules, comments stripped; documented original: work/v19src/cells.py

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class _ce_Key:
    q_len: int
    sliding: bool
    heads: tuple
    page: int
    batch: str
    capacity: str


_ce_FULL_TOPS = (1, 8, 24, 64)
_ce_SLIDING_TOPS = (1, 8, 16, 24, 33, 48, 64)
_ce_DECODE_FULL_TOPS = (1, 3, 7, 11, 15, 23, 31, 47, 63, 95, 127)


def _ce_tops(sliding, q_len):
    return _ce_SLIDING_TOPS if sliding else (_ce_DECODE_FULL_TOPS if q_len == 1 else _ce_FULL_TOPS)


def _ce_batch_bucket(batch, sliding, q_len):
    lo = 1
    for top in _ce_tops(sliding, q_len):
        if batch <= top:
            return str(top) if lo == top else f"{lo}-{top}"
        lo = top + 1
    return f"{lo}+"


def _ce_bucket_low(batch, sliding, q_len):
    lo = 1
    for top in _ce_tops(sliding, q_len):
        if batch <= top:
            return lo
        lo = top + 1
    return lo


def _ce_capacity_bucket(keys):
    if keys <= 32768:
        return "<=32K"
    if keys <= 163840:
        return "32K-160K"
    return ">160K"


def _ce_key_of(cfg, width):
    sliding = cfg["window"] > 0
    capacity = "-" if sliding or cfg["q_len"] == 1 else _ce_capacity_bucket(width * cfg["page_size"])
    return _ce_Key(cfg["q_len"], sliding, (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]),
                   cfg["page_size"], _ce_batch_bucket(cfg["batch"], sliding, cfg["q_len"]), capacity)


def _ce_key(data):
    return _ce_key_of(data["config"], data["page_table"].shape[1])


_ce_HEADS = (16, 2, 64)
_ce_LOG2E = math.log2(math.e)


def _ce_chain(L, window, splits, chunk, attend, covers, heads=_ce_HEADS, page=1, miss=None):
    hq, hkv, d = heads
    prep = _pp_get(hq, hkv, 1 if window else 0)
    combine = _cb_get(splits, L, hq, hkv)

    def plan(data):
        cfg = data["config"]
        span = window + L - 1 if window else data["page_table"].shape[1] * cfg["page_size"]
        if ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) != heads or cfg["page_size"] != page
                or cfg["window"] != window or bool(cfg["rope_theta"]) != bool(window) or not covers(span)):
            return (miss or _fb_attention)(data)
        batch = cfg["batch"]
        tokens = batch * L
        qkv = data["qkv"].contiguous().view(tokens, -1)
        k_cache = data["k_cache"].view(torch.uint8).view(-1, hkv * d)
        v_cache = data["v_cache"].view(torch.uint8).view(-1, hkv * d)
        qf = torch.empty((tokens, hq, d), dtype=torch.float16, device=qkv.device)
        prep(qkv, data["positions"], data["cache_loc"], data["k_scale"].view(1), data["v_scale"].view(1), k_cache,
             v_cache, qf, float(cfg["rope_theta"]))
        part_o = torch.empty((batch, hkv, splits, L * hq // hkv, d), dtype=torch.float32, device=qkv.device)
        part_m = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        part_l = torch.empty(part_o.shape[:4], dtype=torch.float32, device=qkv.device)
        attend(qf, k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"], part_o, part_m,
               part_l, cfg["sm_scale"] * cfg["qk_scale_factor"] * _ce_LOG2E)
        out = torch.empty((batch, L, hq * d), dtype=torch.bfloat16, device=qkv.device)
        combine(part_o, part_m, part_l, qkv, data["v_scale"], out)
        return out

    return plan


def _ce_ad(L, window, cfg, width):
    hq, hkv, _ = _ce_HEADS
    if L == 1 and not window:
        cfg = dict(cfg, batch=_ce_bucket_low(cfg["batch"], False, L))
    splits, chunk, _ = _ad_launch_config(cfg, width)
    return _ce_chain(L, window, splits, chunk, _ad_get(L, window, 1, hq, hkv, splits, chunk),
                     lambda span: _ad_covers(L, window, splits, chunk, span, 1))


def _ce_av(L, window, cfg, width):
    assert L == 8, "attn_verify serves verify blocks only"
    hq, hkv, _ = _ce_HEADS

    def chain(batch):
        splits, chunk, _ = _av_launch_config(dict(cfg, batch=batch), width)
        return _ce_chain(L, window, splits, chunk, _av_get(window, 1, hq, hkv, splits, chunk),
                         lambda span: splits * chunk >= span)

    top = cfg["batch"]
    if window or top == 1:
        return chain(top)
    low = _ce_bucket_low(top, False, L)
    sizes = sorted({low, top} | {1 << k for k in range(low.bit_length(), top.bit_length())})
    sized = [(b, chain(b)) for b in sizes]

    def plan(data):
        batch = data["config"]["batch"]
        return [p for b, p in sized if b <= batch or b == sizes[0]][-1](data)

    return plan


def _ce_os(L, window, cfg, width):
    splits, chunk, _ = _ad_launch_config(cfg, width)
    return _os_plan_for(L, window, splits, chunk, _ad_OCCUPANCY[L])


def _ce_ob(L, window, cfg, width):
    splits, chunk = 8, 256
    assert L == 1 and window and splits * chunk >= window, (L, window)
    if cfg["batch"] <= 16:
        inst = _ol_get(L, window, 1, *_ce_HEADS[:2], splits, chunk, _ol_CLUSTER, PREFETCH=_os_PREFETCH, NWG=2, NS=0,
                       NRW=2, WG1=2)

        def step(data):
            return _ol_step(data, inst, *_ol_buffers(data, splits))
    else:
        fn, _ = _os_cget(window, 1, *_ce_HEADS[:2], splits, chunk)

        def step(data):
            return _os_cstep(data, fn)

    def plan(data):
        c = data["config"]
        if ((c["num_q_heads"], c["num_kv_heads"], c["head_dim"]) == _ce_HEADS and c["page_size"] == 1
                and c["q_len"] == L and c["window"] == window and c["rope_theta"]):
            return step(data)
        return _fb_attention(data)

    return plan


def _ce_vo(L, window, cfg, width):
    assert L == 8 and window, ("verify_onestep serves sliding verify blocks", L, window)
    return _vo_plan_for(window, cfg)


_ce_PATHS = {"ob": _ce_ob, "os": _ce_os, "ad": _ce_ad, "av": _ce_av, "vo": _ce_vo}

_ce_CELLS = {"d1s": (_d1s_ROW, _d1s_PLAN),
             "d1f": (_d1f_ROW, _d1f_PLAN),
             "d16s": (_d16s_ROW, _d16s_PLAN),
             "d32s": (_d32s_ROW, _d32s_PLAN),
             "v1s": (_v1s_ROW, _v1s_PLAN),
             "v1f": (_v1f_ROW, _v1f_PLAN),
             "v16s": (_v16s_ROW, _v16s_PLAN),
             "v32s": (_v32s_ROW, _v32s_PLAN),
             "d16f": (_d16f_ROW, _d16f_PLAN),
             "d32f": (_d32f_ROW, _d32f_PLAN),
             "v16f": (_v16f_ROW, _v16f_PLAN),
             "v32f": (_v32f_ROW, _v32f_PLAN)}

_ce_ROWS = {
    "d1s": (1, 2048, 1, 80001, "cell"),
    "d1f": (1, 0, 1, 80001, "cell"),
    "d16s": (1, 2048, 16, 86001, "cell"),
    "d16f": (1, 0, 16, 86001, "cell"),
    "d2f": (1, 0, 2, 86001, "ad"),
    "d4f": (1, 0, 4, 86001, "ad"),
    "d8f": (1, 0, 8, 86001, "ad"),
    "d12f": (1, 0, 12, 86001, "ad"),
    "d24f": (1, 0, 24, 86001, "ad"),
    "d48f": (1, 0, 48, 86001, "ad"),
    "d64f": (1, 0, 64, 86001, "ad"),
    "d96f": (1, 0, 96, 86001, "ad"),
    "d128f": (1, 0, 128, 86001, "ad"),
    "d32s": (1, 2048, 32, 86001, "cell"),
    "d32f": (1, 0, 32, 86001, "cell"),
    "v1s": (8, 2048, 1, 80008, "cell"),
    "v1f": (8, 0, 1, 80008, "cell"),
    "v16s": (8, 2048, 16, 86008, "cell"),
    "v16f": (8, 0, 16, 86008, "cell"),
    "v32s": (8, 2048, 32, 86008, "cell"),
    "v32f": (8, 0, 32, 86008, "cell"),
    "v8f": (8, 0, 8, 86008, "av"),
    "d8s": (1, 2048, 8, 86001, "ob"),
    "d24s": (1, 2048, 24, 86001, "ob"),
    "d48s": (1, 2048, 48, 86001, "ad"),
    "d64s": (1, 2048, 64, 86001, "ad"),
    "v8s": (8, 2048, 8, 86008, "vo"),
    "v24s": (8, 2048, 24, 86008, "vo"),
    "v48s": (8, 2048, 48, 86008, "vo"),
    "v64s": (8, 2048, 64, 86008, "vo"),
}


def _ce_build():
    table = {}
    hq, hkv, d = _ce_HEADS
    assert {n for n, row in _ce_ROWS.items() if row[4] == "cell"} == set(_ce_CELLS), "every cell row has a module"
    for name, (q_len, window, batch, width, path) in _ce_ROWS.items():
        cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=1, window=window)
        key = _ce_key_of(cfg, width)
        assert key not in table, ("two rows share a cell", key)
        if path == "cell":
            row, plan = _ce_CELLS[name]
            assert row == (q_len, window, batch, width), (name, row, "the module plans for another row")
            table[key] = plan
        else:
            table[key] = _ce_PATHS[path](q_len, window, cfg, width)
    return table


_ce_TABLE = _ce_build()


def _ce_plan(data):
    return _ce_TABLE.get(_ce_key(data), _fb_attention)

# ==== module fallback (u2) ====

# prefix: _fb_
# The plan for every call no cell or row serves: one CuTe prep, attend and combine chain per exact shape.

import math

_fb_AGENTIC_SPREAD = 0.075
_fb_HEADS = {"tp8": (16, 2, 64), "dp": (128, 16, 64)}
# (batch, ctx, heads, layer, q_len, spread, page) of the tests no cell or row serves: muse_attention_decode's TASK.md
# tests at page 64, then muse_decode_layer's page-64 tests that the first list lacks.
_fb_TESTS = (
    (1, 10, "tp8", "sliding", 1, "fixed", 64),
    (3, 2047, "tp8", "sliding", 1, "fixed", 64),
    (4, 3000, "tp8", "full", 1, "fixed", 64),
    (8, 8192, "dp", "full", 1, "mixed", 64),
    (4, 6000, "tp8", "full", 8, "fixed", 64),
    (1, 1048576, "tp8", "full", 8, "fixed", 64),
    (2, 9000, "tp8", "full", 1, "fixed", 64),
    (4, 80000, "tp8", "full", 1, "mixed", 64),
    (2, 20000, "dp", "full", 8, "fixed", 64),
    (1, 3000, "tp8", "full", 1, "fixed", 64),
    (8, 2047, "tp8", "sliding", 1, "fixed", 64),
    (3, 6000, "tp8", "full", 8, "fixed", 64),
    (2, 300000, "tp8", "sliding", 8, "fixed", 64),
    (4, 6000, "tp8", "sliding", 8, "fixed", 64),
)


def _fb_width(ctx, spread, q_len, page):
    longest = ctx if spread == "fixed" else (math.ceil(ctx * (1 + _fb_AGENTIC_SPREAD)) if spread == "agentic"
                                              else 4 * ctx)
    return (longest + q_len + page - 1) // page


def _fb_key(cfg, width):
    return (cfg["q_len"], cfg["window"], (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]),
            cfg["page_size"], cfg["batch"], width)


def _fb_unserved(data):
    raise NotImplementedError(f"attention: no CuTe plan for {data['config']} at page-table width "
                              f"{data['page_table'].shape[1]}")


def _fb_plan(q_len, window, heads, page, batch, width):
    hq, hkv, d = heads
    if q_len not in (1, 8) or d != 64:
        return _fb_unserved
    cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=page, window=window)
    if q_len == 8:
        splits, chunk, _ = _av_launch_config(cfg, width)
        return _ce_chain(q_len, window, splits, chunk, _av_get(window, page, hq, hkv, splits, chunk),
                         lambda span: splits * chunk >= span, heads, page, _fb_unserved)
    splits, chunk, _ = _ad_launch_config(cfg, width)
    if not window and not _ad_balanced(q_len, window, page):
        most = ((_ad_SMEM_PER_SM // _ad_OCCUPANCY[q_len] - _ad_SMEM_PER_CTA_FIXED - _ad_smem_bytes(q_len, window, 0))
                // 4 // _ad_TK * _ad_TK)
        if chunk > most:
            chunk = most
            splits = -(-(width * page) // chunk)
    return _ce_chain(q_len, window, splits, chunk, _ad_get(q_len, window, page, hq, hkv, splits, chunk),
                     lambda span: _ad_covers(q_len, window, splits, chunk, span, page), heads, page, _fb_unserved)


def _fb_build():
    plans = {}
    for batch, ctx, heads, layer, q_len, spread, page in _fb_TESTS:
        hq, hkv, d = _fb_HEADS[heads]
        cfg = dict(batch=batch, q_len=q_len, num_q_heads=hq, num_kv_heads=hkv, head_dim=d, page_size=page,
                   window=2048 if layer == "sliding" else 0)
        key = _fb_key(cfg, _fb_width(ctx, spread, q_len, page))
        plans[key] = plans.get(key) or _fb_plan(*key)
    return plans


_fb_PLANS = _fb_build()


def _fb_attention(data):
    key = _fb_key(data["config"], data["page_table"].shape[1])
    plan = _fb_PLANS.get(key)
    if plan is None:
        plan = _fb_PLANS[key] = _fb_plan(*key)
    return plan(data)

# ==== module entry (64826ed8fdb5) ====

# prefix: _en_
# exports: kernel_fn
# v19's entry.py, comments stripped; documented original: work/v19src/entry.py


def kernel_fn(data: Inputs) -> torch.Tensor:
    return _ce_plan(data)(data)
