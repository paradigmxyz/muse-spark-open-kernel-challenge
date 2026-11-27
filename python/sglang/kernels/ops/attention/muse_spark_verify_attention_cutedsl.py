"""Muse Spark's speculative-verify attention on SM90 as CuTe DSL kernels: 8-token causal (or token-tree) query blocks,
8 q heads per KV head, head dim 64, page-size-1 FP8 E4M3 KV cache. FA3's FP8 arithmetic class (E4M3 Q and P with
FA3's 2^8 offset, FP8 wgmma with FP32 accumulators, exp2 softmax, splits merged in FP32). Deterministic.
"""

import collections
import gc
import math
from functools import cache
from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass import BFloat16, Constexpr, Float32, Int32, Int64, Uint8, const_expr, range_constexpr, select_
from cutlass._mlir.dialects import llvm
from cutlass.cute import arch
from cutlass.cute.nvgpu import warpgroup
from cutlass.cutlass_dsl import dsl_user_op


def _asm(ret, args, code, cons, side_effects=False):
    return llvm.inline_asm(
        ret, args, code, cons, has_side_effects=side_effects, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


def _ir(v, ty):
    return ty(v).ir_value()


def _unpack(st, ty, n):
    return tuple(ty(llvm.extractvalue(ty.mlir_type, st, [i])) for i in range(n))


def _asm_s(ty, args, code, cons, side_effects=False):
    return ty(_asm(ty.mlir_type, args, code, cons, side_effects))


def _asm_v(ty, n, args, code, cons, side_effects=False):
    return _unpack(_asm(llvm.StructType.get_literal([ty.mlir_type] * n), args, code, cons, side_effects), ty, n)


def _op(ret, code, cons, *types, se=False):
    """A dsl_user_op running inline PTX on DSL-typed arguments: ret None (side effects), a type, or (type, n)."""

    @dsl_user_op
    def op(*args, loc=None):
        ir = [_ir(v, ty) for v, ty in zip(args, types, strict=True)]
        if ret is None:
            _asm(None, ir, code, cons, True)
        else:
            return _asm_v(*ret, ir, code, cons, se) if isinstance(ret, tuple) else _asm_s(ret, ir, code, cons, se)

    return op


def _stmt(code):
    """Inline PTX with read-only operands {$r0}, {$r1}, ... = its arguments; no results."""
    return lambda *args: arch.inline_ptx(code, read_only_args=list(args))


def _addr(t: cute.Tensor) -> Int64:
    return t.iterator.toint()


_ldg_f32 = _op(Float32, "ld.global.f32 $0, [$1];", "=f,l", Int64, se=True)
_ldg_cg_f32 = _op(Float32, "ld.global.cg.f32 $0, [$1];", "=f,l", Int64, se=True)
_stg_f32 = _stmt("st.global.f32 [{$r0}], {$r1};")
_stg_v2 = _stmt("st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};")
_lds32 = _op(Int32, "ld.shared.u32 $0, [$1];", "=r,r", Int32, se=True)
_lds_f32 = _op(Float32, "ld.shared.f32 $0, [$1];", "=f,r", Int32, se=True)
_sts32 = _stmt("st.shared.u32 [{$r0}], {$r1};")
_sts_f32 = _stmt("st.shared.f32 [{$r0}], {$r1};")
_cp_async16 = _stmt("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};")
_bar_sync = _stmt("bar.sync {$r0}, {$r1};")
_pack_bf16x2 = _op(Int32, "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", Float32, Float32)
_shfl_up = _op(Int32, "shfl.sync.up.b32 $0, $1, $2, 0, 0xffffffff;", "=r,r,r", Int32, Int32, se=True)
_shfl_xor = _op(Int32, "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", Int32, Int32, se=True)
_shfl_xor_f32 = _op(Float32, "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=f,f,r", Float32, Int32, se=True)
_shfl_idx = _op(Int32, "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", Int32, Int32, se=True)
_ballot = _op(
    Int32, "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tvote.sync.ballot.b32 $0, q, 0xffffffff;\n\t}", "=r,r", Int32,
    se=True)
_popc = _op(Int32, "popc.b32 $0, $1;", "=r,r", Int32)
_mbar_init = _stmt("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};")
_mbar_arrive = _stmt("mbarrier.arrive.shared::cta.b64 _, [{$r0}];")
_cp_async_mbar_arrive = _stmt("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];")
_mbar_wait = _stmt("{{\n\t.reg .pred q;\n\tWAIT1:\n\tmbarrier.try_wait.parity.shared::cta.b64 q, [{$r0}], {$r1};\n\t"
                   "@!q bra WAIT1;\n\t}}")


# attend

_SM = 132
_D = 64
_G = 8
_HKV = 2
_HQ = _G * _HKV
_L = 8
_M = _L * _G
_ROWB = 128
_VTR = 72
_TK = 64
_VTB = 2
_THREADS = 384
_Cfg = collections.namedtuple("_Cfg", "NS LA RB OCC PREG CREG")
_FULL = _Cfg(NS=4, LA=3, RB=8, OCC=2, PREG=32, CREG=104)
_SLIDING = _Cfg(NS=8, LA=7, RB=16, OCC=1, PREG=40, CREG=232)
_FP8 = cutlass.Float8E4M3FN
_ONES = 0x38383838
_P_SCALE = 1.0 / 256
_NEG_INF = float("-inf")
_REC = 6
_SEGW = 5
_VC = _FULL.OCC
_BTHREADS = 384 * _VC
_compiled = {}


def _cfg(window):
    return _SLIDING if window else _FULL


def _smem_bytes(C):
    return _VC * (2 * C.NS * _TK * _ROWB + 2 * _VTB * _VTR * _TK + 2 * _M * _D
                  + C.RB * _TK * 4 + 2 * C.NS * 8 + _REC * 4 + 8 * _SEGW * 4) + 1024


def _launch_config(window, batch):
    """(splits, keys per split): sliding layers about one wave of CTAs; full layers the balanced kernel's 264 slots."""
    ctas = _SM * _cfg(window).OCC
    splits = max(1, ctas // batch)
    if window:
        span = window + _L - 1
        chunk = -(-(-(-span // splits)) // _TK) * _TK
        return -(-span // chunk), chunk
    slots = min(ctas, (11 * splits + 9) // 10 + 1)
    return slots, 0


_ldg_cg_i32 = _op(Int32, "ld.global.cg.b32 $0, [$1];", "=r,l", Int64, se=True)
_ldg_cg_v4 = _op((Int32, 4), "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", Int64, se=True)
_sts64 = _op(None, "st.shared.v2.b32 [$0], {$1, $2};", "r,r,r", Int32, Int32, Int32)
_stg_v4_f32 = _op(
    None, "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", Int64, Float32, Float32, Float32, Float32)
_cp_async4 = _op(None, "cp.async.ca.shared.global [$0], [$1], 4, $2;", "r,l,r", Int32, Int64, Int32)
_cp_async_wait_all = _stmt("cp.async.wait_all;")
_fence_proxy_async = _stmt("fence.proxy.async.shared::cta;")
_fence_mbar_init = _stmt("fence.mbarrier_init.release.cluster;")
_sts128 = _op(None, "st.shared.v4.b32 [$0], {$1, $1, $1, $1};", "r,r", Int32, Int32)
_ldsm4t = _op(
    (Int32, 4), "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", Int32,
    se=True)
_stsm4 = _op(
    None, "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1, $2, $3, $4};", "r,r,r,r,r", Int32, Int32, Int32, Int32,
    Int32)


@dsl_user_op
def _prmt(a, b, sel, *, loc=None):
    return _asm_s(Int32, [_ir(a, Int32), _ir(b, Int32)], f"prmt.b32 $0, $1, $2, {sel:#x};", "=r,r,r")


_keep_or_ninf = _op(
    Float32, "{\n\t.reg .pred q;\n\tsetp.ne.s32 q, $1, 0;\n\tselp.f32 $0, $2, 0fFF800000, q;\n\t}", "=f,r,f", Int32,
    Float32)
_fmax = _op(Float32, "max.f32 $0, $1, $2;", "=f,f,f", Float32, Float32)
_ex2 = _op(Float32, "ex2.approx.ftz.f32 $0, $1;", "=f,f", Float32)
_exp2_fma = _op(
    Float32, "{\n\t.reg .f32 a;\n\tfma.rn.f32 a, $1, $2, $3;\n\tex2.approx.ftz.f32 $0, a;\n\t}", "=f,f,f,f", Float32,
    Float32, Float32)
_finite_or_zero = _op(
    Float32, "{\n\t.reg .pred q;\n\tsetp.eq.f32 q, $1, 0fFF800000;\n\tselp.f32 $0, 0f00000000, $1, q;\n\t}", "=f,f",
    Float32)
_any_below_one = _op(Int32, "{\n\t.reg .pred p, q;\n\tsetp.lt.f32 p, $1, 0f3F800000;\n\t"
                     "vote.sync.any.pred q, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, q;\n\t}", "=r,f", Float32, se=True)
_e4m3x4 = _op(Int32, "{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
              "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,f,f,f,f",
              Float32, Float32, Float32, Float32)
# Four BF16 queries (two words) rounded to E4M3 once, as q.to(torch.float8_e4m3fn) does for FA3.
_bf16x4_e4m3x4 = _op(Int32, "{\n\t.reg .b16 lo, hi;\n\t.reg .b32 a, b;\n\t.reg .f32 fa, fb;\n\t"
                     "shl.b32 a, $1, 16;\n\tand.b32 b, $1, 0xFFFF0000;\n\tmov.b32 fa, a;\n\tmov.b32 fb, b;\n\t"
                     "cvt.rn.satfinite.e4m3x2.f32 lo, fb, fa;\n\t"
                     "shl.b32 a, $2, 16;\n\tand.b32 b, $2, 0xFFFF0000;\n\tmov.b32 fa, a;\n\tmov.b32 fb, b;\n\t"
                     "cvt.rn.satfinite.e4m3x2.f32 hi, fb, fa;\n\tmov.b32 $0, {lo, hi};\n\t}", "=r,r,r", Int32, Int32)
_tid = _op(Int32, "mov.u32 $0, %tid.x;", "=r", se=True)


@cute.jit
def _load_q(mQ, qbase, b, kvh, tw):
    """The block's 8 tokens x 8 q heads of kv head kvh, rounded to E4M3, into the swizzled Q tile (token-major)."""
    for u in range_constexpr(_M * _D // 8 // 128):
        i = u * 128 + tw
        r = i >> 3
        cq = i & 7
        src = mQ.iterator.toint() + ((Int64(b * _L + (r >> 3)) * _HQ + kvh * _G + (r & 7)) * _D + 8 * cq) * 2
        x0, x1, x2, x3 = _ldg_cg_v4(src)
        _sts64(qbase + r * _D + (((cq >> 1) ^ ((r >> 1) & 3)) << 4) + (cq & 1) * 8,
               _bf16x4_e4m3x4(x0, x1), _bf16x4_e4m3x4(x2, x3))
    _fence_proxy_async()


@cute.jit
def _entries(ring, pt_row, i, key0, n, tid, WINDOW):
    if tid < _TK:
        key = key0 + tid
        ok = Int32(key < n)
        _cp_async4(ring + ((i & (_cfg(WINDOW).RB - 1)) * _TK + tid) * 4, pt_row + Int64(key * ok) * 4, ok * 4)


@cute.jit
def _gather(kbase, vbase, ring, kc, vc, i, key0, n, tid, pair, WINDOW):
    ch = tid & 7
    kk0 = tid >> 3
    C = _cfg(WINDOW)
    off = (i % C.NS) * (_TK * _ROWB) + kk0 * _ROWB + ((ch ^ (kk0 & 7)) << 4)
    slot = ring + (i & (C.RB - 1)) * (_TK * 4)
    rows = [_lds32(slot + (kk0 + 16 * u) * 4) for u in range(_TK // 16)]
    for u in range_constexpr(_TK // 16):
        kk = kk0 + 16 * u
        key = key0 + kk
        row = rows[u]
        ok = Int32(key < n)
        src = Int64(row * ok) * (_HKV * _D) + pair * _ROWB + ch * 16
        _cp_async16(kbase + off + u * 16 * _ROWB, kc + src, ok * 16)
        _cp_async16(vbase + off + u * 16 * _ROWB, vc + src, ok * 16)


@cute.jit
def _next(mLen, b, k, n):
    k = k + _TK
    if k >= n:
        b = b + 1
        k = Int32(0)
        n = _ldg_cg_i32(mLen.iterator.toint() + Int64(cutlass.min(b, mLen.shape[0] - 1)) * 4)
    return b, k, n


@cute.jit
def _vt_swizzle(n):
    return (n >> 1) & 3


@cute.jit
def _transpose(vst, vt, h, warp, lane):
    m = lane >> 3
    n = 16 * warp + (lane & 7) + 8 * (m & 1)
    sw = _vt_swizzle(n)
    src = vst + lane * _ROWB + (((h * 4 + warp) ^ (lane & 7)) << 4)
    r = [_ldsm4t(src + kq * 32 * _ROWB) for kq in range(_TK // 32)]
    for kq in range_constexpr(_TK // 32):
        a = _prmt(r[kq][0], r[kq][1], 0x6420)
        b = _prmt(r[kq][0], r[kq][1], 0x7531)
        c = _prmt(r[kq][2], r[kq][3], 0x6420)
        d = _prmt(r[kq][2], r[kq][3], 0x7531)
        _stsm4(vt + n * _TK + (((2 * kq + (m >> 1)) ^ sw) << 4), a, b, c, d)


@cute.jit
def _producer(mK, mV, mPT, mLen, ring, kbase, vbase, full, empty, tid, pair, b0, k0, n0, ntiles, WINDOW):
    C = _cfg(WINDOW)
    pt = mPT.iterator.toint()
    width = Int64(mPT.stride[0]) * 4
    be, ke, ne = b0, k0, n0
    for u in range_constexpr(C.LA):
        if u < ntiles:
            _entries(ring, pt + Int64(be) * width, Int32(u), ke, ne, tid, WINDOW)
            be, ke, ne = _next(mLen, be, ke, ne)
    arch.griddepcontrol_wait()
    _cp_async_wait_all()
    _bar_sync(Int32(1), Int32(128 * _VC))
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    bg, kg, ng = b0, k0, n0
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _entries(ring, pt + Int64(be) * width, i + C.LA, ke, ne, tid, WINDOW)
            be, ke, ne = _next(mLen, be, ke, ne)
        if i >= C.LA:
            _mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _gather(kbase, vbase, ring, kc, vc, i, kg, ng, tid, pair, WINDOW)
        _cp_async_mbar_arrive(full + (i % C.NS) * 8)
        bg, kg, ng = _next(mLen, bg, kg, ng)


@cute.jit
def _mask(acc, kt, t, w, seq, c1, anc_addr, WINDOW, TREE):
    """Causal: query j sees keys up to seq + j. TREE: its ancestors' block keys (its byte of the word at anc_addr) and the
    prefix of a query at seq + depth."""
    for v1 in range_constexpr(2):
        j = 2 * w + v1
        hi = seq + j
        lo = Int32(0)
        a = Int32(0)
        if const_expr(TREE):
            a = (_lds32(anc_addr) >> (8 * v1)) & 0xFF
        if const_expr(WINDOW > 0):
            hi = cutlass.min(c1 - 1, hi)
            depth = j
            if const_expr(TREE):
                depth = _popc(a) - 1
            lo = seq + depth - (WINDOW - 1)
        for c in range_constexpr(_TK // 8):
            for v0 in range_constexpr(2):
                key = kt + 2 * t + v0 + 8 * c
                i = v0 + 2 * v1 + 4 * c
                keep = Int32(key <= hi) & Int32(key >= lo)
                if const_expr(TREE):
                    keep = keep & (a >> cutlass.min(cutlass.max(key - seq, Int32(0)), Int32(31))) & 1
                acc[i] = _keep_or_ninf(keep, acc[i])


@cute.jit
def _tree_rows(mT, b, w):
    """Request b's ancestor bitmasks of query rows 2w and 2w + 1 (one byte each, bit i: block key i is visible)."""
    return (_ldg_cg_i32(mT.iterator.toint() + Int64(b) * _L + 4 * (w >> 1)) >> (16 * (w & 1))) & 0xFFFF


@cute.jit
def _softmax(acc, mrun, alpha, c):
    for v1 in range_constexpr(2):
        part = [acc[2 * v1 + v0 + 4 * k] for v0 in range(2) for k in range(2)]
        for cc in range_constexpr(2, _TK // 8):
            for v0 in range_constexpr(2):
                q = v0 * 2 + (cc & 1)
                part[q] = _fmax(part[q], acc[2 * v1 + v0 + 4 * cc])
        mx = _fmax(_fmax(part[0], part[1]), _fmax(part[2], part[3]))
        mx = _fmax(mx, _shfl_xor_f32(mx, Int32(1)))
        mx = _fmax(mx, _shfl_xor_f32(mx, Int32(2)))
        m_old = mrun[v1]
        m_new = _fmax(m_old, mx * c)
        m_use = _finite_or_zero(m_new)
        alpha[v1] = _ex2(m_old - m_use)
        mrun[v1] = m_new
        bias = Float32(8.0) - m_use
        for cc in range_constexpr(_TK // 8):
            for v0 in range_constexpr(2):
                i = 2 * v1 + v0 + 4 * cc
                acc[i] = _exp2_fma(acc[i], c, bias)


@cute.jit
def _p_to_a(acc, tOrP):
    """QK accumulator (fp32, ((2, 2, N/8), 1, 1)) -> the PV wgmma's A fragment (e4m3, ((4, 2, 2), 1, N/32)): value
    v0 + 2 v1 + 4 c is (row g + 8 v1, key 2 t + v0 + 8 c), matching the gather's V^T permutation (PI16)."""
    p32 = cute.recast_tensor(tOrP, Int32)
    for kb in range_constexpr(cute.size(p32) // 4):
        for v1 in range_constexpr(2):
            for hh in range_constexpr(2):
                i = 16 * kb + 2 * v1 + 8 * hh
                p32[4 * kb + v1 + 2 * hh] = _e4m3x4(acc[i], acc[i + 1], acc[i + 4], acc[i + 5])


@cute.jit
def _rescale(acc_O, alpha):
    for c in range_constexpr(_VTR // 8):
        for v1 in range_constexpr(2):
            for v0 in range_constexpr(2):
                i = v0 + 2 * v1 + 4 * c
                acc_O[i] = acc_O[i] * alpha[v1]


@cute.jit
def _qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_qk.op)
    atom.set(warpgroup.Field.ACCUMULATE, False)
    for kq in range_constexpr(2):
        cute.gemm(atom, acc_S, tSrQ[None, None, kq, h], tSrK[None, None, 2 * h + kq, s], acc_S)
        atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()


@cute.jit
def _pv(tiled_mma_pv, acc_O, tOrP, tOrVt, buf):
    warpgroup.fence()
    atom = cute.make_mma_atom(tiled_mma_pv.op)
    atom.set(warpgroup.Field.ACCUMULATE, True)
    for k in range_constexpr(_TK // 32):
        cute.gemm(atom, acc_O, tOrP[None, None, k], tOrVt[None, None, k, buf], acc_O)
    warpgroup.commit_group()


@cute.jit
def _need_mask(kt, seq, c1, WINDOW):
    need = Int32(kt + _TK > seq + 1)
    if const_expr(WINDOW > 0):
        need = Int32(kt + _TK > cutlass.min(c1, seq + 1)) | Int32(kt < seq + (_L - 1) - (WINDOW - 1))
    return need


@cute.jit
def _take_l(acc_O, mrun):
    """The PV's row sums (ones column) into FP32 registers: Hopper's FP8 wgmma accumulates in ~14 bits."""
    for v1 in range_constexpr(2):
        mrun[2 + v1] = mrun[2 + v1] + acc_O[2 * v1 + 32]
        acc_O[2 * v1 + 32] = Float32(0.0)


@cute.jit
def _step(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase, vt_head, full,
          empty, bar, h, w, lane, t, g, kt, seq, kend, anc_addr, WINDOW, TREE, MASK):
    C = _cfg(WINDOW)
    s = g % C.NS
    _mbar_wait(full + s * 8, (g // C.NS) & 1)
    _qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s)
    _transpose(vbase + s * (_TK * _ROWB), vt_head + (g & 1) * (_VTR * _TK), h, w, lane)
    _pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _VTB * h + ((g - 1) & 1))
    warpgroup.wait_group(1)
    if lane == 0:
        _mbar_arrive(empty + s * 8)
    if const_expr(MASK):
        if _need_mask(kt, seq, kend, WINDOW) != 0:
            _mask(acc_S, kt, t, w, seq, kend, anc_addr, WINDOW, TREE)
    _softmax(acc_S, mrun, alpha, c)
    warpgroup.wait_group(0)
    _take_l(acc_O, mrun)
    for v1 in range_constexpr(2):
        mrun[2 + v1] = mrun[2 + v1] * alpha[v1]
    _fence_proxy_async()
    _bar_sync(bar, Int32(128))
    if _any_below_one(cutlass.min(alpha[0], alpha[1])) != 0:
        _rescale(acc_O, alpha)
    _p_to_a(acc_S, tOrP)


@cute.jit
def _tiles(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase, vt_head, full,
           empty, bar, h, w, lane, t, gi0, ntiles, kt0, seq, kend, anc_addr, WINDOW, TREE):
    C = _cfg(WINDOW)
    s0 = gi0 % C.NS
    _mbar_wait(full + s0 * 8, (gi0 // C.NS) & 1)
    _qk(tiled_mma_qk, acc_S, tSrQ, tSrK, h, s0)
    _transpose(vbase + s0 * (_TK * _ROWB), vt_head + (gi0 & 1) * (_VTR * _TK), h, w, lane)
    _fence_proxy_async()
    warpgroup.wait_group(0)
    if lane == 0:
        _mbar_arrive(empty + s0 * 8)
    if _need_mask(kt0, seq, kend, WINDOW) != 0:
        _mask(acc_S, kt0, t, w, seq, kend, anc_addr, WINDOW, TREE)
    _softmax(acc_S, mrun, alpha, c)
    _bar_sync(bar, Int32(128))
    _p_to_a(acc_S, tOrP)
    kt = kt0
    start = gi0 + 1
    if const_expr(TREE and WINDOW == 0):
        # Only a full layer's last tiles hold block keys; the mask code in the loop over the others would slow it.
        start = gi0 + cutlass.min(ntiles, cutlass.max((seq + 1 - kt0) // _TK, Int32(1)))
        for g in cutlass.range(gi0 + 1, start, unroll=1):
            kt = kt + _TK
            _step(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase, vt_head,
                  full, empty, bar, h, w, lane, t, g, kt, seq, kend, anc_addr, WINDOW, TREE, False)
    for g in cutlass.range(start, gi0 + ntiles, unroll=1):
        kt = kt + _TK
        _step(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase, vt_head, full,
              empty, bar, h, w, lane, t, g, kt, seq, kend, anc_addr, WINDOW, TREE, True)
    gl = gi0 + ntiles - 1
    _pv(tiled_mma_pv, acc_O, tOrP, tOrVt, _VTB * h + (gl & 1))
    warpgroup.wait_group(0)
    _take_l(acc_O, mrun)


@cute.jit
def _store(mO, mM, mL, acc_O, mrun, b, kvh, slot, w, g, t, SPLITS):
    row0 = ((b * _HKV + kvh) * SPLITS + slot) * _M + 16 * w + g
    sc = Float32(_P_SCALE)
    for v1 in range_constexpr(2):
        row = row0 + 8 * v1
        dst = mO.iterator.toint() + Int64(row) * (_D * 4) + t * 16
        for cp in range_constexpr(4):
            e = 2 * v1 + 8 * cp
            _stg_v4_f32(dst + cp * 64, acc_O[e] * sc, acc_O[e + 4] * sc, acc_O[e + 1] * sc, acc_O[e + 5] * sc)
        if t == 0:
            _stg_f32(mM.iterator.toint() + Int64(row) * 4, mrun[v1])
            _stg_f32(mL.iterator.toint() + Int64(row) * 4, mrun[2 + v1] * sc)


@cute.jit
def _empty(mO, mM, mL, head0, split, tid, SPLITS, THREADS):
    zero = Float32(0.0)
    for hh in range_constexpr(2):
        row0 = ((head0 + hh) * SPLITS + split) * _M
        dst = mO.iterator.toint() + Int64(row0) * (_D * 4)
        for k in range_constexpr(-(-_M * _D // 4 // THREADS)):
            i = k * THREADS + tid
            if i < _M * _D // 4:
                _stg_v4_f32(dst + i * 16, zero, zero, zero, zero)
        if tid < _M:
            _stg_f32(mM.iterator.toint() + Int64(row0 + tid) * 4, Float32(_NEG_INF))
            _stg_f32(mL.iterator.toint() + Int64(row0 + tid) * 4, zero)


def _fp8_view(ptr, layout):
    return cute.make_tensor(cute.recast_ptr(ptr, layout.inner, dtype=_FP8), layout.outer)


def _consumer_state(tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ, tw):
    """A consumer thread's QK / PV fragments, S and O accumulators, its rows' (m, l) and rescale factors."""
    thr_qk = tiled_mma_qk.get_slice(tw)
    thr_pv = tiled_mma_pv.get_slice(tw)
    return (
        thr_qk.make_fragment_B(thr_qk.partition_B(sK)), thr_qk.make_fragment_A(thr_qk.partition_A(sQ)),
        thr_pv.make_fragment_B(thr_pv.partition_B(sVt)), thr_pv.make_fragment_A(thr_pv.partition_shape_A((_M, _TK))),
        cute.make_rmem_tensor(thr_qk.partition_shape_C((_M, _TK)), Float32),
        cute.make_rmem_tensor(thr_pv.partition_shape_C((_M, _VTR)), Float32), cute.make_rmem_tensor((4,), Float32),
        cute.make_rmem_tensor((2,), Float32))


def _reset_rows(acc_O, mrun):
    for i in range(cute.size(acc_O)):
        acc_O[i] = Float32(0.0)
    for v1 in range(2):
        mrun[v1] = Float32(_NEG_INF)
        mrun[2 + v1] = Float32(0.0)


@cute.jit
def _fill_ones(vtbase, tid, nb):
    """The PV wgmma's ones columns (8 rows of e4m3 1.0 after the 64 V^T rows) of nb V^T buffers, by 128 threads."""
    per = 8 * _TK // 16
    for k in range_constexpr(-(-nb * per // 128)):
        i = k * 128 + tid
        if i < nb * per:
            _sts128(vtbase + (i // per) * (_VTR * _TK) + 64 * _TK + (i % per) * 16, Int32(_ONES))
    _fence_proxy_async()


@cute.jit
def _consumer(mQ, mLen, mT, mKs, mO, mM, mL, scale_log2, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ, vbase, vtbase, full,
              empty, rec, seg, tid, h, v, pair, WINDOW, TREE, SPLITS):
    tw = tid - 128 * (h + 1)
    kvh = pair * 2 + h
    tSrK, tSrQ, tOrVt, tOrP, acc_S, acc_O, mrun, alpha = _consumer_state(tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ, tw)
    c = scale_log2 * _ldg_cg_f32(mKs.iterator.toint())
    arch.griddepcontrol_wait()
    bar = Int32(2) + 2 * v + h
    qbase = sQ.iterator.toint() + h * (_M * _D)
    vt_head = vtbase + h * (_VTB * _VTR * _TK)
    _sts32(seg, _lds32(rec))
    _sts32(seg + 4, Int32(0))
    _sts32(seg + 8, _lds32(rec + 4))
    _sts32(seg + 12, _lds32(rec + 20))
    while _lds32(seg + 4) < _lds32(rec + 16):
        b = _lds32(seg)
        gi = _lds32(seg + 4)
        kt = _lds32(seg + 8)
        n = _ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)
        nt = cutlass.min(_lds32(rec + 16) - gi, (n + _TK - 1) // _TK - kt // _TK)
        _sts32(seg + 4, gi + nt)
        _load_q(mQ, qbase, b, kvh, _tid() & 127)
        _bar_sync(bar, Int32(128))
        _reset_rows(acc_O, mrun)
        twt = _tid() & 127
        if const_expr(TREE):
            _sts32(seg + 16, _tree_rows(mT, b, twt >> 5))
        _tiles(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase, vt_head,
               full, empty, bar, h, twt >> 5, twt & 31, twt & 3, gi, nt, kt, n - _L, n, seg + 16, WINDOW, TREE)
        b = _lds32(seg)
        tws = _tid() & 127
        _store(mO, mM, mL, acc_O, mrun, b, kvh, _lds32(seg + 12), tws >> 5, (tws >> 2) & 7, tws & 3, SPLITS)
        _sts32(seg, b + 1)
        _sts32(seg + 8, Int32(0))
        _sts32(seg + 12, Int32(0))


@cute.jit
def _schedule(mLen, mO, mM, mL, cta0, tid, pair, CTAS, SPLITS):
    B = mLen.shape[0]
    base = mLen.iterator.toint()
    lane = tid & 31
    rounds = (B + 31) // 32
    ln0 = _ldg_cg_i32(base + Int64(cutlass.min(lane, B - 1)) * 4)
    total, tmax = Int32(0), Int32(0)
    for r in cutlass.range(rounds, unroll=1):
        i = r * 32 + lane
        ln = ln0
        if r > 0:
            ln = _ldg_cg_i32(base + Int64(cutlass.min(i, B - 1)) * 4)
        tl = (ln + _TK - 1) // _TK * Int32(i < B)
        tm = tl
        for d in range_constexpr(5):
            tl = tl + _shfl_xor(tl, Int32(1 << d))
            tm = cutlass.max(tm, _shfl_xor(tm, Int32(1 << d)))
        total = total + tl
        tmax = cutlass.max(tmax, tm)
    den = max(SPLITS - 1, 1)
    W = cutlass.max((total + CTAS - 1) // CTAS, (tmax + den - 1) // den)
    g0a = cta0 * W
    g0b = g0a + W
    nta = cutlass.max(cutlass.min(g0a + W, total) - g0a, Int32(0))
    ntb = cutlass.max(cutlass.min(g0b + W, total) - g0b, Int32(0))
    b0a, f0a, na, b0b, f0b, nb, run = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
    for r in cutlass.range(rounds, unroll=1):
        i = r * 32 + lane
        ln = ln0
        if r > 0:
            ln = _ldg_cg_i32(base + Int64(cutlass.min(i, B - 1)) * 4)
        st = (ln + _TK - 1) // _TK * Int32(i < B)
        incl = st
        for d in range_constexpr(5):
            incl = incl + _shfl_up(incl, Int32(1 << d)) * Int32(lane >= (1 << d))
        incl = incl + run
        excl = incl - st
        if tid < 32:
            ha = _ballot(Int32(i < B) & Int32(excl <= g0a) & Int32(g0a < incl))
            if ha != 0:
                src = _popc((ha & (Int32(0) - ha)) - 1)
                b0a = r * 32 + src
                f0a = _shfl_idx(excl, src)
                na = _shfl_idx(ln, src)
            hb = _ballot(Int32(i < B) & Int32(excl <= g0b) & Int32(g0b < incl))
            if hb != 0:
                src = _popc((hb & (Int32(0) - hb)) - 1)
                b0b = r * 32 + src
                f0b = _shfl_idx(excl, src)
                nb = _shfl_idx(ln, src)
        plast = (incl - 1) // W - excl // W
        for v in range_constexpr(_VC):
            sl = (cta0 + v - (i * SPLITS) % CTAS + CTAS) % CTAS
            fill = _ballot(Int32(i < B) & Int32(sl < SPLITS) & Int32(sl > plast))
            while fill != 0:
                src = _popc((fill & (Int32(0) - fill)) - 1)
                _empty(mO, mM, mL, (r * 32 + src) * _HKV + pair * 2, _shfl_idx(sl, src), tid, SPLITS, _BTHREADS)
                fill = fill & (fill - 1)
        run = _shfl_idx(incl, Int32(31))
    return (b0a, g0a - f0a, nta, cta0 - f0a // W, na), (b0b, g0b - f0b, ntb, cta0 + 1 - f0b // W, nb)


@cute.kernel
def _av_kernel(
        mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor, mT: cute.Tensor,
        mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32,
        tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK_layout: cute.ComposedLayout,
        sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout, WINDOW: Constexpr, TREE: Constexpr,
        SPLITS: Constexpr, CHUNK: Constexpr):
    C = _cfg(WINDOW)
    KS = C.NS * _TK * _ROWB
    VTS = 2 * _VTB * _VTR * _TK
    QS = 2 * _M * _D
    BS = 2 * C.NS * 8
    tid, _, _ = arch.thread_idx()
    cta, _, pair = arch.block_idx()
    arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=_VC * KS, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=_VC * KS, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=_VC * VTS, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=_VC * QS, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=_VC * C.RB * _TK, byte_alignment=16).toint()
    bars = smem.allocate_array(Int64, num_elems=_VC * 2 * C.NS, byte_alignment=8).toint()
    rec = smem.allocate_array(Int32, num_elems=_VC * _REC, byte_alignment=16).toint()
    segs = smem.allocate_array(Int32, num_elems=_VC * 8 * _SEGW, byte_alignment=16).toint()
    shares = _schedule(mLen, mO, mM, mL, cta * _VC, tid, pair, _SM * C.OCC // (_HKV // 2), SPLITS)
    ntiles = Int32(0)
    for v in range_constexpr(_VC):
        b, t0, nt, slot, n = shares[v]
        ntiles = ntiles + nt
        if tid == 0:
            r = rec + v * (_REC * 4)
            _sts32(r, b)
            _sts32(r + 4, t0 * _TK)
            _sts32(r + 12, n)
            _sts32(r + 16, nt)
            _sts32(r + 20, slot)
    if ntiles > 0:
        if tid == 0:
            for s in range_constexpr(_VC * C.NS):
                _mbar_init(bars + (s // C.NS) * BS + (s % C.NS) * 8, Int32(128))
                _mbar_init(bars + (s // C.NS) * BS + (C.NS + s % C.NS) * 8, Int32(8))
            _fence_mbar_init()
        vtbase = vt_ptr.toint()
        if tid < 128:
            _fill_ones(vtbase, tid, 2 * _VTB * _VC)
        arch.sync_threads()
        wg = arch.make_warp_uniform(tid // 128)
        if wg < _VC:
            arch.setmaxregister_decrease(_FULL.PREG)
            r = rec + wg * (_REC * 4)
            _producer(mK, mV, mPT, mLen, ring + wg * (C.RB * _TK * 4), k_ptr.toint() + wg * KS,
                      v_ptr.toint() + wg * KS, bars + wg * BS, bars + wg * BS + C.NS * 8, tid - 128 * wg, pair,
                      _lds32(r), _lds32(r + 4), _lds32(r + 12), _lds32(r + 16), WINDOW)
        else:
            arch.setmaxregister_increase(_FULL.CREG)
            v = (wg - _VC) >> 1
            sK = _fp8_view(k_ptr + cute.assume(v * KS, divby=1024), sK_layout)
            sVt = _fp8_view(vt_ptr + cute.assume(v * VTS, divby=1024), sVt_layout)
            sQ = _fp8_view(q_ptr + cute.assume(v * QS, divby=1024), sQ_layout)
            seg = segs + (arch.make_warp_uniform(tid // 32) - 4 * _VC) * (_SEGW * 4)
            _consumer(
                mQ, mLen, mT, mKs, mO, mM, mL, scale_log2, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ,
                v_ptr.toint() + v * KS, vtbase + v * VTS, bars + v * BS, bars + v * BS + C.NS * 8, rec + v * (_REC * 4),
                seg, tid - 128 * (_VC - 1 + 2 * v), (wg - _VC) & 1, v, pair, WINDOW, TREE, SPLITS)


def _layouts(C):
    """QK^T (64 rows x 64 keys) and PV (64 x 64 dims + 8 ones columns, P from registers) FP8 wgmmas; K, V^T, Q tiles."""
    K = cute.nvgpu.OperandMajorMode.K
    tiled_mma_qk = sm90_utils.make_trivial_tiled_mma(_FP8, _FP8, K, K, Float32, (1, 1, 1), (_M, _TK))
    tiled_mma_pv = sm90_utils.make_trivial_tiled_mma(
        _FP8, _FP8, K, K, Float32, (1, 1, 1), (_M, _VTR), a_source=warpgroup.OperandSource.RMEM)
    kinds = warpgroup.SmemLayoutAtomKind
    sK_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW128, _FP8), (_TK, _ROWB, C.NS), (0, 1, 2))
    sVt_layout = cute.tile_to_shape(
        warpgroup.make_smem_layout_atom(kinds.K_SW64, _FP8), (_VTR, _TK, 2 * _VTB), (0, 1, 2))
    sQ_layout = cute.tile_to_shape(warpgroup.make_smem_layout_atom(kinds.K_SW64, _FP8), (_M, _D, 2), (0, 1, 2))
    return tiled_mma_qk, tiled_mma_pv, sK_layout, sVt_layout, sQ_layout


def _w_smem_bytes(C):
    return (2 * C.NS * _TK * _ROWB + 2 * _VTB * _VTR * _TK + 2 * _M * _D + C.RB * _TK * 4 + 2 * C.NS * 8 + 32 + 1024)


@cute.jit
def _w_producer(mK, mV, mPT, ring, kbase, vbase, full, empty, tid, b, pair, c0, c1, ntiles, WINDOW):
    C = _cfg(WINDOW)
    pt_row = mPT.iterator.toint() + Int64(b) * Int64(mPT.stride[0]) * 4
    for u in range_constexpr(C.LA):
        if u < ntiles:
            _entries(ring, pt_row, Int32(u), c0 + u * _TK, c1, tid, WINDOW)
    arch.griddepcontrol_wait()
    _cp_async_wait_all()
    _bar_sync(Int32(1), Int32(128))
    kc = mK.iterator.toint()
    vc = mV.iterator.toint()
    for i in cutlass.range(ntiles, unroll=1):
        if i + C.LA < ntiles:
            _entries(ring, pt_row, i + C.LA, c0 + (i + C.LA) * _TK, c1, tid, WINDOW)
        if i >= C.LA:
            _mbar_wait(full + ((i - C.LA) % C.NS) * 8, ((i - C.LA) // C.NS) & 1)
        if i >= C.NS:
            _mbar_wait(empty + (i % C.NS) * 8, ((i // C.NS) + 1) & 1)
        _gather(kbase, vbase, ring, kc, vc, i, c0 + i * _TK, c1, tid, pair, WINDOW)
        _cp_async_mbar_arrive(full + (i % C.NS) * 8)


@cute.jit
def _w_consumer(mQ, mT, mKs, mO, mM, mL, scale_log2, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ, vbase, vtbase, full,
                empty, tree_smem, tid, h, b, pair, split, seq, c0, c1, ntiles, WINDOW, TREE, SPLITS):
    tw = tid - 128 * (h + 1)
    w = tw >> 5
    lane = tw & 31
    g = lane >> 2
    t = lane & 3
    kvh = pair * 2 + h
    tSrK, tSrQ, tOrVt, tOrP, acc_S, acc_O, mrun, alpha = _consumer_state(tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ, tw)
    c = scale_log2 * _ldg_cg_f32(mKs.iterator.toint())
    arch.griddepcontrol_wait()

    bar = Int32(2) + h
    _load_q(mQ, sQ.iterator.toint() + h * (_M * _D), b, kvh, tw)
    _bar_sync(bar, Int32(128))
    _reset_rows(acc_O, mrun)
    anc_addr = tree_smem + (h * 4 + w) * 4
    if const_expr(TREE):
        _sts32(anc_addr, _tree_rows(mT, b, w))
    _tiles(tiled_mma_qk, tiled_mma_pv, acc_S, acc_O, tOrP, tSrQ, tSrK, tOrVt, mrun, alpha, c, vbase,
           vtbase + h * (_VTB * _VTR * _TK), full, empty, bar, h, w, lane, t, Int32(0), ntiles, c0, seq, c1, anc_addr,
           WINDOW, TREE)
    _store(mO, mM, mL, acc_O, mrun, b, kvh, split, w, g, t, SPLITS)


@cute.kernel
def _av_w_kernel(
        mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor, mT: cute.Tensor,
        mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32,
        tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma, sK_layout: cute.ComposedLayout,
        sVt_layout: cute.ComposedLayout, sQ_layout: cute.ComposedLayout, WINDOW: Constexpr, TREE: Constexpr,
        SPLITS: Constexpr, CHUNK: Constexpr):
    C = _cfg(WINDOW)
    tid, _, _ = arch.thread_idx()
    split, b, pair = arch.block_idx()
    arch.griddepcontrol_launch_dependents()
    smem = cutlass.memory.SmemAllocator()
    k_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _TK * _ROWB, byte_alignment=1024)
    v_ptr = smem.allocate_array(Uint8, num_elems=C.NS * _TK * _ROWB, byte_alignment=1024)
    vt_ptr = smem.allocate_array(Uint8, num_elems=2 * _VTB * _VTR * _TK, byte_alignment=1024)
    q_ptr = smem.allocate_array(Uint8, num_elems=2 * _M * _D, byte_alignment=1024)
    ring = smem.allocate_array(Int32, num_elems=C.RB * _TK, byte_alignment=16).toint()
    bars = smem.allocate_array(Int64, num_elems=2 * C.NS, byte_alignment=8).toint()
    tree_smem = smem.allocate_array(Int32, num_elems=8, byte_alignment=4).toint()
    n = _ldg_cg_i32(mLen.iterator.toint() + Int64(b) * 4)
    seq = n - _L
    lo0 = Int32(0)
    if const_expr(WINDOW > 0):
        lo0 = cutlass.max(seq - (WINDOW - 1), Int32(0))
    c0 = lo0 + split * CHUNK
    if c0 < n:
        c1 = cutlass.min(n, c0 + CHUNK)
        ntiles = (c1 - c0 + _TK - 1) // _TK
        full = bars
        empty = bars + C.NS * 8
        vtbase = vt_ptr.toint()
        if tid == 0:
            for s in range_constexpr(C.NS):
                _mbar_init(full + s * 8, Int32(128))
                _mbar_init(empty + s * 8, Int32(8))
            _fence_mbar_init()
        if tid < 128:
            _fill_ones(vtbase, tid, 2 * _VTB)
        arch.sync_threads()
        sK = _fp8_view(k_ptr, sK_layout)
        sVt = _fp8_view(vt_ptr, sVt_layout)
        sQ = _fp8_view(q_ptr, sQ_layout)
        wg = arch.make_warp_uniform(tid // 128)
        if wg == 0:
            arch.setmaxregister_decrease(C.PREG)
            _w_producer(
                mK, mV, mPT, ring, k_ptr.toint(), v_ptr.toint(), full, empty, tid, b, pair, c0, c1, ntiles, WINDOW)
        else:
            arch.setmaxregister_increase(C.CREG)
            _w_consumer(mQ, mT, mKs, mO, mM, mL, scale_log2, tiled_mma_qk, tiled_mma_pv, sK, sVt, sQ, v_ptr.toint(),
                        vtbase, full, empty, tree_smem, tid, wg - 1, b, pair, split, seq, c0, c1, ntiles, WINDOW, TREE,
                        SPLITS)
    else:
        _empty(mO, mM, mL, b * _HKV + pair * 2, split, tid, SPLITS, _THREADS)


@cute.jit
def _av_launch(
        mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mPT: cute.Tensor, mLen: cute.Tensor, mT: cute.Tensor,
        mKs: cute.Tensor, mO: cute.Tensor, mM: cute.Tensor, mL: cute.Tensor, scale_log2: Float32, stream,
        WINDOW: Constexpr, TREE: Constexpr, SPLITS: Constexpr, CHUNK: Constexpr):
    C = _cfg(WINDOW)
    args = (mQ, mK, mV, mPT, mLen, mT, mKs, mO, mM, mL, scale_log2, *_layouts(C), WINDOW, TREE, SPLITS, CHUNK)
    if const_expr(WINDOW > 0):
        _av_w_kernel(*args).launch(
            grid=(SPLITS, mLen.shape[0], _HKV // 2), block=(_THREADS, 1, 1), smem=_w_smem_bytes(C), stream=stream,
            use_pdl=True, min_blocks_per_mp=C.OCC, preferred_smem_carveout=100)
    else:
        _av_kernel(*args).launch(
            grid=(_SM * C.OCC // (_HKV // 2) // _VC, 1, _HKV // 2), block=(_BTHREADS, 1, 1),
            smem=_smem_bytes(C), stream=stream, use_pdl=True, min_blocks_per_mp=1, preferred_smem_carveout=100)


def _fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


def _get(WINDOW, TREE, SPLITS, CHUNK):
    key = (WINDOW, TREE, SPLITS, CHUNK)
    fn = _compiled.get(key)
    if fn is None:
        M, D = _M, _D
        tokens, rows, batch, width = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        part = (batch, _HKV, SPLITS, M, D)
        args = [
            _fake(BFloat16, (tokens, _HQ, D), (_HQ * D, D, 1)), _fake(Uint8, (rows, _HKV * D), (_HKV * D, 1)),
            _fake(Uint8, (rows, _HKV * D), (_HKV * D, 1)), _fake(Int32, (batch, width), (cute.sym_int(), 1)),
            _fake(Int32, (batch,), (1,)), _fake(Uint8, (cute.sym_int(), _L), (_L, 1)), _fake(Float32, (), ()),
            _fake(Float32, part, (_HKV * SPLITS * M * D, SPLITS * M * D, M * D, D, 1)),
            _fake(Float32, part[:4], (_HKV * SPLITS * M, SPLITS * M, M, 1)),
            _fake(Float32, part[:4], (_HKV * SPLITS * M, SPLITS * M, M, 1))]
        fn = cute.compile(
            _av_launch, *args, Float32(0.0),
            _stream(), WINDOW, TREE, SPLITS, CHUNK,
            options="--enable-tvm-ffi --ptxas-options '-O1'")
        _compiled[key] = fn
        gc.collect()   # CuTe module cycles must not be collected later, during CUDA graph capture
    return fn


# combine: merge the splits' (O, m, l) per query row, normalize by l and scale by v_scale.

_cb_ONE_WARP_CTAS = 16
_cb_compiled = {}


_cb_ldcg_v4 = _op((Float32, 4), "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", Int64, se=True)
_cb_ldcg_v4_if = _op((Float32, 4), "{\n\t.reg .pred q;\n\tsetp.ne.b32 q, $5, 0;\n\tmov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\t"
                     "mov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t@q ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];\n\t}",
                     "=f,=f,=f,=f,l,r", Int64, Int32, se=True)
_cb_rcp = _op(Float32, "rcp.approx.ftz.f32 $0, $1;", "=f,f", Float32)
_cb_ldg_v2 = _op((Int32, 2), "ld.global.v2.b32 {$0, $1}, [$2];", "=r,=r,l", Int64, se=True)


@dsl_user_op
def _cb_norm_gate(x0, x1, x2, x3, g0, g1, g2, g3, eps, *, loc=None):
    """rms_norm(x) * sigmoid(g) of a head as norm_gate.cuh computes it, its operations in its order (lane dg: its
    threads dg, dg + 8)."""
    b = ["{", ".reg .b32 x<8>, g<8>, s, t;"]
    for j in range(4):
        b += [f"shl.b32 x{2 * j}, ${4 + j}, 16;", f"and.b32 x{2 * j + 1}, ${4 + j}, 0xffff0000;",
              f"shl.b32 g{2 * j}, ${8 + j}, 16;", f"and.b32 g{2 * j + 1}, ${8 + j}, 0xffff0000;"]
    for r, i in (("s", 0), ("t", 4)):
        b += [f"mul.rn.f32 {r}, x{i}, x{i};"] + [f"fma.rn.f32 {r}, x{k}, x{k}, {r};" for k in range(i + 1, i + 4)]
    b += ["add.rn.f32 s, s, t;"]
    for m in (4, 2, 1):
        b += [f"shfl.sync.bfly.b32 t, s, {m}, 0x1f, 0xffffffff;", "add.rn.f32 s, s, t;"]
    b += ["fma.rn.f32 s, s, 0f3C800000, $12;", "rsqrt.approx.f32 s, s;"]
    for i in range(8):
        b += [f"mul.rn.f32 x{i}, x{i}, s;", f"mul.rn.f32 g{i}, g{i}, 0fBFB8AA3B;", f"ex2.approx.f32 g{i}, g{i};",
              f"add.rn.f32 g{i}, g{i}, 0f3F800000;", f"div.approx.f32 g{i}, 0f3F800000, g{i};",
              f"mul.rn.f32 x{i}, x{i}, g{i};"]
    b += [f"cvt.rn.bf16x2.f32 ${j}, x{2 * j + 1}, x{2 * j};" for j in range(4)] + ["}"]
    return _asm_v(
        Int32, 4, [_ir(v, Int32) for v in (x0, x1, x2, x3, g0, g1, g2, g3)] + [_ir(eps, Float32)], "\n\t".join(b),
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,f", True)


def _cb_max_tree(vals):
    while len(vals) > 1:
        vals = [arch.fmax(vals[i], vals[i + 1]) if i + 1 < len(vals) else vals[i] for i in range(0, len(vals), 2)]
    return vals[0]


def _cb_config(SPLITS):
    """(lanes per row over the splits, warps per CTA, splits whose O is loaded unconditionally)."""
    per_thread = 4 if SPLITS <= 16 else 9
    SL = 1
    while SL < 32 and SL * per_thread < SPLITS:
        SL *= 2
    K = (SPLITS + SL - 1) // SL
    return SL, 1 if SL <= 4 else SL // 4, min(2, K) if SPLITS >= 64 else K


@cute.kernel
def _cb_kernel(
        part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, v_scale: cute.Tensor, out: cute.Tensor,
        gate: cute.Tensor, eps: Float32, SPLITS: Constexpr, SL: Constexpr,
        NW: Constexpr, E: Constexpr, GATE: Constexpr):
    RPC = 4 * NW // SL
    K = (SPLITS + SL - 1) // SL
    tidx, _, _ = arch.thread_idx()
    bidx, _, _ = arch.block_idx()
    grp = tidx >> 3
    dg = tidx & 7
    slot = grp % SL
    row = bidx * RPC + grp // SL
    hq = row % _HQ
    t = row // _HQ
    b = t // _L
    r = (t % _L) * _G + hq % _G
    kvh = hq // _G
    vs = _ldg_f32(_addr(v_scale))
    arch.griddepcontrol_wait()
    if const_expr(GATE):
        # The gate (the projection's output, three kernels back) is read after the wait, coherently.
        g_addr = _addr(gate) + (Int64(t) * Int64(gate.stride[0]) + hq * _D + 4 * dg) * 2
        gw = list(_cb_ldg_v2(g_addr)) + list(_cb_ldg_v2(g_addr + 64))
        arch.griddepcontrol_launch_dependents()

    ml0 = ((b * _HKV + kvh) * SPLITS + slot) * _M + r
    m_base = _addr(part_m) + Int64(ml0) * 4
    l_base = _addr(part_l) + Int64(ml0) * 4
    o_base = _addr(part_o) + (Int64(ml0) * _D + 4 * dg) * 4
    neg_inf = Float32(_NEG_INF)
    ms, ls, os, steps = [], [], [], []
    for k in range_constexpr(K):
        full = const_expr((k + 1) * SL <= SPLITS)
        in_range = slot + k * SL < SPLITS
        step = Int32(k * SL * _M) if full else Int32(select_(in_range, Int32(k * SL * _M), Int32(0)))
        steps.append(step)
        mk = _ldg_cg_f32(m_base + step * 4)
        ms.append(mk if full else Float32(select_(in_range, mk, neg_inf)))
        ls.append(_ldg_cg_f32(l_base + step * 4))
        if const_expr(k < E):
            os.append(list(_cb_ldcg_v4(o_base + step * (_D * 4))) + list(_cb_ldcg_v4(o_base + step * (_D * 4) + 128)))
    for k in range_constexpr(E, K):
        take = Int32(select_(ms[k] > neg_inf, Int32(1), Int32(0)))
        os.append(list(_cb_ldcg_v4_if(o_base + steps[k] * (_D * 4), take))
                  + list(_cb_ldcg_v4_if(o_base + steps[k] * (_D * 4) + 128, take)))

    mx = _cb_max_tree(ms)
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            mx = arch.fmax(mx, _shfl_xor_f32(mx, Int32(off)))
    warp = tidx >> 5
    lane = tidx & 31
    if const_expr(SL > 4):
        smem = cutlass.memory.SmemAllocator()
        red_m = smem.allocate_array(Float32, num_elems=NW, byte_alignment=16).toint()
        red_o = smem.allocate_array(Float32, num_elems=NW * 72, byte_alignment=16).toint()
        if lane == 0:
            _sts_f32(red_m + warp * 4, mx)
        arch.barrier()
        for w in range_constexpr(NW):
            mx = arch.fmax(mx, _lds_f32(red_m + w * 4))

    acc = [Float32(0.0)] * 8
    lsum = Float32(0.0)
    zero = Float32(0.0)
    for k in range_constexpr(K):
        live = ms[k] > neg_inf
        w = _ex2(arch.fmax(ms[k] - mx, neg_inf))
        lsum = lsum + w * Float32(select_(live, ls[k], zero))
        for i in range_constexpr(8):
            acc[i] = acc[i] + w * Float32(select_(live, os[k][i], zero))
    for off in (8, 16):
        if const_expr(off < 8 * SL):
            lsum = lsum + _shfl_xor_f32(lsum, Int32(off))
            for i in range_constexpr(8):
                acc[i] = acc[i] + _shfl_xor_f32(acc[i], Int32(off))
    if const_expr(SL > 4):
        if lane < 8:
            for i in range_constexpr(8):
                _sts_f32(red_o + (warp * 72 + dg * 9 + i) * 4, acc[i])
            _sts_f32(red_o + (warp * 72 + dg * 9 + 8) * 4, lsum)
        arch.barrier()
        for i in range_constexpr(8):
            acc[i] = _lds_f32(red_o + (dg * 9 + i) * 4)
        lsum = _lds_f32(red_o + (dg * 9 + 8) * 4)
        for w in range_constexpr(1, NW):
            for i in range_constexpr(8):
                acc[i] = acc[i] + _lds_f32(red_o + (w * 72 + dg * 9 + i) * 4)
            lsum = lsum + _lds_f32(red_o + (w * 72 + dg * 9 + 8) * 4)

    inv = vs * _cb_rcp(lsum)
    o = [acc[i] * inv for i in range(8)]
    ow = [_pack_bf16x2(o[2 * j], o[2 * j + 1]) for j in range(4)]
    if const_expr(GATE):
        ow = _cb_norm_gate(*ow, *gw, eps)
    stores = slot == 0 if const_expr(SL <= 4) else tidx < 8
    if stores:
        dst = _addr(out) + (Int64(row) * _D + 4 * dg) * 2
        _stg_v2(dst, ow[0], ow[1])
        _stg_v2(dst + 64, ow[2], ow[3])


@cute.jit
def _cb_launch(
        part_o: cute.Tensor, part_m: cute.Tensor, part_l: cute.Tensor, v_scale: cute.Tensor, out: cute.Tensor,
        gate: cute.Tensor, eps: Float32, stream, SPLITS: Constexpr,
        SL: Constexpr, NW: Constexpr, E: Constexpr, GATE: Constexpr):
    rpc = 4 * NW // SL
    smem = (NW + NW * 72) * 4 + 32 if const_expr(SL > 4) else 0
    bound = dict(min_blocks_per_mp=_cb_ONE_WARP_CTAS, preferred_smem_carveout=100) if const_expr(NW == 1) else {}
    _cb_kernel(part_o, part_m, part_l, v_scale, out, gate, eps, SPLITS, SL, NW, E, GATE).launch(
        grid=(out.shape[0] * (_HQ // rpc), 1, 1), block=(32 * NW, 1, 1), smem=smem, stream=stream, use_pdl=True,
        **bound)


def _cb_get(SPLITS, GATE=False):
    SL, NW, E = _cb_config(SPLITS)
    key = (SPLITS, GATE)
    if key not in _cb_compiled:
        B = cute.sym_int()
        po = _fake(Float32, (B, _HKV, SPLITS, _M, _D), (_HKV * SPLITS * _M * _D, SPLITS * _M * _D, _M * _D, _D, 1))
        ml = [_fake(Float32, (B, _HKV, SPLITS, _M), (_HKV * SPLITS * _M, SPLITS * _M, _M, 1)) for _ in range(2)]
        vs = _fake(Float32, (), (), 4)
        out = _fake(BFloat16, (cute.sym_int(), _HQ * _D), (_HQ * _D, 1))
        gate = _fake(BFloat16, (cute.sym_int(), _HQ * _D), (cute.sym_int64(divisibility=8), 1))
        _cb_compiled[key] = cute.compile(
            _cb_launch, po, ml[0], ml[1], vs, out, gate, Float32(0.0),
            _stream(), SPLITS, SL, NW, E, GATE,
            options="--enable-tvm-ffi")
        gc.collect()
    return _cb_compiled[key]


# Host side.

_ones = {}
_no_tree = {}


def _device_index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


def prepare_muse_spark_verify_attention(device: torch.device) -> None:
    """Allocate the unit kv scale used when a layer has none (outside graph capture)."""
    i = _device_index(torch.device(device))
    if i not in _ones:
        _ones[i] = torch.ones((), dtype=torch.float32, device=torch.device("cuda", i))
        _no_tree[i] = torch.zeros((1, _L), dtype=torch.uint8, device=torch.device("cuda", i))


@cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@cache
def _device_supported(device_index: int) -> bool:
    props = torch.cuda.get_device_properties(device_index)
    return (props.major, props.minor) == (9, 0) and props.multi_processor_count == _SM


def muse_spark_verify_attention_supported(
        *, num_q_heads: int, num_kv_heads: int, head_dim: int, q_len: int, page_size: int,
        kv_dtype: torch.dtype) -> bool:
    return (head_dim == _D and q_len == _L and num_q_heads == _G * num_kv_heads and num_kv_heads == _HKV
            and page_size == 1 and kv_dtype == torch.float8_e4m3fn and _device_supported(torch.cuda.current_device()))


def compile_muse_spark_verify_attention(*, plan_batches: list[int], windows: tuple[int, ...], tree: bool) -> None:
    """Compile, outside graph capture, the kernels of calls planned for these batch sizes."""
    for batch in plan_batches:
        for window in windows:
            splits, chunk = _launch_config(window, batch)
            _get(window, tree, splits, chunk)
            _cb_get(splits)


def muse_spark_verify_attention(
        *, q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor,
        cache_seqlens: torch.Tensor, window: int, softmax_scale: float, k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None, gate: Optional[torch.Tensor] = None,
        gate_eps: float = 0.0, tree_mask: Optional[torch.Tensor] = None,
        plan_batch: Optional[int] = None) -> torch.Tensor:
    """Causal attention of 8-token verify blocks over a page-size-1 FP8 E4M3 KV cache.

    q: bf16 [B * 8, Hq, 64]; k_cache, v_cache: e4m3 [slots, ..., Hkv, 64]; page_table int32 [B, width]; cache_seqlens
    int32 [B] (keys, the block included); window: keys a query sees, itself included (0: all). Returns bf16 [B * 8,
    Hq * 64], or with gate rms_norm(that per head, gate_eps) * sigmoid(gate). tree_mask: uint8 [>= B, 8], bit i of row j
    when query j sees block key i (parents first), query j at cache_seqlens - 8 + popcount - 1; masks (2 << j) - 1 give
    the causal result bit for bit. plan_batch: split keys as for that many requests (a CUDA graph's padded B).
    """
    hq, hkv = q.shape[1], k_cache.shape[-2]
    batch = cache_seqlens.shape[0]
    dev = q.device
    splits, chunk = _launch_config(window, batch if plan_batch is None else plan_batch)
    part_o = torch.empty((batch, hkv, splits, _M, _D), dtype=torch.float32, device=dev)
    part_m = torch.empty((batch, hkv, splits, _M), dtype=torch.float32, device=dev)
    part_l = torch.empty((batch, hkv, splits, _M), dtype=torch.float32, device=dev)
    k_scale = _ones[dev.index] if k_scale is None else k_scale.reshape(())
    v_scale = _ones[dev.index] if v_scale is None else v_scale.reshape(())
    _get(window, tree_mask is not None, splits, chunk)(
        q, k_cache.view(torch.uint8).view(-1, hkv * _D), v_cache.view(torch.uint8).view(-1, hkv * _D), page_table,
        cache_seqlens, _no_tree[dev.index] if tree_mask is None else tree_mask, k_scale, part_o, part_m, part_l,
        softmax_scale * math.log2(math.e))
    if out is None:
        out = torch.empty((q.shape[0], hq * _D), dtype=torch.bfloat16, device=dev)
    out2 = out.view(q.shape[0], hq * _D)
    _cb_get(splits, gate is not None)(
        part_o, part_m, part_l, v_scale, out2, out2 if gate is None else gate, gate_eps)
    return out
