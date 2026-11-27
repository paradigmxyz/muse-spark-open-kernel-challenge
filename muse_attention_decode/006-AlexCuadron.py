# okc: problem=muse_attention_decode
"""Attention routes, later sections override earlier ones. First route, duo backbone (duo-w1): one Triton launch per call.

grid = (S splits, B * Hkv/2 head pairs). Every CTA owns one request b, one pair of KV heads (both heads per CTA:
page-size-1 rows are 128 B = full lines), and one contiguous chunk of the request's cached keys.
  prologue : q rmsnorm (+RoPE on sliding) -> E4M3 (FA3-style fp8 query; qk factor folded into the score scale)
  attention: page-table gather -> K,V (fp8) ; QK^T fp8 MMA, P.V fp16 MMA, online softmax (exp2)
  new tokens: the LAST split CTA of each (b, pair) normalizes/ropes/rounds the block's new K,V, stores them to the
             cache (exactly one writer per row) and attends them from registers (causal inside the block)
  combine  : fp32 partials (m, l, acc) -> workspace; self-resetting atomic counter per (b, pair); the last-arriving
             CTA merges all S splits and applies rmsnorm(a) * sigmoid(gate) -> BF16 out.
Graph-safe: no host sync, no data-dependent allocation; S/BLOCK depend only on shapes/config.
"""
from typing import TypedDict

import torch
import triton
import triton.language as tl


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


LOG2E = 1.4426950408889634
# fp32 -> E4M3: hardware RNE cvt on the GPU; exact software RNE under the CPU interpreter (its cast drops the
# mantissa carry, PITFALLS.md #1). Both are round-to-nearest-even with saturation to +-448.
try:  # (w4 RISK F2) interpreter flag from triton.knobs (no process-environment access in the submission)
    _INTERP_MODE = bool(triton.knobs.runtime.interpret)
except AttributeError:  # older Triton
    _INTERP_MODE = not torch.cuda.is_available()
HW_CVT = tl.constexpr(not _INTERP_MODE)


@triton.jit
def _to_e4m3(x, HW: tl.constexpr = HW_CVT):
    # round to the E4M3 grid in fp32 first (exact afterwards; PITFALLS.md #1), round-half-to-EVEN like torch's
    # .to(float8_e4m3fn) ((w4): bf16 inputs hit exact ties ~3 % of the time). The grid step 2^(e-3) and its inverse
    # are built from exponent bits (exact, no division / no MUFU.EX2 approximation).
    if HW:  # GPU: cvt.rn.satfinite.e4m3x2.f32 (hardware RNE, 1 instruction / 2 values), same result
        return x.to(tl.float8e4nv)  # cvt.rn.satfinite saturates to +-448 itself (same bits for non-NaN x)
    bits = x.to(tl.int32, bitcast=True)
    e = tl.maximum(((bits >> 23) & 255) - 127, -6)
    step = ((e + 124) << 23).to(tl.float32, bitcast=True)    # 2^(e-3)
    istep = ((130 - e) << 23).to(tl.float32, bitcast=True)   # 2^(3-e)
    r = x * istep  # exact, |r| < 16
    f = tl.floor(r + 0.5)
    odd = (f - 2.0 * tl.floor(f * 0.5)) != 0.0
    f = tl.where(((f - r) == 0.5) & odd, f - 1.0, f)
    y = tl.minimum(tl.maximum(f * step, -448.0), 448.0)
    return y.to(tl.float8e4nv)


@triton.jit
def _gpu_fence(HW: tl.constexpr = HW_CVT):
    """(duo2) per-thread fence.acq_rel.gpu: every thread's own partial stores / red.adds are performed at GPU scope
    before the CTA barrier and the single-thread acq_rel counter atomic (threadFenceReduction pattern). Without it a
    warp's red.adds can still be in flight when thread 0 releases the counter -> the last arriver reads a partial sum
    (seen on B200: test 10 flaky 0.20-0.37 rel-L2). No-op under the CPU interpreter."""
    if HW:
        tl.inline_asm_elementwise("fence.acq_rel.gpu;\n\tmov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _rel_sync():
    _gpu_fence()
    tl.debug_barrier()


@triton.jit
def _acq_sync():
    tl.debug_barrier()
    _gpu_fence()


@triton.jit
def _aud_trap():
    """(aud-attn) device trap: the end of a bounded wait (a genuine deadlock)."""
    tl.inline_asm_elementwise("trap;\n\tmov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _cos_sin(ang, HW: tl.constexpr = HW_CVT):
    """(rope sprint) GPU: the seed's Cody-Waite reduction below, then MUFU cos.approx/sin.approx.ftz.f32 on |r| <= pi
    (abs err ~2^-20.9 there; 2 MUFU + 2 FMUL.RZ per angle instead of 2 x 8 FFMA polynomials). CPU: the seed's polynomial."""
    if HW:
        k = tl.floor(ang * 0.15915493667125702 + 0.5)
        r = tl.fma(-k, 6.28125, ang)
        r = tl.fma(-k, 0.0019353071693331003, r)
        r = tl.fma(-k, 1.0253131677018246e-11, r)
        cs = tl.inline_asm_elementwise("cos.approx.ftz.f32 $0, $1;", "=f,f", [r], dtype=tl.float32, is_pure=True, pack=1)
        sn = tl.inline_asm_elementwise("sin.approx.ftz.f32 $0, $1;", "=f,f", [r], dtype=tl.float32, is_pure=True, pack=1)
        return cs, sn
    return _cos_sin_poly(ang)


@triton.jit
def _cos_sin_poly(ang):
    """cos/sin of fp32 angles (|ang| <~ 1e6): Cody-Waite reduction by 2*pi (3-term split, fma) to |r| <= pi, then
    shared Taylor polynomials in r^2 (abs err < 1e-6; libdevice cosf+sinf cost ~2.5x the instructions)."""
    k = tl.floor(ang * 0.15915493667125702 + 0.5)
    r = tl.fma(-k, 6.28125, ang)
    r = tl.fma(-k, 0.0019353071693331003, r)
    r = tl.fma(-k, 1.0253131677018246e-11, r)
    z = r * r
    sp = -7.647163731819816e-13
    sp = tl.fma(sp, z, 1.6059043836821613e-10)
    sp = tl.fma(sp, z, -2.505210838544172e-08)
    sp = tl.fma(sp, z, 2.755731922398589e-06)
    sp = tl.fma(sp, z, -0.0001984126984126984)
    sp = tl.fma(sp, z, 0.008333333333333333)
    sp = tl.fma(sp, z, -0.16666666666666666)
    sn = tl.fma(sp * z, r, r)
    cp = 4.779477332387385e-14
    cp = tl.fma(cp, z, -1.1470745597729725e-11)
    cp = tl.fma(cp, z, 2.08767569878681e-09)
    cp = tl.fma(cp, z, -2.755731922398589e-07)
    cp = tl.fma(cp, z, 2.48015873015873e-05)
    cp = tl.fma(cp, z, -0.001388888888888889)
    cp = tl.fma(cp, z, 0.041666666666666664)
    cp = tl.fma(cp, z, -0.5)
    cs = tl.fma(cp, z, 1.0)
    return cs, sn


@triton.jit
def _exp2_f16(x, USE_ASM: tl.constexpr):
    # (w3) x: fp16 (<= 0 or -inf). GPU: ex2.approx.f16x2 (2 results per MUFU op); CPU interpreter: exp2.
    if USE_ASM:
        return tl.inline_asm_elementwise("ex2.approx.f16x2 $0, $1;", "=r,r", [x], dtype=tl.float16,
                                         is_pure=True, pack=2)
    else:
        return tl.exp2(x.to(tl.float32)).to(tl.float16)


@triton.jit
def _update16(s16, v16, m, l, acc, USE_ASM: tl.constexpr, PSHIFT: tl.constexpr = 8.0):
    # (w3) f16 online softmax step; s16: [M, N] fp16 scores in log2 units (masked = -inf); m, l fp32 [M]
    # (w4 RISK F1) exponent shifted by +PSHIFT: P = 2^(s - m + 8) in [0, 256] keeps tail keys out of the fp16 subnormal
    # range; the factor 2^8 is common to l and acc (and to every split's partial), so o = acc / l is unchanged.
    m_new = tl.maximum(m, tl.max(s16, 1).to(tl.float32))
    alpha = tl.exp2(m - m_new)
    p = _exp2_f16(s16 - (m_new - PSHIFT).to(tl.float16)[:, None], USE_ASM)
    l = l * alpha + tl.sum(p, 1).to(tl.float32)
    acc = acc * alpha[:, None] + tl.dot(p, v16)
    return m_new, l, acc


@triton.jit
def _norm_rope_x(x, xp, d, ROPE: tl.constexpr, cs, sn):
    """rmsnorm (fp32, eps 1e-5) of preloaded [R, 64] rows x (+ interleaved RoPE: xp = partner elements)."""
    rr = tl.rsqrt(tl.sum(x * x, axis=1) / 64.0 + 1e-5)
    xn = x * rr[:, None]
    if ROPE:
        sign = tl.where((d % 2) == 0, -1.0, 1.0)
        xn = xn * cs + sign[None, :] * (xp * rr[:, None]) * sn
    return xn


@triton.jit
def _atomic_combine2(o, l, m, acc_ptr, l_ptr, cnt, bp, r2, d, vscale, gt2, out_ptr, b, h0,
                     S: tl.constexpr, RPV: tl.constexpr, MREF: tl.constexpr, L: tl.constexpr, HQ: tl.constexpr,
                     HKV: tl.constexpr, G: tl.constexpr):
    """(w4) fixed-reference red.add combine on combined rows [2*RPV, 64] (o unnormalised acc, l, m)."""
    f = tl.exp2(tl.minimum(m - MREF, 100.0))
    ri = bp.to(tl.int64) * (2 * RPV) + r2
    o_ptr = acc_ptr + ri[:, None] * 64 + d[None, :]
    tl.atomic_add(o_ptr, o * f[:, None], sem="relaxed", scope="gpu")
    tl.atomic_add(l_ptr + ri, l * f, sem="relaxed", scope="gpu")
    _rel_sync()
    arrived = tl.atomic_add(cnt, 1, sem="acq_rel", scope="gpu")
    if arrived == S - 1:
        _acq_sync()
        A = tl.load(o_ptr, cache_modifier=".cg")
        LS = tl.load(l_ptr + ri, cache_modifier=".cg")
        # (duo2) LS is REPLICATED across threads (every thread holding a column of row r loads l[r]) while only one
        # owner thread re-zeroes l[r]: without this barrier a lagging warp can read the owner's 0 -> LS = 0 for part of
        # a row -> mixed scales inside the rmsnorm -> 0.4 rel-L2 (flaky on B200). All reads complete before any reset.
        tl.debug_barrier()
        tl.store(o_ptr, tl.zeros([2 * RPV, 64], tl.float32))
        tl.store(l_ptr + ri, tl.zeros([2 * RPV], tl.float32))
        tl.store(cnt, 0)  # self-reset for the next replay
        _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, L, HQ, HKV, G, RPV)


@triton.jit
def _store_partial2(o_base, ml_base, slot, A, LS, M, d, RPV: tl.constexpr):
    r2 = tl.arange(0, 2 * RPV)
    r0 = slot.to(tl.int64) * (2 * RPV) + r2
    tl.store(o_base + r0[:, None] * 64 + d[None, :], (A / tl.where(LS > 0, LS, 1.0)[:, None]).to(tl.float32))
    tl.store(ml_base + r0 * 2, M)
    tl.store(ml_base + r0 * 2 + 1, LS)


@triton.jit
def _merge(o_base, ml_base, first, count, d, RPV: tl.constexpr, SB: tl.constexpr):
    """merge `count` compact slots starting at `first`; returns (m, l, acc) over the 2*RPV combined rows."""
    R2: tl.constexpr = 2 * RPV
    r2 = tl.arange(0, R2)
    M = tl.full([R2], -1e30, tl.float32)
    LS = tl.zeros([R2], tl.float32)
    A = tl.zeros([R2, 64], tl.float32)
    for j0 in range(0, count, SB):
        jj = j0 + tl.arange(0, SB)
        jm = jj < count
        j = (first + jj).to(tl.int64)
        ri = j[:, None] * R2 + r2[None, :]  # [SB, R2]
        m2 = jm[:, None]
        ms = tl.load(ml_base + ri * 2, mask=m2, other=-1e30, cache_modifier=".cg")
        ls = tl.load(ml_base + ri * 2 + 1, mask=m2, other=0.0, cache_modifier=".cg")
        os = tl.load(o_base + ri[:, :, None] * 64 + d[None, None, :], mask=m2[:, :, None], other=0.0,
                     cache_modifier=".cg").to(tl.float32)
        n = tl.maximum(M, tl.max(ms, axis=0))
        w = tl.exp2(ms - n[None, :]) * ls
        e = tl.exp2(M - n)
        LS = LS * e + tl.sum(w, axis=0)
        A = A * e[:, None] + tl.sum(os * w[:, :, None], axis=0)
        M = n
    return M, LS, A


@triton.jit
def _epilogue2(A, LS, vscale, gt, out_ptr, b, h0, d, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
               G: tl.constexpr, RPV: tl.constexpr):
    """rmsnorm(a) * sigmoid(gate) -> BF16 for the 2*RPV combined rows (row = head*RPV + token*G + g)."""
    r2 = tl.arange(0, 2 * RPV)
    hh = r2 // RPV
    rr = r2 % RPV
    tok = (b * L + rr // G).to(tl.int64)
    qh = (h0 + hh) * G + rr % G
    o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
    o = o * tl.rsqrt(tl.sum(o * o, axis=1) / 64.0 + 1e-5)[:, None]
    o = o * tl.sigmoid(gt)
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], o.to(tl.bfloat16))


@triton.jit
def _w2_opaque(x, HW: tl.constexpr = HW_CVT):
    """(r4c) identity the compiler cannot rematerialize (keeps a cheap 1-D computation from being re-done in the
    consumer's replicated layout)."""
    if HW:
        return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=False, pack=1)
    return x


@triton.jit
def _cl_base(PARTB: tl.constexpr):
    """(r4c) 32-bit shared address of this CTA's partial region: the last PARTB bytes of the dynamic shared memory
    (the launch requests Triton's own size + PARTB, so the region never overlaps Triton's buffers)."""
    return tl.inline_asm_elementwise(
        "{\n\t.reg .u32 t;\n\tmov.u32 t, %dynamic_smem_size;\n\tmov.u32 $0, global_smem;\n\tadd.u32 $0, $0, t;\n\t"
        "sub.u32 $0, $0, $1;\n\t}", "=r,r", [tl.full([], PARTB, tl.int32)], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _cl_st(addr, x):
    tl.inline_asm_elementwise("st.shared.f32 [$1], $2;\n\tmov.u32 $0, 0;", "=r,r,f", [addr, x], dtype=tl.int32,
                              is_pure=False, pack=1)


@triton.jit
def _cl_ld(addr, rank):
    return tl.inline_asm_elementwise(
        "{\n\t.reg .u32 ra;\n\tmapa.shared::cluster.u32 ra, $1, $2;\n\tld.shared::cluster.f32 $0, [ra];\n\t}",
        "=f,r,r", [addr, rank], dtype=tl.float32, is_pure=False, pack=1)


@triton.jit
def _cl_arrive():
    tl.inline_asm_elementwise("barrier.cluster.arrive.release;\n\tmov.u32 $0, 0;", "=r", [], dtype=tl.int32,
                              is_pure=False, pack=1)


@triton.jit
def _cl_wait():
    tl.inline_asm_elementwise("barrier.cluster.wait.acquire;\n\tmov.u32 $0, 0;", "=r", [], dtype=tl.int32,
                              is_pure=False, pack=1)


@triton.jit
def _r3_v16(v, VALU: tl.constexpr, HW: tl.constexpr = HW_CVT):
    """(r3c) E4M3 -> fp16 for P.V. VALU: integer-pipe bit move, f16 bits = sign<<15 | (x & 0x7F) << 7 = (V * 2^-8)
    exactly (E4M3 subnormals -> fp16 subnormals); keeps the F2FP/MUFU pipe free for the softmax. Else: cvt (exact)."""
    if VALU:
        if HW:
            return tl.inline_asm_elementwise(
                "{\n\t.reg .b32 t0, t1, u0, u1;\n\t"
                "prmt.b32 t0, $2, 0, 0x1404;\n\tprmt.b32 t1, $2, 0, 0x3424;\n\t"
                "shr.b32 u0, t0, 1;\n\tshr.b32 u1, t1, 1;\n\t"
                "and.b32 u0, u0, 0x3FFF3FFF;\n\tand.b32 u1, u1, 0x3FFF3FFF;\n\t"
                "and.b32 t0, t0, 0x80008000;\n\tand.b32 t1, t1, 0x80008000;\n\t"
                "or.b32 $0, u0, t0;\n\tor.b32 $1, u1, t1;\n\t}",
                "=r,=r,r", [v.to(tl.uint8, bitcast=True)], dtype=tl.float16, is_pure=True, pack=4)
        else:
            return (v.to(tl.float32) * 0.00390625).to(tl.float16)
    else:
        return v.to(tl.float16)


@triton.jit
def _r5_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, MASKED: tl.constexpr, VALU: tl.constexpr,
             EX16: tl.constexpr, LS16: tl.constexpr = False, LMMA: tl.constexpr = False):
    """(r5c) H16 tile with half the MUFU work on sm_90 (conversion pipe 16 lanes/clk/SM): P = 2^(s - m + 8) by
    ex2.approx.f16x2 (2 results per MUFU op). EX16 1: fp32 scores, exponent argument (in [-inf, 8], fp16 ulp <= 2^-7)
    packed to f16x2 (1 F2FP per 2 values, as the P pack it replaces): 50 -> 34 conversion-pipe ops per thread per tile.
    EX16 2: fp16 QK accumulation (QGMMA f16) and fp16 argument math (HFMA2): no F2FP at all (~18 ops), coarser scores."""
    if EX16 == 2:
        raw = tl.dot(q8, tl.trans(k), out_dtype=tl.float16)
        if MASKED:
            raw = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), raw, float("-inf"))
        m_new = tl.maximum(m, tl.max(raw, 1).to(tl.float32) * qk_scale)
        arg = raw * qk_scale.to(tl.float16) - (m_new - 8.0).to(tl.float16)[:, None]
    else:
        raw = tl.dot(q8, tl.trans(k))
        if MASKED:
            raw = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), raw, float("-inf"))
        m_new = tl.maximum(m, tl.max(raw, 1) * qk_scale)
        arg = (raw * qk_scale - (m_new - 8.0)[:, None]).to(tl.float16)
    alpha = tl.exp2(m - m_new)
    p = _exp2_f16(arg, HW_CVT)
    if LMMA:  # (r6c) row sums on the tensor core: l [R, 16] += P . ones (every column = the row sum; fp32 accumulate)
        l = tl.dot(p, tl.full([p.shape[1], 16], 1.0, tl.float16), l * alpha[:, None])
    elif LS16:  # (r6c) per-tile row sum in fp16 (HADD2, 2 per op; P <= 256, 64 keys -> <= 16384, rel err ~1e-3), fp32 across tiles
        l = l * alpha + tl.sum(p, 1).to(tl.float32)
    else:
        l = l * alpha + tl.sum(p.to(tl.float32), 1)
    acc = acc * alpha[:, None] + tl.dot(p, _r3_v16(v, VALU))
    return m_new, l, acc


@triton.jit
def _r3_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, MASKED: tl.constexpr, VALU: tl.constexpr):
    raw = tl.dot(q8, tl.trans(k))
    if MASKED:
        raw = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), raw, float("-inf"))
    m_new = tl.maximum(m, tl.max(raw, 1) * qk_scale)
    alpha = tl.exp2(m - m_new)
    p = tl.exp2(raw * qk_scale - (m_new - 8.0)[:, None])  # P = 2^(s - m + 8) in [0, 256]: one FFMA + one MUFU
    l = l * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), _r3_v16(v, VALU))
    return m_new, l, acc


@triton.jit
def _r1_pv(p, v, HW: tl.constexpr = HW_CVT):
    """(r1c) P.V with P = 2^score unnormalised (range 2^-73..2^73): bf16 operands on the GPU (exponent range of fp32;
    E4M3 V is exact in bf16), fp32 under the CPU interpreter (its bf16 dot is broken, PITFALLS #2)."""
    if HW:
        return tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
    else:
        return tl.dot(p.to(tl.float32), v.to(tl.float32))


@triton.jit
def _r1_tile(q8, k, v, tcur, c1, rstart, l, acc, qk_scale, MASKED: tl.constexpr):
    sc = tl.dot(q8, tl.trans(k)) * qk_scale
    p = tl.exp2(sc)
    if MASKED:
        p = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), p, 0.0)
    return l + tl.sum(p, 1), acc + _r1_pv(p, v)


@triton.jit
def _w2_red4(base, rr, x, R: tl.constexpr, HW: tl.constexpr = HW_CVT):
    """(r1c) fire-and-forget fp32 add of x [R, 64] into rows rr of a [*, 64] fp32 buffer with red.global.add.v4.f32
    (one 16-B L2 atomic per 4 columns instead of 4 scalar ones). Interpreter: tl.atomic_add."""
    if HW:
        xe, xo = tl.split(tl.reshape(x, (R, 32, 2)))   # columns 2j, 2j+1
        x0, x2 = tl.split(tl.reshape(xe, (R, 16, 2)))  # columns 4i, 4i+2
        x1, x3 = tl.split(tl.reshape(xo, (R, 16, 2)))  # columns 4i+1, 4i+3
        p = base + rr[:, None] * 64 + (tl.arange(0, 16) * 4)[None, :]
        tl.inline_asm_elementwise("red.relaxed.gpu.global.add.v4.f32 [$1], {$2, $3, $4, $5};\n\tmov.u32 $0, 0;",
                                  "=r,l,f,f,f,f", [p.to(tl.int64), x0, x1, x2, x3], dtype=tl.int32, is_pure=False, pack=1)
    else:
        tl.atomic_add(base + rr[:, None] * 64 + tl.arange(0, 64)[None, :], x, sem="relaxed", scope="gpu")


@triton.jit
def _w2_redbf(base, rr, x, R: tl.constexpr):
    """(r5c) fire-and-forget bf16x2 add of x [R, 64] (fp32, rounded RN to bf16) into rows rr of a bf16 [*, 64] buffer
    (GPU only)."""
    xe, xo = tl.split(tl.reshape(x, (R, 32, 2)))   # columns 2j, 2j+1
    pe = base + rr[:, None] * 64 + (tl.arange(0, 32) * 2)[None, :]
    tl.inline_asm_elementwise(
        "{\n\t.reg .b32 t;\n\tcvt.rn.bf16x2.f32 t, $3, $2;\n\tred.relaxed.gpu.global.add.noftz.bf16x2 [$1], t;\n\t"
        "mov.u32 $0, 0;\n\t}", "=r,l,f,f", [pe.to(tl.int64), xe, xo], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _w2_norm_rope(x, cs, sn, NR: tl.constexpr):
    """rmsnorm (fp32, eps 1e-5) + interleaved RoPE of [NR, 64] rows; cs/sn [NR, 32] per pair (2i, 2i+1)."""
    rr = tl.rsqrt(tl.sum(x * x, axis=1) / 64.0 + 1e-5)
    xn = x * rr[:, None]
    xe, xo = tl.split(tl.reshape(xn, (NR, 32, 2)))
    return tl.reshape(tl.join(xe * cs - xo * sn, xo * cs + xe * sn), (NR, 64))


@triton.jit
def _w2_l2_prefetch(ptrs, HW: tl.constexpr = HW_CVT):
    if HW:
        tl.inline_asm_elementwise("prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32,
                                  is_pure=False, pack=1)


@triton.jit
def _w2_epi(A, LS, vscale, gt, ob, FSIG: tl.constexpr = False, HW: tl.constexpr = HW_CVT):
    o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
    o = o * tl.rsqrt(tl.sum(o * o, axis=1) / 64.0 + 1e-5)[:, None]
    if FSIG and HW:  # (r4c) sigmoid(x) = 0.5 + 0.5 tanh(x / 2): one MUFU.TANH (abs err ~2^-11) instead of ex2 + IEEE div
        th = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [gt.to(tl.float32) * 0.5], dtype=tl.float32,
                                       is_pure=True, pack=1)
        o = o * tl.fma(th, 0.5, 0.5)
    else:
        o = o * tl.sigmoid(gt.to(tl.float32))
    tl.store(ob, o.to(tl.bfloat16))


_W2_SMS = {}


def _w2_sms(dev):
    n = _W2_SMS.get(str(dev))
    if n is None:
        n = torch.cuda.get_device_properties(dev).multi_processor_count
        _W2_SMS[str(dev)] = n
    return n


def _w2_occupancy(ck, warps, dev):
    ck._init_handles()
    props = torch.cuda.get_device_properties(dev)
    regs = max(1, int(ck.n_regs))
    rr = (regs + 7) // 8 * 8
    by_reg = 65536 // (rr * 32 * warps)
    smem = int(getattr(ck.metadata, "shared", 0) or 0)
    smcap = int(getattr(props, "shared_memory_per_multiprocessor", 0) or 233472)
    by_smem = smcap // (smem + 1024)
    by_thr = 2048 // (32 * warps)
    return min(by_reg, by_smem, by_thr, 32), int(getattr(ck, "n_spills", 0) or 0), regs


_INV = {}


def _inv_freq_table(theta, dev):
    key = (float(theta), str(dev))
    t = _INV.get(key)
    if t is None:
        t = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
        _INV[key] = t
    return t


_INTERP = _INTERP_MODE


# =====================================================================================================================
# (duo2-w3) FULL-LAYER DECODE (L == 1, window == 0, G == 8): self-contained block (merge rule: _w3_ prefix, one
# dispatch line in kernel_fn). Shared seed helpers are only CALLED (_to_e4m3, _norm_rope_x, _cos_sin, _epilogue2,
# _store_partial2, _merge, _atomic_combine2, _rel_sync, _acq_sync, _fused_dec), never edited.
# Plan per batch class (shape only): CTAs = cta_per_sm x SM count (one resident wave), BLOCK_N keys/tile, warps,
# pipeline stages, maxnreg; core: "lean" (_w3_fd_lean, fixed-reference softmax) or the seed _fused_dec core
# (swap = keys-on-M wgmma/tcgen05 tile, else 16-row mma.sync tile).
# B200 sweeps (jobs item5-duo2-w3-1025051109-mnu, -1025052546-ygy; seed 22.6/139.3/260.0 us B1/B16/B32):
#   seed core noswap (16-row mma.sync tile) st7 2 CTA/SM: 18.4/98.3/172.1; lean noswap: 2 CTA/SM 18.4/94.2/159.7,
#   1 CTA/SM 16.4/108.5/215.0. The seed swap tile's per-tile cross-thread max/sum reductions over keys (104 SHFL +
#   14 BAR per 64-key tile on sm_100) are its latency chain; the lean core has no per-tile reduction at all.
# =====================================================================================================================
W3_FULL_DEC = {
    # (0003) back to the B200-measured 0001 configs (job ygy: 16.4 / 94.2 / 159.7 us); QLATE (loop-carried q8 ->
    # per-tile layout conversion, +200 SASS/tile) and BAL regressed in lead-0004 (18.4 / 110.6 / 198.6 us).
    "small": {"cta_per_sm": 1, "block_n": 64, "warps": 4, "stages": 9, "maxnreg": None, "swap": False, "lean": True,
              "x": True, "vx": True, "kx": False, "fixch": True, "npf": 2},
    "large": {"cta_per_sm": 2, "block_n": 64, "warps": 4, "stages": 7, "maxnreg": None, "swap": False, "lean": True,
              "x": True, "vx": True, "kx": False, "fixch": True, "npf": 2,
              # (d2f6-w1) flat length-balanced partition (_w3_fd_flat): ovh = restart charge (tiles) per request,
              # npf2 = L2 prefetch of the 2nd touched request's first tiles, fsb = merge slots per load
              "flat": True, "ovh": 12, "npf2": 0, "fsb": 16, "lf": True, "p32": True,
              "eq": True, "nz": True},  # (d2f6-w3 fdtail-0001) eq / nz, see _w3_fd_flat
    # (d2f6-w2 w2mlp-0001) B*Hkv/2 >= 32 (full decode B32): 128-key tiles, 2 smem K/V buffers (2 x 32 KB in flight per
    # CTA vs 3 x 16 KB); half the per-tile pt-wait / barrier chain. B200 (H200 plan, read flush): FIXCH fd32 -3.2..-3.7 %
    # (jobs ufu, lcy, tab). With the flat partition (d2f6-w1) ovh is in tiles -> 6 x 128 keys = the large class's 12 x 64.
    "xlarge": {"cta_per_sm": 2, "block_n": 128, "warps": 4, "stages": 5, "maxnreg": None, "swap": False, "lean": True,
               "x": True, "vx": True, "kx": False, "fixch": True, "npf": 2,
               "flat": True, "ovh": 6, "npf2": 0, "fsb": 16, "lf": True, "p32": True,
              "eq": True, "nz": True},  # (d2f6-w3 fdtail-0001) eq / nz, see _w3_fd_flat
}
W3_COMBINE_MAX_GROUPS = 4  # red.add fixed-reference combine iff B*Hkv/2 < 4 (as the seed)
W3_GROUP = 32              # tree combine: split-group size; SB splits per merge load
W3_SB = 32
_W3_NSM = {}


def _w3_num_sms(dev):
    if dev.type != "cuda":
        return 132
    k = str(dev)
    if k not in _W3_NSM:
        _W3_NSM[k] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _W3_NSM[k]


_W3_CPS = {}  # (device, shape) -> CTAs/SM actually resident for the compiled kernel (occupancy guard)


def _w3_cps(fd, dev, skey):
    return min(fd["cta_per_sm"], _W3_CPS.get((str(dev), skey), 1e9))


def _w3_guard(ck, fd, dev, skey):
    if dev.type != "cuda" or (str(dev), skey) in _W3_CPS:
        return
    try:
        regs = max(int(ck.n_regs), 1)
    except Exception:
        _W3_CPS[(str(dev), skey)] = 1e9


def _w3_cls(cfg):
    g = cfg["batch"] * (cfg["num_kv_heads"] // 2)
    return "small" if g < 16 else ("xlarge" if g >= 32 and "xlarge" in W3_FULL_DEC else "large")


def _w3_owns(cfg):
    hkv = cfg["num_kv_heads"]
    return (cfg["q_len"] == 1 and not cfg["window"] and hkv % 2 == 0 and cfg["num_q_heads"] == 8 * hkv
            and W3_FULL_DEC.get(_w3_cls(cfg)) is not None)


# =====================================================================================================================
# (d2f-r2b) _w3_fd_x: _w3_fd_lean (noswap, fixed-reference softmax) with a CONVERSION-FREE fp8 operand path.
# sm_90 fact: F2F / F2FP / MUFU run at 16 lanes/clk/SM (8 issue cycles per warp instruction); BEST's loop has
# 64 F2F + 68 F2FP + 8 MUFU per warp per 64-key tile = 1120 conversion-pipe cycles/warp, x2 warps/SMSP (2 CTAs x 4
# warps) = 2240 cycles = 1.13 us @1.98 GHz = the measured H200 per-tile slope (1.12 us). Here:
#  VX: V is read as int16 (2 adjacent columns per element) -> the PV B-operand load is ldmatrix.trans (b16), which
#      gives each thread {V[k][2j], V[k][2j+1], V[k+1][2j], V[k+1][2j+1]}; one inline-asm per register splits even /
#      odd columns and converts E4M3 -> BF16 with integer ops: bf16 bits = sign<<15 | (b & 0x7f) << 4 (= v * 2^-120,
#      exact incl. subnormals) then one mul.bf16x2 by 2^120 (exact): PRMT + SHL + LOP3 + HMUL2, no conversion pipe.
#      Two PV dots (even / odd columns) of [R,N] x [N,64]; columns re-interleaved once after the loop.
#  KX: K converted E4M3 -> F16 with integer ops (f16 bits = sign<<15 | (b & 0x7f) << 7 = k * 2^-8, exact incl.
#      subnormals): PRMT + SHL + LOP3 per 2 values; 2^8 folded into the score scale; q in f16 (E4M3-exact).
# =====================================================================================================================
@triton.jit
def _x_v_half(v16, SELB: tl.constexpr):
    """v16: int16 [N, 64] (byte 0 = column 2j, byte 1 = column 2j+1 of the fp8 V row) -> bf16 [N, 64] of column
    2j (SELB = 0) or 2j+1 (SELB = 1): prmt (byte + sign replicate) -> shl 4 -> and -> mul.bf16x2 by 2^120."""
    if SELB == 0:
        return tl.inline_asm_elementwise(
            """{
            .reg .b32 t, w;
            mov.b32 w, 0x7B807B80;
            prmt.b32 t, $1, 0, 0xA280;
            shl.b32 t, t, 4;
            and.b32 t, t, 0x87F087F0;
            mul.rn.bf16x2 $0, t, w;
            }""", "=r,r", [v16], dtype=tl.bfloat16, is_pure=True, pack=2)
    else:
        return tl.inline_asm_elementwise(
            """{
            .reg .b32 t, w;
            mov.b32 w, 0x7B807B80;
            prmt.b32 t, $1, 0, 0xB391;
            shl.b32 t, t, 4;
            and.b32 t, t, 0x87F087F0;
            mul.rn.bf16x2 $0, t, w;
            }""", "=r,r", [v16], dtype=tl.bfloat16, is_pure=True, pack=2)


@triton.jit
def _x_v_split(v16):
    return _x_v_half(v16, 0), _x_v_half(v16, 1)


@triton.jit
def _x_k_f16(k8):
    """k8: fp8 e4m3 [N, 128] -> f16 [N, 128] equal to k * 2^-8 (integer ops only)."""
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 t, u;
        prmt.b32 t, $2, 0, 0x9180;
        prmt.b32 u, $2, 0, 0xB3A2;
        shl.b32 t, t, 7;
        shl.b32 u, u, 7;
        and.b32 $0, t, 0xBF80BF80;
        and.b32 $1, u, 0xBF80BF80;
        }""",
        "=r,=r,r", [k8.to(tl.uint8, bitcast=True)], dtype=tl.float16, is_pure=True, pack=4)


@triton.jit
def _x_prefetch(ptrs, HW: tl.constexpr):
    if HW:
        tl.inline_asm_elementwise("prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32,
                                  is_pure=False, pack=1)


@triton.jit
def _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t, hi, h0, c, c64, qk_scale, lT, acc_e, acc_o,
            HKV: tl.constexpr, PAGE: tl.constexpr, MASKED: tl.constexpr, LREF: tl.constexpr,
            HW: tl.constexpr, VX: tl.constexpr, KX: tl.constexpr, maxkv=0):
    """MASKED 0: full tile; 1: tail tile (index clamped to hi-1, p masked); 2 (FIXCH): seq-independent loop bounds:
    page-table index clamped to the table width (shape), K/V gathers predicated off for t >= hi (no traffic)."""
    if MASKED == 1:
        tc = tl.minimum(t, hi - 1)
    elif MASKED == 2:
        tc = tl.minimum(t, maxkv - 1)
    else:
        tc = t
    if PAGE == 1:
        phys = tl.load(pt_ptr + b * pt_stride + tc).to(tl.int64)
    else:
        phys = tl.load(pt_ptr + b * pt_stride + tc // PAGE).to(tl.int64) * PAGE + tc % PAGE
    row = phys * (HKV * 64) + h0 * 64
    if MASKED == 2:
        kvm = (t < hi)[:, None]
        k = tl.load(kc_ptr + row[:, None] + c[None, :], mask=kvm, other=0.0)
    else:
        kvm = (t >= 0)[:, None]
        k = tl.load(kc_ptr + row[:, None] + c[None, :])
    if HW and KX:
        sc = tl.dot(qop, tl.trans(_x_k_f16(k)))
    else:
        sc = tl.dot(qop, tl.trans(k))
    p = tl.exp2(sc * qk_scale - LREF)
    if MASKED:
        p = tl.where((t < hi)[None, :], p, 0.0)
    lT += p
    if HW:
        if VX:
            if MASKED == 2:
                v16 = tl.load(vc16_ptr + (phys * (HKV * 32) + h0 * 32)[:, None] + c64[None, :], mask=kvm, other=0)
            else:
                v16 = tl.load(vc16_ptr + (phys * (HKV * 32) + h0 * 32)[:, None] + c64[None, :])
            ve, vo = _x_v_split(v16)
            pb = p.to(tl.bfloat16)
            acc_e = tl.dot(pb, ve, acc_e)
            acc_o = tl.dot(pb, vo, acc_o)
        else:
            v = tl.load(vc_ptr + row[:, None] + c[None, :])
            acc_e = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16), acc_e)
    else:  # CPU interpreter: fp32 operands, even / odd column loads
        ve = tl.load(vc_ptr + row[:, None] + 2 * c64[None, :], mask=kvm, other=0.0).to(tl.float32)
        vo = tl.load(vc_ptr + row[:, None] + 2 * c64[None, :] + 1, mask=kvm, other=0.0).to(tl.float32)
        acc_e = tl.dot(p, ve, acc_e)
        acc_o = tl.dot(p, vo, acc_o)
    return lT, acc_e, acc_o


def _s1_owns(cfg):
    if cfg["window"] <= 0 or cfg["page_size"] != 1 or cfg["num_q_heads"] != 8 * cfg["num_kv_heads"]:
        return False
    if cfg["batch"] != 1:
        return False


# ===================== end svx-w1b `_s1_` =====================


# =====================================================================================================================
# (svx-w4) FULL-LAYER DECODE, LEAN-FENCE COMBINE (merge rule: _s4_ prefix, one dispatch line in kernel_fn).
# The seed _w3_fd_x / plan W3_FULL_DEC unchanged except the end-of-kernel combine of _s4_fdx (see its docstring).
# B200 per-CTA timeline (globaltimer), full decode B1 (132 splits, red.add into one accumulator): the kernel span
# 10.3 us = 0.9 prologue + 10 tiles (loop ends median 7.3 / last 8.0) + 2.3 us combine chain after the last loop
# (red.add, fence, BAR, MEMBAR, acq_rel ATOMG, BAR, MEMBAR, .cg loads, epilogue); lean fences: span 9.66 us.
# B1 plan: 2 CTA/SM (264 splits x 5 tiles) + 2 accumulator copies: span 9.26 us (seed 10.2), hvbench 15.2 (16.4).
# =====================================================================================================================
S4_LF = {"small": True, "large": True, "xlarge": True}  # per W3_FULL_DEC class; None = seed path
# (integ6) H200 tld: fd1 w4-0002 (LF only) 12.70/12.61 vs w4-0003 (2 CTA/SM + 2 copies) 13.28/12.90/12.90 -> 0002
S4_NCP = 1
S4_CPS = None
_S4_WS = {}
_S4_TS = [None]  # diagnostic: per-CTA timestamps buffer (None = off)
_S4_FLAT = True  # (attn-int7 FLAT) length-balanced _s4_fdx split (nearby 'mixed' spread); False = equal page-table chunks
_S4_FLAT_SKIP = ()  # batches that keep the equal-chunk launch
_S4_FLAT_MINT = 8  # FLAT only when today's equal chunk is >= this many key tiles (short tables: seq_lens wait > balance gain)
S4_NPFO = {}  # (b1lat) per W3_FULL_DEC class: 3 = NPF page-table loads at t = 0 (+ CTA barrier); 0 = seed order


def _s4_owns(cfg):
    return S4_LF is not None and _w3_owns(cfg) and bool(W3_FULL_DEC[_w3_cls(cfg)].get("x")) \
        and bool(W3_FULL_DEC[_w3_cls(cfg)].get("fixch")) and not W3_FULL_DEC[_w3_cls(cfg)].get("bal") \
        and S4_LF.get(_w3_cls(cfg)) is not None and not W3_FULL_DEC[_w3_cls(cfg)].get("flat")


@triton.jit
def _s4_now(x):
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [x], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def _s4_smid(x):
    return tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [x], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _s4_red_combine(o, l, acc_ptr, l_ptr, cnt, slot, nsplit, r2, d, vscale, gt2, out_ptr, b, h0,
                    RPV: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, NCP: tl.constexpr = 1,
                    cp=0, PDLC: tl.constexpr = False):
    """seed _w3_atomic_combine_n (fixed reference: weight 1) with lean fences: every thread's red.adds + fence +
    CTA barrier (release), acquire-only counter atomic, the last arriver: CTA barrier, .cg reads, barrier, re-zero."""
    ri = (slot.to(tl.int64) * NCP) * (2 * RPV) + r2  # copy 0 of this slot
    rw = ri + cp * (2 * RPV)  # this split's copy (NCP copies: 1/NCP of the same-line L2 atomic serialisation)
    tl.atomic_add(acc_ptr + rw[:, None] * 64 + d[None, :], o, sem="relaxed", scope="gpu")
    tl.atomic_add(l_ptr + rw, l, sem="relaxed", scope="gpu")
    if not PDLC:
        _rel_sync()
        arrived = tl.atomic_add(cnt, 1, sem="acquire", scope="gpu")
        if arrived == nsplit - 1:
            tl.debug_barrier()
            o_ptr = acc_ptr + ri[:, None] * 64 + d[None, :]
            A = tl.load(o_ptr, cache_modifier=".cg")
            LS = tl.load(l_ptr + ri, cache_modifier=".cg")
            for cc in tl.static_range(1, NCP):
                A += tl.load(o_ptr + cc * (2 * RPV * 64), cache_modifier=".cg")
                LS += tl.load(l_ptr + ri + cc * (2 * RPV), cache_modifier=".cg")
            tl.debug_barrier()  # replicated LS / A reads complete before the owner threads re-zero
            for cc in tl.static_range(NCP):
                tl.store(o_ptr + cc * (2 * RPV * 64), tl.zeros([2 * RPV, 64], tl.float32))
                tl.store(l_ptr + ri + cc * (2 * RPV), tl.zeros([2 * RPV], tl.float32))
            tl.store(cnt, 0)  # self-reset for the next replay
            _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)


@triton.jit
def _s4_fdx(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr,
             out_ptr, ws_o_ptr, ws_ml_ptr, ws2_o_ptr, ws2_ml_ptr, cnt_ptr, vc16_ptr,
             pt_stride, qk_mul, maxkv,
             HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
             S: tl.constexpr, BLOCK_N: tl.constexpr, GSZ: tl.constexpr, NG: tl.constexpr, SB: tl.constexpr,
             COMBINE: tl.constexpr, LREF: tl.constexpr, HW: tl.constexpr, VX: tl.constexpr, KX: tl.constexpr,
             FIXCH: tl.constexpr = False, CH: tl.constexpr = 0, NPF: tl.constexpr = 0, LF: tl.constexpr = False,
             NCP: tl.constexpr = 1, ts_ptr=None, TSON: tl.constexpr = False, PDLC: tl.constexpr = False,
             NPFO: tl.constexpr = 0, FLAT: tl.constexpr = False, NBAT: tl.constexpr = 1, NBP: tl.constexpr = 1,
             NBS: tl.constexpr = 1, CHT0: tl.constexpr = 1):
    """(svx-w4) the seed _w3_fd_x with LEAN-FENCE combines (LF): release = every thread's fence.acq_rel.gpu + CTA
    barrier (threadFenceReduction pattern) as in the seed, but the counter atomic is acquire-only (no 2nd MEMBAR
    before it) and the last arriver follows it with a CTA barrier only (no 3rd MEMBAR; its loads are .cg / after
    the acquire's L1 invalidate): 1 MEMBAR.ALL.GPU per CTA instead of 3 on the critical end-of-kernel chain.
    TSON: per-CTA globaltimer stamps (diagnostic only)."""
    if PDLC:
        _spc_trigger()
    s = tl.program_id(0)
    bp = tl.program_id(1)
    if TSON:
        cid = (bp * S + s).to(tl.int64) * 8
        tl.store(ts_ptr + cid, _s4_now(s))
        tl.store(ts_ptr + cid + 4, _s4_smid(s).to(tl.int64))
    NPAIR: tl.constexpr = HKV // 2
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    R: tl.constexpr = 2 * G
    RPV: tl.constexpr = G
    kvrow: tl.constexpr = HKV * 64
    VSPLIT: tl.constexpr = VX or (not HW)
    if FLAT:  # (attn-int7 FLAT) 1-D grid of S CTAs: (request, kv pair, split) from seq_lens, equal key tiles per split
        ib = tl.arange(0, NBP)
        tia = (tl.load(seq_ptr + ib, mask=ib < NBAT, other=0).to(tl.int32) + BLOCK_N - 1) // BLOCK_N  # key tiles per request
        # cht = the smallest per-split tile cap with sum over groups of max(1, ceil(tiles / cht)) <= S (binary search;
        # hi = ceil(total / (S - groups)) always fits since each group rounds up by < 1 split)
        tot = tl.sum(tia, 0) * NPAIR
        lo = tl.maximum((tot + S - 1) // S, 1)
        hi = tl.maximum((tot + (S - NBAT * NPAIR) - 1) // (S - NBAT * NPAIR), 1)
        hi = tl.minimum(hi, CHT0)  # today's equal chunk (CHT0 tiles, <= S / groups splits per group) always fits too
        lo = tl.minimum(lo, hi)
        for _it in tl.static_range(NBS):  # static steps (an scf.while here stops the K/V loop pipelining)
            mid = (lo + hi) // 2
            fit = tl.sum(tl.where(ib < NBAT, tl.maximum((tia + mid - 1) // mid, 1), 0), 0) * NPAIR <= S
            hi = tl.where(fit, mid, hi)
            lo = tl.where(fit, lo, mid + 1)
        cht = hi
        nsa = tl.where(ib < NBAT, tl.maximum((tia + cht - 1) // cht, 1), 0)  # splits per group (>= 1: new token)
        cse = tl.cumsum(nsa * NPAIR, 0)  # inclusive prefix of CTAs over requests
        fb = tl.sum((cse <= s).to(tl.int32), 0)  # this CTA's request; >= NBAT = spare CTA (no work)
        fvalid = fb < NBAT
        fsel = ib == fb
        fns = tl.maximum(tl.sum(tl.where(fsel, nsa, 0), 0), 1)
        floc = s - (tl.sum(tl.where(fsel, cse, 0), 0) - fns * NPAIR)  # CTA index inside the request
        fpair = floc // fns
        fj = floc - fpair * fns  # split index inside the (request, pair) group
        fch = (tl.sum(tl.where(fsel, tia, 0), 0) + fns - 1) // fns  # the group's tiles cut into fns near-equal runs (<= cht)
        bp = tl.minimum(fb, NBAT - 1) * NPAIR + tl.where(fvalid, fpair, 0)
    b = bp // NPAIR
    pair = bp % NPAIR
    h0 = 2 * pair
    r = tl.arange(0, R)
    hh = r // G
    c = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    d = tl.arange(0, 64)
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    if FIXCH and NPF > 0 and NPFO == 3:  # (b1lat) the NPF page-table loads FIRST + CTA barrier (sm_90a otherwise schedules
        # the q rmsnorm before them, so the early prefetch waited for the q round trip); prefetches follow below
        tpz = s * CH + tl.arange(0, NPF * BLOCK_N)
        tpcz = tl.minimum(tpz, maxkv - 1)
        if PAGE == 1:
            phz = tl.load(pt_ptr + b * pt_stride + tpcz)
        else:
            phz = tl.load(pt_ptr + b * pt_stride + tpcz // PAGE) * PAGE + tpcz % PAGE
        phz = tl.maximum(phz, 0).to(tl.int64) * kvrow + h0 * 64
        tl.debug_barrier()
    qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
    if FLAT:
        last = fvalid & (fj == fns - 1)
    else:
        last = s == S - 1
    h2 = tl.arange(0, 2)
    kp = rowb + HQ * 64 + h0 * 64 + h2[:, None] * 64 + d[None, :]
    lm = (h2[:, None] >= 0) & last
    kx = tl.load(kp, mask=lm, other=0.0).to(tl.float32)
    vx = tl.load(kp + HKV * 64, mask=lm, other=0.0).to(tl.float32)
    loc = tl.load(loc_ptr + b).to(tl.int64)
    seq = tl.load(seq_ptr + b)
    if FLAT:
        c0 = tl.where(fvalid, fj * (fch * BLOCK_N), 0)
        c1 = tl.where(fvalid, tl.minimum(c0 + fch * BLOCK_N, seq), 0)
    elif FIXCH:  # (d2f-r2b) shape-based split bounds: the page-table gathers do not wait for seq_lens
        c0 = s * CH
        c1 = tl.minimum(c0 + CH, seq)
    else:
        chunk = tl.cdiv(tl.cdiv(seq, S), BLOCK_N) * BLOCK_N
        c0 = tl.minimum(s * chunk, seq)
        c1 = tl.minimum(c0 + chunk, seq)
    kscale = tl.load(ks_ptr)
    vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    gt2 = tl.load(rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
    cs0 = tl.zeros([1, 64], tl.float32)
    sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]
    nn = tl.arange(0, BLOCK_N)
    if FIXCH:
        mid_hi = c0
        if NPF > 0 and NPFO == 3:  # (b1lat) prefetches of the t = 0 page-table loads
            _x_prefetch(kc_ptr + phz, HW)
            _x_prefetch(vc_ptr + phz, HW)
        if NPF > 0 and NPFO == 0:  # (d2f-r2b) L2 prefetch of the first NPF tiles' K/V rows, issued before the q-norm (in-order
            # issue would otherwise hold the pipeline prologue's gathers behind the q round trip)
            tp = c0 + tl.arange(0, NPF * BLOCK_N)
            tpc = tl.minimum(tp, maxkv - 1)
            if PAGE == 1:
                ph = tl.load(pt_ptr + b * pt_stride + tpc)
            else:
                ph = tl.load(pt_ptr + b * pt_stride + tpc // PAGE) * PAGE + tpc % PAGE
            ph = tl.maximum(ph, 0).to(tl.int64) * kvrow + h0 * 64
            _x_prefetch(kc_ptr + ph, HW)
            _x_prefetch(vc_ptr + ph, HW)
    else:
        mid_hi = c0 + (c1 - c0) // BLOCK_N * BLOCK_N
    lT = tl.zeros([R, BLOCK_N], tl.float32)
    if VSPLIT:
        acc_e = tl.zeros([R, 64], tl.float32)
        acc_o = tl.zeros([R, 64], tl.float32)
    else:
        acc_e = tl.zeros([R, 128], tl.float32)
        acc_o = tl.zeros([R, 1], tl.float32)
    qn = _norm_rope_x(qx, qx, d, False, cs0, cs0)
    q8 = _to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
    if HW and KX:
        qop = q8.to(tl.float16)
        qks = qk_scale * 256.0
    else:
        qop = q8
        qks = qk_scale
    if TSON:
        tl.store(ts_ptr + cid + 1, _s4_now(s))
        tl.store(ts_ptr + cid + 5, ((c1 - c0 + BLOCK_N - 1) // BLOCK_N).to(tl.int64))
    if FLAT:
        for t0 in range(c0, c1, BLOCK_N):  # runtime trip count ceil((c1 - c0) / BLOCK_N), tail tile masked
            lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c, c64,
                                       qks, lT, acc_e, acc_o, HKV, PAGE, 2, LREF, HW, VX, KX, maxkv)
    elif FIXCH:
        for t0 in range(c0, c0 + CH, BLOCK_N):  # trip count = CH / BLOCK_N (shape): masked, pipelined
            lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c, c64,
                                       qks, lT, acc_e, acc_o, HKV, PAGE, 2, LREF, HW, VX, KX, maxkv)
    else:
        for t0 in range(c0, mid_hi, BLOCK_N):
            lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c, c64,
                                       qks, lT, acc_e, acc_o, HKV, PAGE, 0, LREF, HW, VX, KX)
        if mid_hi < c1:
            lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, mid_hi + nn, c1, h0, c,
                                       c64, qks, lT, acc_e, acc_o, HKV, PAGE, 1, LREF, HW, VX, KX)
    l = tl.sum(lT, 1)
    if TSON:
        tl.store(ts_ptr + cid + 2, _s4_now(s))
    if VSPLIT:
        acc = tl.reshape(tl.join(acc_e, acc_o), (R, 128))
    else:
        acc = acc_e
    if last:
        kn = _to_e4m3(_norm_rope_x(kx, kx, d, False, cs0, cs0) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = loc * kvrow + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 128))
        vf = tl.reshape(vn.to(tl.float32), (1, 128))
        pn = tl.exp2(tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale - LREF)
        l = l + pn
        acc = acc + pn[:, None] * vf
    o = tl.sum(tl.where(sel, tl.reshape(acc, (R, 2, 64)), 0.0), axis=1)
    m = tl.full([R], LREF, tl.float32)
    if S == 1:
        _epilogue2(o, l, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)
    else:
        if FLAT:  # red.add sums into the group's rows; the group's last arriver (of fns) normalises + re-zeroes
            if fvalid:
                _s4_red_combine(o, l, ws_o_ptr, ws_ml_ptr, cnt_ptr + bp * (NG + 1), bp, fns, r, d, vscale, gt2, out_ptr,
                                b, h0, RPV, HQ, HKV, G, 1, 0, False)
        elif COMBINE == 1:
            if LF:  # fixed reference (m = LREF for every split): plain fp32 red.add sums
                _s4_red_combine(o, l, ws_o_ptr, ws_ml_ptr, cnt_ptr + bp * (NG + 1), bp, S, r, d, vscale, gt2, out_ptr,
                                b, h0, RPV, HQ, HKV, G, NCP, s % NCP, PDLC)
            else:
                _atomic_combine2(o, l, m, ws_o_ptr, ws_ml_ptr, cnt_ptr + bp * (NG + 1), bp, r, d, vscale, gt2,
                                 out_ptr, b, h0, S, RPV, LREF, 1, HQ, HKV, G)
        else:
            _store_partial2(ws_o_ptr, ws_ml_ptr, bp * S + s, o, l, m, d, RPV)
            _rel_sync()
            gi = s // GSZ
            gfirst = gi * GSZ
            gcount = tl.minimum(S - gfirst, GSZ)
            if LF:
                arrived = tl.atomic_add(cnt_ptr + bp * (NG + 1) + gi, 1, sem="acquire", scope="gpu")
            else:
                arrived = tl.atomic_add(cnt_ptr + bp * (NG + 1) + gi, 1, sem="acq_rel", scope="gpu")
            if arrived == gcount - 1:
                if LF:
                    tl.debug_barrier()
                else:
                    _acq_sync()
                tl.store(cnt_ptr + bp * (NG + 1) + gi, 0)
                M, LS, A = _merge(ws_o_ptr, ws_ml_ptr, bp * S + gfirst, gcount, d, RPV, SB)
                if NG == 1:
                    _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)
                else:
                    _store_partial2(ws2_o_ptr, ws2_ml_ptr, bp * NG + gi, A, LS, M, d, RPV)
                    _rel_sync()
                    if LF:
                        arr2 = tl.atomic_add(cnt_ptr + bp * (NG + 1) + NG, 1, sem="acquire", scope="gpu")
                    else:
                        arr2 = tl.atomic_add(cnt_ptr + bp * (NG + 1) + NG, 1, sem="acq_rel", scope="gpu")
                    if arr2 == NG - 1:
                        if LF:
                            tl.debug_barrier()
                        else:
                            _acq_sync()
                        tl.store(cnt_ptr + bp * (NG + 1) + NG, 0)
                        M, LS, A = _merge(ws2_o_ptr, ws2_ml_ptr, bp * NG, NG, d, RPV, SB)
                        _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)

    if TSON:
        tl.store(ts_ptr + cid + 3, _s4_now(s))


def _s4_kernel_fn(data):
    cfg = data["config"]
    B = cfg["batch"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    npair = hkv // 2
    groups = B * npair
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    assert qkv.is_contiguous() and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
    fd = W3_FULL_DEC[_w3_cls(cfg)]
    if S4_CPS and S4_CPS.get(_w3_cls(cfg)):
        raise NotImplementedError  # trim: path outside the launch census
    BN = fd["block_n"]
    max_kv = pt.shape[1] * cfg["page_size"]
    skey = ("s4", B, hq, hkv, cfg["page_size"], _w3_cls(cfg), fd["cta_per_sm"])
    ctas = max(1, int(_w3_cps(fd, dev, skey) * _w3_num_sms(dev)))
    S = max(1, min(ctas // groups, triton.cdiv(max_kv, BN)))  # one resident wave; >= 1 tile per split
    flat = bool(_S4_FLAT) and B not in _S4_FLAT_SKIP and S >= 2 and ctas >= 2 * groups and _S4_TS[0] is None \
        and bool(S4_LF[_w3_cls(cfg)]) and triton.cdiv(max_kv, S) >= _S4_FLAT_MINT * BN
    nbs, cht0 = 1, 1
    if flat:  # (attn-int7 FLAT) one resident wave of ctas CTAs, length-balanced on the device
        cht0 = triton.cdiv(triton.cdiv(max_kv, S), BN)  # today's chunk in key tiles (an upper bound for the split cap)
        S = ctas
        # binary-search steps for the split cap: hi - lo < min(today's chunk, ceil(groups * width tiles / (S - groups)))
        nbs = max(1, min(cht0, triton.cdiv(groups * triton.cdiv(max_kv, BN), S - groups)).bit_length())
    GSZ = min(W3_GROUP, S)
    NG = triton.cdiv(S, GSZ)
    SB = max(1, min(W3_SB, triton.next_power_of_2(GSZ)))
    COMBINE = 1 if (flat or groups < W3_COMBINE_MAX_GROUPS or (B in _SPC_FDL and S4_LF[_w3_cls(cfg)] and _S4_TS[0] is None)) else 0
    RPV = G
    NCP = max(1, min(S4_NCP, S)) if (COMBINE == 1 and S4_LF[_w3_cls(cfg)] and not flat) else 1
    key = ("s4", str(dev), B, hq, hkv, S, NG, COMBINE, NCP)
    ws = _S4_WS.get(key)
    if ws is None:  # once per shape; counters / red.add accumulators self-resetting
        if COMBINE == 1:
            ws = (torch.zeros((groups * NCP * 2 * RPV * 64,), dtype=torch.float32, device=dev),
                  torch.zeros((groups * NCP * 2 * RPV,), dtype=torch.float32, device=dev),
                  torch.empty((1,), dtype=torch.float32, device=dev), torch.empty((1,), dtype=torch.float32, device=dev),
                  torch.zeros((groups * (NG + 1),), dtype=torch.int32, device=dev))
        else:
            ws = (torch.empty((groups * S * 2 * RPV * 64,), dtype=torch.float32, device=dev),
                  torch.empty((groups * S * 2 * RPV * 2,), dtype=torch.float32, device=dev),
                  torch.empty((groups * NG * 2 * RPV * 64,), dtype=torch.float32, device=dev),
                  torch.empty((groups * NG * 2 * RPV * 2,), dtype=torch.float32, device=dev),
                  torch.zeros((groups * (NG + 1),), dtype=torch.int32, device=dev))
        _S4_WS[key] = ws
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    opts = dict(num_warps=fd["warps"], num_stages=fd["stages"])
    if fd.get("maxnreg"):
        raise NotImplementedError  # trim: path outside the launch census
    args = (qkv, data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws[0], ws[1], ws[2], ws[3], ws[4], pt.stride(0), qk_mul)
    spc = ((B in _SPC_FD or B in _SPC_FDL) and COMBINE == 1 and S > 1 and bool(S4_LF[_w3_cls(cfg)]) and NCP == 1 and _S4_TS[0] is None) \
        and not flat
    CH = triton.cdiv(triton.cdiv(max_kv, S), BN) * BN
    ck = _s4_fdx[(S, 1 if flat else groups)](*args[:15], data["v_cache"].view(torch.int16), *args[15:], max_kv, HQ=hq, HKV=hkv,
                              G=G, PAGE=cfg["page_size"], S=S, BLOCK_N=BN, GSZ=GSZ, NG=NG, SB=SB, COMBINE=COMBINE,
                              LREF=fd.get("lref", 16.0), HW=not _INTERP and dev.type == "cuda",
                              VX=fd.get("vx", True), KX=fd.get("kx", True), FIXCH=True, CH=CH, NPF=fd.get("npf", 0),
                              LF=bool(S4_LF[_w3_cls(cfg)]), NCP=NCP, ts_ptr=_S4_TS[0], TSON=_S4_TS[0] is not None, PDLC=spc,
                              NPFO=0 if flat else int(S4_NPFO.get(_w3_cls(cfg), 0)), FLAT=flat, NBAT=B,
                              NBP=triton.next_power_of_2(B), NBS=nbs, CHT0=cht0, **opts)
    _w3_guard(ck, fd, dev, skey)
    if spc:  # (sp-combine) PDL-chained epilogue: group = (b, kv pair), 2*G rows, accumulator rows (bp * 2G + r)
        pdl = {} if (_INTERP or not _SPC_PDL) else dict(launch_pdl=True)
        _spc_epi[(groups, 2 * G // _spc_rr(2 * G))](qkv, data["v_scale"], out, ws[0], ws[1], KIND=0, L=1, HQ=hq, HKV=hkv, G=G, NRH=1, R=2 * G, RR=_spc_rr(2 * G),
                            LST=2 * G, CNTL=False, FSIG=False, num_warps=_SPC_WARPS, num_stages=1, **pdl)
    return out


# ===== svx6 _x6fd_ (fd1: 2 CTA/SM, stages 5, 2 fp32 acc copies, lean fences; block_x6fd.py, fp32-rewritten) =====


# ==============================================================================================================
# (svx6 graft _x6fd_) svx6-w2-0002 full decode B*npair<4: 2 CTA/SM, stages 5, nc2 accumulator copies, lean fences (B200 fd1 -1.75 vs lead-0008, -0.7 vs 36661a4a)
# copied+renamed: HW_CVT, LOG2E, W3_COMBINE_MAX_GROUPS, W3_FULL_DEC, W3_GROUP, W3_SB, _INTERP, _INV, _W3_CPS, _W3_NSM, _W3_WS, _acq_sync, _atomic_combine2, _fused_dec, _gpu_fence, _inv_freq_table, _rel_sync, _to_e4m3, _w3_atomic_combine_n, _w3_cps, _w3_fd_bal, _w3_fd_lean, _w3_fd_x, _w3_guard, _w3_kernel_fn, _w3_nc_combine, _w3_num_sms
# shared (identical in seed/worker/target): _cos_sin, _epilogue2, _merge, _norm_rope_x, _pt_rows, _store_partial2, _w3_cls, _w3_lean_tile, _w3_swap_tile, _x_k_f16, _x_prefetch, _x_tile, _x_v_half, _x_v_split

_x6fd_LOG2E = 1.4426950408889634

_x6fd_HW_CVT = tl.constexpr(not _INTERP_MODE)

@triton.jit
def _x6fd__to_e4m3(x, HW: tl.constexpr = _x6fd_HW_CVT):
    # round to the E4M3 grid in fp32 first (exact afterwards; PITFALLS.md #1), round-half-to-EVEN like torch's
    # .to(float8_e4m3fn) ((w4): bf16 inputs hit exact ties ~3 % of the time). The grid step 2^(e-3) and its inverse
    # are built from exponent bits (exact, no division / no MUFU.EX2 approximation).
    if HW:  # GPU: cvt.rn.satfinite.e4m3x2.f32 (hardware RNE, 1 instruction / 2 values), same result
        return x.to(tl.float8e4nv)  # cvt.rn.satfinite saturates to +-448 itself (same bits for non-NaN x)
    bits = x.to(tl.int32, bitcast=True)
    e = tl.maximum(((bits >> 23) & 255) - 127, -6)
    step = ((e + 124) << 23).to(tl.float32, bitcast=True)    # 2^(e-3)
    istep = ((130 - e) << 23).to(tl.float32, bitcast=True)   # 2^(3-e)
    r = x * istep  # exact, |r| < 16
    f = tl.floor(r + 0.5)
    odd = (f - 2.0 * tl.floor(f * 0.5)) != 0.0
    f = tl.where(((f - r) == 0.5) & odd, f - 1.0, f)
    y = tl.minimum(tl.maximum(f * step, -448.0), 448.0)
    return y.to(tl.float8e4nv)

@triton.jit
def _x6fd__gpu_fence(HW: tl.constexpr = _x6fd_HW_CVT):
    """(duo2) per-thread fence.acq_rel.gpu: every thread's own partial stores / red.adds are performed at GPU scope
    before the CTA barrier and the single-thread acq_rel counter atomic (threadFenceReduction pattern). Without it a
    warp's red.adds can still be in flight when thread 0 releases the counter -> the last arriver reads a partial sum
    (seen on B200: test 10 flaky 0.20-0.37 rel-L2). No-op under the CPU interpreter."""
    if HW:
        tl.inline_asm_elementwise("fence.acq_rel.gpu;\n\tmov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)

@triton.jit
def _x6fd__rel_sync():
    _x6fd__gpu_fence()
    tl.debug_barrier()

@triton.jit
def _x6fd__acq_sync():
    tl.debug_barrier()
    _x6fd__gpu_fence()


@triton.jit
def _x6fd__atomic_combine2(o, l, m, acc_ptr, l_ptr, cnt, bp, r2, d, vscale, gt2, out_ptr, b, h0,
                     S: tl.constexpr, RPV: tl.constexpr, MREF: tl.constexpr, L: tl.constexpr, HQ: tl.constexpr,
                     HKV: tl.constexpr, G: tl.constexpr):
    """(w4) fixed-reference red.add combine on combined rows [2*RPV, 64] (o unnormalised acc, l, m)."""
    f = tl.exp2(tl.minimum(m - MREF, 100.0))
    ri = bp.to(tl.int64) * (2 * RPV) + r2
    o_ptr = acc_ptr + ri[:, None] * 64 + d[None, :]
    tl.atomic_add(o_ptr, o * f[:, None], sem="relaxed", scope="gpu")
    tl.atomic_add(l_ptr + ri, l * f, sem="relaxed", scope="gpu")
    _x6fd__rel_sync()
    arrived = tl.atomic_add(cnt, 1, sem="acq_rel", scope="gpu")
    if arrived == S - 1:
        _x6fd__acq_sync()
        A = tl.load(o_ptr, cache_modifier=".cg")
        LS = tl.load(l_ptr + ri, cache_modifier=".cg")
        # (duo2) LS is REPLICATED across threads (every thread holding a column of row r loads l[r]) while only one
        # owner thread re-zeroes l[r]: without this barrier a lagging warp can read the owner's 0 -> LS = 0 for part of
        # a row -> mixed scales inside the rmsnorm -> 0.4 rel-L2 (flaky on B200). All reads complete before any reset.
        tl.debug_barrier()
        tl.store(o_ptr, tl.zeros([2 * RPV, 64], tl.float32))
        tl.store(l_ptr + ri, tl.zeros([2 * RPV], tl.float32))
        tl.store(cnt, 0)  # self-reset for the next replay
        _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, L, HQ, HKV, G, RPV)


_x6fd__INTERP = _INTERP_MODE

_x6fd_W3_FULL_DEC = {
    # (0003) back to the B200-measured 0001 configs (job ygy: 16.4 / 94.2 / 159.7 us); QLATE (loop-carried q8 ->
    # per-tile layout conversion, +200 SASS/tile) and BAL regressed in lead-0004 (18.4 / 110.6 / 198.6 us).
    "small": {"cta_per_sm": 2, "block_n": 64, "warps": 4, "stages": 5, "maxnreg": None, "swap": False, "lean": True,
              "x": True, "vx": True, "kx": False, "fixch": True, "npf": 2, "lf": 1, "nc": 2},
    "large": {"cta_per_sm": 2, "block_n": 64, "warps": 4, "stages": 7, "maxnreg": None, "swap": False, "lean": True,
              "x": True, "vx": True, "kx": False, "fixch": True, "npf": 2},
}

_x6fd_W3_COMBINE_MAX_GROUPS = 4  # red.add fixed-reference combine iff B*Hkv/2 < 4 (as the seed)

_x6fd_W3_GROUP = 32              # tree combine: split-group size; SB splits per merge load

_x6fd_W3_SB = 32

_x6fd__W3_WS = {}

_x6fd__W3_NSM = {}

def _x6fd__w3_num_sms(dev):
    if dev.type != "cuda":
        return 132
    k = str(dev)
    if k not in _x6fd__W3_NSM:
        _x6fd__W3_NSM[k] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _x6fd__W3_NSM[k]

_x6fd__W3_CPS = {}  # (device, shape) -> CTAs/SM actually resident for the compiled kernel (occupancy guard)

def _x6fd__w3_cps(fd, dev, skey):
    return min(fd["cta_per_sm"], _x6fd__W3_CPS.get((str(dev), skey), 1e9))

def _x6fd__w3_guard(ck, fd, dev, skey):
    if dev.type != "cuda" or (str(dev), skey) in _x6fd__W3_CPS:
        return
    try:
        regs = max(int(ck.n_regs), 1)
    except Exception:
        _x6fd__W3_CPS[(str(dev), skey)] = 1e9


@triton.jit
def _x6fd__w3_nc_combine(o, l, acc_ptr, l_ptr, cnt, bp, s, r2, d, vscale, gt2, out_ptr, b, h0, scr_ptr,
                   S: tl.constexpr, RPV: tl.constexpr, NC: tl.constexpr, LF: tl.constexpr, HQ: tl.constexpr,
                   HW: tl.constexpr,
                   HKV: tl.constexpr, G: tl.constexpr, PDLC: tl.constexpr = False):
    """(svx6-w2) fixed-reference red.add combine over NC accumulator copies (split s -> copy s % NC): the same-line
    red.add queue per copy is S/NC deep instead of S; the last arriver reads all NC copies in ONE batch of
    independent .cg loads ([NC, 2*RPV, 64]), sums them, re-zeroes them, norm-gates. LF (lean fences): the counter
    atomic is acquire-only (every thread already fenced its red.adds before the bar), and the acquire side is
    bar.sync only (data reads are .cg = L2, after thread 0's acquire)."""
    R2: tl.constexpr = 2 * RPV
    cp = (s % NC).to(tl.int64)
    ri = (bp.to(tl.int64) * NC + cp) * R2 + r2
    o_ptr = acc_ptr + ri[:, None] * 64 + d[None, :]
    if PDLC:
        tl.atomic_add(o_ptr, o, sem="relaxed", scope="gpu")
        tl.atomic_add(l_ptr + ri, l, sem="relaxed", scope="gpu")
        return
    if LF == 2:  # (AR) returning atomics: each thread waits for its own atomics to be PERFORMED at L2 (the
        # returned old values are consumed by a non-pure asm before the bar) instead of a MEMBAR.GPU
        xo = tl.atomic_add(o_ptr, o, sem="relaxed", scope="gpu")
        xl = tl.atomic_add(l_ptr + ri, l, sem="relaxed", scope="gpu")
        # every thread contributes its returned values to one sum (forces the wait); thread 0 stores it to a scratch
        # word (value unused, benign race) -- then the bar orders all performed atomics before the counter atomic
        tl.store(scr_ptr, tl.sum(tl.sum(xo, axis=1) + xl, axis=0))
        tl.debug_barrier()
    else:
        tl.atomic_add(o_ptr, o, sem="relaxed", scope="gpu")
        tl.atomic_add(l_ptr + ri, l, sem="relaxed", scope="gpu")
        _x6fd__rel_sync()
    if LF:
        arrived = tl.atomic_add(cnt, 1, sem="acquire", scope="gpu")
    else:
        arrived = tl.atomic_add(cnt, 1, sem="acq_rel", scope="gpu")
    if arrived == S - 1:
        if LF:
            tl.debug_barrier()
        else:
            _x6fd__acq_sync()
        ci = tl.arange(0, NC)
        idx = (bp.to(tl.int64) * NC + ci)[:, None] * R2 + r2[None, :]  # [NC, R2]
        a_ptr = acc_ptr + idx[:, :, None] * 64 + d[None, None, :]
        A3 = tl.load(a_ptr, cache_modifier=".cg")
        L3 = tl.load(l_ptr + idx, cache_modifier=".cg")
        A = tl.sum(A3, axis=0)
        LS = tl.sum(L3, axis=0)
        tl.debug_barrier()  # all (replicated) reads complete before any re-zero
        tl.store(a_ptr, tl.zeros([NC, R2, 64], tl.float32))
        tl.store(l_ptr + idx, tl.zeros([NC, R2], tl.float32))
        tl.store(cnt, 0)  # self-reset for the next replay
        _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)

@triton.jit
def _x6fd__w3_fd_x(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr,
             out_ptr, ws_o_ptr, ws_ml_ptr, ws2_o_ptr, ws2_ml_ptr, cnt_ptr, vc16_ptr,
             pt_stride, qk_mul, maxkv,
             HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
             S: tl.constexpr, BLOCK_N: tl.constexpr, GSZ: tl.constexpr, NG: tl.constexpr, SB: tl.constexpr,
             COMBINE: tl.constexpr, LREF: tl.constexpr, HW: tl.constexpr, VX: tl.constexpr, KX: tl.constexpr,
             FIXCH: tl.constexpr = False, CH: tl.constexpr = 0, NPF: tl.constexpr = 0, NC: tl.constexpr = 1,
             LF: tl.constexpr = 0, NPFC: tl.constexpr = False, PDLC: tl.constexpr = False):
    """_w3_fd_lean (noswap) with the conversion-free operand paths VX / KX (see the block comment)."""
    if PDLC:
        _spc_trigger()
    s = tl.program_id(0)
    bp = tl.program_id(1)
    NPAIR: tl.constexpr = HKV // 2
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    R: tl.constexpr = 2 * G
    RPV: tl.constexpr = G
    kvrow: tl.constexpr = HKV * 64
    VSPLIT: tl.constexpr = VX or (not HW)
    b = bp // NPAIR
    pair = bp % NPAIR
    h0 = 2 * pair
    r = tl.arange(0, R)
    hh = r // G
    c = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    d = tl.arange(0, 64)
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
    last = s == S - 1
    h2 = tl.arange(0, 2)
    kp = rowb + HQ * 64 + h0 * 64 + h2[:, None] * 64 + d[None, :]
    lm = (h2[:, None] >= 0) & last
    kx = tl.load(kp, mask=lm, other=0.0).to(tl.float32)
    vx = tl.load(kp + HKV * 64, mask=lm, other=0.0).to(tl.float32)
    loc = tl.load(loc_ptr + b).to(tl.int64)
    seq = tl.load(seq_ptr + b)
    if FIXCH:  # (d2f-r2b) shape-based split bounds: the page-table gathers do not wait for seq_lens
        c0 = s * CH
        c1 = tl.minimum(c0 + CH, seq)
    else:
        chunk = tl.cdiv(tl.cdiv(seq, S), BLOCK_N) * BLOCK_N
        c0 = tl.minimum(s * chunk, seq)
        c1 = tl.minimum(c0 + chunk, seq)
    kscale = tl.load(ks_ptr)
    vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    if PDLC:
        gt2 = tl.zeros([R, 64], tl.float32)
    else:
        gt2 = tl.load(rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
    cs0 = tl.zeros([1, 64], tl.float32)
    sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]
    nn = tl.arange(0, BLOCK_N)
    if FIXCH:
        mid_hi = c0
        if NPF > 0:  # (d2f-r2b) L2 prefetch of the first NPF tiles' K/V rows, issued before the q-norm (in-order
            # issue would otherwise hold the pipeline prologue's gathers behind the q round trip)
            tp = c0 + tl.arange(0, NPF * BLOCK_N)
            if NPFC:  # (svx6-w2) clamp to this split's chunk (no prefetch of the next split's rows)
                tpc = tl.minimum(tp, tl.minimum(c0 + CH, maxkv) - 1)
            else:
                tpc = tl.minimum(tp, maxkv - 1)
            if PAGE == 1:
                ph = tl.load(pt_ptr + b * pt_stride + tpc)
            else:
                ph = tl.load(pt_ptr + b * pt_stride + tpc // PAGE) * PAGE + tpc % PAGE
            ph = tl.maximum(ph, 0).to(tl.int64) * kvrow + h0 * 64
            _x_prefetch(kc_ptr + ph, HW)
            _x_prefetch(vc_ptr + ph, HW)
    else:
        mid_hi = c0 + (c1 - c0) // BLOCK_N * BLOCK_N
    lT = tl.zeros([R, BLOCK_N], tl.float32)
    if VSPLIT:
        acc_e = tl.zeros([R, 64], tl.float32)
        acc_o = tl.zeros([R, 64], tl.float32)
    else:
        acc_e = tl.zeros([R, 128], tl.float32)
        acc_o = tl.zeros([R, 1], tl.float32)
    qn = _norm_rope_x(qx, qx, d, False, cs0, cs0)
    q8 = _x6fd__to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
    if HW and KX:
        qop = q8.to(tl.float16)
        qks = qk_scale * 256.0
    else:
        qop = q8
        qks = qk_scale
    if FIXCH:
        for t0 in range(c0, c0 + CH, BLOCK_N):  # trip count = CH / BLOCK_N (shape): masked, pipelined
            lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c, c64,
                                       qks, lT, acc_e, acc_o, HKV, PAGE, 2, LREF, HW, VX, KX, maxkv)
    else:
        for t0 in range(c0, mid_hi, BLOCK_N):
            lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c, c64,
                                       qks, lT, acc_e, acc_o, HKV, PAGE, 0, LREF, HW, VX, KX)
        if mid_hi < c1:
            lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, mid_hi + nn, c1, h0, c,
                                       c64, qks, lT, acc_e, acc_o, HKV, PAGE, 1, LREF, HW, VX, KX)
    l = tl.sum(lT, 1)
    if VSPLIT:
        acc = tl.reshape(tl.join(acc_e, acc_o), (R, 128))
    else:
        acc = acc_e
    if last:
        kn = _x6fd__to_e4m3(_norm_rope_x(kx, kx, d, False, cs0, cs0) / kscale)
        vn = _x6fd__to_e4m3(vx / vscale)
        dst = loc * kvrow + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 128))
        vf = tl.reshape(vn.to(tl.float32), (1, 128))
        pn = tl.exp2(tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale - LREF)
        l = l + pn
        acc = acc + pn[:, None] * vf
    o = tl.sum(tl.where(sel, tl.reshape(acc, (R, 2, 64)), 0.0), axis=1)
    m = tl.full([R], LREF, tl.float32)
    if S == 1:
        _epilogue2(o, l, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)
    else:
        if COMBINE == 1 and (NC > 1 or LF or PDLC):
            _x6fd__w3_nc_combine(o, l, ws_o_ptr, ws_ml_ptr, cnt_ptr + bp * (NG + 1), bp, s, r, d, vscale, gt2, out_ptr,
                           b, h0, ws2_ml_ptr, S, RPV, NC, LF, HQ, HW, HKV, G, PDLC)
        elif COMBINE == 1:
            _x6fd__atomic_combine2(o, l, m, ws_o_ptr, ws_ml_ptr, cnt_ptr + bp * (NG + 1), bp, r, d, vscale, gt2, out_ptr,
                             b, h0, S, RPV, LREF, 1, HQ, HKV, G)
        else:
            _store_partial2(ws_o_ptr, ws_ml_ptr, bp * S + s, o, l, m, d, RPV)
            _x6fd__rel_sync()
            gi = s // GSZ
            gfirst = gi * GSZ
            gcount = tl.minimum(S - gfirst, GSZ)
            arrived = tl.atomic_add(cnt_ptr + bp * (NG + 1) + gi, 1, sem="acq_rel", scope="gpu")
            if arrived == gcount - 1:
                _x6fd__acq_sync()
                tl.store(cnt_ptr + bp * (NG + 1) + gi, 0)
                M, LS, A = _merge(ws_o_ptr, ws_ml_ptr, bp * S + gfirst, gcount, d, RPV, SB)
                if NG == 1:
                    _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)
                else:
                    _store_partial2(ws2_o_ptr, ws2_ml_ptr, bp * NG + gi, A, LS, M, d, RPV)
                    _x6fd__rel_sync()
                    arr2 = tl.atomic_add(cnt_ptr + bp * (NG + 1) + NG, 1, sem="acq_rel", scope="gpu")
                    if arr2 == NG - 1:
                        _x6fd__acq_sync()
                        tl.store(cnt_ptr + bp * (NG + 1) + NG, 0)
                        M, LS, A = _merge(ws2_o_ptr, ws2_ml_ptr, bp * NG, NG, d, RPV, SB)
                        _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)

def _x6fd__w3_kernel_fn(data):
    cfg = data["config"]
    B = cfg["batch"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    npair = hkv // 2
    groups = B * npair
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    assert qkv.is_contiguous() and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
    fd = _x6fd_W3_FULL_DEC[_w3_cls(cfg)]
    spc = B == 1 and bool(_FD1SPC_CFG["pdlc"]) and fd.get("x") and not fd.get("bal")
    if B == 1:
        fd = dict(fd, **_FD1SPC_CFG["core"])
    BN = fd["block_n"]
    max_kv = pt.shape[1] * cfg["page_size"]
    skey = (B, hq, hkv, cfg["page_size"], _w3_cls(cfg))
    ctas = max(1, int(_x6fd__w3_cps(fd, dev, skey) * _x6fd__w3_num_sms(dev)))
    S = max(1, min(ctas // groups, triton.cdiv(max_kv, BN)))  # one resident wave; >= 1 tile per split
    if B == 1:
        S = max(1, min(int(S * _FD1SPC_CFG["split_mult"]), triton.cdiv(max_kv, BN)))
    spc = spc and S > 1
    GSZ = min(_x6fd_W3_GROUP, S)
    NG = triton.cdiv(S, GSZ)
    SB = max(1, min(_x6fd_W3_SB, triton.next_power_of_2(GSZ)))
    COMBINE = 1 if groups < _x6fd_W3_COMBINE_MAX_GROUPS else 0
    RPV = G
    NC = max(1, int(fd.get("nc", 1))) if (COMBINE == 1 and fd.get("x") and not fd.get("bal")) else 1
    key = ("w3", str(dev), B, hq, hkv, S, NG, COMBINE) + ((NC,) if NC > 1 else ()) + (("fd1spc",) if spc else ())
    ws = _x6fd__W3_WS.get(key)
    if ws is None:  # once per shape; counters / red.add accumulators self-resetting
        if COMBINE == 1:
            ws = (torch.zeros((groups * NC * 2 * RPV * 64,), dtype=torch.float32, device=dev),
                  torch.zeros((groups * NC * 2 * RPV,), dtype=torch.float32, device=dev),
                  torch.empty((1,), dtype=torch.float32, device=dev), torch.empty((1,), dtype=torch.float32, device=dev),
                  torch.zeros((groups * (NG + 1),), dtype=torch.int32, device=dev))
        else:
            raise NotImplementedError  # trim: path outside the launch census
        _x6fd__W3_WS[key] = ws
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * _x6fd_LOG2E
    opts = dict(num_warps=fd["warps"], num_stages=fd["stages"])
    if fd.get("maxnreg"):
        raise NotImplementedError  # trim: path outside the launch census
    args = (qkv, data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws[0], ws[1], ws[2], ws[3], ws[4], pt.stride(0), qk_mul)
    if fd.get("bal"):
        raise NotImplementedError  # trim: path outside the launch census
    elif fd.get("x"):
        CH = triton.cdiv(triton.cdiv(max_kv, S), BN) * BN
        if fd.get("bch"):  # (svx6-w2) balanced chunk: 16-key granularity instead of BLOCK_N (last tile masked)
            raise NotImplementedError  # trim: path outside the launch census
        ck = _x6fd__w3_fd_x[(S, groups)](*args[:15], data["v_cache"].view(torch.int16), *args[15:], max_kv, HQ=hq, HKV=hkv,
                                   G=G, PAGE=cfg["page_size"], S=S, BLOCK_N=BN, GSZ=GSZ, NG=NG, SB=SB, COMBINE=COMBINE,
                                   LREF=fd.get("lref", 16.0), HW=not _x6fd__INTERP and dev.type == "cuda",
                                   VX=fd.get("vx", True), KX=fd.get("kx", True), FIXCH=bool(fd.get("fixch")),
                                   CH=CH if fd.get("fixch") else 0, NPF=fd.get("npf", 0) if fd.get("fixch") else 0,
                                   **({"NC": NC, "LF": int(fd.get("lf", 0))} if (NC > 1 or fd.get("lf")) else {}),
                                   **({"NPFC": True} if fd.get("npfc") else {}), **({"PDLC": True} if spc else {}), **opts)
        if spc:
            RR = min(_FD1SPC_CFG["rr"], 2 * G)
            pdl = {} if (_INTERP_MODE or not _FD1SPC_CFG["pdl"]) else dict(launch_pdl=True)
            _fd1spc_epi[(groups, 2 * G // RR)](qkv, data["v_scale"], out, ws[0], ws[1], HQ=hq, HKV=hkv,
                G=G, NC=NC, RR=RR, num_warps=_FD1SPC_CFG["warps"], num_stages=1, **pdl)
    else:
        raise NotImplementedError  # trim: path outside the launch census
    _x6fd__w3_guard(ck, fd, dev, skey)
    return out


def _x6fd_owns(cfg):
    return bool(_X6FD_ON and cfg["q_len"] == 1 and not cfg["window"] and cfg["num_kv_heads"] % 2 == 0 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["batch"] * (cfg["num_kv_heads"] // 2) < 4)
# ==============================================================================================================


# ==============================================================================================================
# (svx6 graft _x7p_) (integ7) ctl-17-0005 FP32 PROP full verify (flat proportional split, online fp32 softmax, fp32 slots)
# copied+renamed: C17_FV, HW_CVT, LOG2E, _C17_WS, _W1_SMS, _c17_fv_flat, _c17_fv_kernel_fn, _c17_fv_seg, _c17_gate, _c17_l2h_hook, _c17_l2h_patch, _c17_merge, _c17_store_part32, _c17_tile32, _w1_acq_sync, _w1_e4m3, _w1_fence, _w1_num_sms, _w1_rel_sync, _w1_store_part, _w1_tile, _w1_u, _w1_v16
# shared (identical in seed/worker/target): _w1_epi, _w1_ex2h, _w1_rms


_X7P_ON = False  # (integ7) ctl-17-0005 PROP full verify; H200 bench decides


def _x7p__c17_fv_owns(cfg):
    raise NotImplementedError  # trim: path outside the launch census


def _x7p_owns(cfg):
    return bool(_X7P_ON and _x7p__c17_fv_owns(cfg))
# ==============================================================================================================


# ==============================================================================================================
# (svx6 graft _x7f_) (integ7) ctl-20-0006 _w1_ full verify
# copied+renamed: HW_CVT, LOG2E, W1, _W1_LAST, _W1_SMS, _W1_WS, _c20_pbf, _c20_pbt, _c20_uf, _c20_vbf, _c20_vbr, _w1_acq_sync, _w1_e4m3, _w1_fence, _w1_kernel_fn, _w1_l2h_hook, _w1_l2h_patch, _w1_launch_params, _w1_num_sms, _w1_rel_sync, _w1_store_part, _w1_tile, _w1_u, _w1_v16, _w1_ver
# shared (identical in seed/worker/target): _w1_epi, _w1_ex2h, _w1_merge, _w1_merge_u, _w1_rms, _w1_tile_d


_X7F_GROUPS = None  # (integ7) ctl-20-0006 FREF=4 _w1_ full verify for B*Hkv in [lo, hi); H200 bench decides


def _x7f_owns(cfg):
    g = cfg["batch"] * cfg["num_kv_heads"]
    return bool(_X7F_GROUPS is not None and cfg["q_len"] > 1 and not cfg["window"] and cfg["head_dim"] == 64
                and cfg["num_q_heads"] // cfg["num_kv_heads"] * cfg["q_len"] == 64 and _X7F_GROUPS[0] <= g < _X7F_GROUPS[1])
# ==============================================================================================================


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    if _x6fd_owns(cfg):
        return _x6fd__w3_kernel_fn(data)  # (svx6 graft, integ6-fp32-next)
    if _s1_owns(cfg):
        raise NotImplementedError  # trim: path outside the launch census
    if _s4_owns(cfg):
        return _s4_kernel_fn(data)  # (svx-w4) full decode, lean-fence combine
    if _s3_owns(cfg):
        raise NotImplementedError  # trim: path outside the launch census
    if _s8c_owns(cfg):
        return _s8c_kernel_fn(data)  # (s8c) sl8-w3: sd32 PACK new-token programs + QF2
    if _s2_owns(cfg):
        return _s2_kernel_fn(data)  # svx-w2
    # (w4 RISK F4) the kernels index qkv rows / cache rows with constexpr strides


# (duo2-w1) plan: shape/config only. S = min(CTAS_PER_SM * SMs // (B*Hkv), ceil(max_kv / MIN_CHUNK)) (one wave of
# resident CTAs); red.add combine iff B*Hkv < RED_MAX_GROUPS, else tree of GROUP-split groups.
# B200 job zsl: 4 CTAs/SM at maxnreg 128 (no hot-loop spills on sm_90; a few on sm_100) beats 3/SM (162-178 regs)
# by 12 % at B32 / 9 % at B16; at B=1 (latency-bound, red.add combine) 2-3/SM without the register cap is faster (24.6 vs 28.7 us).
W1 = dict(ctas_per_sm=4, maxnreg=128, ctas_per_sm_small=2, maxnreg_small=None, stages=5, block_n=64, warps=4,
          min_chunk=64, group=12, group_bal=8, red_max_groups=8, cexpr=dict(PSHIFT=8.0, TAU=0.0, PV8=False, FIRST_REG=True, STATIC=False, MERGE_U=True, ACC_REG=False, DEFER=False, NCOPY=1),
          # (d2f-r2d) red.add class (B*Hkv < 8: full verify B1): no register-prefetched first tile. With FIRST_REG the
          # first tile is gathered into registers and computed BEFORE the loop, so the pipeliner's prologue gathers of
          # tiles 1..4 issue only after tile 0's data arrived (+1 dependent DRAM round trip per CTA); without it all
          # num_stages-1 tiles are in flight at loop entry. B200 batched (jobs eeb, oau, rgu, htk): -0.8..-2.0 us.
          cexpr_small=dict(FIRST_REG=False),
          # (d2f-r3a) SWAPG (non-small): B200 job item5-d2f-r3a-1025155628-yao, us_mean fv16/fv32: base 107.4/218.8,
          # swap 106.2/218.9; with the L2 fetch limited to 64 B (H200-like half-row penalty, FINDINGS s2):
          # base 120.9/226.6 -> swap 111.2/223.0 (recovers ~70 % / ~50 % of the penalty).
          swapg=True,
          # (d2f-r4a) l2h 1: `.L2::128B` prefetch-size hint on the K/V cp.async gathers (PTX post-pass, _w1_l2h_patch):
          # an L2 miss on this CTA's 64-B half row fetches the whole 128-B row, the sibling-head CTA hits L2. B200 job
          # item5-d2f-r4a-1025175052-kef: = cuCtxSetLimit(L2 fetch 128) exactly, fv16/fv32 113.5/231.7 -> 110.3/227.1.
          # H200 hypothesis: random 64-B half-row accesses run at ~0.55 of the 128-B gather rate (FINDINGS s2).
          l2h=1,
          # (d2f-r6a-0002 via d2f-r6d / lead-0008) per-class override of the batched (tree-combine) class, keyed by the
          # group count B*Hkv (shape/config only; >= 8 = every non-small class): 128-key tiles, 168 regs, 3 CTAs/SM,
          # 5 stages, no register-prefetched first tile. sm_90 SASS: 470 instr per 128 keys (235 per 64) vs 307 per 64-key
          # tile. B200 with the H200 132-SM plan forced (r6a okz, 2 reps): fv16/fv32 116.3/236.5 -> 107.8/222.0 us.
          # Entries: (min_groups, overrides); overrides may carry a `cexpr` dict.
          class_over=[(8, dict(block_n=128, maxnreg=168, ctas_per_sm=3, stages=5, cexpr=dict(FIRST_REG=False, FIX=True, PTRUNC=True, LBF=False, EMU=1082))),
                      # (d2f6-w1 EXPEMU, expemu-0002) 1 of 8 exps on the FMA pipe (fp32 Cody-Waite + deg-2 minimax): B200
                      # fv16 -3.0 % vs integ-0002; fv32 (B*Hkv >= 64) flat -> keeps all-MUFU exps
                      (64, dict(block_n=128, maxnreg=168, ctas_per_sm=3, stages=5, cexpr=dict(FIRST_REG=False, FIX=True, PTRUNC=True, LBF=False)))],
          # (integ-0003, item5 FP32-intermediates rule) FP32 partial slots in the tree combine; LBF=False: the row sum l
          # accumulates the fp32 P' in fp32 (vmath-0003's LBF=True summed the bf16 P' in bf16 = rule risk). B200 job gco
          # (mean vs integ6): LBF=False fv16 -4.7 %; LBF=2 (fp32 sum of the bf16 P') +0.0 % (slower); bf16 LBF -6.4 %.
          p32=True)


def _w1_owns(cfg):
    raise NotImplementedError  # trim: path outside the launch census


# ======================================================================================================================
# (svx-w3b) FULL-LAYER VERIFY, B1 CLASS (window 0, q_len 8, G*L == 64, batch 1, B*Hkv < W1 red_max_groups).
# Merge rule: `_s3_` block + one dispatch line at the top of kernel_fn; everything else byte-identical to SEED.
# Kernel = the seed's _w1_ver (one KV head per CTA, 64-row tile, FP8 QK^T, fp16 online softmax, P.V fp16) restricted to
# the red.add combine class, with H200 L2-contention options on the S-way fixed-reference combine (S = 132 splits
# per KV head: the seed issues 264 x 16 KB of fp32 ATOM-with-return into ONE 16-KB accumulator per head):
#   RED 0 = Triton atomic_add (seed, ATOMG.F32x4 with return), 1 = red.global.add.v4.f32 (no return value),
#       2 = red.global.add.noftz.v4.bf16x2 (bf16 accumulator, half the atomic bytes), NCOPY accumulator copies,
#   LF lean fences (one MEMBAR.ALL.GPU per CTA: release fence + barrier, acquire-only counter atomic),
#   and the seed's plan knobs (cps, stages, VX conversion-free V operand, DEFER) exposed in S3 for benching.
# Timeline hooks (_S3_TS) are bench-only (TSON False in production: no code emitted).
# ======================================================================================================================
S3 = dict(on=False,  # (integ6-fp32) bf16 red accumulator + fp16 QK (_w1_tile)
           cps=2, maxnreg=None, stages=5, block_n=64, warps=4, ncopy=2, red=2, lf=True, vx=False,
          defer=False, l2h=1, pshift=8.0, swapg=False)


def _s3_owns(cfg):
    if not S3.get("on"):
        return False


# ===================== (l73) lat7-w3: FP32 exp2 split MUFU / FMA-pipe polynomial, V E4M3->fp16 on the ALU =====================
# 2^x for fp32 x (x <= ~8.5 here): Cody-Waite split x = j + f, j = rint(max(x, -125)) via the 1.5*2^23 magic add (exact),
# f in [-0.5, 0.5] exact, 2^f by a degree-5 relative-minimax polynomial (Horner, 5 FFMA), 2^j by adding j to the exponent
# field (integer add; |j| <= 125 keeps the result normal). Measured over 2.1M fp32 x in [-60, 8.5] (numpy model of this
# exact op sequence, lat7-w3 NOTES): max rel err 2.13e-7 (2.6 ulp), mean 6.6e-8 -- the accuracy class of MUFU
# ex2.approx.f32 (2^-22.5). Used on mask-free tiles only (finite x). FP32 in, FP32 out.
_L73_PSTEP = ("max.f32 xc, $X, 0fC2FA0000;\n\tadd.rn.f32 tt, xc, 0f4B400000;\n\tsub.rn.f32 jj, tt, 0f4B400000;\n\t"
              "sub.rn.f32 ff, xc, jj;\n\tfma.rn.f32 pp, ff, 0f3AAE0472, 0f3C1E862A;\n\tfma.rn.f32 pp, pp, ff, 0f3D635B72;\n\t"
              "fma.rn.f32 pp, pp, ff, 0f3E75FC8C;\n\tfma.rn.f32 pp, pp, ff, 0f3F317214;\n\tfma.rn.f32 pp, pp, ff, 0f3F800001;\n\t"
              "mov.b32 tb, tt;\n\tshl.b32 tb, tb, 23;\n\tmov.b32 pb, pp;\n\tadd.s32 pb, pb, tb;\n\tmov.b32 $Y, pb;\n\t")


def _l73_ex2_asm(npoly, pack):
    body = "{\n\t.reg .f32 xc, tt, jj, ff, pp;\n\t.reg .b32 tb, pb;\n\t"
    for i in range(pack):
        if i < npoly:
            body += _L73_PSTEP.replace("$X", "$%d" % (pack + i)).replace("$Y", "$%d" % i)
        else:
            body += "ex2.approx.ftz.f32 $%d, $%d;\n\t" % (i, pack + i)
    return body + "}"


_L73_A21 = tl.constexpr(_l73_ex2_asm(1, 2))
_L73_A41 = tl.constexpr(_l73_ex2_asm(1, 4))
_L73_A42 = tl.constexpr(_l73_ex2_asm(2, 4))
_L73_A43 = tl.constexpr(_l73_ex2_asm(3, 4))


@triton.jit
def _l73_poly(x):
    """Interpreter form of the polynomial exp2 above (same op sequence in tl ops)."""
    xc = tl.maximum(x, -125.0)
    t = xc + 12582912.0
    j = t - 12582912.0
    f = xc - j
    p = f * 0.001327647129073739 + 0.009675541892647743
    p = p * f + 0.05550713092088699
    p = p * f + 0.24022120237350464
    p = p * f + 0.6931469440460205
    p = p * f + 1.0000001192092896
    return (p.to(tl.int32, bitcast=True) + (t.to(tl.int32, bitcast=True) << 23)).to(tl.float32, bitcast=True)


@triton.jit
def _l73_ex2(x, NPOLY: tl.constexpr, PACK: tl.constexpr, HW: tl.constexpr = HW_CVT):
    """fp32 2^x: per group of PACK consecutive register values NPOLY by the FMA-pipe polynomial, the rest by MUFU.EX2."""
    if NPOLY == 0:
        return tl.exp2(x)
    elif HW:
        if PACK == 2:
            return tl.inline_asm_elementwise(_L73_A21, "=f,=f,f,f", [x], dtype=tl.float32, is_pure=True, pack=2)
        elif NPOLY == 1:
            return tl.inline_asm_elementwise(_L73_A41, "=f,=f,=f,=f,f,f,f,f", [x], dtype=tl.float32, is_pure=True, pack=4)
        elif NPOLY == 2:
            return tl.inline_asm_elementwise(_L73_A42, "=f,=f,=f,=f,f,f,f,f", [x], dtype=tl.float32, is_pure=True, pack=4)
        else:
            return tl.inline_asm_elementwise(_L73_A43, "=f,=f,=f,=f,f,f,f,f", [x], dtype=tl.float32, is_pure=True, pack=4)
    else:
        return _l73_poly(x)


@triton.jit
def _l73_v16(v, VCV: tl.constexpr, HW: tl.constexpr = HW_CVT):
    """E4M3 -> fp16 bits of V * 2^-8 (exact, subnormals included). VCV 1: _r3_v16's 10-op form; VCV 2: 8 ALU ops per 4
    values: half h = 0x00bb (PRMT), x = h << 7 puts e,m at bits 13..7 and the sign at bit 14; x + (x & 0x4000) moves the
    sign to bit 15 (bit 15 of x is 0, no carry across halves)."""
    if VCV == 2 and HW:
        return tl.inline_asm_elementwise(
            "{\n\t.reg .b32 t0, t1, u0, u1;\n\t"
            "prmt.b32 t0, $2, 0, 0x4140;\n\tprmt.b32 t1, $2, 0, 0x4342;\n\t"
            "shl.b32 t0, t0, 7;\n\tshl.b32 t1, t1, 7;\n\t"
            "and.b32 u0, t0, 0x40004000;\n\tand.b32 u1, t1, 0x40004000;\n\t"
            "add.u32 $0, t0, u0;\n\tadd.u32 $1, t1, u1;\n\t}",
            "=r,=r,r", [v.to(tl.uint8, bitcast=True)], dtype=tl.float16, is_pure=True, pack=4)
    else:
        return _r3_v16(v, True)


@triton.jit
def _l73_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, MASKED: tl.constexpr, NPOLY: tl.constexpr,
              PACK: tl.constexpr, VCV: tl.constexpr):
    """_r3_tile (fp32 scores, one FFMA per score for scale + max shift, P = 2^(s - m + 8) in fp32, fp32 row sums of the
    unrounded P, fp16 P only as the P.V operand) with the exp2 split between MUFU and the FMA pipe on mask-free tiles."""
    raw = tl.dot(q8, tl.trans(k))
    if MASKED:
        raw = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), raw, float("-inf"))
    m_new = tl.maximum(m, tl.max(raw, 1) * qk_scale)
    alpha = tl.exp2(m - m_new)
    arg = raw * qk_scale - (m_new - 8.0)[:, None]
    if MASKED:
        p = tl.exp2(arg)
    else:
        p = _l73_ex2(arg, NPOLY, PACK)
    l = l * alpha + tl.sum(p, 1)
    if VCV == 3:  # E4M3 P (as FA3's FP8 P.V; P <= 256 < 448) . E4M3 V: no V conversion
        acc = acc * alpha[:, None] + tl.dot(_to_e4m3(p), v)
    elif VCV > 0:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), _l73_v16(v, VCV))
    else:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
    return m_new, l, acc


@triton.jit
def _vc_v16(v, KD: tl.constexpr):
    """(vcore KD & 32) V tile converted to fp16 at the top of its own tile (its smem staging then precedes QK; frees the fp8
    registers before the softmax). Exact: E4M3 -> fp16 is exact and the tile's P.V already took v.to(fp16)."""
    if (KD & 32) != 0:
        return v.to(tl.float16)
    else:
        return v


@triton.jit
def _vc_kop(k, KD: tl.constexpr, HW: tl.constexpr = HW_CVT):
    """(vcore KD) identity on a K tile at the top of ITS OWN tile iteration. Without it Triton places the K tile's shared-memory
    staging (local_alloc -> STS) right after the prefetch LDG, i.e. BEFORE the previous tile's QK/softmax/PV: every tile then
    waits a full DRAM trip for the NEXT tile's K before computing (sm_90a SASS: LDG K(i+1) -> STS -> BAR -> QGMMA(i)). With the
    opaque identity the STS sits after tile i-1's code, so the one-tile-ahead K prefetch is actually in flight under tile i-1."""
    if KD and HW:
        return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [k.to(tl.uint8, bitcast=True)], dtype=tl.uint8,
                                         is_pure=False, pack=4).to(tl.float8e4nv, bitcast=True)
    else:
        return k


# ===================== svx-w2 (_s2_) kernels: copies of _w2_sv_attn / _w2_sd_attn + H200 L2 variants =====================
@triton.jit
def _s2_sv_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
             wa_ptr, wl_ptr, wm_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr, npt,
             L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
             WINDOW: tl.constexpr, S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr,
             COMBINE: tl.constexpr, SB: tl.constexpr, MREF: tl.constexpr, F16P: tl.constexpr,
             ABL: tl.constexpr = 0, GLATE: tl.constexpr = False, NRH: tl.constexpr = 1, PF: tl.constexpr = 0, DYN: tl.constexpr = False,
             VRED: tl.constexpr = False, FSM: tl.constexpr = False, FREF: tl.constexpr = False,
             NOMASK: tl.constexpr = False, H16: tl.constexpr = False, VALU: tl.constexpr = False,
             CLU: tl.constexpr = False, ENEW: tl.constexpr = False, CSX: tl.constexpr = False,
             FSIG: tl.constexpr = False, PIPE: tl.constexpr = False, NSTG: tl.constexpr = 3,
             QF: tl.constexpr = 0, QNC: tl.constexpr = False, LS16: tl.constexpr = False, LMMA: tl.constexpr = False,
             OWN: tl.constexpr = False, EX16: tl.constexpr = 0, LBRED: tl.constexpr = False,
             LBRED2: tl.constexpr = False, L2PF: tl.constexpr = False, NRU: tl.constexpr = False,
             GH: tl.constexpr = False, CPAD: tl.constexpr = 1, BRED: tl.constexpr = 0, NCP: tl.constexpr = 1,
             LF: tl.constexpr = False, L73: tl.constexpr = False, L73P: tl.constexpr = 0,
             L73K: tl.constexpr = 4, L73V: tl.constexpr = 0, SPEC: tl.constexpr = 0, PDLC: tl.constexpr = False,
             QH: tl.constexpr = False, SVPF_NEW_EPI: tl.constexpr = False, KD: tl.constexpr = 0):
    if PDLC:
        _spc_trigger()
    if GH:  # (s2) grid (HKV * NS, B): the two KV-head CTAs of one (b, split) are adjacent in launch order
        p0 = tl.program_id(0)
        s = p0 // HKV
        bh = tl.program_id(1) * HKV + p0 % HKV
    else:
        s = tl.program_id(0)
        bh = tl.program_id(1)
    NS: tl.constexpr = S + NEWSEP
    PSH: tl.constexpr = 8.0 if (FSM or H16) else 0.0  # f16 softmax: P = 2^(s - m + 8) (fp16 subnormal guard, common factor)          # partials per (b, head)
    R: tl.constexpr = G * L // NRH         # rows per CTA (NRH row splits of the 64 = 8 tokens x 8 q heads)
    LL: tl.constexpr = L // NRH
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    KVROW: tl.constexpr = HKV * 64
    CH: tl.constexpr = TN * NT
    bhh = bh // NRH
    rh = bh % NRH
    b = bhh // HKV
    h = bhh % HKV
    d = tl.arange(0, 64)
    r = tl.arange(0, R)
    lj = rh * LL + r // G
    qh = h * G + r % G
    tok = (b * L + lj).to(tl.int64)
    qp = qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]
    if SPEC:  # (lat7 802) page-table entries of this CTA's chunk of the PREDICTED window (seq_pred = npt * PAGE - L: the
        # table is sized for the longest request) leave with the seq load; used only if the exact chunk bounds match.
        sp_ = npt * PAGE - L
        if SPEC == 3:
            lop_ = 0
        else:
            lop_ = tl.maximum(sp_ - (WINDOW - 1), 0)
        c0p = tl.minimum(lop_ + s * CH, sp_)
        c1p = tl.minimum(c0p + CH, sp_)
        nnp = tl.arange(0, TN)
        sph = ()
        for itp in tl.static_range(NT):
            tpp = c0p + itp * TN + nnp
            if PAGE == 1:
                sph = sph + (tl.load(pt_ptr + b * pt_stride + tpp, mask=tpp < c1p, other=0).to(tl.int64),)
            else:
                sph = sph + (tl.load(pt_ptr + b * pt_stride + tpp // PAGE, mask=tpp < c1p, other=0).to(tl.int64) * PAGE
                             + tpp % PAGE,)
    if QF:  # (r6c) every seq-independent load is issued BEFORE the seq load (a CTA barrier keeps ptxas from hoisting
        # the seq load and its stall above them): q, gate, new k/v rows, positions, RoPE tables leave at t = 0
        # instead of one DRAM round trip later.
        if NEWSEP:
            is_new = s == S
        else:
            is_new = s == S - 1
        if ENEW and (QF & 4):
            NBE: tl.constexpr = 16
            cie = tl.arange(0, NBE)
            cve = (cie < L) & is_new
            ctoke = (b * L + cie).to(tl.int64)
            kbe = qkv_ptr + ctoke[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
            kx = tl.load(kbe, mask=cve[:, None], other=0.0).to(tl.float32)
            vx = tl.load(kbe + HKV * 64, mask=cve[:, None], other=0.0).to(tl.float32)
            cpos = tl.load(pos_ptr + b * L + cie, mask=cve, other=0)
            cloc = tl.load(loc_ptr + b * L + cie, mask=cve, other=0).to(tl.int64)
            ivn = tl.load(inv_ptr + tl.arange(0, 32))
        if QF & 1:
            qx = tl.load(qp).to(tl.float32)
            posl = tl.load(pos_ptr + b * L + rh * LL + tl.arange(0, LL))
            kscale = tl.load(ks_ptr)
            vscale = tl.load(vs_ptr)
        gp = qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]
        if (QF & 2) and not GLATE and not CLU:
            gt = tl.load(gp)
        if CSX and (QF & 1):
            i1q = tl.arange(0, LL * 32)
            peq = tl.load(pos_ptr + b * L + rh * LL + i1q // 32)
            ivq = tl.load(inv_ptr + i1q % 32)
        if not (QF & 8):
            tl.debug_barrier()
    # ---- dependent chain first: seq -> page table -> first K/V tile ----
    if ABL == 5:
        seq = pt_stride - 8
    else:
        seq = tl.load(seq_ptr + b)
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    rstart = tl.maximum(seq + lj - (WINDOW - 1), 0)
    if NEWSEP:
        is_new = s == S
        c0 = tl.minimum(lo + s * CH, seq)
    else:
        is_new = s == S - 1
        c0 = tl.minimum(lo + s * CH, seq)
    c1 = tl.minimum(c0 + CH, seq)
    nn = tl.arange(0, TN)
    if PF > 0:
        # (deep prefetch) every tile's page-table entries now (one round trip), K/V of the first PF tiles in flight
        phs = ()
        if SPEC:
            hit = (c0 == c0p) & (c1 == c1p)
        for it in tl.static_range(NT):
            tq = c0 + it * TN + nn
            if SPEC:
                if hit:
                    phq = sph[it]
                else:
                    if PAGE == 1:
                        phq = tl.load(pt_ptr + b * pt_stride + tq, mask=tq < c1, other=0).to(tl.int64)
                    else:
                        phq = tl.load(pt_ptr + b * pt_stride + tq // PAGE, mask=tq < c1, other=0).to(tl.int64) * PAGE + tq % PAGE
                phs = phs + (phq,)
            elif PAGE == 1:
                phs = phs + (tl.load(pt_ptr + b * pt_stride + tq, mask=tq < c1, other=0).to(tl.int64),)
            else:
                phs = phs + (tl.load(pt_ptr + b * pt_stride + tq // PAGE, mask=tq < c1, other=0).to(tl.int64) * PAGE + tq % PAGE,)
        if QH:  # (svph) q prologue in the page-table shadow: q / positions / RoPE table loaded at t = 0 (QF & 1)
            tl.static_assert(CSX and (QF & 1) == 1, "QH needs CSX and QF & 1 (peq / ivq)")
            cx1, sx1 = _cos_sin(peq.to(tl.float32) * ivq)
            ct = tl.reshape(_w2_opaque(cx1), (LL, 32))
            st = tl.reshape(_w2_opaque(sx1), (LL, 32))
            cq = tl.reshape(tl.broadcast_to(ct[:, None, :], (LL, G, 32)), (R, 32))
            sq = tl.reshape(tl.broadcast_to(st[:, None, :], (LL, G, 32)), (R, 32))
            q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, R))
        ks = ()
        vs = ()
        for it in tl.static_range(PF):
            if it < NT:
                tq = c0 + it * TN + nn
                kvo = phs[it][:, None] * KVROW + h * 64 + d[None, :]
                ks = ks + (tl.load(kc_ptr + kvo, mask=(tq < c1)[:, None], other=0.0),)
                vs = vs + (tl.load(vc_ptr + kvo, mask=(tq < c1)[:, None], other=0.0),)
    else:
        t = c0 + nn
        tm = t < c1
        if SPEC:
            hit = (c0 == c0p) & (c1 == c1p)
            if hit:
                phys = sph[0]
            else:
                if PAGE == 1:
                    phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
                else:
                    phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
        elif ABL == 1:
            phys = t.to(tl.int64)
        elif PAGE == 1:
            phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
        else:
            phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
        if QH:  # (svph) q prologue in the page-table shadow: q / positions / RoPE table loaded at t = 0 (QF & 1)
            tl.static_assert(CSX and (QF & 1) == 1, "QH needs CSX and QF & 1 (peq / ivq)")
            cx1, sx1 = _cos_sin(peq.to(tl.float32) * ivq)
            ct = tl.reshape(_w2_opaque(cx1), (LL, 32))
            st = tl.reshape(_w2_opaque(sx1), (LL, 32))
            cq = tl.reshape(tl.broadcast_to(ct[:, None, :], (LL, G, 32)), (R, 32))
            sq = tl.reshape(tl.broadcast_to(st[:, None, :], (LL, G, 32)), (R, 32))
            q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, R))
        kvo = phys[:, None] * KVROW + h * 64 + d[None, :]
        k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
        v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
        if NT > 1:
            t2 = t + TN
            tm2 = t2 < c1
            if SPEC:
                if hit:
                    phys_n = sph[1]
                else:
                    if PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
            elif ABL == 1:
                phys_n = t2.to(tl.int64)
            elif PAGE == 1:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
            else:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    if L2PF and NT > 1:  # (r5c) every page-table entry of this CTA's chunk now (1-D, one round trip, in flight with tile 0)
        iaq = c0 + tl.arange(0, CH)
        tmaq = iaq < c1
        if PAGE == 1:
            paq = tl.load(pt_ptr + b * pt_stride + iaq, mask=tmaq, other=0).to(tl.int64)
        else:
            paq = tl.load(pt_ptr + b * pt_stride + iaq // PAGE, mask=tmaq, other=0).to(tl.int64) * PAGE + iaq % PAGE
    # ---- independent loads: q rows (+RoPE partners), positions, scales, gate (epilogue) ----
    if ENEW and not (QF & 4):  # (r4c) the new-token CTA's k/v rows, positions and cache rows now (not after the q prologue)
        NBE: tl.constexpr = 16
        cie = tl.arange(0, NBE)
        cve = (cie < L) & is_new
        ctoke = (b * L + cie).to(tl.int64)
        kbe = qkv_ptr + ctoke[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
        kx = tl.load(kbe, mask=cve[:, None], other=0.0).to(tl.float32)
        vx = tl.load(kbe + HKV * 64, mask=cve[:, None], other=0.0).to(tl.float32)
        cpos = tl.load(pos_ptr + b * L + cie, mask=cve, other=0)
        cloc = tl.load(loc_ptr + b * L + cie, mask=cve, other=0).to(tl.int64)
    if not (QF & 1):
        qx = tl.load(qp).to(tl.float32)
        posl = tl.load(pos_ptr + b * L + rh * LL + tl.arange(0, LL))
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    gp = qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]
    if CLU:  # (r4c) this CTA reduces rows [s*RC, (s+1)*RC) of the (b, h) cluster: their gate rows now
        RC: tl.constexpr = R // NS
        cl_r = s * RC + tl.arange(0, RC)
        cl_tok = (b * L + cl_r // G).to(tl.int64)
        cl_qh = h * G + cl_r % G
        gtc = tl.load(qkv_ptr + cl_tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + cl_qh[:, None] * 64 + d[None, :])
    if GLATE:  # gate rows: L2 prefetch now (one per 128-B row), loaded by the last arriver next to the partial sums
        if is_new:
            _w2_l2_prefetch(qkv_ptr + tok * ROW + (HQ * 64 + 2 * HKV * 64) + qh * 64)
    elif not CLU and not (QF & 2):
        gt = tl.load(gp)
    # ---- q prologue: rmsnorm, RoPE (one angle row per token, broadcast over G heads), E4M3 ----
    d2 = tl.arange(0, 32)
    if not QH:
        if CSX:  # (r4c) cos/sin once per (token, pair) in a 1-D layout (2 angles / thread), then broadcast over the G heads
            if QF & 1:
                cx1, sx1 = _cos_sin(peq.to(tl.float32) * ivq)
            else:
                i1 = tl.arange(0, LL * 32)
                pe = tl.load(pos_ptr + b * L + rh * LL + i1 // 32)
                cx1, sx1 = _cos_sin(pe.to(tl.float32) * tl.load(inv_ptr + i1 % 32))
            ct = tl.reshape(_w2_opaque(cx1), (LL, 32))
            st = tl.reshape(_w2_opaque(sx1), (LL, 32))
        else:
            ct, st = _cos_sin(posl.to(tl.float32)[:, None] * tl.load(inv_ptr + d2)[None, :])  # [L, 32]
        cq = tl.reshape(tl.broadcast_to(ct[:, None, :], (LL, G, 32)), (R, 32))
        sq = tl.reshape(tl.broadcast_to(st[:, None, :], (LL, G, 32)), (R, 32))
        if ABL == 10 or ABL == 12:  # (ablation) no q prologue math
            q8 = _to_e4m3(qx)
        elif QNC:  # (r6c) |q| <= 8 after rmsnorm + RoPE (pair norms preserved): the +-448 clamp is dead work
            q8 = _w2_norm_rope(qx, cq, sq, R).to(tl.float8e4nv)
        else:
            q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, R))
    m = tl.full([R], -1e30, tl.float32)
    l = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, 64], tl.float32)
    # ---- new tokens ----
    if is_new and ABL != 11 and ABL != 12 and not SVPF_NEW_EPI:
        NB: tl.constexpr = 16
        ci = tl.arange(0, NB)
        cv = ci < L
        ctok = (b * L + ci).to(tl.int64)
        if not ENEW:
            kb = qkv_ptr + ctok[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
            kx = tl.load(kb, mask=cv[:, None], other=0.0).to(tl.float32)
            vx = tl.load(kb + HKV * 64, mask=cv[:, None], other=0.0).to(tl.float32)
            cpos = tl.load(pos_ptr + b * L + ci, mask=cv, other=0)
            cloc = tl.load(loc_ptr + b * L + ci, mask=cv, other=0).to(tl.int64)
        if NRU and CSX and NRH == 1 and NB == 2 * LL:
            # (r5c) the new keys are the query tokens: reuse q's angles (rows 0..7; rows 8..15 are padding, kx = 0)
            cn = tl.reshape(tl.permute(tl.join(ct, ct), (2, 0, 1)), (NB, 32))
            sn_ = tl.reshape(tl.permute(tl.join(st, st), (2, 0, 1)), (NB, 32))
        else:
            if (QF & 4) and ENEW:
                cn, sn_ = _cos_sin(cpos.to(tl.float32)[:, None] * ivn[None, :])  # [NB, 32]
            else:
                cn, sn_ = _cos_sin(cpos.to(tl.float32)[:, None] * tl.load(inv_ptr + d2)[None, :])  # [NB, 32]
        kn = _to_e4m3(_w2_norm_rope(kx, cn, sn_, NB) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = cloc[:, None] * KVROW + h * 64 + d[None, :]
        smask = cv[:, None] & (rh == 0)  # one writer per new row
        tl.store(kc_ptr + dst, kn, mask=smask)
        tl.store(vc_ptr + dst, vn, mask=smask)
        sc = tl.dot(q8, tl.trans(kn)) * qk_scale
        sc = tl.where(cv[None, :] & (ci[None, :] <= lj[:, None]), sc, float("-inf"))
        if H16:  # (r3c) online max; P = 2^(s - m + 8) in fp16; V fp16 (x 2^-8 if VALU, folded into the epilogue)
            m = tl.maximum(m, tl.max(sc, 1))
            p = tl.exp2(sc - (m[:, None] - PSH))
            l = tl.sum(p, 1)
            acc = tl.dot(p.to(tl.float16), _r3_v16(vn, VALU))
        elif FREF:
            p = tl.exp2(sc)  # (r1c) fixed reference 0: |score| <= ~73 (log2 units) by QK-norm, P in bf16 range
            l = tl.sum(p, 1)
            acc = _r1_pv(p, vn)
        else:
            m = tl.maximum(m, tl.max(sc, 1))
            p = tl.exp2(sc - (m[:, None] - PSH))
            l = tl.sum(p, 1)
            acc = tl.dot(p.to(tl.float16), vn.to(tl.float16))
    if FSM:
        sc16 = qk_scale.to(tl.float16)
    if L2PF and NT > 1:  # (r5c) L2 prefetch of the K and V rows of tiles 1.. (no registers held): their loads hit L2
        _w2_l2_prefetch(kc_ptr + paq * KVROW + h * 64)
        _w2_l2_prefetch(vc_ptr + paq * KVROW + h * 64)
    # ---- cached keys: NT tiles of TN keys, next tile's K/V (and the one after's page table) prefetched ----
    if LMMA:
        l = l[:, None] + tl.zeros([R, 16], tl.float32)  # (r6c) [R, 16] row-sum accumulator (P . ones)
    if PIPE:  # (r4c) rolled loop, Triton software pipeline (cp.async K/V into shared memory, NSTG stages)
        if c0 < c1:
            for it in tl.range(0, NT, num_stages=NSTG):
                tcur = c0 + it * TN + nn
                tmc = tcur < c1
                if PAGE == 1:
                    php = tl.load(pt_ptr + b * pt_stride + tcur, mask=tmc, other=0).to(tl.int64)
                else:
                    php = tl.load(pt_ptr + b * pt_stride + tcur // PAGE, mask=tmc, other=0).to(tl.int64) * PAGE + tcur % PAGE
                kvp = php[:, None] * KVROW + h * 64 + d[None, :]
                kk = tl.load(kc_ptr + kvp, mask=tmc[:, None], other=0.0)
                vv = tl.load(vc_ptr + kvp, mask=tmc[:, None], other=0.0)
                m, l, acc = _r3_tile(q8, kk, vv, tcur, c1, rstart, m, l, acc, qk_scale, True, VALU)
    elif DYN:  # rolled loop (fewer registers than the unrolled one on sm_90): K/V one tile ahead, page table two ahead
        for it in range(NT):
            k = k_c
            v = v_c
            tcur = c0 + it * TN + nn
            kvo = phys_n[:, None] * KVROW + h * 64 + d[None, :]
            tmn = (tcur + TN) < c1
            k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
            v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
            t3 = tcur + 2 * TN
            if PAGE == 1:
                phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=t3 < c1, other=0).to(tl.int64)
            else:
                phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=t3 < c1, other=0).to(tl.int64) * PAGE + t3 % PAGE
            sc = tl.dot(q8, tl.trans(k)) * qk_scale
            sc = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), sc, float("-inf"))
            m_new = tl.maximum(m, tl.max(sc, 1))
            alpha = tl.exp2(m - m_new)
            p = tl.exp2(sc - m_new[:, None])
            l = l * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
            m = m_new
    elif c0 < c1 and ABL != 7 and ABL != 13 and ABL != 12:
        rs_hi = tl.maximum(seq + (rh * LL + LL - 1) - (WINDOW - 1), 0)  # latest window start of this CTA's rows
        if PF > 0:
            kq = ks  # grown inside this block only (scf.if yields keep their types)
            vq = vs
        for it in tl.static_range(NT):
            tcur = c0 + it * TN + nn
            if PF > 0:
                k = _vc_kop(kq[it], (KD >> it) & 1)
                v = _vc_v16(vq[it], KD)
                if it + PF < NT:
                    tq = tcur + PF * TN
                    kvo = phs[it + PF][:, None] * KVROW + h * 64 + d[None, :]
                    kq = kq + (tl.load(kc_ptr + kvo, mask=(tq < c1)[:, None], other=0.0),)
                    vq = vq + (tl.load(vc_ptr + kvo, mask=(tq < c1)[:, None], other=0.0),)
            else:
                k = _vc_kop(k_c, (KD >> it) & 1)
                v = _vc_v16(v_c, KD)
            if PF == 0 and it + 1 < NT:
                tmn = (tcur + TN) < c1
                kvo = phys_n[:, None] * KVROW + h * 64 + d[None, :]
                k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
                v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
                if it + 2 < NT:  # page table two tiles ahead
                    t3 = tcur + 2 * TN
                    tm3 = t3 < c1
                    if SPEC:
                        if hit:
                            phys_n = sph[it + 2]
                        else:
                            if PAGE == 1:
                                phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                            else:
                                phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
                    elif ABL == 1:
                        phys_n = t3.to(tl.int64)
                    elif PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
            if H16:  # (r3c) fp32 scores, fp16 P via ex2.approx.f16x2, fp16 V: 1-1.5 conversion-pipe ops / score (FREF: 3)
                ts = c0 + it * TN
                if (ts >= rs_hi) & (ts + TN <= c1):
                    if L73:  # (l73) mask-free tile: exp2 split MUFU / polynomial, V on the ALU
                        m, l, acc = _l73_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, False, L73P, L73K, L73V)
                    elif EX16 > 0:
                        m, l, acc = _r5_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, False, VALU, EX16, LS16, LMMA)
                    else:
                        m, l, acc = _r3_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, False, VALU)
                else:
                    if L73:
                        m, l, acc = _l73_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, True, L73P, L73K, L73V)
                    elif EX16 > 0:
                        m, l, acc = _r5_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, True, VALU, EX16, LS16, LMMA)
                    else:
                        m, l, acc = _r3_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, True, VALU)
            elif FREF:  # (r1c) fixed-reference softmax: no running max / rescale; interior tiles mask-free
                if NOMASK:
                    ts = c0 + it * TN
                    if (ts >= rs_hi) & (ts + TN <= c1):
                        l, acc = _r1_tile(q8, k, v, tcur, c1, rstart, l, acc, qk_scale, False)
                    else:
                        l, acc = _r1_tile(q8, k, v, tcur, c1, rstart, l, acc, qk_scale, True)
                else:
                    l, acc = _r1_tile(q8, k, v, tcur, c1, rstart, l, acc, qk_scale, True)
            elif FSM:  # (r1c) fp16 scores + ex2.approx.f16x2 softmax (half the MUFU/FMA issue of the fp32 path)
                s16 = tl.dot(q8, tl.trans(k), out_dtype=tl.float16) * sc16
                s16 = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), s16, float("-inf"))
                m, l, acc = _update16(s16, v.to(tl.float16), m, l, acc, HW_CVT)
            else:
                if ABL == 2:
                    sc = tl.sum(k.to(tl.float32), 1)[None, :] * qk_scale + tl.sum(q8.to(tl.float32), 1)[:, None]
                else:
                    sc = tl.dot(q8, tl.trans(k)) * qk_scale
                sc = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), sc, float("-inf"))
                m_new = tl.maximum(m, tl.max(sc, 1))
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(sc - m_new[:, None])
                l = l * alpha + tl.sum(p, 1)
                if ABL == 2:
                    acc = acc * alpha[:, None] + tl.sum(p, 1)[:, None] * tl.sum(v.to(tl.float32), 0)[None, :]
                else:
                    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
                m = m_new
    if LMMA:  # (r6c) all 16 columns hold the same fp32 row sum
        l = tl.max(l, 1)
    # ---- combine + epilogue ----
    if VALU:
        vscale = vscale * 256.0  # V entered P.V as V * 2^-8 (exact)
    ob = out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :]
    if CLU:
        # (r4c) thread-block-cluster combine: the NS split CTAs of one (b, h) form a cluster. Each writes its partial
        # (m, l, acc) to its own shared memory (a region above Triton's allocation), cluster barrier (release/acquire),
        # then CTA s reads rows [s*RC, (s+1)*RC) of all NS partials over DSMEM, merges them with the exact max and
        # writes their epilogue. No global atomics, counters, fences or workspace; the epilogue is spread over NS CTAs.
        PARTB: tl.constexpr = R * 64 * 4 + 2 * R * 4
        sbase = _cl_base(PARTB)
        _cl_st(sbase + (r[:, None] * 64 + d[None, :]) * 4, acc)
        _cl_st(sbase + R * 256 + r * 4, m)
        _cl_st(sbase + R * 256 + R * 4 + r * 4, l)
        _cl_arrive()
        _cl_wait()
        jj = tl.arange(0, NS)
        cl_i = tl.arange(0, RC)
        mrow = s * RC + cl_i
        ms = _cl_ld(sbase + R * 256 + mrow[None, :] * 4 + 0 * jj[:, None], jj[:, None] + 0 * mrow[None, :])  # [NS, RC]
        ls = _cl_ld(sbase + R * 256 + R * 4 + mrow[None, :] * 4 + 0 * jj[:, None], jj[:, None] + 0 * mrow[None, :])
        xa = (mrow[None, :, None] * 64 + d[None, None, :]) * 4 + 0 * jj[:, None, None]
        xs = _cl_ld(sbase + xa, jj[:, None, None] + 0 * xa)  # [NS, RC, 64]
        _cl_arrive()  # this CTA's remote reads are done (release); its own smem must outlive the others' reads
        mx = tl.max(ms, 0)
        w = tl.exp2(ms - mx[None, :])
        LSc = tl.sum(w * ls, 0)
        Ac = tl.sum(xs * w[:, :, None], 0)
        obc = out_ptr + cl_tok[:, None] * (HQ * 64) + cl_qh[:, None] * 64 + d[None, :]
        _w2_epi(Ac, LSc, vscale, gtc, obc, FSIG)
        _cl_wait()
    elif NS == 1 or ABL == 3 or ABL == 13 or ABL == 12:
        if GLATE:
            gt = tl.load(gp)
        _w2_epi(acc, l, vscale, gt, ob, FSIG)
    else:
        rr = bh.to(tl.int64) * R + r
        if COMBINE == 1 and (BRED > 0 or NCP > 1 or CPAD > 1 or VRED or LF):
            # (s2) fixed-reference red.add combine, H200 L2-contention variants: NCP accumulator copies (split s adds
            # into copy s % NCP: NS/NCP same-address atomics instead of NS), BRED bf16 accumulator (half the atomic
            # ops/bytes), CPAD counter stride (one 128-B line per counter instead of 32 counters per line).
            if FREF:
                f = tl.full([R], 1.0, tl.float32)
            else:
                f = tl.exp2(tl.minimum(m - MREF, 100.0))
            rw = (bh.to(tl.int64) * NCP + s % NCP) * R + r  # this split's copy
            wab = wa_ptr.to(tl.pointer_type(tl.bfloat16))
            if BRED == 2:  # red.v4.bf16x2 (no return value; 16 B per op)
                _s2_redbf(wab, rw, acc * f[:, None], R)
            elif BRED:  # ATOMG.E.ADD.BF16x8
                tl.atomic_add(wab + rw[:, None] * 64 + d[None, :], (acc * f[:, None]).to(tl.bfloat16),
                              sem="relaxed", scope="gpu")
            elif VRED:  # red.v4.f32 (no return value)
                _w2_red4(wa_ptr, rw, acc * f[:, None], R)
            else:
                tl.atomic_add(wa_ptr + rw[:, None] * 64 + d[None, :], acc * f[:, None], sem="relaxed", scope="gpu")
            tl.atomic_add(wl_ptr + rw, l * f, sem="relaxed", scope="gpu")  # Triton masks the replicated l lanes
            if not PDLC:
                _rel_sync()
                if LF:  # (s2) lean fences: release = every thread's fence + CTA barrier (threadFenceReduction pattern), so the
                    # counter atomic itself is acquire-only (no 2nd MEMBAR before it) and the last arriver's loads follow it through
                    # the CTA barrier (no 3rd MEMBAR); the .cg loads read L2
                    arrived = tl.atomic_add(cnt_ptr + bh * CPAD, 1, sem="acquire", scope="gpu")
                else:
                    arrived = tl.atomic_add(cnt_ptr + bh * CPAD, 1, sem="acq_rel", scope="gpu")
                if arrived == NS - 1:
                    if LF:
                        tl.debug_barrier()
                    else:
                        _acq_sync()
                    r0 = bh.to(tl.int64) * NCP * R + r
                    if BRED:
                        A = tl.load(wab + r0[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                    else:
                        A = tl.load(wa_ptr + r0[:, None] * 64 + d[None, :], cache_modifier=".cg")
                    LS = tl.load(wl_ptr + r0, cache_modifier=".cg")
                    for cc in tl.static_range(1, NCP):
                        if BRED:
                            A += tl.load(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                        else:
                            A += tl.load(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg")
                        LS += tl.load(wl_ptr + r0 + cc * R, cache_modifier=".cg")
                    if GLATE:
                        gt = tl.load(gp)
                    tl.debug_barrier()  # every thread's reads done before any reset (LS is replicated across threads)
                    for cc in tl.static_range(NCP):
                        if BRED:
                            tl.store(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.bfloat16))
                        else:
                            tl.store(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.float32))
                        tl.store(wl_ptr + r0 + cc * R, tl.zeros([R], tl.float32))
                    tl.store(cnt_ptr + bh * CPAD, 0)
                    _w2_epi(A, LS, vscale, gt, ob, FSIG)
        elif COMBINE == 1:
            if FREF:
                f = tl.full([R], 1.0, tl.float32)  # every split shares the fixed reference: a plain sum
            else:
                f = tl.exp2(tl.minimum(m - MREF, 100.0))
            ap = wa_ptr + rr[:, None] * 64 + d[None, :]
            if OWN and s == NS - 1:
                # (r5c) owner combine: the last split (it also carries the new tokens -> the straggler) keeps its own
                # partial in registers: no red.add / release fence / counter atomic of its own on the critical path.
                # It waits until the other NS - 1 splits have arrived (all are dispatched before it: lower blockIdx.x,
                # and the plan keeps the grid within one wave), then adds the accumulated sum (acquire: volatile poll +
                # fence.acq_rel; .cg loads).
                cv = tl.load(cnt_ptr + bh, volatile=True)
                t0 = _s4_now(cv)
                dt = t0 - t0
                while (cv < NS - 1) & (dt < 2000000000):  # (aud-attn) bounded: %globaltimer 2 s, then trap
                    cv = tl.load(cnt_ptr + bh, volatile=True)
                    dt = _s4_now(cv) - t0
                if cv < NS - 1:
                    _aud_trap()
                _acq_sync()
                A = tl.load(ap, cache_modifier=".cg") + acc * f[:, None]
                LS = tl.load(wl_ptr + rr, cache_modifier=".cg") + l * f
                if GLATE:
                    gt = tl.load(gp)
                tl.debug_barrier()  # every thread's reads done before any reset
                tl.store(ap, tl.zeros([R, 64], tl.float32))
                tl.store(wl_ptr + rr, tl.zeros([R], tl.float32))
                tl.store(cnt_ptr + bh, 0)
                _w2_epi(A, LS, vscale, gt, ob, FSIG)
            elif OWN:
                if VRED:
                    _w2_red4(wa_ptr, rr, acc * f[:, None], R)
                else:
                    tl.atomic_add(ap, acc * f[:, None], sem="relaxed", scope="gpu")
                tl.atomic_add(wl_ptr + rr, l * f, sem="relaxed", scope="gpu")
                _rel_sync()
                tl.atomic_add(cnt_ptr + bh, 1, sem="acq_rel", scope="gpu")
            elif LBRED:
                # (r5c) bf16x2 red.add accumulator: half the L2 atomic bytes of the fp32 one (fixed reference: bf16 has
                # the fp32 exponent range; 8-bit mantissa, <= NS roundings: ~0.5 % rel, inside the 15 % sliding bound)
                wab = wa_ptr.to(tl.pointer_type(tl.bfloat16))
                apb = wab + rr[:, None] * 64 + d[None, :]
                if LBRED2:
                    tl.atomic_add(apb, (acc * f[:, None]).to(tl.bfloat16), sem="relaxed", scope="gpu")
                else:
                    _w2_redbf(wab, rr, acc * f[:, None], R)
                tl.atomic_add(wl_ptr + rr, l * f, sem="relaxed", scope="gpu")
                _rel_sync()
                arrived = tl.atomic_add(cnt_ptr + bh, 1, sem="acq_rel", scope="gpu")
                if arrived == NS - 1:
                    _acq_sync()
                    A = tl.load(apb, cache_modifier=".cg").to(tl.float32)
                    LS = tl.load(wl_ptr + rr, cache_modifier=".cg")
                    if GLATE:
                        gt = tl.load(gp)
                    tl.debug_barrier()
                    tl.store(apb, tl.zeros([R, 64], tl.bfloat16))
                    tl.store(wl_ptr + rr, tl.zeros([R], tl.float32))
                    tl.store(cnt_ptr + bh, 0)
                    _w2_epi(A, LS, vscale, gt, ob, FSIG)
            else:
              if VRED:  # (r1c) 16-B vector red.add: a quarter of the L2 atomic ops
                _w2_red4(wa_ptr, rr, acc * f[:, None], R)
              else:
                tl.atomic_add(ap, acc * f[:, None], sem="relaxed", scope="gpu")
              tl.atomic_add(wl_ptr + rr, l * f, sem="relaxed", scope="gpu")
              _rel_sync()
              arrived = tl.atomic_add(cnt_ptr + bh, 1, sem="acq_rel", scope="gpu")
              if arrived == NS - 1:
                _acq_sync()
                A = tl.load(ap, cache_modifier=".cg")
                LS = tl.load(wl_ptr + rr, cache_modifier=".cg")
                if GLATE:
                    gt = tl.load(gp)
                tl.debug_barrier()  # every thread's reads done before any reset (LS is replicated across threads)
                tl.store(ap, tl.zeros([R, 64], tl.float32))
                tl.store(wl_ptr + rr, tl.zeros([R], tl.float32))
                tl.store(cnt_ptr + bh, 0)
                _w2_epi(A, LS, vscale, gt, ob, FSIG)
        else:
            slot = bh.to(tl.int64) * NS + s
            so = (slot * R + r)
            if F16P:
                tl.store(wa_ptr + so[:, None] * 64 + d[None, :], (acc / tl.where(l > 0, l, 1.0)[:, None]).to(tl.float32))
            else:
                tl.store(wa_ptr + so[:, None] * 64 + d[None, :], acc)
            tl.store(wl_ptr + so, l)
            tl.store(wm_ptr + so, m)
            _rel_sync()
            arrived = tl.atomic_add(cnt_ptr + bh, 1, sem="acq_rel", scope="gpu")
            if arrived == NS - 1:
                _acq_sync()
                tl.store(cnt_ptr + bh, 0)
                if GLATE:
                    gt = tl.load(gp)
                M = tl.full([R], -1e30, tl.float32)
                LS = tl.zeros([R], tl.float32)
                A = tl.zeros([R, 64], tl.float32)
                for j0 in tl.static_range(0, NS, SB):
                    jj = j0 + tl.arange(0, SB)
                    jm = jj < NS
                    ri = (bh.to(tl.int64) * NS + jj)[:, None] * R + r[None, :]  # [SB, R]
                    ms = tl.load(wm_ptr + ri, mask=jm[:, None], other=-1e30, cache_modifier=".cg")
                    ls = tl.load(wl_ptr + ri, mask=jm[:, None], other=0.0, cache_modifier=".cg")
                    os_ = tl.load(wa_ptr + ri[:, :, None] * 64 + d[None, None, :], mask=jm[:, None, None], other=0.0,
                                  cache_modifier=".cg").to(tl.float32)
                    n_ = tl.maximum(M, tl.max(ms, 0))
                    if F16P:
                        w = tl.exp2(ms - n_[None, :]) * ls
                    else:
                        w = tl.exp2(ms - n_[None, :])
                    e = tl.exp2(M - n_)
                    if F16P:
                        LS = LS * e + tl.sum(w, 0)
                    else:
                        LS = LS * e + tl.sum(w * ls, 0)
                    A = A * e[:, None] + tl.sum(os_ * w[:, :, None], 0)
                    M = n_
                _w2_epi(A, LS, vscale, gt, ob, FSIG)


@triton.jit
def _so_sv_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
             wa_ptr, wl_ptr, wm_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr, npt,
             L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
             WINDOW: tl.constexpr, S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr,
             COMBINE: tl.constexpr, SB: tl.constexpr, MREF: tl.constexpr, F16P: tl.constexpr,
             ABL: tl.constexpr = 0, GLATE: tl.constexpr = False, NRH: tl.constexpr = 1, PF: tl.constexpr = 0, DYN: tl.constexpr = False,
             VRED: tl.constexpr = False, FSM: tl.constexpr = False, FREF: tl.constexpr = False,
             NOMASK: tl.constexpr = False, H16: tl.constexpr = False, VALU: tl.constexpr = False,
             CLU: tl.constexpr = False, ENEW: tl.constexpr = False, CSX: tl.constexpr = False,
             FSIG: tl.constexpr = False, PIPE: tl.constexpr = False, NSTG: tl.constexpr = 3,
             QF: tl.constexpr = 0, QNC: tl.constexpr = False, LS16: tl.constexpr = False, LMMA: tl.constexpr = False,
             OWN: tl.constexpr = False, EX16: tl.constexpr = 0, LBRED: tl.constexpr = False,
             LBRED2: tl.constexpr = False, L2PF: tl.constexpr = False, NRU: tl.constexpr = False,
             GH: tl.constexpr = False, CPAD: tl.constexpr = 1, BRED: tl.constexpr = 0, NCP: tl.constexpr = 1,
             LF: tl.constexpr = False, L73: tl.constexpr = False, L73P: tl.constexpr = 0,
             L73K: tl.constexpr = 4, L73V: tl.constexpr = 0, SPEC: tl.constexpr = 0, PDLC: tl.constexpr = False,
             QH: tl.constexpr = False, SVPF_NEW_EPI: tl.constexpr = False, KD: tl.constexpr = 0,
             VPRE: tl.constexpr = 0, FROZ: tl.constexpr = 0, FRSH: tl.constexpr = 14.0,
             FRSC: tl.constexpr = 6.103515625e-05, NORED: tl.constexpr = 0,
             POSSEQ: tl.constexpr = 0, NPRE: tl.constexpr = 0):
    if PDLC:
        _spc_trigger()
    if GH:  # (s2) grid (HKV * NS, B): the two KV-head CTAs of one (b, split) are adjacent in launch order
        p0 = tl.program_id(0)
        s = p0 // HKV
        bh = tl.program_id(1) * HKV + p0 % HKV
    else:
        s = tl.program_id(0)
        bh = tl.program_id(1)
    NS: tl.constexpr = S + NEWSEP
    PSH: tl.constexpr = 8.0 if (FSM or H16) else 0.0  # f16 softmax: P = 2^(s - m + 8) (fp16 subnormal guard, common factor)          # partials per (b, head)
    R: tl.constexpr = G * L // NRH         # rows per CTA (NRH row splits of the 64 = 8 tokens x 8 q heads)
    LL: tl.constexpr = L // NRH
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    KVROW: tl.constexpr = HKV * 64
    CH: tl.constexpr = TN * NT
    bhh = bh // NRH
    rh = bh % NRH
    b = bhh // HKV
    h = bhh % HKV
    d = tl.arange(0, 64)
    r = tl.arange(0, R)
    lj = rh * LL + r // G
    qh = h * G + r % G
    tok = (b * L + lj).to(tl.int64)
    qp = qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]
    if SPEC:  # (lat7 802) page-table entries of this CTA's chunk of the PREDICTED window (seq_pred = npt * PAGE - L: the
        # table is sized for the longest request) leave with the seq load; used only if the exact chunk bounds match.
        sp_ = npt * PAGE - L
        if SPEC == 3:
            lop_ = 0
        else:
            lop_ = tl.maximum(sp_ - (WINDOW - 1), 0)
        c0p = tl.minimum(lop_ + s * CH, sp_)
        c1p = tl.minimum(c0p + CH, sp_)
        nnp = tl.arange(0, TN)
        sph = ()
        for itp in tl.static_range(NT):
            tpp = c0p + itp * TN + nnp
            if PAGE == 1:
                sph = sph + (tl.load(pt_ptr + b * pt_stride + tpp, mask=tpp < c1p, other=0).to(tl.int64),)
            else:
                sph = sph + (tl.load(pt_ptr + b * pt_stride + tpp // PAGE, mask=tpp < c1p, other=0).to(tl.int64) * PAGE
                             + tpp % PAGE,)
    if QF:  # (r6c) every seq-independent load is issued BEFORE the seq load (a CTA barrier keeps ptxas from hoisting
        # the seq load and its stall above them): q, gate, new k/v rows, positions, RoPE tables leave at t = 0
        # instead of one DRAM round trip later.
        if NEWSEP:
            is_new = s == S
        else:
            is_new = s == S - 1
        if ENEW and (QF & 4):
            NBE: tl.constexpr = 16
            cie = tl.arange(0, NBE)
            cve = (cie < L) & is_new
            ctoke = (b * L + cie).to(tl.int64)
            kbe = qkv_ptr + ctoke[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
            kx = tl.load(kbe, mask=cve[:, None], other=0.0).to(tl.float32)
            vx = tl.load(kbe + HKV * 64, mask=cve[:, None], other=0.0).to(tl.float32)
            cpos = tl.load(pos_ptr + b * L + cie, mask=cve, other=0)
            cloc = tl.load(loc_ptr + b * L + cie, mask=cve, other=0).to(tl.int64)
            ivn = tl.load(inv_ptr + tl.arange(0, 32))
        if QF & 1:
            qx = tl.load(qp).to(tl.float32)
            posl = tl.load(pos_ptr + b * L + rh * LL + tl.arange(0, LL))
            kscale = tl.load(ks_ptr)
            vscale = tl.load(vs_ptr)
        gp = qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]
        if (QF & 2) and not GLATE and not CLU:
            gt = tl.load(gp)
        if CSX and (QF & 1):
            i1q = tl.arange(0, LL * 32)
            peq = tl.load(pos_ptr + b * L + rh * LL + i1q // 32)
            ivq = tl.load(inv_ptr + i1q % 32)
        if not (QF & 8):
            tl.debug_barrier()
    if NPRE:
        if NEWSEP:
            is_new = s == S
        else:
            is_new = s == S - 1
        NBP: tl.constexpr = 16
        ci = tl.arange(0, NBP)
        cv = (ci < L) & is_new
        ctok = (b * L + ci).to(tl.int64)
        kb = qkv_ptr + ctok[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
        kx = tl.load(kb, mask=cv[:, None], other=0.).to(tl.float32)
        vx = tl.load(kb + HKV * 64, mask=cv[:, None], other=0.).to(tl.float32)
        cpos = tl.load(pos_ptr + b * L + ci, mask=cv, other=0)
        cloc = tl.load(loc_ptr + b * L + ci, mask=cv, other=0).to(tl.int64)
        niv = tl.load(inv_ptr + tl.arange(0, 32))
        nks = tl.load(ks_ptr)
        nvs = tl.load(vs_ptr)
        if NPRE == 2:
            tl.debug_barrier()
    # ---- dependent chain first: seq -> page table -> first K/V tile ----
    if ABL == 5:
        seq = pt_stride - 8
    elif POSSEQ:
        seq = tl.load(pos_ptr + b * L).to(tl.int32)
    else:
        seq = tl.load(seq_ptr + b)
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    rstart = tl.maximum(seq + lj - (WINDOW - 1), 0)
    if NEWSEP:
        is_new = s == S
        c0 = tl.minimum(lo + s * CH, seq)
    else:
        is_new = s == S - 1
        c0 = tl.minimum(lo + s * CH, seq)
    c1 = tl.minimum(c0 + CH, seq)
    nn = tl.arange(0, TN)
    if PF > 0:
        # (deep prefetch) every tile's page-table entries now (one round trip), K/V of the first PF tiles in flight
        phs = ()
        if SPEC:
            hit = (c0 == c0p) & (c1 == c1p)
        for it in tl.static_range(NT):
            tq = c0 + it * TN + nn
            if SPEC:
                if hit:
                    phq = sph[it]
                else:
                    if PAGE == 1:
                        phq = tl.load(pt_ptr + b * pt_stride + tq, mask=tq < c1, other=0).to(tl.int64)
                    else:
                        phq = tl.load(pt_ptr + b * pt_stride + tq // PAGE, mask=tq < c1, other=0).to(tl.int64) * PAGE + tq % PAGE
                phs = phs + (phq,)
            elif PAGE == 1:
                phs = phs + (tl.load(pt_ptr + b * pt_stride + tq, mask=tq < c1, other=0).to(tl.int64),)
            else:
                phs = phs + (tl.load(pt_ptr + b * pt_stride + tq // PAGE, mask=tq < c1, other=0).to(tl.int64) * PAGE + tq % PAGE,)
        if NPRE:
            cn, sn_ = _cos_sin(cpos.to(tl.float32)[:, None] * niv[None, :])
            kn_pre = _to_e4m3(_w2_norm_rope(kx, cn, sn_, NBP) / nks)
            vn_pre = _to_e4m3(vx / nvs)
        if QH:  # (svph) q prologue in the page-table shadow: q / positions / RoPE table loaded at t = 0 (QF & 1)
            tl.static_assert(CSX and (QF & 1) == 1, "QH needs CSX and QF & 1 (peq / ivq)")
            cx1, sx1 = _cos_sin(peq.to(tl.float32) * ivq)
            ct = tl.reshape(_w2_opaque(cx1), (LL, 32))
            st = tl.reshape(_w2_opaque(sx1), (LL, 32))
            cq = tl.reshape(tl.broadcast_to(ct[:, None, :], (LL, G, 32)), (R, 32))
            sq = tl.reshape(tl.broadcast_to(st[:, None, :], (LL, G, 32)), (R, 32))
            q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, R))
        ks = ()
        vs = ()
        for it in tl.static_range(PF):
            if it < NT:
                tq = c0 + it * TN + nn
                kvo = phs[it][:, None] * KVROW + h * 64 + d[None, :]
                ks = ks + (tl.load(kc_ptr + kvo, mask=(tq < c1)[:, None], other=0.0),)
                vs = vs + (tl.load(vc_ptr + kvo, mask=(tq < c1)[:, None], other=0.0),)
    else:
        t = c0 + nn
        tm = t < c1
        if SPEC:
            hit = (c0 == c0p) & (c1 == c1p)
            if hit:
                phys = sph[0]
            else:
                if PAGE == 1:
                    phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
                else:
                    phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
        elif ABL == 1:
            phys = t.to(tl.int64)
        elif PAGE == 1:
            phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
        else:
            phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
        if NPRE:
            cn, sn_ = _cos_sin(cpos.to(tl.float32)[:, None] * niv[None, :])
            kn_pre = _to_e4m3(_w2_norm_rope(kx, cn, sn_, NBP) / nks)
            vn_pre = _to_e4m3(vx / nvs)
        if QH:  # (svph) q prologue in the page-table shadow: q / positions / RoPE table loaded at t = 0 (QF & 1)
            tl.static_assert(CSX and (QF & 1) == 1, "QH needs CSX and QF & 1 (peq / ivq)")
            cx1, sx1 = _cos_sin(peq.to(tl.float32) * ivq)
            ct = tl.reshape(_w2_opaque(cx1), (LL, 32))
            st = tl.reshape(_w2_opaque(sx1), (LL, 32))
            cq = tl.reshape(tl.broadcast_to(ct[:, None, :], (LL, G, 32)), (R, 32))
            sq = tl.reshape(tl.broadcast_to(st[:, None, :], (LL, G, 32)), (R, 32))
            q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, R))
        kvo = phys[:, None] * KVROW + h * 64 + d[None, :]
        k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
        v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
        if NT > 1:
            t2 = t + TN
            tm2 = t2 < c1
            if SPEC:
                if hit:
                    phys_n = sph[1]
                else:
                    if PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
            elif ABL == 1:
                phys_n = t2.to(tl.int64)
            elif PAGE == 1:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
            else:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    if L2PF and NT > 1:  # (r5c) every page-table entry of this CTA's chunk now (1-D, one round trip, in flight with tile 0)
        iaq = c0 + tl.arange(0, CH)
        tmaq = iaq < c1
        if PAGE == 1:
            paq = tl.load(pt_ptr + b * pt_stride + iaq, mask=tmaq, other=0).to(tl.int64)
        else:
            paq = tl.load(pt_ptr + b * pt_stride + iaq // PAGE, mask=tmaq, other=0).to(tl.int64) * PAGE + iaq % PAGE
    # ---- independent loads: q rows (+RoPE partners), positions, scales, gate (epilogue) ----
    if ENEW and not (QF & 4):  # (r4c) the new-token CTA's k/v rows, positions and cache rows now (not after the q prologue)
        NBE: tl.constexpr = 16
        cie = tl.arange(0, NBE)
        cve = (cie < L) & is_new
        ctoke = (b * L + cie).to(tl.int64)
        kbe = qkv_ptr + ctoke[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
        kx = tl.load(kbe, mask=cve[:, None], other=0.0).to(tl.float32)
        vx = tl.load(kbe + HKV * 64, mask=cve[:, None], other=0.0).to(tl.float32)
        cpos = tl.load(pos_ptr + b * L + cie, mask=cve, other=0)
        cloc = tl.load(loc_ptr + b * L + cie, mask=cve, other=0).to(tl.int64)
    if not (QF & 1):
        qx = tl.load(qp).to(tl.float32)
        posl = tl.load(pos_ptr + b * L + rh * LL + tl.arange(0, LL))
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    gp = qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]
    if CLU:  # (r4c) this CTA reduces rows [s*RC, (s+1)*RC) of the (b, h) cluster: their gate rows now
        RC: tl.constexpr = R // NS
        cl_r = s * RC + tl.arange(0, RC)
        cl_tok = (b * L + cl_r // G).to(tl.int64)
        cl_qh = h * G + cl_r % G
        gtc = tl.load(qkv_ptr + cl_tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + cl_qh[:, None] * 64 + d[None, :])
    if GLATE:  # gate rows: L2 prefetch now (one per 128-B row), loaded by the last arriver next to the partial sums
        if is_new:
            _w2_l2_prefetch(qkv_ptr + tok * ROW + (HQ * 64 + 2 * HKV * 64) + qh * 64)
    elif not CLU and not (QF & 2):
        gt = tl.load(gp)
    # ---- q prologue: rmsnorm, RoPE (one angle row per token, broadcast over G heads), E4M3 ----
    d2 = tl.arange(0, 32)
    if not QH:
        if CSX:  # (r4c) cos/sin once per (token, pair) in a 1-D layout (2 angles / thread), then broadcast over the G heads
            if QF & 1:
                cx1, sx1 = _cos_sin(peq.to(tl.float32) * ivq)
            else:
                i1 = tl.arange(0, LL * 32)
                pe = tl.load(pos_ptr + b * L + rh * LL + i1 // 32)
                cx1, sx1 = _cos_sin(pe.to(tl.float32) * tl.load(inv_ptr + i1 % 32))
            ct = tl.reshape(_w2_opaque(cx1), (LL, 32))
            st = tl.reshape(_w2_opaque(sx1), (LL, 32))
        else:
            ct, st = _cos_sin(posl.to(tl.float32)[:, None] * tl.load(inv_ptr + d2)[None, :])  # [L, 32]
        cq = tl.reshape(tl.broadcast_to(ct[:, None, :], (LL, G, 32)), (R, 32))
        sq = tl.reshape(tl.broadcast_to(st[:, None, :], (LL, G, 32)), (R, 32))
        if ABL == 10 or ABL == 12:  # (ablation) no q prologue math
            q8 = _to_e4m3(qx)
        elif QNC:  # (r6c) |q| <= 8 after rmsnorm + RoPE (pair norms preserved): the +-448 clamp is dead work
            q8 = _w2_norm_rope(qx, cq, sq, R).to(tl.float8e4nv)
        else:
            q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, R))
    m = tl.full([R], -1e30, tl.float32)
    l = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, 64], tl.float32)
    # ---- new tokens ----
    if is_new and ABL != 11 and ABL != 12 and not SVPF_NEW_EPI:
        NB: tl.constexpr = 16
        ci = tl.arange(0, NB)
        cv = ci < L
        ctok = (b * L + ci).to(tl.int64)
        if not ENEW and not NPRE:
            kb = qkv_ptr + ctok[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
            kx = tl.load(kb, mask=cv[:, None], other=0.0).to(tl.float32)
            vx = tl.load(kb + HKV * 64, mask=cv[:, None], other=0.0).to(tl.float32)
            cpos = tl.load(pos_ptr + b * L + ci, mask=cv, other=0)
            cloc = tl.load(loc_ptr + b * L + ci, mask=cv, other=0).to(tl.int64)
        if NPRE:
            kn = kn_pre
            vn = vn_pre
        else:
            if NRU and CSX and NRH == 1 and NB == 2 * LL:
                # (r5c) the new keys are the query tokens: reuse q's angles (rows 0..7; rows 8..15 are padding, kx = 0)
                cn = tl.reshape(tl.permute(tl.join(ct, ct), (2, 0, 1)), (NB, 32))
                sn_ = tl.reshape(tl.permute(tl.join(st, st), (2, 0, 1)), (NB, 32))
            else:
                if (QF & 4) and ENEW:
                    cn, sn_ = _cos_sin(cpos.to(tl.float32)[:, None] * ivn[None, :])  # [NB, 32]
                else:
                    cn, sn_ = _cos_sin(cpos.to(tl.float32)[:, None] * tl.load(inv_ptr + d2)[None, :])  # [NB, 32]
            kn = _to_e4m3(_w2_norm_rope(kx, cn, sn_, NB) / kscale)
            vn = _to_e4m3(vx / vscale)
        dst = cloc[:, None] * KVROW + h * 64 + d[None, :]
        smask = cv[:, None] & (rh == 0)  # one writer per new row
        tl.store(kc_ptr + dst, kn, mask=smask)
        tl.store(vc_ptr + dst, vn, mask=smask)
        sc = tl.dot(q8, tl.trans(kn)) * qk_scale
        sc = tl.where(cv[None, :] & (ci[None, :] <= lj[:, None]), sc, float("-inf"))
        if H16:  # (r3c) online max; P = 2^(s - m + 8) in fp16; V fp16 (x 2^-8 if VALU, folded into the epilogue)
            m = tl.maximum(m, tl.max(sc, 1))
            p = tl.exp2(sc - (m[:, None] - PSH))
            l = tl.sum(p, 1)
            acc = tl.dot(p.to(tl.float16), _r3_v16(vn, VALU))
        elif FREF:
            p = tl.exp2(sc)  # (r1c) fixed reference 0: |score| <= ~73 (log2 units) by QK-norm, P in bf16 range
            l = tl.sum(p, 1)
            acc = _r1_pv(p, vn)
        else:
            m = tl.maximum(m, tl.max(sc, 1))
            p = tl.exp2(sc - (m[:, None] - PSH))
            l = tl.sum(p, 1)
            acc = tl.dot(p.to(tl.float16), vn.to(tl.float16))
    if FSM:
        sc16 = qk_scale.to(tl.float16)
    if L2PF and NT > 1:  # (r5c) L2 prefetch of the K and V rows of tiles 1.. (no registers held): their loads hit L2
        _w2_l2_prefetch(kc_ptr + paq * KVROW + h * 64)
        _w2_l2_prefetch(vc_ptr + paq * KVROW + h * 64)
    # ---- cached keys: NT tiles of TN keys, next tile's K/V (and the one after's page table) prefetched ----
    if LMMA:
        l = l[:, None] + tl.zeros([R, 16], tl.float32)  # (r6c) [R, 16] row-sum accumulator (P . ones)
    fbad = tl.zeros([R], tl.int32)
    if PIPE:  # (r4c) rolled loop, Triton software pipeline (cp.async K/V into shared memory, NSTG stages)
        if c0 < c1:
            for it in tl.range(0, NT, num_stages=NSTG):
                tcur = c0 + it * TN + nn
                tmc = tcur < c1
                if PAGE == 1:
                    php = tl.load(pt_ptr + b * pt_stride + tcur, mask=tmc, other=0).to(tl.int64)
                else:
                    php = tl.load(pt_ptr + b * pt_stride + tcur // PAGE, mask=tmc, other=0).to(tl.int64) * PAGE + tcur % PAGE
                kvp = php[:, None] * KVROW + h * 64 + d[None, :]
                kk = tl.load(kc_ptr + kvp, mask=tmc[:, None], other=0.0)
                vv = tl.load(vc_ptr + kvp, mask=tmc[:, None], other=0.0)
                m, l, acc = _r3_tile(q8, kk, vv, tcur, c1, rstart, m, l, acc, qk_scale, True, VALU)
    elif DYN:  # rolled loop (fewer registers than the unrolled one on sm_90): K/V one tile ahead, page table two ahead
        for it in range(NT):
            k = k_c
            v = v_c
            tcur = c0 + it * TN + nn
            kvo = phys_n[:, None] * KVROW + h * 64 + d[None, :]
            tmn = (tcur + TN) < c1
            k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
            v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
            t3 = tcur + 2 * TN
            if PAGE == 1:
                phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=t3 < c1, other=0).to(tl.int64)
            else:
                phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=t3 < c1, other=0).to(tl.int64) * PAGE + t3 % PAGE
            sc = tl.dot(q8, tl.trans(k)) * qk_scale
            sc = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), sc, float("-inf"))
            m_new = tl.maximum(m, tl.max(sc, 1))
            alpha = tl.exp2(m - m_new)
            p = tl.exp2(sc - m_new[:, None])
            l = l * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
            m = m_new
    elif c0 < c1 and ABL != 7 and ABL != 13 and ABL != 12:
        rs_hi = tl.maximum(seq + (rh * LL + LL - 1) - (WINDOW - 1), 0)  # latest window start of this CTA's rows
        if PF > 0:
            kq = ks  # grown inside this block only (scf.if yields keep their types)
            vq = vs
        for it in tl.static_range(NT):
            tcur = c0 + it * TN + nn
            if PF > 0:
                k = _vc_kop(kq[it], (KD >> it) & 1)
                v = _so_vpre(vq[it], KD, L73V, VPRE)
                if it + PF < NT:
                    tq = tcur + PF * TN
                    kvo = phs[it + PF][:, None] * KVROW + h * 64 + d[None, :]
                    kq = kq + (tl.load(kc_ptr + kvo, mask=(tq < c1)[:, None], other=0.0),)
                    vq = vq + (tl.load(vc_ptr + kvo, mask=(tq < c1)[:, None], other=0.0),)
            else:
                k = _vc_kop(k_c, (KD >> it) & 1)
                v = _so_vpre(v_c, KD, L73V, VPRE)
            if PF == 0 and it + 1 < NT:
                tmn = (tcur + TN) < c1
                kvo = phys_n[:, None] * KVROW + h * 64 + d[None, :]
                k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
                v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
                if it + 2 < NT:  # page table two tiles ahead
                    t3 = tcur + 2 * TN
                    tm3 = t3 < c1
                    if SPEC:
                        if hit:
                            phys_n = sph[it + 2]
                        else:
                            if PAGE == 1:
                                phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                            else:
                                phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
                    elif ABL == 1:
                        phys_n = t3.to(tl.int64)
                    elif PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
            if H16:  # (r3c) fp32 scores, fp16 P via ex2.approx.f16x2, fp16 V: 1-1.5 conversion-pipe ops / score (FREF: 3)
                ts = c0 + it * TN
                if (ts >= rs_hi) & (ts + TN <= c1):
                    if L73:  # (l73) mask-free tile: exp2 split MUFU / polynomial, V on the ALU
                        m, l, acc, fbad = _so_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, False, L73P, L73K, L73V, VPRE, (FROZ == 1) * ((it > 0) + (it == 1)) + (FROZ == 2) * (1 + 2 * (it == 0)), fbad, FRSH, FRSC)
                    elif EX16 > 0:
                        m, l, acc = _r5_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, False, VALU, EX16, LS16, LMMA)
                    else:
                        m, l, acc = _r3_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, False, VALU)
                else:
                    if L73:
                        m, l, acc, fbad = _so_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, True, L73P, L73K, L73V, VPRE, (FROZ == 1) * ((it > 0) + (it == 1)) + (FROZ == 2) * (1 + 2 * (it == 0)), fbad, FRSH, FRSC)
                    elif EX16 > 0:
                        m, l, acc = _r5_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, True, VALU, EX16, LS16, LMMA)
                    else:
                        m, l, acc = _r3_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, True, VALU)
            elif FREF:  # (r1c) fixed-reference softmax: no running max / rescale; interior tiles mask-free
                if NOMASK:
                    ts = c0 + it * TN
                    if (ts >= rs_hi) & (ts + TN <= c1):
                        l, acc = _r1_tile(q8, k, v, tcur, c1, rstart, l, acc, qk_scale, False)
                    else:
                        l, acc = _r1_tile(q8, k, v, tcur, c1, rstart, l, acc, qk_scale, True)
                else:
                    l, acc = _r1_tile(q8, k, v, tcur, c1, rstart, l, acc, qk_scale, True)
            elif FSM:  # (r1c) fp16 scores + ex2.approx.f16x2 softmax (half the MUFU/FMA issue of the fp32 path)
                s16 = tl.dot(q8, tl.trans(k), out_dtype=tl.float16) * sc16
                s16 = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), s16, float("-inf"))
                m, l, acc = _update16(s16, v.to(tl.float16), m, l, acc, HW_CVT)
            else:
                if ABL == 2:
                    sc = tl.sum(k.to(tl.float32), 1)[None, :] * qk_scale + tl.sum(q8.to(tl.float32), 1)[:, None]
                else:
                    sc = tl.dot(q8, tl.trans(k)) * qk_scale
                sc = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), sc, float("-inf"))
                m_new = tl.maximum(m, tl.max(sc, 1))
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(sc - m_new[:, None])
                l = l * alpha + tl.sum(p, 1)
                if ABL == 2:
                    acc = acc * alpha[:, None] + tl.sum(p, 1)[:, None] * tl.sum(v.to(tl.float32), 0)[None, :]
                else:
                    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
                m = m_new
    if LMMA:  # (r6c) all 16 columns hold the same fp32 row sum
        l = tl.max(l, 1)
    # ---- combine + epilogue ----
    if VALU:
        vscale = vscale * 256.0  # V entered P.V as V * 2^-8 (exact)
    ob = out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :]
    if CLU:
        # (r4c) thread-block-cluster combine: the NS split CTAs of one (b, h) form a cluster. Each writes its partial
        # (m, l, acc) to its own shared memory (a region above Triton's allocation), cluster barrier (release/acquire),
        # then CTA s reads rows [s*RC, (s+1)*RC) of all NS partials over DSMEM, merges them with the exact max and
        # writes their epilogue. No global atomics, counters, fences or workspace; the epilogue is spread over NS CTAs.
        PARTB: tl.constexpr = R * 64 * 4 + 2 * R * 4
        sbase = _cl_base(PARTB)
        _cl_st(sbase + (r[:, None] * 64 + d[None, :]) * 4, acc)
        _cl_st(sbase + R * 256 + r * 4, m)
        _cl_st(sbase + R * 256 + R * 4 + r * 4, l)
        _cl_arrive()
        _cl_wait()
        jj = tl.arange(0, NS)
        cl_i = tl.arange(0, RC)
        mrow = s * RC + cl_i
        ms = _cl_ld(sbase + R * 256 + mrow[None, :] * 4 + 0 * jj[:, None], jj[:, None] + 0 * mrow[None, :])  # [NS, RC]
        ls = _cl_ld(sbase + R * 256 + R * 4 + mrow[None, :] * 4 + 0 * jj[:, None], jj[:, None] + 0 * mrow[None, :])
        xa = (mrow[None, :, None] * 64 + d[None, None, :]) * 4 + 0 * jj[:, None, None]
        xs = _cl_ld(sbase + xa, jj[:, None, None] + 0 * xa)  # [NS, RC, 64]
        _cl_arrive()  # this CTA's remote reads are done (release); its own smem must outlive the others' reads
        mx = tl.max(ms, 0)
        w = tl.exp2(ms - mx[None, :])
        LSc = tl.sum(w * ls, 0)
        Ac = tl.sum(xs * w[:, :, None], 0)
        obc = out_ptr + cl_tok[:, None] * (HQ * 64) + cl_qh[:, None] * 64 + d[None, :]
        _w2_epi(Ac, LSc, vscale, gtc, obc, FSIG)
        _cl_wait()
    elif NS == 1 or ABL == 3 or ABL == 13 or ABL == 12:
        if GLATE:
            gt = tl.load(gp)
        _w2_epi(acc, l, vscale, gt, ob, FSIG)
    else:
        rr = bh.to(tl.int64) * R + r
        if COMBINE == 1 and (BRED > 0 or NCP > 1 or CPAD > 1 or VRED or LF):
            # (s2) fixed-reference red.add combine, H200 L2-contention variants: NCP accumulator copies (split s adds
            # into copy s % NCP: NS/NCP same-address atomics instead of NS), BRED bf16 accumulator (half the atomic
            # ops/bytes), CPAD counter stride (one 128-B line per counter instead of 32 counters per line).
            if FREF:
                f = tl.full([R], 1.0, tl.float32)
            else:
                f = tl.exp2(tl.minimum(m - MREF, 100.0))
            rw = (bh.to(tl.int64) * NCP + s % NCP) * R + r  # this split's copy
            wab = wa_ptr.to(tl.pointer_type(tl.bfloat16))
            if BRED == 2:  # red.v4.bf16x2 (no return value; 16 B per op)
                _s2_redbf(wab, rw, acc * f[:, None], R)
            elif BRED:  # ATOMG.E.ADD.BF16x8
                tl.atomic_add(wab + rw[:, None] * 64 + d[None, :], (acc * f[:, None]).to(tl.bfloat16),
                              sem="relaxed", scope="gpu")
            elif NORED:  # (svso ablation) no partial reds: one dependent scalar store keeps the work alive
                tl.store(wm_ptr + (s % 1), tl.sum(tl.sum(acc * f[:, None], 1) + l * f, 0))
            elif VRED:  # red.v4.f32 (no return value)
                _w2_red4(wa_ptr, rw, acc * f[:, None], R)
            else:
                tl.atomic_add(wa_ptr + rw[:, None] * 64 + d[None, :], acc * f[:, None], sem="relaxed", scope="gpu")
            if not NORED:
                tl.atomic_add(wl_ptr + rw, l * f, sem="relaxed", scope="gpu")  # Triton masks the replicated l lanes
            if not PDLC:
                _rel_sync()
                if LF:  # (s2) lean fences: release = every thread's fence + CTA barrier (threadFenceReduction pattern), so the
                    # counter atomic itself is acquire-only (no 2nd MEMBAR before it) and the last arriver's loads follow it through
                    # the CTA barrier (no 3rd MEMBAR); the .cg loads read L2
                    arrived = tl.atomic_add(cnt_ptr + bh * CPAD, 1, sem="acquire", scope="gpu")
                else:
                    arrived = tl.atomic_add(cnt_ptr + bh * CPAD, 1, sem="acq_rel", scope="gpu")
                if arrived == NS - 1:
                    if LF:
                        tl.debug_barrier()
                    else:
                        _acq_sync()
                    r0 = bh.to(tl.int64) * NCP * R + r
                    if BRED:
                        A = tl.load(wab + r0[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                    else:
                        A = tl.load(wa_ptr + r0[:, None] * 64 + d[None, :], cache_modifier=".cg")
                    LS = tl.load(wl_ptr + r0, cache_modifier=".cg")
                    for cc in tl.static_range(1, NCP):
                        if BRED:
                            A += tl.load(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                        else:
                            A += tl.load(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg")
                        LS += tl.load(wl_ptr + r0 + cc * R, cache_modifier=".cg")
                    if GLATE:
                        gt = tl.load(gp)
                    tl.debug_barrier()  # every thread's reads done before any reset (LS is replicated across threads)
                    for cc in tl.static_range(NCP):
                        if BRED:
                            tl.store(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.bfloat16))
                        else:
                            tl.store(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.float32))
                        tl.store(wl_ptr + r0 + cc * R, tl.zeros([R], tl.float32))
                    tl.store(cnt_ptr + bh * CPAD, 0)
                    _w2_epi(A, LS, vscale, gt, ob, FSIG)
        elif COMBINE == 1:
            if FREF:
                f = tl.full([R], 1.0, tl.float32)  # every split shares the fixed reference: a plain sum
            else:
                f = tl.exp2(tl.minimum(m - MREF, 100.0))
            ap = wa_ptr + rr[:, None] * 64 + d[None, :]
            if OWN and s == NS - 1:
                # (r5c) owner combine: the last split (it also carries the new tokens -> the straggler) keeps its own
                # partial in registers: no red.add / release fence / counter atomic of its own on the critical path.
                # It waits until the other NS - 1 splits have arrived (all are dispatched before it: lower blockIdx.x,
                # and the plan keeps the grid within one wave), then adds the accumulated sum (acquire: volatile poll +
                # fence.acq_rel; .cg loads).
                cv = tl.load(cnt_ptr + bh, volatile=True)
                t0 = _s4_now(cv)
                dt = t0 - t0
                while (cv < NS - 1) & (dt < 2000000000):  # (aud-attn) bounded: %globaltimer 2 s, then trap
                    cv = tl.load(cnt_ptr + bh, volatile=True)
                    dt = _s4_now(cv) - t0
                if cv < NS - 1:
                    _aud_trap()
                _acq_sync()
                A = tl.load(ap, cache_modifier=".cg") + acc * f[:, None]
                LS = tl.load(wl_ptr + rr, cache_modifier=".cg") + l * f
                if GLATE:
                    gt = tl.load(gp)
                tl.debug_barrier()  # every thread's reads done before any reset
                tl.store(ap, tl.zeros([R, 64], tl.float32))
                tl.store(wl_ptr + rr, tl.zeros([R], tl.float32))
                tl.store(cnt_ptr + bh, 0)
                _w2_epi(A, LS, vscale, gt, ob, FSIG)
            elif OWN:
                if VRED:
                    _w2_red4(wa_ptr, rr, acc * f[:, None], R)
                else:
                    tl.atomic_add(ap, acc * f[:, None], sem="relaxed", scope="gpu")
                tl.atomic_add(wl_ptr + rr, l * f, sem="relaxed", scope="gpu")
                _rel_sync()
                tl.atomic_add(cnt_ptr + bh, 1, sem="acq_rel", scope="gpu")
            elif LBRED:
                # (r5c) bf16x2 red.add accumulator: half the L2 atomic bytes of the fp32 one (fixed reference: bf16 has
                # the fp32 exponent range; 8-bit mantissa, <= NS roundings: ~0.5 % rel, inside the 15 % sliding bound)
                wab = wa_ptr.to(tl.pointer_type(tl.bfloat16))
                apb = wab + rr[:, None] * 64 + d[None, :]
                if LBRED2:
                    tl.atomic_add(apb, (acc * f[:, None]).to(tl.bfloat16), sem="relaxed", scope="gpu")
                else:
                    _w2_redbf(wab, rr, acc * f[:, None], R)
                tl.atomic_add(wl_ptr + rr, l * f, sem="relaxed", scope="gpu")
                _rel_sync()
                arrived = tl.atomic_add(cnt_ptr + bh, 1, sem="acq_rel", scope="gpu")
                if arrived == NS - 1:
                    _acq_sync()
                    A = tl.load(apb, cache_modifier=".cg").to(tl.float32)
                    LS = tl.load(wl_ptr + rr, cache_modifier=".cg")
                    if GLATE:
                        gt = tl.load(gp)
                    tl.debug_barrier()
                    tl.store(apb, tl.zeros([R, 64], tl.bfloat16))
                    tl.store(wl_ptr + rr, tl.zeros([R], tl.float32))
                    tl.store(cnt_ptr + bh, 0)
                    _w2_epi(A, LS, vscale, gt, ob, FSIG)
            else:
              if VRED:  # (r1c) 16-B vector red.add: a quarter of the L2 atomic ops
                _w2_red4(wa_ptr, rr, acc * f[:, None], R)
              else:
                tl.atomic_add(ap, acc * f[:, None], sem="relaxed", scope="gpu")
              tl.atomic_add(wl_ptr + rr, l * f, sem="relaxed", scope="gpu")
              _rel_sync()
              arrived = tl.atomic_add(cnt_ptr + bh, 1, sem="acq_rel", scope="gpu")
              if arrived == NS - 1:
                _acq_sync()
                A = tl.load(ap, cache_modifier=".cg")
                LS = tl.load(wl_ptr + rr, cache_modifier=".cg")
                if GLATE:
                    gt = tl.load(gp)
                tl.debug_barrier()  # every thread's reads done before any reset (LS is replicated across threads)
                tl.store(ap, tl.zeros([R, 64], tl.float32))
                tl.store(wl_ptr + rr, tl.zeros([R], tl.float32))
                tl.store(cnt_ptr + bh, 0)
                _w2_epi(A, LS, vscale, gt, ob, FSIG)
        else:
            slot = bh.to(tl.int64) * NS + s
            so = (slot * R + r)
            if F16P:
                tl.store(wa_ptr + so[:, None] * 64 + d[None, :], (acc / tl.where(l > 0, l, 1.0)[:, None]).to(tl.float32))
            else:
                tl.store(wa_ptr + so[:, None] * 64 + d[None, :], acc)
            tl.store(wl_ptr + so, l)
            tl.store(wm_ptr + so, m)
            _rel_sync()
            arrived = tl.atomic_add(cnt_ptr + bh, 1, sem="acq_rel", scope="gpu")
            if arrived == NS - 1:
                _acq_sync()
                tl.store(cnt_ptr + bh, 0)
                if GLATE:
                    gt = tl.load(gp)
                M = tl.full([R], -1e30, tl.float32)
                LS = tl.zeros([R], tl.float32)
                A = tl.zeros([R, 64], tl.float32)
                for j0 in tl.static_range(0, NS, SB):
                    jj = j0 + tl.arange(0, SB)
                    jm = jj < NS
                    ri = (bh.to(tl.int64) * NS + jj)[:, None] * R + r[None, :]  # [SB, R]
                    ms = tl.load(wm_ptr + ri, mask=jm[:, None], other=-1e30, cache_modifier=".cg")
                    ls = tl.load(wl_ptr + ri, mask=jm[:, None], other=0.0, cache_modifier=".cg")
                    os_ = tl.load(wa_ptr + ri[:, :, None] * 64 + d[None, None, :], mask=jm[:, None, None], other=0.0,
                                  cache_modifier=".cg").to(tl.float32)
                    n_ = tl.maximum(M, tl.max(ms, 0))
                    if F16P:
                        w = tl.exp2(ms - n_[None, :]) * ls
                    else:
                        w = tl.exp2(ms - n_[None, :])
                    e = tl.exp2(M - n_)
                    if F16P:
                        LS = LS * e + tl.sum(w, 0)
                    else:
                        LS = LS * e + tl.sum(w * ls, 0)
                    A = A * e[:, None] + tl.sum(os_ * w[:, :, None], 0)
                    M = n_
                _w2_epi(A, LS, vscale, gt, ob, FSIG)


@triton.jit
def _s2_redbf(base, rr, x, R: tl.constexpr, HW: tl.constexpr = HW_CVT):
    """(s2) fire-and-forget bf16 add of x [R, 64] into rows rr of a [*, 64] bf16 buffer: red.global.add.noftz.v4.bf16x2
    (8 columns = 16 B per op, no return value). GPU only (the interpreter has no bf16 atomics)."""
    if HW:
        xb = x.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        lo, hi = tl.split(tl.reshape(xb, (R, 32, 2)))   # columns 2j, 2j+1
        u = lo | (hi << 16)                              # [R, 32]: bf16x2 pair j
        ue, uo = tl.split(tl.reshape(u, (R, 16, 2)))   # pairs 2k, 2k+1
        u0, u2 = tl.split(tl.reshape(ue, (R, 8, 2)))   # pairs 4i, 4i+2
        u1, u3 = tl.split(tl.reshape(uo, (R, 8, 2)))   # pairs 4i+1, 4i+3
        p = base + rr[:, None] * 64 + (tl.arange(0, 8) * 8)[None, :]
        tl.inline_asm_elementwise("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [$1], {$2, $3, $4, $5};\n\tmov.u32 $0, 0;",
                                  "=r,l,r,r,r,r", [p.to(tl.int64), u0, u1, u2, u3], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _s2_sd_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
                wa_ptr, wl_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr,
                HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
                S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr, MREF: tl.constexpr,
                GLATE: tl.constexpr = False, FREF: tl.constexpr = False, QF: tl.constexpr = False,
                CPAD: tl.constexpr = 1, BRED: tl.constexpr = 0, NCP: tl.constexpr = 1, VRED: tl.constexpr = False,
                LF: tl.constexpr = False, L73D: tl.constexpr = 0, PDLC: tl.constexpr = False,
                 QH: tl.constexpr = False):
    if PDLC:
        _spc_trigger()
    s = tl.program_id(0)
    bp = tl.program_id(1)
    NS: tl.constexpr = S + NEWSEP
    NPAIR: tl.constexpr = HKV // 2
    R: tl.constexpr = 2 * G
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    KVROW: tl.constexpr = HKV * 64
    CH: tl.constexpr = TN * NT
    b = bp // NPAIR
    h0 = 2 * (bp % NPAIR)
    d = tl.arange(0, 64)
    c = tl.arange(0, 128)
    r = tl.arange(0, R)
    hh = r // G
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    if QF:  # (r6c) seq-independent loads (q rows, position, scales, gate, RoPE table) before the seq load + barrier
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
        gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
        if not GLATE:
            gt = tl.load(gp)
        ivd = tl.load(inv_ptr + tl.arange(0, 32))
        tl.debug_barrier()
    # ---- dependent chain first: seq -> page table -> first K/V tile ----
    seq = tl.load(seq_ptr + b)
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    if NEWSEP:
        is_new = s == S
    else:
        is_new = s == S - 1
    c0 = tl.minimum(lo + s * CH, seq)
    c1 = tl.minimum(c0 + CH, seq)
    nn = tl.arange(0, TN)
    t = c0 + nn
    tm = t < c1
    if PAGE == 1:
        phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
    else:
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
    if QH:  # (svph) q prologue in the chain shadow (q/pos/table loaded at t = 0 by QF), before the K/V loads
        tl.static_assert(QF, "QH needs QF (qx / pos / ivd loaded at t = 0)")
        cs, sn = _cos_sin(pos.to(tl.float32) * ivd)  # [32]
        csr = tl.broadcast_to(cs[None, :], (R, 32))
        snr = tl.broadcast_to(sn[None, :], (R, 32))
        qn = _w2_norm_rope(qx, csr, snr, R)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]  # [R, 2, 1]
        q8 = _to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
        qT = tl.trans(q8)
    kvo = phys[:, None] * KVROW + h0 * 64 + c[None, :]
    k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
    v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
    if NT > 1:
        t2 = t + TN
        tm2 = t2 < c1
        if PAGE == 1:
            phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
        else:
            phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    # ---- independent loads ----
    if not QF:
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
    if GLATE:
        if is_new:
            _w2_l2_prefetch(rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r) * 64)
    elif not QF:
        gt = tl.load(gp)
    # ---- q prologue: rmsnorm + RoPE (one position) -> block-diagonal [R, 128] E4M3 ----
    d2 = tl.arange(0, 32)
    if not QH:
        if QF:
            cs, sn = _cos_sin(pos.to(tl.float32) * ivd)  # [32]
        else:
            cs, sn = _cos_sin(pos.to(tl.float32) * tl.load(inv_ptr + d2))  # [32]
        csr = tl.broadcast_to(cs[None, :], (R, 32))
        snr = tl.broadcast_to(sn[None, :], (R, 32))
        qn = _w2_norm_rope(qx, csr, snr, R)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]  # [R, 2, 1]
        q8 = _to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
        qT = tl.trans(q8)
    m = tl.full([R], -1e30, tl.float32)
    l = tl.zeros([R], tl.float32)
    accT = tl.zeros([128, R], tl.float32)
    # ---- new token: both heads' k/v, norm/RoPE/E4M3, single-writer store, attend from registers ----
    if is_new:
        h2 = tl.arange(0, 2)
        kp = rowb + HQ * 64 + h0 * 64 + h2[:, None] * 64 + d[None, :]
        kx = tl.load(kp).to(tl.float32)
        vx = tl.load(kp + HKV * 64).to(tl.float32)
        loc = tl.load(loc_ptr + b).to(tl.int64)
        kn = _to_e4m3(_w2_norm_rope(kx, tl.broadcast_to(cs[None, :], (2, 32)), tl.broadcast_to(sn[None, :], (2, 32)), 2) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = loc * KVROW + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 128))
        sc = tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale
        if FREF:  # (r1c) fixed reference 0 (QK-norm bounds |score| <= ~73 in log2 units)
            pn = tl.exp2(sc)
            l = pn
            accT = tl.reshape(vn.to(tl.float32), (128, 1)) * pn[None, :]
        elif L73D > 0:  # (l73) every P carries the common factor 2^8 (P = 2^(s - m + 8)): the new key's P is 256 (L73D 2: V * 2^-8)
            m = sc
            l = tl.full([R], 256.0, tl.float32)
            accT = tl.reshape(vn.to(tl.float32) * (1.0 if L73D == 2 else 256.0), (128, 1)) + tl.zeros([128, R], tl.float32)
        else:
            m = sc
            l = tl.full([R], 1.0, tl.float32)
            accT = tl.reshape(vn.to(tl.float32), (128, 1)) + tl.zeros([128, R], tl.float32)
    # ---- cached keys ----
    if c0 < c1:
        for it in tl.static_range(NT):
            k = k_c
            v = v_c
            tcur = c0 + it * TN + nn
            if it + 1 < NT:
                tmn = (tcur + TN) < c1
                kvo = phys_n[:, None] * KVROW + h0 * 64 + c[None, :]
                k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
                v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
                if it + 2 < NT:
                    t3 = tcur + 2 * TN
                    tm3 = t3 < c1
                    if PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
            if L73D > 0:  # (l73) fp32 scores; scale folded into the exp FFMA; mask only on a partial chunk
                raw = tl.dot(k, qT)  # [TN, R] fp32
                if c0 + (it + 1) * TN > c1:
                    raw = tl.where((tcur < c1)[:, None], raw, float("-inf"))
                m_new = tl.maximum(m, tl.max(raw, 0) * qk_scale)
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(raw * qk_scale - (m_new - 8.0)[None, :])  # fp32 P in [0, 256]
                l = l * alpha + tl.sum(p, 0)  # fp32 row sums of the unrounded P
                if L73D == 2:  # fp16 P . (V * 2^-8 by ALU bit moves; 2^8 folded into vscale)
                    accT = accT * alpha[None, :] + tl.dot(tl.trans(_l73_v16(v, 2)), p.to(tl.float16))
                elif L73D == 3:  # E4M3 P (as FA3's FP8 P.V; P <= 256 < 448) . E4M3 V: no V conversion
                    accT = accT * alpha[None, :] + tl.dot(tl.trans(v), _to_e4m3(p))
                else:
                    accT = accT * alpha[None, :] + tl.dot(tl.trans(v.to(tl.float16)), p.to(tl.float16))
                m = m_new
            elif FREF:
                sT = tl.dot(k, qT) * qk_scale  # [TN, R]
                p = tl.where((tcur < c1)[:, None], tl.exp2(sT), 0.0)
                l = l + tl.sum(p, 0)
                accT = accT + _r1_pv(tl.trans(v), p)
            else:
                sT = tl.dot(k, qT) * qk_scale  # [TN, R]
                sT = tl.where((tcur < c1)[:, None], sT, float("-inf"))
                m_new = tl.maximum(m, tl.max(sT, 0))
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(sT - m_new[None, :])
                l = l * alpha + tl.sum(p, 0)
                accT = accT * alpha[None, :] + tl.dot(tl.trans(v.to(tl.float16)), p.to(tl.float16))
                m = m_new
    if L73D == 2:
        vscale = vscale * 256.0  # V entered P.V as V * 2^-8 (exact)
    acc = tl.trans(accT)  # [R, 128]: each row keeps its own head's half
    o = tl.sum(tl.where(sel, tl.reshape(acc, (R, 2, 64)), 0.0), axis=1)  # [R, 64]
    ob = out_ptr + b.to(tl.int64) * (HQ * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
    if NS == 1:
        if GLATE:
            gt = tl.load(gp)
        _w2_epi(o, l, vscale, gt, ob)
    else:
        rr = bp.to(tl.int64) * R + r
        if FREF:
            f = tl.full([R], 1.0, tl.float32)
        else:
            f = tl.exp2(tl.minimum(m - MREF, 100.0))
        # (s2) NCP accumulator copies (split s -> copy s % NCP), BRED bf16 accumulator, CPAD counter stride
        rw = (bp.to(tl.int64) * NCP + s % NCP) * R + r
        r0 = bp.to(tl.int64) * NCP * R + r
        wab = wa_ptr.to(tl.pointer_type(tl.bfloat16))
        if BRED == 2:
            _s2_redbf(wab, rw, o * f[:, None], R)
        elif BRED:
            tl.atomic_add(wab + rw[:, None] * 64 + d[None, :], (o * f[:, None]).to(tl.bfloat16), sem="relaxed", scope="gpu")
        elif VRED:
            _w2_red4(wa_ptr, rw, o * f[:, None], R)
        else:
            tl.atomic_add(wa_ptr + rw[:, None] * 64 + d[None, :], o * f[:, None], sem="relaxed", scope="gpu")
        tl.atomic_add(wl_ptr + rw, l * f, sem="relaxed", scope="gpu")  # Triton masks the replicated l lanes
        if not PDLC:
            _rel_sync()
            if LF:  # (s2) lean fences: release = every thread's fence + CTA barrier (threadFenceReduction pattern), so the
                # counter atomic itself is acquire-only (no 2nd MEMBAR before it) and the last arriver's loads follow it through
                # the CTA barrier (no 3rd MEMBAR); the .cg loads read L2
                arrived = tl.atomic_add(cnt_ptr + bp * CPAD, 1, sem="acquire", scope="gpu")
            else:
                arrived = tl.atomic_add(cnt_ptr + bp * CPAD, 1, sem="acq_rel", scope="gpu")
            if arrived == NS - 1:
                if LF:
                    tl.debug_barrier()
                else:
                    _acq_sync()
                if BRED:
                    A = tl.load(wab + r0[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                else:
                    A = tl.load(wa_ptr + r0[:, None] * 64 + d[None, :], cache_modifier=".cg")
                LS = tl.load(wl_ptr + r0, cache_modifier=".cg")
                for cc in tl.static_range(1, NCP):
                    if BRED:
                        A += tl.load(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                    else:
                        A += tl.load(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg")
                    LS += tl.load(wl_ptr + r0 + cc * R, cache_modifier=".cg")
                if GLATE:
                    gt = tl.load(gp)
                tl.debug_barrier()  # all reads done before any reset (LS replicated across threads)
                for cc in tl.static_range(NCP):
                    if BRED:
                        tl.store(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.bfloat16))
                    else:
                        tl.store(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.float32))
                    tl.store(wl_ptr + r0 + cc * R, tl.zeros([R], tl.float32))
                tl.store(cnt_ptr + bp * CPAD, 0)
                _w2_epi(A, LS, vscale, gt, ob)

_S2_PLAN = {1: dict(tn=64, nt=1, newsep=1, combine=1, sb=4, warps=4, f16p=0, maxnreg=128, nrh=2, fref=0, h16=1, valu=1),
            16: dict(tn=64, nt=2, newsep=1, combine=1, sb=4, warps=4, f16p=0, maxnreg=128, fref=0, h16=1, valu=1, enew=1, fsig=1, csx=1),
            32: dict(tn=64, nt=4, newsep=1, combine=1, sb=4, warps=4, f16p=0, maxnreg=128, fref=0, h16=1, valu=1, enew=1, fsig=1, csx=1)}
_S2_DPLAN = {1: dict(tn=64, nt=1, newsep=1, warps=4),
             16: dict(tn=128, nt=1, newsep=0, warps=4),
             32: dict(tn=128, nt=2, newsep=1, warps=8)}
# svx-w2 plan: (B200 jobs ypo/cii, H200 grid forced: sv16 20.7 -> 19.35, sv32 26.8 -> 24.7, sd16 16.65 -> 16.45, sd32 21.5 -> 20.55 us_mean)
for _k in (16, 32):
    _S2_PLAN[_k].update(l2h=1, gh=1, cpad=32, bred=0, lf=1)
_S2_DPLAN[16].update(newsep=1, cpad=32, bred=0, lf=1)
_S2_DPLAN[32].update(cpad=32, bred=0, lf=1)
_S2_PLAN[1].update(cpad=32, bred=0, lf=1, l2h=1)  # (0002) B1: 33-deep combine; B200-neutral (12.3 us floor), H200 decides
_S2_DPLAN[1].update(cpad=32, bred=0, lf=1)
S2_ON = True
# (integ6) per plan-key mode for the _s2_ kernels: "svx" = svx-w2-0002 plans as H200-measured (oqs); "mrg" = lead-0008's plan
# (fp16-score tile EX16=2 + QF early loads; sd32 one-wave tn128 nt1 newsep0) WITH svx's combine/L2 flags (l2h, gh, cpad,
# bred2 asm red, lf); "l8" = not owned here (lead-0008's _w2_ path, judge wkp). Keyed by batch class only (shape/config).
_S2_PLAN_SVX = {k: dict(v) for k, v in _S2_PLAN.items()}
_S2_DPLAN_SVX = {k: dict(v) for k, v in _S2_DPLAN.items()}
_S2_PLAN_MRG = {k: dict(v, ex16=2) if k != 1 else dict(v) for k, v in _S2_PLAN.items()}  # H200 tld: qf off 12.61/17.06 vs on 12.86-12.99/17.15-17.22
_S2_DPLAN_MRG = {k: dict(v) for k, v in _S2_DPLAN.items()}
_S2_DPLAN_MRG[32] = dict(tn=128, nt=1, newsep=0, warps=4, cpad=32, bred=0, lf=1)
S2_MODE = {1: "svx", 16: "mrg", 32: "mrg"}
S2_DMODE = {1: "svx", 16: "svx", 32: "mrg"}
# (l73) lat7-w3 FP32 key-phase plans (B200 jobs vhf/cit, INST=3): sliding verify B16/B32 run the fp32 H16-form tile `_l73_tile`
# (one FFMA per score for qk scale + max shift, P = 2^(s - m + 8) by MUFU.EX2 in fp32, fp32 row sums of the unrounded P,
# fp16 P only as the P.V operand, mask-free interior tiles); B16 also loads every page-table entry of its chunk upfront and
# keeps both K/V tiles in flight (pf=nt=2); sliding decode B16 the same fold + mask-free full chunk (L73D 1).
_S2_PLAN_MRG[16].update(l73=1, l73p=0, l73v=0, pf=2)
_S2_PLAN_MRG[32].update(l73=1, l73p=0, l73v=0)
_S2_PLAN_MRG[16].update(pf=1, kd=35)  # (sp5-sv16 sv16_pf1kdv; KD helpers = vcore's)
_S2_DPLAN_SVX[16].update(l73d=1)
# (lat7 integ) 802 SPEC flag kept in _s2_sv_attn but OFF at B16/B32: H200 job item5-1026141906-xab (INST=3) — spec at sv16/sv32 is a
# B200-only gain (H200: sv16 spec +0.35, sv32 spec +0.3..+0.8 worse than the l73 tiles alone)


def _s2_pkey(tab, B):
    return min(tab, key=lambda k: (abs(k - B), k))


def _s2_mode(kind, B):
    md = S2_MODE if kind == "sv" else S2_DMODE
    return md.get(_s2_pkey(md, B), "svx")


def _s2_ptab(kind, B):
    m = _s2_mode(kind, B)
    if kind == "sv":
        return _S2_PLAN_MRG if m == "mrg" else _S2_PLAN_SVX
    return _S2_DPLAN_MRG if m == "mrg" else _S2_DPLAN_SVX
_S2_WS = {}
_S2_CHOICE = {}


def _s2_owns(cfg):
    if not S2_ON or cfg["window"] <= 0 or cfg["num_q_heads"] != 8 * cfg["num_kv_heads"]:
        return False
    if cfg["q_len"] in (4, 8):  # (attn-int7 QL) the sv kernel takes L = 4 (32 rows) as it takes 8
        return _s2_mode("sv", cfg["batch"]) != "l8"
    return cfg["q_len"] == 1 and cfg["num_kv_heads"] % 2 == 0 and _s2_mode("sd", cfg["batch"]) != "l8"


def _s2_kernel_fn(data):
    if data["config"]["q_len"] == 1:
        return _s2_sd_launch(data)
    return _s2_sv_launch(data)


def _s2_sv_launch(data, plan=None):
    if plan is None:
        plan = _s2_auto("sv", data)
    grid, args, kw, out = _s2_sv_args(data, plan)
    kn = getattr(getattr(triton, "knobs", None), "runtime", None)
    hook = False  # (integ6 nohook) judge rejects edits of loaded modules: L2::128B PTX hint post-pass disabled
    if hook:  # installed only around this launch; the jit cache key includes the hook's key
        raise NotImplementedError  # trim: path outside the launch census
    cfg = data["config"]
    if (cfg["batch"] in _SPC_SV2 and kw["COMBINE"] == 1 and kw["NRH"] == 1 and kw["NCP"] == 1 and kw["BRED"] == 0
            and (kw["VRED"] or kw["LF"] or kw["CPAD"] > 1) and kw["S"] + kw["NEWSEP"] > 1):
        _s2_sv_attn[grid](*args, **kw, PDLC=True)
        G, L = kw["G"], kw["L"]
        R = G * L
        RR = min(_XSV_RR.get(cfg["batch"], _SPC_SV2_RR), R)  # (item10-hs-xsv) per-batch epilogue rows (B32: 8)
        pdl = {} if (_INTERP_MODE or not _SPC_PDL) else dict(launch_pdl=True)
        if kw.get("SVPF_NEW_EPI", False):
            _svpf_new_epi[(cfg["batch"] * kw["HKV"], R // RR)](data["qkv"], data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"],
                         data["k_scale"], data["v_scale"], out, args[10], args[11], args[16], args[15],
                         L=L, HQ=kw["HQ"], HKV=kw["HKV"], G=G, RR=RR, FSIG=kw["FSIG"], num_warps=4, num_stages=1, **pdl)
        else:
            _spc_epi3[(cfg["batch"] * kw["HKV"], R // RR)](data["qkv"], data["v_scale"], out, args[10], args[11], L=L, HQ=kw["HQ"],
                                                     HKV=kw["HKV"], G=G, NCOPY=1, RR=RR, FSIG=kw["FSIG"], VSC=256.0 if kw["VALU"] else 1.0,
                                                     num_warps=_SPC_FV_WARPS, num_stages=1, **pdl)
        return out
    try:
        _s2_sv_attn[grid](*args, **kw)
    finally:
        if hook:
            raise NotImplementedError  # trim: path outside the launch census
    return out


def _s2_ws(key, nacc, nl, ncnt, dev):
    ws = _S2_WS.get(key)
    if ws is None:  # zeroed once; accumulators and counters are re-zeroed by the last arriver of every call
        ws = (torch.zeros((nacc,), dtype=torch.float32, device=dev), torch.zeros((nl,), dtype=torch.float32, device=dev),
              torch.empty((1,), dtype=torch.float32, device=dev), torch.zeros((ncnt,), dtype=torch.int32, device=dev))
        _S2_WS[key] = ws
    return ws


def _s2_sv_args(data, plan):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    pl = dict(plan)
    TN, NT = pl["tn"], pl["nt"]
    window = cfg["window"]
    max_kv = min(window - 1, pt.shape[1] * cfg["page_size"])
    S = max(1, triton.cdiv(max_kv, TN * NT))
    NS = S + pl["newsep"]
    NRH = pl.get("nrh", 1)
    R = G * L
    combine = pl["combine"]
    NCP = max(1, min(int(pl.get("ncp", 1)), NS)) if combine == 1 else 1
    CPAD = int(pl.get("cpad", 1)) if combine == 1 else 1
    GH = bool(pl.get("gh", 0)) and NRH == 1
    nbh = B * hkv * NRH
    key = ("sv", str(dev), B, hkv, R, NS, combine, pl["f16p"], NRH, NCP, CPAD)
    if combine == 1:
        ws = _s2_ws(key, nbh * NCP * R * 64, nbh * NCP * R, nbh * CPAD, dev)
    else:
        raise NotImplementedError  # trim: path outside the launch census
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq_table(cfg["rope_theta"], dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    args = (qkv, data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws[0], ws[1], ws[2], ws[3], pt.stride(0), qk_mul, inv, pt.shape[1])
    kw = dict(L=L, HQ=hq, HKV=hkv, G=G, PAGE=cfg["page_size"], WINDOW=window, S=S, NEWSEP=pl["newsep"], TN=TN, NT=NT,
              SPEC=int(pl.get("spec", 0)),  # (lat7 802) speculative page-table block (all NT tiles)
              **({"SVPF_NEW_EPI": True} if pl.get("new_epi") and NS > 1 else {}),
              **({"KD": int(pl.get("kd", 0))} if pl.get("kd", 0) else {}),  # (vcore) K smem staging deferred to its own tile
              COMBINE=combine, SB=pl["sb"], MREF=24.0, F16P=pl["f16p"], ABL=pl.get("abl", 0),
              GLATE=bool(pl.get("glate", 0)), NRH=NRH, PF=pl.get("pf", 0),
              DYN=bool(pl.get("dyn", 0)) and NT > 1, VRED=bool(pl.get("vred", 0)), FSM=False,
              FREF=bool(pl.get("fref", 0)), NOMASK=bool(pl.get("nomask", 0)),
              H16=bool(pl.get("l73", 0)), VALU=bool(pl.get("l73", 0)) and int(pl.get("l73v", 1)) in (1, 2),  # (integ6-fp32) fp32 scores/exp; (l73) fp32 _l73_tile path
              L73=bool(pl.get("l73", 0)), L73P=int(pl.get("l73p", 0)), L73K=int(pl.get("l73k", 4)), L73V=int(pl.get("l73v", 1)),
              CLU=False, ENEW=bool(pl.get("enew", 0)),
              CSX=bool(pl.get("csx", 0)), FSIG=bool(pl.get("fsig", 0)),
              PIPE=bool(pl.get("pipe", 0)), NSTG=int(pl.get("nstg", 3)),
              GH=GH, CPAD=CPAD, LF=bool(pl.get("lf", 0)), BRED=0,  # (integ6-fp32) fp32 red.add accumulator
              NCP=NCP,
              QF=int(pl.get("qfm", 7 if pl.get("qf", 0) else 0)), QNC=bool(pl.get("qnc", 0)) and not _INTERP_MODE,
              LS16=False, LMMA=False, EX16=0,
              L2PF=bool(pl.get("l2pf", 0)), NRU=bool(pl.get("nru", 0)),
              **({"QH": True} if (pl.get("qh", 0) and pl.get("csx", 0) and int(pl.get("qfm", 7 if pl.get("qf", 0) else 0)) & 1) else {}),  # (svph) only when set AND its precondition (CSX, QF & 1) holds; seed jit key unchanged
              num_warps=pl["warps"], num_stages=1,
              **({"maxnreg": pl["maxnreg"]} if pl.get("maxnreg") and not _INTERP_MODE else {}))
    if GH:
        return (NS * hkv, B), args, kw, out
    return (NS, nbh), args, kw, out


def _s2_sd_launch(data, plan=None):
    if plan is None:
        plan = _s2_auto("sd", data)
    grid, args, kw, out = _s2_sd_args(data, plan)
    cfg = data["config"]
    if (cfg["batch"] in _SPC_SD2 and kw["NCP"] == 1 and kw["BRED"] == 0 and not kw["GLATE"] and grid[0] > 1):
        raise NotImplementedError  # trim: path outside the launch census
    _s2_sd_attn[grid](*args, **kw)
    return out


def _s2_sd_args(data, plan):
    cfg = data["config"]
    B = cfg["batch"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    pl = dict(plan)
    TN, NT = pl["tn"], pl["nt"]
    window = cfg["window"]
    max_kv = min(window - 1, pt.shape[1] * cfg["page_size"])
    S = max(1, triton.cdiv(max_kv, TN * NT))
    NS = S + pl["newsep"]
    R = 2 * G
    npair = hkv // 2
    NCP = max(1, min(int(pl.get("ncp", 1)), NS))
    CPAD = int(pl.get("cpad", 1))
    bred = 0  # (integ6-fp32) fp32 accumulator
    vred = bool(pl.get("vred", 0))
    if bred == 2 and R * 8 < 32 * pl["warps"]:
        raise NotImplementedError  # trim: path outside the launch census
    if vred and R * 16 < 32 * pl["warps"]:
        raise NotImplementedError  # trim: path outside the launch census
    key = ("dec", str(dev), B, hkv, R, NCP, CPAD)
    ws = _s2_ws(key, B * npair * NCP * R * 64, B * npair * NCP * R, B * npair * CPAD, dev)
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq_table(cfg["rope_theta"], dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    args = (qkv, data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws[0], ws[1], ws[3], pt.stride(0), qk_mul, inv)
    kw = dict(HQ=hq, HKV=hkv, G=G, PAGE=cfg["page_size"], WINDOW=window, S=S, NEWSEP=pl["newsep"], TN=TN, NT=NT,
              MREF=24.0, GLATE=bool(pl.get("glate", 0)), FREF=bool(pl.get("fref", 0)),
              CPAD=CPAD, BRED=bred, NCP=NCP, VRED=vred, LF=bool(pl.get("lf", 0)), QF=bool(pl.get("qf", 0)), num_warps=pl["warps"], num_stages=1,
              L73D=int(pl.get("l73d", 0)),
              **({"QH": True} if (pl.get("qh", 0) and (pl.get("qf", 0) or int(pl.get("qfm", 0)) & 1)) else {}),  # (svph) only when set AND q loads at t = 0
              **({"maxnreg": pl["maxnreg"]} if pl.get("maxnreg") and not _INTERP_MODE else {}))
    return (NS, B * npair), args, kw, out


_S2_PLAN_BY_WORK = True  # (attn-int7 DPW) plan / mode lookup at batch * num_kv_heads / 2 (= batch on tp8: scored plans unchanged)


def _s2_auto(kind, data):
    cfg = data["config"]
    B, hkv = cfg["batch"], cfg["num_kv_heads"]
    Bp = B * max(1, hkv // 2) if _S2_PLAN_BY_WORK else B
    dev = data["qkv"].device
    pt = data["page_table"]
    max_kv = min(cfg["window"] - 1, pt.shape[1] * cfg["page_size"])
    key = (kind, str(dev), B, cfg["q_len"], cfg["num_q_heads"], hkv, cfg["page_size"], cfg["window"], max_kv)
    pl = _S2_CHOICE.get(key)
    if pl is not None:
        return pl
    if kind == "sv":
        tb = _s2_ptab("sv", Bp)
        base = dict(tb[_s2_pkey(tb, Bp)])
        groups = B * hkv
        nsorder = (1, 0)
        fn, mk = _s2_sv_attn, _s2_sv_args
    else:
        tb = _s2_ptab("sd", Bp)
        base = dict(tb[_s2_pkey(tb, Bp)])
        groups = B * (hkv // 2)
        nsorder = (base["newsep"], 1 - base["newsep"])
        fn, mk = _s2_sd_attn, _s2_sd_args
    base.pop("bh2", None)
    if kind == "sv" and B in _SVPF_CFG:
        base.update(_SVPF_CFG[B])
    choice = base
    if dev.type == "cuda" and not _INTERP_MODE and not base.get("fixed"):
        try:
            nsm = _w2_sms(dev)
            found = None
            for nt in (1, 2, 4, 8, 16, 32):
                if nt < base["nt"]:
                    continue
                S = max(1, triton.cdiv(max_kv, base["tn"] * nt))
                for ns in nsorder:
                    ctas = (S + ns) * groups * base.get("nrh", 1)
                    if ctas > 32 * nsm:
                        continue
                    r0 = None
                    for mr in base.get("mrs", (None, 128)):  # (s2) plan key mrs: register caps tried in order
                        if mr is not None and r0 is not None and r0 <= mr:
                            continue  # this cap changes nothing
                        cand = dict(base, nt=nt, newsep=ns)
                        cand.pop("maxnreg", None)
                        if mr:
                            cand["maxnreg"] = mr
                        grid, args, kw, _ = mk(data, cand)
                        ck = fn.warmup(*args, grid=grid, **kw)
                        occ, spills, regs = _w2_occupancy(ck, cand["warps"], dev)
                        if mr is None:
                            r0 = regs
                        if spills <= 64 and ctas <= occ * nsm:
                            found = dict(cand, _occ=occ, _regs=regs, _ctas=ctas)
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                choice = {k: v for k, v in found.items() if not k.startswith("_")}
                _S2_CHOICE[("info",) + key] = found
        except Exception as e:
            raise NotImplementedError  # trim: path outside the launch census
    if kind == "sv" and cfg["q_len"] * cfg["num_q_heads"] // hkv < 64 and choice["nt"] > 4:
        choice = dict(choice, nt=4)  # (attn-int7 QL) mma blocks: the occupancy search ends too deep (B48 page 16 nt 16: 0.65x -> 1.10x)
    _S2_CHOICE[key] = choice
    return choice

from typing import TypedDict
import torch
import triton
import triton.language as tl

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
_c3_LOG2E = 1.4426950408889634
try:
    _c3__INTERP_MODE = bool(triton.knobs.runtime.interpret)
except AttributeError:
    _c3__INTERP_MODE = not torch.cuda.is_available()
_c3_HW_CVT = tl.constexpr(not _c3__INTERP_MODE)


@triton.jit
def _c3__w5_fence(HW: tl.constexpr=_c3_HW_CVT):
    if HW:
        tl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;', '=r', [], dtype=tl.int32, is_pure=False, pack=1)

@triton.jit
def _c3__w5_rel_sync():
    _c3__w5_fence()
    tl.debug_barrier()

@triton.jit
def _c3__w5_acq_sync():
    tl.debug_barrier()
    _c3__w5_fence()

@triton.jit
def _c3__w5_e4m3(x, HW: tl.constexpr=_c3_HW_CVT):
    if HW:
        return x.to(tl.float8e4nv)  # cvt.rn.satfinite saturates to +-448 itself (same bits for non-NaN x)
    bits = x.to(tl.int32, bitcast=True)
    e = tl.maximum((bits >> 23 & 255) - 127, -6)
    step = (e + 124 << 23).to(tl.float32, bitcast=True)
    istep = (130 - e << 23).to(tl.float32, bitcast=True)
    r = x * istep
    f = tl.floor(r + 0.5)
    odd = f - 2.0 * tl.floor(f * 0.5) != 0.0
    f = tl.where((f - r == 0.5) & odd, f - 1.0, f)
    y = tl.minimum(tl.maximum(f * step, -448.0), 448.0)
    return y.to(tl.float8e4nv)

@triton.jit
def _c3__w5_ex2(x, HW: tl.constexpr):
    if HW:
        return tl.inline_asm_elementwise('ex2.approx.ftz.f32 $0, $1;', '=r,r', [x], dtype=tl.float32, is_pure=True, pack=1)
    else:
        return tl.exp2(x)

@triton.jit
def _c3__w5_rms(x):
    return x * tl.rsqrt(tl.sum(x * x, axis=1) / 64.0 + 1e-05)[:, None]

@triton.jit
def _c3__w5_pv(p, v, acc, HW: tl.constexpr, VCVT: tl.constexpr=0):
    if HW:
        if VCVT == 1:
            vb = v.to(tl.float16).to(tl.float32).to(tl.bfloat16)
        else:
            vb = v.to(tl.bfloat16)
        return tl.dot(p.to(tl.bfloat16), vb, acc)
    else:
        return tl.dot(p, v.to(tl.float32), acc)

@triton.jit
def _c3__w5_tile(q8, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t0, hi, h, sc, l, acc, HKV: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr, MASKED: tl.constexpr, LREF: tl.constexpr, LELT: tl.constexpr, HW: tl.constexpr, LMMA: tl.constexpr=False, VCVT: tl.constexpr=0):
    D = tl.arange(0, 64)
    t = t0 + tl.arange(0, BLOCK_N)
    if MASKED:
        tv = t < hi
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tv, other=0)
    else:
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE)
    row = (phys.to(tl.int64) * PAGE + t % PAGE) * (HKV * 64) + h * 64
    kp = kc_ptr + row[:, None] + D[None, :]
    vp = vc_ptr + row[:, None] + D[None, :]
    if MASKED:
        k = tl.load(kp, mask=tv[:, None], other=0.0)
        v = tl.load(vp, mask=tv[:, None], other=0.0)
    else:
        k = tl.load(kp)
        v = tl.load(vp)
    s = tl.dot(q8, tl.trans(k))
    p = _c3__w5_ex2(s * sc - LREF, HW)
    if MASKED:
        p = tl.where(tv[None, :], p, 0.0)
    if LMMA:
        if HW:
            l = tl.dot(p.to(tl.bfloat16), tl.full([BLOCK_N, 16], 1.0, tl.bfloat16), l)
        else:
            l = tl.dot(p, tl.full([BLOCK_N, 16], 1.0, tl.float32), l)
    elif LELT:
        l = l + p
    else:
        l = l + tl.sum(p, 1)
    acc = _c3__w5_pv(p, v, acc, HW, VCVT)
    return (l, acc)

@triton.jit
def _c3__w5_epi(A, LS, vscale, gt, out_ptr, b, h, d, L: tl.constexpr, HQ: tl.constexpr, G: tl.constexpr):
    """rmsnorm(a) * sigmoid(gate) -> BF16 for the G*L rows of KV head h (row = token*G + g)."""
    r = tl.arange(0, G * L)
    tok = (b * L + r // G).to(tl.int64)
    qh = h * G + r % G
    o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
    o = _c3__w5_rms(o)
    o = o * tl.sigmoid(gt)
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], o.to(tl.bfloat16))

@triton.jit
def _c3__w5_store_part(o_base, l_base, slot, A, LS, d, R: tl.constexpr):
    r = tl.arange(0, R)
    r0 = slot.to(tl.int64) * R + r
    tl.store(o_base + r0[:, None] * 64 + d[None, :], (A / tl.where(LS > 0, LS, 1.0)[:, None]).to(tl.float32))
    tl.store(l_base + r0, LS)

@triton.jit
def _c3__w5_merge(o_base, l_base, first, count, d, R: tl.constexpr, GMAX: tl.constexpr):
    """fixed reference: merge = l-weighted sum of `count` normalised fp16 partial slots (statically unrolled up to GMAX
    slots so the slot loads are in flight together; .cg = L2)."""
    r = tl.arange(0, R)
    LS = tl.zeros([R], tl.float32)
    A = tl.zeros([R, 64], tl.float32)
    for j in tl.static_range(GMAX):
        ok = j < count
        ri = (first + j).to(tl.int64) * R + r
        ls = tl.load(l_base + ri, mask=ok & (r >= 0), other=0.0, cache_modifier='.cg')
        os = tl.load(o_base + ri[:, None] * 64 + d[None, :], mask=ok & (r >= 0)[:, None], other=0.0, cache_modifier='.cg').to(tl.float32)
        LS = LS + ls
        A = A + os * ls[:, None]
    return (LS, A)

@triton.jit
def _c3__w5_ver(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, S: tl.constexpr, BLOCK_N: tl.constexpr, GSZ: tl.constexpr, NG: tl.constexpr, COMBINE: tl.constexpr, LREF: tl.constexpr, HW: tl.constexpr, LELT: tl.constexpr=True, NCOPY: tl.constexpr=1, LMMA: tl.constexpr=False, VCVT: tl.constexpr=0, GRIDT: tl.constexpr=False, PDLC: tl.constexpr=False, BAL: tl.constexpr=False, NTB: tl.constexpr=0):
    if PDLC:
        _spc_trigger()
    if GRIDT:
        bh = tl.program_id(0)
        s = tl.program_id(1)
    else:
        s = tl.program_id(0)
        bh = tl.program_id(1)
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    R: tl.constexpr = G * L
    kvrow: tl.constexpr = HKV * 64
    b = bh // HKV
    h = bh % HKV
    d = tl.arange(0, 64)
    rows = tl.arange(0, R)
    tok = (b * L + rows // G).to(tl.int64)
    qh = h * G + rows % G
    qx = tl.load(qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    if BAL and NTB == 2:  # (sp2-fv1tail) new tokens on an SM whose BAL pair holds base + base tiles (splits rem, rem+1)
        seq0 = tl.load(seq_ptr + b)
        rem0 = tl.cdiv(seq0, BLOCK_N) % S
        last = s == tl.where(2 * rem0 + 1 < S, (rem0 + h) % S, tl.where(h == 0, S - 1, 0))
    elif BAL and NTB == 1:  # (sp2-fv1tail) new tokens to the owner of the LAST chunk (base size, never base+1)
        last = tl.where(h == 0, s, S - 1 - s) == S - 1
    else:
        last = s == S - 1
    ci = tl.arange(0, 16)
    cvalid = ci < L
    ctok = b * L + ci
    cmask = cvalid[:, None]
    lmask = cmask & last
    kb = qkv_ptr + ctok.to(tl.int64)[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
    kx = tl.load(kb, mask=lmask, other=0.0).to(tl.float32)
    vx = tl.load(kb + HKV * 64, mask=lmask, other=0.0).to(tl.float32)
    cloc = tl.load(loc_ptr + ctok, mask=cvalid & last, other=0).to(tl.int64)
    seq = tl.load(seq_ptr + b)
    kscale = tl.load(ks_ptr)
    vscale = tl.load(vs_ptr)
    sc = qk_mul * kscale
    if S > 1:
        gt = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    if BAL:  # (b1lat) 64-key-tile-balanced splits (base or base+1 tiles); KV head 1 takes the splits in reverse order so the
        # CTA pair an SM runs, (s, head 0) and (s, head 1), holds base + base+1 tiles (seed fv1: 10 + 10, 7 empty splits/head)
        spb = tl.where(h == 0, s, S - 1 - s)
        ntb = tl.cdiv(seq, BLOCK_N)
        c0 = tl.minimum((spb * (ntb // S) + tl.minimum(spb, ntb % S)) * BLOCK_N, seq)
        c1 = tl.minimum(c0 + (ntb // S + (spb < ntb % S).to(tl.int32)) * BLOCK_N, seq)
    else:
        chunk = tl.cdiv(tl.cdiv(seq, S), BLOCK_N) * BLOCK_N
        c0 = tl.minimum(s * chunk, seq)
        c1 = tl.minimum(c0 + chunk, seq)
    q8 = _c3__w5_e4m3(_c3__w5_rms(qx))
    if LMMA:
        lT = tl.zeros([R, 16], tl.float32)
    elif LELT:
        lT = tl.zeros([R, BLOCK_N], tl.float32)
    else:
        lT = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, 64], tl.float32)
    mid_hi = c0 + (c1 - c0) // BLOCK_N * BLOCK_N
    for t0 in range(c0, mid_hi, BLOCK_N):
        lT, acc = _c3__w5_tile(q8, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t0, c1, h, sc, lT, acc, HKV, PAGE, BLOCK_N, False, LREF, LELT, HW, LMMA, VCVT)
    if mid_hi < c1:
        lT, acc = _c3__w5_tile(q8, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, mid_hi, c1, h, sc, lT, acc, HKV, PAGE, BLOCK_N, True, LREF, LELT, HW, LMMA, VCVT)
    if LMMA:
        l = tl.max(lT, 1)
    elif LELT:
        l = tl.sum(lT, 1)
    else:
        l = lT
    if last:
        kn = _c3__w5_e4m3(_c3__w5_rms(kx) / kscale)
        vn = _c3__w5_e4m3(vx / vscale)
        dst = cloc[:, None] * kvrow + h * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn, mask=cmask)
        tl.store(vc_ptr + dst, vn, mask=cmask)
        nvalid = cvalid[None, :] & (ci[None, :] <= (rows // G)[:, None])
        scn = tl.dot(q8, tl.trans(kn)) * sc - LREF
        pn = tl.where(nvalid, _c3__w5_ex2(scn, HW), 0.0)
        l = l + tl.sum(pn, axis=1)
        acc = acc + tl.dot(pn, vn.to(tl.float32))
    if S == 1:
        gt1 = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]).to(tl.float32)
        _c3__w5_epi(acc, l, vscale, gt1, out_ptr, b, h, d, L, HQ, G)
    elif COMBINE == 1:
        cp = s % NCOPY
        ri = (bh.to(tl.int64) * NCOPY + cp) * R + rows
        tl.atomic_add(ws_o_ptr + ri[:, None] * 64 + d[None, :], acc, sem='relaxed', scope='gpu')
        tl.atomic_add(ws_l_ptr + ri, l, sem='relaxed', scope='gpu')
        if not PDLC:
            _c3__w5_rel_sync()
            arrived = tl.atomic_add(cnt_ptr + bh, 1, sem='acq_rel', scope='gpu')
            if arrived == S - 1:
                _c3__w5_acq_sync()
                A = tl.zeros([R, 64], tl.float32)
                LS = tl.zeros([R], tl.float32)
                for c in tl.range(0, NCOPY, num_stages=1):
                    rc = (bh.to(tl.int64) * NCOPY + c) * R + rows
                    A += tl.load(ws_o_ptr + rc[:, None] * 64 + d[None, :], cache_modifier='.cg')
                    LS += tl.load(ws_l_ptr + rc, cache_modifier='.cg')
                tl.debug_barrier()
                for c in tl.range(0, NCOPY, num_stages=1):
                    rc = (bh.to(tl.int64) * NCOPY + c) * R + rows
                    tl.store(ws_o_ptr + rc[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.float32))
                    tl.store(ws_l_ptr + rc, tl.zeros([R], tl.float32))
                tl.store(cnt_ptr + bh, 0)
                _c3__w5_epi(A, LS, vscale, gt, out_ptr, b, h, d, L, HQ, G)
    else:
        _c3__w5_store_part(ws_o_ptr, ws_l_ptr, bh * S + s, acc, l, d, R)
        _c3__w5_rel_sync()
        gi = s // GSZ
        gfirst = gi * GSZ
        gcount = tl.minimum(S - gfirst, GSZ)
        arrived = tl.atomic_add(cnt_ptr + bh * (NG + 1) + gi, 1, sem='acq_rel', scope='gpu')
        if arrived == gcount - 1:
            _c3__w5_acq_sync()
            tl.store(cnt_ptr + bh * (NG + 1) + gi, 0)
            LS, A = _c3__w5_merge(ws_o_ptr, ws_l_ptr, bh * S + gfirst, gcount, d, R, GSZ)
            if NG == 1:
                _c3__w5_epi(A, LS, vscale, gt, out_ptr, b, h, d, L, HQ, G)
            else:
                _c3__w5_store_part(ws2_o_ptr, ws2_l_ptr, bh * NG + gi, A, LS, d, R)
                _c3__w5_rel_sync()
                arr2 = tl.atomic_add(cnt_ptr + bh * (NG + 1) + NG, 1, sem='acq_rel', scope='gpu')
                if arr2 == NG - 1:
                    _c3__w5_acq_sync()
                    tl.store(cnt_ptr + bh * (NG + 1) + NG, 0)
                    LS, A = _c3__w5_merge(ws2_o_ptr, ws2_l_ptr, bh * NG, NG, d, R, NG)
                    _c3__w5_epi(A, LS, vscale, gt, out_ptr, b, h, d, L, HQ, G)

@triton.jit
def _c3__w5_qrows(qkv_ptr, b, h, rows, d, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr):
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    tok = (b * L + rows // G).to(tl.int64)
    qh = h * G + rows % G
    return qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]

@triton.jit
def _c3__w5_newtok(q8, qkv_ptr, loc_ptr, kc_ptr, vc_ptr, b, h, rows, d, sc, kscale, vscale, l, acc, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, LREF: tl.constexpr, HW: tl.constexpr):
    """the block's L new tokens of KV head h: rmsnorm/E4M3, single-writer store, attended from registers (causal)."""
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    kvrow: tl.constexpr = HKV * 64
    ci = tl.arange(0, 16)
    cvalid = ci < L
    ctok = b * L + ci
    cmask = cvalid[:, None]
    kb = qkv_ptr + ctok.to(tl.int64)[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
    kx = tl.load(kb, mask=cmask, other=0.0).to(tl.float32)
    vx = tl.load(kb + HKV * 64, mask=cmask, other=0.0).to(tl.float32)
    cloc = tl.load(loc_ptr + ctok, mask=cvalid, other=0).to(tl.int64)
    kn = _c3__w5_e4m3(_c3__w5_rms(kx) / kscale)
    vn = _c3__w5_e4m3(vx / vscale)
    dst = cloc[:, None] * kvrow + h * 64 + d[None, :]
    tl.store(kc_ptr + dst, kn, mask=cmask)
    tl.store(vc_ptr + dst, vn, mask=cmask)
    nvalid = cvalid[None, :] & (ci[None, :] <= (rows // G)[:, None])
    scn = tl.dot(q8, tl.trans(kn)) * sc - LREF
    pn = tl.where(nvalid, _c3__w5_ex2(scn, HW), 0.0)
    return (l + tl.sum(pn, axis=1), acc + tl.dot(pn, vn.to(tl.float32)))

@triton.jit
def _c3__w5_finish(acc, l, gt, s, bh, b, h, rows, d, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, L: tl.constexpr, HQ: tl.constexpr, G: tl.constexpr, S: tl.constexpr, GSZ: tl.constexpr, NG: tl.constexpr, COMBINE: tl.constexpr, NCOPY: tl.constexpr):
    """split combine of one (request, KV head) group bh (fixed reference: plain sums) + norm-gate epilogue."""
    R: tl.constexpr = G * L
    if S == 1:
        _c3__w5_epi(acc, l, vscale, gt, out_ptr, b, h, d, L, HQ, G)
    elif COMBINE == 1:
        cp = s % NCOPY
        ri = (bh.to(tl.int64) * NCOPY + cp) * R + rows
        tl.atomic_add(ws_o_ptr + ri[:, None] * 64 + d[None, :], acc, sem='relaxed', scope='gpu')
        tl.atomic_add(ws_l_ptr + ri, l, sem='relaxed', scope='gpu')
        _c3__w5_rel_sync()
        arrived = tl.atomic_add(cnt_ptr + bh, 1, sem='acq_rel', scope='gpu')
        if arrived == S - 1:
            _c3__w5_acq_sync()
            A = tl.zeros([R, 64], tl.float32)
            LS = tl.zeros([R], tl.float32)
            for c in tl.range(0, NCOPY, num_stages=1):
                rc = (bh.to(tl.int64) * NCOPY + c) * R + rows
                A += tl.load(ws_o_ptr + rc[:, None] * 64 + d[None, :], cache_modifier='.cg')
                LS += tl.load(ws_l_ptr + rc, cache_modifier='.cg')
            tl.debug_barrier()
            for c in tl.range(0, NCOPY, num_stages=1):
                rc = (bh.to(tl.int64) * NCOPY + c) * R + rows
                tl.store(ws_o_ptr + rc[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.float32))
                tl.store(ws_l_ptr + rc, tl.zeros([R], tl.float32))
            tl.store(cnt_ptr + bh, 0)
            _c3__w5_epi(A, LS, vscale, gt, out_ptr, b, h, d, L, HQ, G)
    else:
        _c3__w5_store_part(ws_o_ptr, ws_l_ptr, bh * S + s, acc, l, d, R)
        _c3__w5_rel_sync()
        gi = s // GSZ
        gfirst = gi * GSZ
        gcount = tl.minimum(S - gfirst, GSZ)
        arrived = tl.atomic_add(cnt_ptr + bh * (NG + 1) + gi, 1, sem='acq_rel', scope='gpu')
        if arrived == gcount - 1:
            _c3__w5_acq_sync()
            tl.store(cnt_ptr + bh * (NG + 1) + gi, 0)
            LS, A = _c3__w5_merge(ws_o_ptr, ws_l_ptr, bh * S + gfirst, gcount, d, R, GSZ)
            if NG == 1:
                _c3__w5_epi(A, LS, vscale, gt, out_ptr, b, h, d, L, HQ, G)
            else:
                _c3__w5_store_part(ws2_o_ptr, ws2_l_ptr, bh * NG + gi, A, LS, d, R)
                _c3__w5_rel_sync()
                arr2 = tl.atomic_add(cnt_ptr + bh * (NG + 1) + NG, 1, sem='acq_rel', scope='gpu')
                if arr2 == NG - 1:
                    _c3__w5_acq_sync()
                    tl.store(cnt_ptr + bh * (NG + 1) + NG, 0)
                    LS, A = _c3__w5_merge(ws2_o_ptr, ws2_l_ptr, bh * NG, NG, d, R, NG)
                    _c3__w5_epi(A, LS, vscale, gt, out_ptr, b, h, d, L, HQ, G)

@triton.jit
def _c3__w5_tile2(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t0, hi, h0, sc, l0, a0, l1, a1, HKV: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr, MASKED: tl.constexpr, LREF: tl.constexpr, HW: tl.constexpr, VCVT: tl.constexpr):
    D = tl.arange(0, 64)
    t = t0 + tl.arange(0, BLOCK_N)
    if MASKED:
        tv = t < hi
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tv, other=0)
    else:
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE)
    row = (phys.to(tl.int64) * PAGE + t % PAGE) * (HKV * 64) + h0 * 64
    kp = kc_ptr + row[:, None] + D[None, :]
    vp = vc_ptr + row[:, None] + D[None, :]
    if MASKED:
        k0 = tl.load(kp, mask=tv[:, None], other=0.0)
        k1 = tl.load(kp + 64, mask=tv[:, None], other=0.0)
        v0 = tl.load(vp, mask=tv[:, None], other=0.0)
        v1 = tl.load(vp + 64, mask=tv[:, None], other=0.0)
    else:
        k0 = tl.load(kp)
        k1 = tl.load(kp + 64)
        v0 = tl.load(vp)
        v1 = tl.load(vp + 64)
    ones = tl.full([BLOCK_N, 16], 1.0, tl.float32)
    s0 = tl.dot(q0, tl.trans(k0))
    s1 = tl.dot(q1, tl.trans(k1))
    p0 = _c3__w5_ex2(s0 * sc - LREF, HW)
    p1 = _c3__w5_ex2(s1 * sc - LREF, HW)
    if MASKED:
        p0 = tl.where(tv[None, :], p0, 0.0)
        p1 = tl.where(tv[None, :], p1, 0.0)
    if HW:
        l0 = tl.dot(p0.to(tl.bfloat16), ones.to(tl.bfloat16), l0)
        l1 = tl.dot(p1.to(tl.bfloat16), ones.to(tl.bfloat16), l1)
    else:
        l0 = tl.dot(p0, ones, l0)
        l1 = tl.dot(p1, ones, l1)
    a0 = _c3__w5_pv(p0, v0, a0, HW, VCVT)
    a1 = _c3__w5_pv(p1, v1, a1, HW, VCVT)
    return (l0, a0, l1, a1)

@triton.jit
def _c3__w5_ver2(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, S: tl.constexpr, BLOCK_N: tl.constexpr, GSZ: tl.constexpr, NG: tl.constexpr, COMBINE: tl.constexpr, LREF: tl.constexpr, HW: tl.constexpr, NCOPY: tl.constexpr=1, VCVT: tl.constexpr=0, GRIDT: tl.constexpr=False):
    if GRIDT:
        bp = tl.program_id(0)
        s = tl.program_id(1)
    else:
        s = tl.program_id(0)
        bp = tl.program_id(1)
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    R: tl.constexpr = G * L
    NPAIR: tl.constexpr = HKV // 2
    b = bp // NPAIR
    h0 = 2 * (bp % NPAIR)
    d = tl.arange(0, 64)
    rows = tl.arange(0, R)
    qx0 = tl.load(_c3__w5_qrows(qkv_ptr, b, h0, rows, d, L, HQ, HKV, G)).to(tl.float32)
    qx1 = tl.load(_c3__w5_qrows(qkv_ptr, b, h0 + 1, rows, d, L, HQ, HKV, G)).to(tl.float32)
    seq = tl.load(seq_ptr + b)
    kscale = tl.load(ks_ptr)
    vscale = tl.load(vs_ptr)
    sc = qk_mul * kscale
    chunk = tl.cdiv(tl.cdiv(seq, S), BLOCK_N) * BLOCK_N
    c0 = tl.minimum(s * chunk, seq)
    c1 = tl.minimum(c0 + chunk, seq)
    q0 = _c3__w5_e4m3(_c3__w5_rms(qx0))
    q1 = _c3__w5_e4m3(_c3__w5_rms(qx1))
    l0 = tl.zeros([R, 16], tl.float32)
    l1 = tl.zeros([R, 16], tl.float32)
    a0 = tl.zeros([R, 64], tl.float32)
    a1 = tl.zeros([R, 64], tl.float32)
    mid_hi = c0 + (c1 - c0) // BLOCK_N * BLOCK_N
    for t0 in range(c0, mid_hi, BLOCK_N):
        l0, a0, l1, a1 = _c3__w5_tile2(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t0, c1, h0, sc, l0, a0, l1, a1, HKV, PAGE, BLOCK_N, False, LREF, HW, VCVT)
    if mid_hi < c1:
        l0, a0, l1, a1 = _c3__w5_tile2(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, mid_hi, c1, h0, sc, l0, a0, l1, a1, HKV, PAGE, BLOCK_N, True, LREF, HW, VCVT)
    m0 = tl.max(l0, 1)
    m1 = tl.max(l1, 1)
    if s == S - 1:
        m0, a0 = _c3__w5_newtok(q0, qkv_ptr, loc_ptr, kc_ptr, vc_ptr, b, h0, rows, d, sc, kscale, vscale, m0, a0, L, HQ, HKV, G, LREF, HW)
        m1, a1 = _c3__w5_newtok(q1, qkv_ptr, loc_ptr, kc_ptr, vc_ptr, b, h0 + 1, rows, d, sc, kscale, vscale, m1, a1, L, HQ, HKV, G, LREF, HW)
    gt0 = tl.load(_c3__w5_qrows(qkv_ptr, b, h0, rows, d, L, HQ, HKV, G) + (HQ * 64 + 2 * HKV * 64)).to(tl.float32)
    _c3__w5_finish(a0, m0, gt0, s, b * HKV + h0, b, h0, rows, d, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, L, HQ, G, S, GSZ, NG, COMBINE, NCOPY)
    gt1 = tl.load(_c3__w5_qrows(qkv_ptr, b, h0 + 1, rows, d, L, HQ, HKV, G) + (HQ * 64 + 2 * HKV * 64)).to(tl.float32)
    _c3__w5_finish(a1, m1, gt1, s, b * HKV + h0 + 1, b, h0 + 1, rows, d, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, L, HQ, G, S, GSZ, NG, COMBINE, NCOPY)
_c3_W5 = dict(ctas_per_sm=4, maxnreg=128, ctas_per_sm_small=2, maxnreg_small=None, stages=5, block_n=64, warps=4, min_chunk=64, group=12, red_max_groups=8, lref=16.0, cexpr=dict(LELT=False, NCOPY=1, LMMA=False, VCVT=1), pair=False, pair_small=False)
_c3_W5_USE = {'small': True, 'large': True}
_c3_W5_ARCH = None
_c3_W5_ARCH_CEXPR = {}
_c3_W5_ARCH_PLAN = {9: [(0, dict(cexpr=dict(LMMA=False, VCVT=1))), (8, dict(cexpr=dict(LMMA=False, VCVT=1, GRIDT=True)))]}  # (integ6-fp32s) pair kernel _w5_ver2 dropped: its row sums are always P.ones on the tensor core
_c3__W5_WS = {}
_c3__W5_SMS = {}

def _c3__w5_cap():
    if 'cap' not in _c3__W5_SMS:
        try:
            _c3__W5_SMS['cap'] = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() and (not _c3__INTERP_MODE) else None
        except Exception:
            raise NotImplementedError  # trim: path outside the launch census
    return _c3__W5_SMS['cap']

def _c3__w5_owns(cfg):
    if _c3_W5_ARCH is not None and _c3__w5_cap() is not None and (_c3__w5_cap() not in _c3_W5_ARCH):
        raise NotImplementedError  # trim: path outside the launch census
    if cfg['window'] or cfg['q_len'] <= 1 or cfg['num_q_heads'] // cfg['num_kv_heads'] * cfg['q_len'] not in (32, 64):  # (attn-int7 QL) L 4 / 8
        raise NotImplementedError  # trim: path outside the launch census
    small = cfg['batch'] * cfg['num_kv_heads'] < _c3_W5['red_max_groups']
    return bool(_c3_W5_USE['small' if small else 'large'])

def _c3__w5_num_sms(dev):
    if dev.type != 'cuda':
        return 132
    k = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _c3__W5_SMS.get(k)
    if n is None:
        n = torch.cuda.get_device_properties(k).multi_processor_count
        _c3__W5_SMS[k] = n
    return n

def _c3__w5_launch_params(cfg, max_pages, sms=132, interp=False, cuda=True):
    B, L = (cfg['batch'], cfg['q_len'])
    hq, hkv = (cfg['num_q_heads'], cfg['num_kv_heads'])
    G = hq // hkv
    groups = B * hkv
    max_kv = max_pages * cfg['page_size']
    small = groups < _c3_W5['red_max_groups']
    W5P = _c3_W5
    if cuda and (not interp):
        ent = [e for e in _c3_W5_ARCH_PLAN.get(_c3__w5_cap(), ()) if groups >= e[0]]
        if ent:
            ov = max(ent, key=lambda e: e[0])[1]
            W5P = dict(_c3_W5)
            W5P.update({k: v for k, v in ov.items() if k != 'cexpr'})
            W5P['cexpr'] = dict(_c3_W5['cexpr'], **ov.get('cexpr', {}))
    if B == 1 and L == 8 and hq == 16 and hkv == 2:  # (b1occ d_fv128, H200 R1 fv1 -1.09) fv1: BLOCK_N 128
        W5P = dict(W5P, block_n=128)
    cps = W5P['ctas_per_sm_small'] if small else W5P['ctas_per_sm']
    pair = bool(W5P.get('pair_small' if small else 'pair')) and hkv % 2 == 0
    units = groups // 2 if pair else groups
    S = max(1, min(cps * sms // units, triton.cdiv(max_kv, W5P['min_chunk'])))
    gsz = min(W5P['group'], S)
    ng = triton.cdiv(S, gsz)
    COMBINE = 1 if small else 0
    cexpr = dict(L=L, HQ=hq, HKV=hkv, G=G, PAGE=cfg['page_size'], S=S, BLOCK_N=W5P['block_n'], GSZ=gsz, NG=ng, COMBINE=COMBINE, LREF=W5P['lref'], HW=not interp and cuda)
    cexpr.update(W5P['cexpr'])
    if cuda and (not interp) and (_c3__w5_cap() in _c3_W5_ARCH_CEXPR):
        raise NotImplementedError  # trim: path outside the launch census
    if pair:
        raise NotImplementedError  # trim: path outside the launch census
    opts = dict(num_warps=W5P['warps'], num_stages=W5P['stages'])
    mr = W5P['maxnreg_small'] if small else W5P['maxnreg']
    if mr:
        opts['maxnreg'] = mr
    if small and (not pair) and _C3_W5_BAL and not cexpr.get('GRIDT'):
        cexpr['BAL'] = True  # (b1lat) fv1 class: tile-balanced splits
        if _C3_W5_NTB:
            cexpr['NTB'] = int(_C3_W5_NTB)  # (sp2-fv1tail) new-token placement
    grid = (units, S) if cexpr.get('GRIDT') else (S, units)
    return (_c3__w5_ver2 if pair else _c3__w5_ver, grid, cexpr, opts)

@triton.jit
def _spc_epi3(qkv_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
              G: tl.constexpr, NCOPY: tl.constexpr, RR: tl.constexpr, FSIG: tl.constexpr = False,
              VSC: tl.constexpr = 1.0):
    """(sp-combine) PDL epilogue of a (b, kv head) red.add combine (c3 full verify, s2 sliding verify): CTA (group bh,
    row slice rs) of RR rows; row = token * G + q head (copies c at (bh * NCOPY + c) * R)."""
    bh = tl.program_id(0)
    rs = tl.program_id(1)
    R: tl.constexpr = G * L
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    rows = rs * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    b = bh // HKV
    h = bh % HKV
    tok = (b * L + rows // G).to(tl.int64)
    qh = h * G + rows % G
    gt = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    vscale = tl.load(vs_ptr) * VSC  # (s2 VALU: V entered P.V as V * 2^-8)
    _spc_wait()
    A = tl.zeros([RR, 64], tl.float32)
    LS = tl.zeros([RR], tl.float32)
    for c in tl.static_range(NCOPY):
        rc = (bh.to(tl.int64) * NCOPY + c) * R + rows
        A += tl.load(wa_ptr + rc[:, None] * 64 + d[None, :], cache_modifier='.cg')
        LS += tl.load(wl_ptr + rc, cache_modifier='.cg')
    tl.debug_barrier()
    for c in tl.static_range(NCOPY):
        rc = (bh.to(tl.int64) * NCOPY + c) * R + rows
        tl.store(wa_ptr + rc[:, None] * 64 + d[None, :], tl.zeros([RR, 64], tl.float32))
        tl.store(wl_ptr + rc, tl.zeros([RR], tl.float32))
    if FSIG:
        _w2_epi(A, LS, vscale, gt, out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], FSIG)
    else:
        o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
        o = _c3__w5_rms(o)
        o = o * tl.sigmoid(gt)
        tl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], o.to(tl.bfloat16))


_SPC_FV = (1,)    # full-verify batches (c3 COMBINE==1 class) routed to the PDL two-node chain
_SPC_FV_RR = 8    # rows per epilogue CTA (64 rows per group -> 8 CTAs per group; B200 lrt: rr8 -3.2/-3.4, rr16 -3.1/-3.2, rr64 -2.2/-2.4 us)
_SPC_FV_WARPS = 4


def _c3__w5_kernel_fn(data):
    cfg = data['config']
    B, L = (cfg['batch'], cfg['q_len'])
    hq, hkv = (cfg['num_q_heads'], cfg['num_kv_heads'])
    qkv = data['qkv']
    dev = qkv.device
    pt = data['page_table']
    assert qkv.is_contiguous() and data['k_cache'].is_contiguous() and data['v_cache'].is_contiguous()
    assert pt.is_contiguous()
    kern, grid, cx, opts = _c3__w5_launch_params(cfg, pt.shape[1], _c3__w5_num_sms(dev), _c3__INTERP_MODE, dev.type == 'cuda')
    S, NG, COMBINE = (cx['S'], cx['NG'], cx['COMBINE'])
    groups, R = (B * hkv, cx['G'] * L)
    nc = cx.get('NCOPY', 1)
    key = ('w5', str(dev), B, L, hq, hkv, S, NG, COMBINE, nc)
    ws = _c3__W5_WS.get(key)
    if ws is None:
        if COMBINE == 1:
            ws = (torch.zeros((groups * nc * R * 64,), dtype=torch.float32, device=dev), torch.zeros((groups * nc * R,), dtype=torch.float32, device=dev), torch.empty((1,), dtype=torch.float32, device=dev), torch.empty((1,), dtype=torch.float32, device=dev), torch.zeros((groups * (NG + 1),), dtype=torch.int32, device=dev))
        else:
            ws = (torch.empty((groups * S * R * 64,), dtype=torch.float32, device=dev), torch.empty((groups * S * R,), dtype=torch.float32, device=dev), torch.empty((groups * NG * R * 64,), dtype=torch.float32, device=dev), torch.empty((groups * NG * R,), dtype=torch.float32, device=dev), torch.zeros((groups * (NG + 1),), dtype=torch.int32, device=dev))
        _c3__W5_WS[key] = ws
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg['qk_scale_factor'] * cfg['sm_scale'] * _c3_LOG2E
    if B in _SPC_FV and COMBINE == 1 and S > 1 and kern is _c3__w5_ver:
        _c3__W5_LAST = kern[grid](qkv, data['cache_loc'], data['seq_lens'], pt, data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], out, ws[0], ws[1], ws[2], ws[3], ws[4], pt.stride(0), qk_mul, **cx, **opts, PDLC=True)
        RR = min(_SPC_FV_RR, R)
        pdl = {} if (_c3__INTERP_MODE or not _SPC_PDL) else dict(launch_pdl=True)
        _spc_epi3[(groups, R // RR)](qkv, data['v_scale'], out, ws[0], ws[1], L=L, HQ=hq, HKV=hkv, G=cx['G'], NCOPY=nc,
                                     RR=RR, num_warps=_SPC_FV_WARPS, num_stages=1, **pdl)
        return out
    _c3__W5_LAST = kern[grid](qkv, data['cache_loc'], data['seq_lens'], pt, data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], out, ws[0], ws[1], ws[2], ws[3], ws[4], pt.stride(0), qk_mul, **cx, **opts)
    return out
# ================= vfx block _x3_ from /work/home/w/fix/sub_v4.py =================

# ================= x3: item5-vfx-w3 — Gluon (sm_90a) full-verify kernel, prefix _x3_ =================
# One CTA = one warpgroup = (request b, KV-head pair, split s). cp.async ring of gathered FULL 128-B K/V rows (both
# heads), async wgmma: QK^T fp8 (Q from registers), V fp8 -> bf16 into a double-buffered smem tile while QK^T runs,
# fixed-reference softmax P = 2^(s*sc - LREF) in bf16, P.V wgmma left in flight across the next tile's issue/convert.
# New tokens: the last split builds one extra 64-key tile in smem (rows 0..L-1 = the block's K/V, single writer to
# the cache) and runs it through the same tile code with the causal mask. Combine = the seed's _c3__w5_finish logic
# (COMBINE=0: normalised fp16 slots, self-resetting group counters, two-level merge) + rmsnorm*sigmoid(gate).
# sm_90 only (wgmma); everything else falls back to _c3_kernel_fn.
try:
    from triton.experimental import gluon as _x3_gluon
    from triton.experimental.gluon import language as _x3_gl
    from triton.experimental.gluon.language.nvidia import hopper as _x3_hop
    _X3_OK = True
except Exception:  # pragma: no cover
    _X3_OK = False

# (integ6-fp32s, root 10:27Z) row sums from FP32 unrounded P only: x3 lsum=0 (CUDA-core sum of fp32 P), c3 LMMA off
_X3_CFG = dict(ord=1, balm=0, mu=8, mode='pair', any_cap=False, lsum=0, vbit=False, maxnreg=None, cps=2, stages=4, lref=16.0, group=12, min_chunk=64, enable=True, pt_dist=1)
_X3_WS = {}
_X3_STATE = {}

if _X3_OK:
    gl = _x3_gl

    @_x3_gluon.jit
    def _x3__ex2(x):
        return gl.inline_asm_elementwise('ex2.approx.ftz.f32 $0, $1;', '=r,r', [x], dtype=gl.float32, is_pure=True, pack=1)

    @_x3_gluon.jit
    def _x3__fence_gpu():
        gl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)

    @_x3_gluon.jit
    def _x3__rms(x):
        return x * gl.rsqrt(gl.sum(x * x, axis=1) / 64.0 + 1e-05)[:, None]

    @_x3_gluon.jit
    def _x3__e4m3(x):
        return gl.minimum(gl.maximum(x, -448.0), 448.0).to(gl.float8e4nv)

    @_x3_gluon.jit
    def _x3__v16(v8, VBIT: gl.constexpr):
        if VBIT:
            # e4m3 -> bf16 by bit placement (value * 2^-120, exact incl. subnormals) then * 2^120 (exact): 9 ops / 4 values.
            # output order within each group of 4: [b0, b2, b1, b3] (columns permuted; undone at the output store)
            return gl.inline_asm_elementwise(
                "{\n.reg .b32 t, u, q2, c;\n"
                "mov.b32 c, 0x7B807B80;\n"
                "and.b32 t, $2, 0x7F007F00;\n shr.b32 t, t, 4;\n and.b32 u, $2, 0x80008000;\n or.b32 t, t, u;\n"
                "shl.b32 q2, $2, 8;\n"
                "and.b32 u, q2, 0x7F007F00;\n shr.b32 u, u, 4;\n and.b32 q2, q2, 0x80008000;\n or.b32 u, u, q2;\n"
                "mul.rn.bf16x2 $0, u, c;\n mul.rn.bf16x2 $1, t, c;\n}",
                "=r,=r,r", [v8.to(gl.uint8, bitcast=True)], dtype=gl.bfloat16, is_pure=True, pack=4)
        else:
            # e4m3 -> f16 (exact, F2FP) -> f32 -> bf16 (exact)
            return v8.to(gl.float16).to(gl.float32).to(gl.bfloat16)

    @_x3_gluon.jit
    def _x3__issue(k_ring, v_ring, st, kc_ptr, vc_ptr, phys, t, c1, h0, rk, ck, KVW: gl.constexpr, PAGE: gl.constexpr):
        tv = t < c1
        roff = (phys.to(gl.int64) * PAGE + t % PAGE) * KVW + h0 * 64
        off = roff[:, None] + ck[None, :]
        m = tv[:, None] & (ck[None, :] >= 0)
        _x3_hop.async_copy.async_load(k_ring.index(st), kc_ptr + off, mask=m)
        _x3_hop.async_copy.async_load(v_ring.index(st), vc_ptr + off, mask=m)
        _x3_hop.async_copy.commit_group()

    @_x3_gluon.jit
    def _x3__sm(s0, sc, t0, c1, MS: gl.constexpr, LREF: gl.constexpr, MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr):
        if MODE == 2:
            cols = gl.arange(0, 64, layout=gl.SliceLayout(0, MS))
            rows = gl.arange(0, 64, layout=gl.SliceLayout(1, MS))
            ok = (cols[None, :] <= (rows // G)[:, None]) & (cols[None, :] < L)
            p0 = gl.where(ok, _x3__ex2(s0 * sc - LREF), 0.0)
        elif MODE == 1:
            cols = gl.arange(0, 64, layout=gl.SliceLayout(0, MS))
            # vfx fix: select (not a -inf bias) so a non-finite score of a masked key can never reach P
            p0 = gl.where((t0 + cols < c1)[None, :], _x3__ex2(s0 * sc - LREF), 0.0)
        else:
            p0 = _x3__ex2(s0 * sc - LREF)
        return p0

    @_x3_gluon.jit
    def _x3__lpart(p):
        # (integ7 LSUM 2) thread-local partial row sums of a [64, 64] FP32 P tile (wgmma accumulator layout: column =
        # 8*j + 2*(lane%4) + e, so the sum over j stays inside the thread: no shuffles per tile); the 8 partial sums
        # per row are reduced once after the key loop. FP32 sum of the unrounded P (root 10:27Z), only the order differs.
        return gl.sum(gl.reshape(p, [64, 8, 8]), axis=1)

    @_x3_gluon.jit
    def _x3__tile(q0, q1, kst, vst, v16a, v16b, vb, ones_s, a0, a1, la0, la1, p0b, p1b, l0, l1, sc, t0, c1,
                  MS: gl.constexpr, MO: gl.constexpr, MO8: gl.constexpr, POP: gl.constexpr, POP8: gl.constexpr, BLV: gl.constexpr,
                  LREF: gl.constexpr, MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, MMAV: gl.constexpr, LSUM: gl.constexpr, VBIT: gl.constexpr,
                  ORD: gl.constexpr = 0):
        # MODE 0: full 64-key tile, 1: masked tail tile (t < c1), 2: the block's new tokens (causal)
        # ORD 0: both QK^T issued up front; ORD 1: QK^T(head 1) issued after QK^T(head 0) completes (fewer live registers)
        vd0 = v16a.index(vb)
        vd1 = v16b.index(vb)
        if MMAV == 3:
            zs = gl.zeros([64, 64], gl.float32, MS)
            s0 = _x3_hop.warpgroup_mma(q0, kst.slice(0, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
            if ORD == 0:
                s1 = _x3_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                if LSUM == 1:
                    a0, a1, la0, la1, p0b, p1b = _x3_hop.warpgroup_mma_wait(2, deps=[a0, a1, la0, la1, p0b, p1b])
                else:
                    a0, a1, p0b, p1b = _x3_hop.warpgroup_mma_wait(2, deps=[a0, a1, p0b, p1b])
            else:
                if LSUM == 1:
                    a0, a1, la0, la1, p0b, p1b = _x3_hop.warpgroup_mma_wait(1, deps=[a0, a1, la0, la1, p0b, p1b])
                else:
                    a0, a1, p0b, p1b = _x3_hop.warpgroup_mma_wait(1, deps=[a0, a1, p0b, p1b])
            vd0.store(_x3__v16(vst.slice(0, 64, 1).load(BLV), VBIT))
            vd1.store(_x3__v16(vst.slice(64, 64, 1).load(BLV), VBIT))
            if ORD == 0:
                s0, s1 = _x3_hop.warpgroup_mma_wait(0, deps=[s0, s1])
                p0 = _x3__sm(s0, sc, t0, c1, MS, LREF, MODE, G, L)
                p1 = _x3__sm(s1, sc, t0, c1, MS, LREF, MODE, G, L)
            else:
                s0 = _x3_hop.warpgroup_mma_wait(0, deps=[s0])
                s1 = _x3_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                p0 = _x3__sm(s0, sc, t0, c1, MS, LREF, MODE, G, L)
                s1 = _x3_hop.warpgroup_mma_wait(0, deps=[s1])
                p1 = _x3__sm(s1, sc, t0, c1, MS, LREF, MODE, G, L)
        else:
            KOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MS, k_width=4)
            zs = gl.zeros([64, 64], gl.float32, MS)
            s0 = _x3_hop.mma_v2(q0, kst.slice(0, 64, 1).permute((1, 0)).load(KOP), zs)
            s1 = _x3_hop.mma_v2(q1, kst.slice(64, 64, 1).permute((1, 0)).load(KOP), zs)
            vd0.store(_x3__v16(vst.slice(0, 64, 1).load(BLV), VBIT))
            vd1.store(_x3__v16(vst.slice(64, 64, 1).load(BLV), VBIT))
            p0 = _x3__sm(s0, sc, t0, c1, MS, LREF, MODE, G, L)
            p1 = _x3__sm(s1, sc, t0, c1, MS, LREF, MODE, G, L)
        if LSUM == 0:
            l0 = l0 + gl.sum(p0, axis=1)
            l1 = l1 + gl.sum(p1, axis=1)
        if LSUM == 2:
            l0 = l0 + _x3__lpart(p0)
            l1 = l1 + _x3__lpart(p1)
        p0b = gl.convert_layout(p0.to(gl.bfloat16), POP)
        p1b = gl.convert_layout(p1.to(gl.bfloat16), POP)
        if MMAV == 3:
            _x3_hop.fence_async_shared()
            gl.barrier()
            a0 = _x3_hop.warpgroup_mma(p0b, vd0, a0, is_async=True)
            if LSUM == 1:
                la0 = _x3_hop.warpgroup_mma(gl.convert_layout(p0b, POP8), ones_s, la0, is_async=True)
            a1 = _x3_hop.warpgroup_mma(p1b, vd1, a1, is_async=True)
            if LSUM == 1:
                la1 = _x3_hop.warpgroup_mma(gl.convert_layout(p1b, POP8), ones_s, la1, is_async=True)
        else:
            VOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MO, k_width=2)
            gl.barrier()
            a0 = _x3_hop.mma_v2(p0b, vd0.load(VOP), a0)
            a1 = _x3_hop.mma_v2(p1b, vd1.load(VOP), a1)
            if LSUM == 1:
                OOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MO8, k_width=2)
                la0 = _x3_hop.mma_v2(gl.convert_layout(p0b, POP8), ones_s.load(OOP), la0)
                la1 = _x3_hop.mma_v2(gl.convert_layout(p1b, POP8), ones_s.load(OOP), la1)
        return a0, a1, la0, la1, p0b, p1b, l0, l1

    @_x3_gluon.jit
    def _x3__step(i, q0, q1, k_ring, v_ring, v16a, v16b, ones_s, a0, a1, la0, la1, p0b, p1b, l0, l1, sc, c0, c1, pn, tn,
                  kc_ptr, vc_ptr, ptb, h0, rk, ck, KVW: gl.constexpr, PAGE: gl.constexpr, STAGES: gl.constexpr,
                  MS: gl.constexpr, MO: gl.constexpr, MO8: gl.constexpr, POP: gl.constexpr, POP8: gl.constexpr, BLV: gl.constexpr,
                  LREF: gl.constexpr, MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, MMAV: gl.constexpr, LSUM: gl.constexpr, VBIT: gl.constexpr, ORD: gl.constexpr = 0):
        # refill the stage freed by tile i-1 (all its readers passed the barrier inside _x3__tile)
        _x3__issue(k_ring, v_ring, (i + STAGES - 1) % STAGES, kc_ptr, vc_ptr, pn, tn, c1, h0, rk, ck, KVW, PAGE)
        tn = tn + 64
        pn = gl.load(ptb + tn // PAGE, mask=tn < c1, other=0)
        _x3_hop.async_copy.wait_group(STAGES - 1)
        # vfx: each thread makes its completed cp.async bytes visible to the async proxy BEFORE the CTA barrier
        _x3_hop.fence_async_shared()
        gl.barrier()
        st = i % STAGES
        a0, a1, la0, la1, p0b, p1b, l0, l1 = _x3__tile(q0, q1, k_ring.index(st), v_ring.index(st), v16a, v16b, i % 2, ones_s, a0, a1, la0, la1, p0b, p1b, l0, l1,
                                                       sc, c0 + i * 64, c1, MS, MO, MO8, POP, POP8, BLV, LREF, MODE, G, L, MMAV, LSUM, VBIT, ORD)
        return a0, a1, la0, la1, p0b, p1b, l0, l1, pn, tn

    @_x3_gluon.jit
    def _x3__epi(A, LS, vscale, gt, out_ptr, b, h, rows, d, L: gl.constexpr, HQ: gl.constexpr, G: gl.constexpr):
        tok = (b * L + rows // G).to(gl.int64)
        qh = h * G + rows % G
        o = A * (vscale / gl.where(LS > 0, LS, 1.0))[:, None]
        o = _x3__rms(o)
        o = o / (1.0 + gl.exp(-gt))
        gl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], o.to(gl.bfloat16))

    @_x3_gluon.jit
    def _x3__store_part(o_base, l_base, slot, A, LS, rows, d):
        r0 = slot.to(gl.int64) * 64 + rows
        gl.store(o_base + r0[:, None] * 64 + d[None, :], (A / gl.where(LS > 0, LS, 1.0)[:, None]).to(gl.float32))
        gl.store(l_base + r0, LS)

    @_x3_gluon.jit
    def _x3__merge(o_base, l_base, first, count, rows, d, BL: gl.constexpr, GMAX: gl.constexpr):
        LS = gl.zeros([64], gl.float32, gl.SliceLayout(1, BL))
        A = gl.zeros([64, 64], gl.float32, BL)
        for j in gl.static_range(GMAX):
            ok = j < count
            ri = (first + j).to(gl.int64) * 64 + rows
            ls = gl.load(l_base + ri, mask=ok & (rows >= 0), other=0.0, cache_modifier='.cg')
            os = gl.load(o_base + ri[:, None] * 64 + d[None, :], mask=(ok & (rows >= 0))[:, None] & (d[None, :] >= 0), other=0.0, cache_modifier='.cg').to(gl.float32)
            LS = LS + ls
            A = A + os * ls[:, None]
        return LS, A

    @_x3_gluon.jit
    def _x3__merge_v(o_base, l_base, first, gfirst, count, rows, d, chunk, lts, seq, S: gl.constexpr, BL: gl.constexpr, GMAX: gl.constexpr):
        """vfx v4: first-level merge that SKIPS empty splits (their partial slots hold registers of never-issued wgmma
        accumulators); validity is recomputed from the split geometry, so the attention loop never touches its accumulators
        conditionally (a select there cost ~10 % at B32 on the H200, job hhy)."""
        LS = gl.zeros([64], gl.float32, gl.SliceLayout(1, BL))
        A = gl.zeros([64, 64], gl.float32, BL)
        for j in gl.static_range(GMAX):
            sj = gfirst + j
            c0 = gl.minimum(gl.minimum(sj * chunk, lts), seq)
            c1 = gl.minimum(gl.minimum((sj + 1) * chunk, lts), seq)
            ok = (j < count) & ((c1 > c0) | (sj == S - 1))
            ri = (first + j).to(gl.int64) * 64 + rows
            ls = gl.load(l_base + ri, mask=ok & (rows >= 0), other=0.0, cache_modifier='.cg')
            os = gl.load(o_base + ri[:, None] * 64 + d[None, :], mask=(ok & (rows >= 0))[:, None] & (d[None, :] >= 0), other=0.0, cache_modifier='.cg').to(gl.float32)
            LS = LS + ls
            A = A + os * ls[:, None]
        return LS, A

    @_x3_gluon.jit
    def _x3__finish_v(A, LS, gt, s, bh, b, h, rows, d, dp, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq,
                      BL: gl.constexpr, L: gl.constexpr, HQ: gl.constexpr, G: gl.constexpr, S: gl.constexpr, GSZ: gl.constexpr, NG: gl.constexpr):
        if S == 1:
            _x3__epi(A, LS, vscale, gt, out_ptr, b, h, rows, dp, L, HQ, G)
        else:
            _x3__store_part(ws_o_ptr, ws_l_ptr, bh * S + s, A, LS, rows, d)
            _x3__fence_gpu()
            gl.barrier()
            gi = s // GSZ
            gfirst = gi * GSZ
            gcount = gl.minimum(S - gfirst, GSZ)
            arrived = gl.atomic_add(cnt_ptr + bh * (NG + 1) + gi, 1, sem='acq_rel', scope='gpu')
            if arrived == gcount - 1:
                gl.barrier()
                _x3__fence_gpu()
                gl.store(cnt_ptr + bh * (NG + 1) + gi, 0)
                LS2, A2 = _x3__merge_v(ws_o_ptr, ws_l_ptr, bh * S + gfirst, gfirst, gcount, rows, d, chunk, lts, seq, S, BL, GSZ)
                if NG == 1:
                    _x3__epi(A2, LS2, vscale, gt, out_ptr, b, h, rows, dp, L, HQ, G)
                else:
                    _x3__store_part(ws2_o_ptr, ws2_l_ptr, bh * NG + gi, A2, LS2, rows, d)
                    _x3__fence_gpu()
                    gl.barrier()
                    arr2 = gl.atomic_add(cnt_ptr + bh * (NG + 1) + NG, 1, sem='acq_rel', scope='gpu')
                    if arr2 == NG - 1:
                        gl.barrier()
                        _x3__fence_gpu()
                        gl.store(cnt_ptr + bh * (NG + 1) + NG, 0)
                        LS3, A3 = _x3__merge(ws2_o_ptr, ws2_l_ptr, bh * NG, NG, rows, d, BL, NG)
                        _x3__epi(A3, LS3, vscale, gt, out_ptr, b, h, rows, dp, L, HQ, G)

    @_x3_gluon.jit
    def _x3__finish(A, LS, gt, s, bh, b, h, rows, d, dp, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr,
                    BL: gl.constexpr, L: gl.constexpr, HQ: gl.constexpr, G: gl.constexpr, S: gl.constexpr, GSZ: gl.constexpr, NG: gl.constexpr):
        if S == 1:
            _x3__epi(A, LS, vscale, gt, out_ptr, b, h, rows, dp, L, HQ, G)
        else:
            _x3__store_part(ws_o_ptr, ws_l_ptr, bh * S + s, A, LS, rows, d)
            _x3__fence_gpu()
            gl.barrier()
            gi = s // GSZ
            gfirst = gi * GSZ
            gcount = gl.minimum(S - gfirst, GSZ)
            arrived = gl.atomic_add(cnt_ptr + bh * (NG + 1) + gi, 1, sem='acq_rel', scope='gpu')
            if arrived == gcount - 1:
                gl.barrier()
                _x3__fence_gpu()
                gl.store(cnt_ptr + bh * (NG + 1) + gi, 0)
                LS2, A2 = _x3__merge(ws_o_ptr, ws_l_ptr, bh * S + gfirst, gcount, rows, d, BL, GSZ)
                if NG == 1:
                    _x3__epi(A2, LS2, vscale, gt, out_ptr, b, h, rows, dp, L, HQ, G)
                else:
                    _x3__store_part(ws2_o_ptr, ws2_l_ptr, bh * NG + gi, A2, LS2, rows, d)
                    _x3__fence_gpu()
                    gl.barrier()
                    arr2 = gl.atomic_add(cnt_ptr + bh * (NG + 1) + NG, 1, sem='acq_rel', scope='gpu')
                    if arr2 == NG - 1:
                        gl.barrier()
                        _x3__fence_gpu()
                        gl.store(cnt_ptr + bh * (NG + 1) + NG, 0)
                        LS3, A3 = _x3__merge(ws2_o_ptr, ws2_l_ptr, bh * NG, NG, rows, d, BL, NG)
                        _x3__epi(A3, LS3, vscale, gt, out_ptr, b, h, rows, dp, L, HQ, G)

    @_x3_gluon.jit
    def _x3__ver(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul,
                 L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S: gl.constexpr,
                 GSZ: gl.constexpr, NG: gl.constexpr, LREF: gl.constexpr, STAGES: gl.constexpr, MMAV: gl.constexpr, LSUM: gl.constexpr, VBIT: gl.constexpr, ORD: gl.constexpr = 0):
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        KVW: gl.constexpr = HKV * 64
        NPAIR: gl.constexpr = HKV // 2
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        BLKV: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
        BLV: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
        if MMAV == 3:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
            MO8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
        else:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
            MO8: gl.constexpr = MO
        QOP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
        POP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MO, k_width=2)
        POP8: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MO8, k_width=2)
        SKV: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
        SV16: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)

        s = gl.program_id(0)
        bp = gl.program_id(1)
        b = bp // NPAIR
        h0 = 2 * (bp % NPAIR)

        k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, 128], SKV)
        v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, 128], SKV)
        v16a = gl.allocate_shared_memory(gl.bfloat16, [2, BN, 64], SV16)
        v16b = gl.allocate_shared_memory(gl.bfloat16, [2, BN, 64], SV16)
        SON: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=16, rank=2)
        if LSUM == 1:
            ones_s = gl.allocate_shared_memory(gl.bfloat16, [BN, 8], SON, gl.full([BN, 8], 1.0, gl.bfloat16, gl.BlockedLayout([1, 8], [32, 1], [4, 1], [1, 0])))
        else:
            ones_s = v16a

        seq = gl.load(seq_ptr + b)
        kscale = gl.load(ks_ptr)
        vscale = gl.load(vs_ptr)
        sc = qk_mul * kscale
        # vfx fix: balanced tile partition -> the LAST split always holds the final (possibly partial) tile when seq >= 1,
        # and a split is empty only when the request has fewer tiles than S.
        # vfx fix v3: the seed's chunking (chunk = ceil64(seq/S)), except that every split boundary is capped at the start of
        # the request's final tile -> the LAST split (new-token writer) always holds the final tile; identical to the old
        # chunking whenever (S-1)*chunk < seq (all scored shapes).
        chunk = gl.cdiv(gl.cdiv(seq, S), BN) * BN
        lts = (gl.maximum(seq - 1, 0) // BN) * BN
        c0 = gl.minimum(gl.minimum(s * chunk, lts), seq)
        c1 = gl.where(s == S - 1, seq, gl.minimum(gl.minimum((s + 1) * chunk, lts), seq))
        nt = gl.cdiv(c1 - c0, BN)

        rk = gl.arange(0, BN, layout=gl.SliceLayout(1, BLKV))
        ck = gl.arange(0, 128, layout=gl.SliceLayout(0, BLKV))
        ptb = pt_ptr + b * pt_stride
        for j in gl.static_range(STAGES - 1):
            tj = c0 + j * BN + rk
            pj = gl.load(ptb + tj // PAGE, mask=tj < c1, other=0)
            _x3__issue(k_ring, v_ring, j, kc_ptr, vc_ptr, pj, tj, c1, h0, rk, ck, KVW, PAGE)
        tn = c0 + (STAGES - 1) * BN + rk
        pn = gl.load(ptb + tn // PAGE, mask=tn < c1, other=0)

        # queries (both heads): rmsnorm -> E4M3 (the 5.47 factor and 1/8 live in qk_mul) -> wgmma A registers
        rq = gl.arange(0, 64, layout=gl.SliceLayout(1, BLQ))
        dq = gl.arange(0, 64, layout=gl.SliceLayout(0, BLQ))
        qoff = (b * L + rq // G).to(gl.int64)[:, None] * ROW + (h0 * G + rq % G)[:, None] * 64 + dq[None, :]
        q0 = gl.convert_layout(_x3__e4m3(_x3__rms(gl.load(qkv_ptr + qoff).to(gl.float32))), QOP)
        q1 = gl.convert_layout(_x3__e4m3(_x3__rms(gl.load(qkv_ptr + qoff + G * 64).to(gl.float32))), QOP)

        if MMAV == 3:
            a0 = _x3_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
            a1 = _x3_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
            if LSUM == 1:
                la0 = _x3_hop.warpgroup_mma_init(gl.zeros([64, 8], gl.float32, MO8))
                la1 = _x3_hop.warpgroup_mma_init(gl.zeros([64, 8], gl.float32, MO8))
            else:
                la0 = gl.zeros([64, 8], gl.float32, MO8)
                la1 = gl.zeros([64, 8], gl.float32, MO8)
        else:
            a0 = gl.zeros([64, 64], gl.float32, MO)
            a1 = gl.zeros([64, 64], gl.float32, MO)
            la0 = gl.zeros([64, 8], gl.float32, MO8)
            la1 = gl.zeros([64, 8], gl.float32, MO8)
        p0b = gl.zeros([64, 64], gl.bfloat16, POP)
        p1b = gl.zeros([64, 64], gl.bfloat16, POP)
        if LSUM == 2:
            l0 = _x3__lpart(gl.zeros([64, 64], gl.float32, MS))
            l1 = _x3__lpart(gl.zeros([64, 64], gl.float32, MS))
        else:
            l0 = gl.zeros([64], gl.float32, gl.SliceLayout(1, MS))
            l1 = gl.zeros([64], gl.float32, gl.SliceLayout(1, MS))
        nfull = (c1 - c0) // BN
        for i in range(nfull):
            a0, a1, la0, la1, p0b, p1b, l0, l1, pn, tn = _x3__step(i, q0, q1, k_ring, v_ring, v16a, v16b, ones_s, a0, a1, la0, la1, p0b, p1b, l0, l1, sc, c0, c1, pn, tn,
                                                                   kc_ptr, vc_ptr, ptb, h0, rk, ck, KVW, PAGE, STAGES, MS, MO, MO8, POP, POP8, BLV, LREF, 0, G, L, MMAV, LSUM, VBIT, ORD)
        if nfull < nt:
            a0, a1, la0, la1, p0b, p1b, l0, l1, pn, tn = _x3__step(nfull, q0, q1, k_ring, v_ring, v16a, v16b, ones_s, a0, a1, la0, la1, p0b, p1b, l0, l1, sc, c0, c1, pn, tn,
                                                                   kc_ptr, vc_ptr, ptb, h0, rk, ck, KVW, PAGE, STAGES, MS, MO, MO8, POP, POP8, BLV, LREF, 1, G, L, MMAV, LSUM, VBIT, ORD)
        _x3_hop.async_copy.wait_group(0)
        if s == S - 1:
            # the block's own L new tokens: rmsnorm/E4M3, single-writer cache store, one extra masked tile from smem
            gl.barrier()
            BL8: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
            r8 = gl.arange(0, L, layout=gl.SliceLayout(1, BL8))
            c8 = gl.arange(0, 128, layout=gl.SliceLayout(0, BL8))
            xo = (b * L + r8).to(gl.int64)[:, None] * ROW + h0 * 64 + c8[None, :]
            kx = gl.load(qkv_ptr + xo + HQ * 64).to(gl.float32)
            vx = gl.load(qkv_ptr + xo + (HQ * 64 + HKV * 64)).to(gl.float32)
            sq = kx * kx
            ss0 = gl.sum(gl.where(c8[None, :] < 64, sq, 0.0), axis=1)
            ss1 = gl.sum(gl.where(c8[None, :] >= 64, sq, 0.0), axis=1)
            r0 = gl.rsqrt(ss0 / 64.0 + 1e-05)
            r1 = gl.rsqrt(ss1 / 64.0 + 1e-05)
            kn = _x3__e4m3(kx * gl.where(c8[None, :] < 64, r0[:, None], r1[:, None]) / kscale)
            vn = _x3__e4m3(vx / vscale)
            cloc = gl.load(loc_ptr + b * L + r8).to(gl.int64)
            dst = cloc[:, None] * KVW + h0 * 64 + c8[None, :]
            gl.store(kc_ptr + dst, kn)
            gl.store(vc_ptr + dst, vn)
            k_ring.index(0).slice(0, L).store(kn)
            v_ring.index(0).slice(0, L).store(vn)
            _x3_hop.fence_async_shared()
            gl.barrier()
            a0, a1, la0, la1, p0b, p1b, l0, l1 = _x3__tile(q0, q1, k_ring.index(0), v_ring.index(0), v16a, v16b, nt % 2, ones_s, a0, a1, la0, la1, p0b, p1b, l0, l1, sc, 0, 0,
                                                           MS, MO, MO8, POP, POP8, BLV, LREF, 2, G, L, MMAV, LSUM, VBIT, ORD)
        if MMAV == 3:
            if LSUM == 1:
                a0, a1, la0, la1, p0b, p1b = _x3_hop.warpgroup_mma_wait(0, deps=[a0, a1, la0, la1, p0b, p1b])
            else:
                a0, a1, p0b, p1b = _x3_hop.warpgroup_mma_wait(0, deps=[a0, a1, p0b, p1b])
        if LSUM == 1:
            l0 = gl.convert_layout(gl.max(la0, axis=1), gl.SliceLayout(1, MS))
            l1 = gl.convert_layout(gl.max(la1, axis=1), gl.SliceLayout(1, MS))
        if LSUM == 2:
            l0 = gl.convert_layout(gl.sum(l0, axis=1), gl.SliceLayout(1, MS))
            l1 = gl.convert_layout(gl.sum(l1, axis=1), gl.SliceLayout(1, MS))

        A0 = gl.convert_layout(a0, BLQ)
        A1 = gl.convert_layout(a1, BLQ)
        L0 = gl.convert_layout(l0, gl.SliceLayout(1, BLQ))
        L1 = gl.convert_layout(l1, gl.SliceLayout(1, BLQ))
        # vfx fix: a split that attended nothing contributes exact zeros (never registers of an unissued wgmma)
        GOFF: gl.constexpr = HQ * 64 + 2 * HKV * 64
        if VBIT:
            dp = (dq & 60) | ((dq & 1) << 1) | ((dq >> 1) & 1)
        else:
            dp = dq
        goff = (b * L + rq // G).to(gl.int64)[:, None] * ROW + (h0 * G + rq % G)[:, None] * 64 + dp[None, :]
        gt0 = gl.load(qkv_ptr + goff + GOFF).to(gl.float32)
        _x3__finish_v(A0, L0, gt0, s, b * HKV + h0, b, h0, rq, dq, dp, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq, BLQ, L, HQ, G, S, GSZ, NG)
        gt1 = gl.load(qkv_ptr + goff + (GOFF + G * 64)).to(gl.float32)
        _x3__finish_v(A1, L1, gt1, s, b * HKV + h0 + 1, b, h0 + 1, rq, dq, dp, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq, BLQ, L, HQ, G, S, GSZ, NG)


    @_x3_gluon.jit
    def _x3__issue1(k_ring, v_ring, st, kc_ptr, vc_ptr, phys, t, c1, h, rk, ck, KVW: gl.constexpr, PAGE: gl.constexpr):
        tv = t < c1
        roff = (phys.to(gl.int64) * PAGE + t % PAGE) * KVW + h * 64
        off = roff[:, None] + ck[None, :]
        m = tv[:, None] & (ck[None, :] >= 0)
        _x3_hop.async_copy.async_load(k_ring.index(st), kc_ptr + off, mask=m)
        _x3_hop.async_copy.async_load(v_ring.index(st), vc_ptr + off, mask=m)
        _x3_hop.async_copy.commit_group()

    @_x3_gluon.jit
    def _x3__tile1(q0, kst, vst, v16a, vb, ones_s, a0, la0, p0b, l0, sc, t0, c1,
                   MS: gl.constexpr, MO: gl.constexpr, MO8: gl.constexpr, POP: gl.constexpr, POP8: gl.constexpr, BLV: gl.constexpr,
                   LREF: gl.constexpr, MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, MMAV: gl.constexpr, LSUM: gl.constexpr, VBIT: gl.constexpr):
        vd0 = v16a.index(vb)
        if MMAV == 3:
            zs = gl.zeros([64, 64], gl.float32, MS)
            s0 = _x3_hop.warpgroup_mma(q0, kst.permute((1, 0)), zs, use_acc=False, is_async=True)
            if LSUM == 1:
                a0, la0, p0b = _x3_hop.warpgroup_mma_wait(1, deps=[a0, la0, p0b])
            else:
                a0, p0b = _x3_hop.warpgroup_mma_wait(1, deps=[a0, p0b])
            vd0.store(_x3__v16(vst.load(BLV), VBIT))
            s0 = _x3_hop.warpgroup_mma_wait(0, deps=[s0])
        else:
            KOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MS, k_width=4)
            zs = gl.zeros([64, 64], gl.float32, MS)
            s0 = _x3_hop.mma_v2(q0, kst.permute((1, 0)).load(KOP), zs)
            vd0.store(_x3__v16(vst.load(BLV), VBIT))
        if MODE == 2:
            cols = gl.arange(0, 64, layout=gl.SliceLayout(0, MS))
            rows = gl.arange(0, 64, layout=gl.SliceLayout(1, MS))
            ok = (cols[None, :] <= (rows // G)[:, None]) & (cols[None, :] < L)
            p0 = gl.where(ok, _x3__ex2(s0 * sc - LREF), 0.0)
        elif MODE == 1:
            cols = gl.arange(0, 64, layout=gl.SliceLayout(0, MS))
            # vfx fix: select (not a -inf bias) so a non-finite score of a masked key can never reach P
            p0 = gl.where((t0 + cols < c1)[None, :], _x3__ex2(s0 * sc - LREF), 0.0)
        else:
            p0 = _x3__ex2(s0 * sc - LREF)
        if LSUM == 0:
            l0 = l0 + gl.sum(p0, axis=1)
        p0b = gl.convert_layout(p0.to(gl.bfloat16), POP)
        if MMAV == 3:
            _x3_hop.fence_async_shared()
            gl.barrier()
            a0 = _x3_hop.warpgroup_mma(p0b, vd0, a0, is_async=True)
            if LSUM == 1:
                la0 = _x3_hop.warpgroup_mma(gl.convert_layout(p0b, POP8), ones_s, la0, is_async=True)
        else:
            VOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MO, k_width=2)
            gl.barrier()
            a0 = _x3_hop.mma_v2(p0b, vd0.load(VOP), a0)
            if LSUM == 1:
                OOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MO8, k_width=2)
                la0 = _x3_hop.mma_v2(gl.convert_layout(p0b, POP8), ones_s.load(OOP), la0)
        return a0, la0, p0b, l0

    @_x3_gluon.jit
    def _x3__step1(i, q0, k_ring, v_ring, v16a, ones_s, a0, la0, p0b, l0, sc, c0, c1, pn, tn,
                   kc_ptr, vc_ptr, ptb, h, rk, ck, KVW: gl.constexpr, PAGE: gl.constexpr, STAGES: gl.constexpr,
                   MS: gl.constexpr, MO: gl.constexpr, MO8: gl.constexpr, POP: gl.constexpr, POP8: gl.constexpr, BLV: gl.constexpr,
                   LREF: gl.constexpr, MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, MMAV: gl.constexpr, LSUM: gl.constexpr, VBIT: gl.constexpr):
        _x3__issue1(k_ring, v_ring, (i + STAGES - 1) % STAGES, kc_ptr, vc_ptr, pn, tn, c1, h, rk, ck, KVW, PAGE)
        tn = tn + 64
        pn = gl.load(ptb + tn // PAGE, mask=tn < c1, other=0)
        _x3_hop.async_copy.wait_group(STAGES - 1)
        # vfx: each thread makes its completed cp.async bytes visible to the async proxy BEFORE the CTA barrier
        _x3_hop.fence_async_shared()
        gl.barrier()
        st = i % STAGES
        a0, la0, p0b, l0 = _x3__tile1(q0, k_ring.index(st), v_ring.index(st), v16a, i % 2, ones_s, a0, la0, p0b, l0,
                                      sc, c0 + i * 64, c1, MS, MO, MO8, POP, POP8, BLV, LREF, MODE, G, L, MMAV, LSUM, VBIT)
        return a0, la0, p0b, l0, pn, tn

    @_x3_gluon.jit
    def _x3__ver1(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul,
                  L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S: gl.constexpr,
                  GSZ: gl.constexpr, NG: gl.constexpr, LREF: gl.constexpr, STAGES: gl.constexpr, MMAV: gl.constexpr, LSUM: gl.constexpr, VBIT: gl.constexpr):
        """one KV head per CTA (64-B half rows; both heads of a request adjacent in the grid), grid (B*HKV, S)."""
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        KVW: gl.constexpr = HKV * 64
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        BLKV: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
        BLV: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
        if MMAV == 3:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
            MO8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
        else:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
            MO8: gl.constexpr = MO
        QOP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
        POP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MO, k_width=2)
        POP8: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MO8, k_width=2)
        SKV: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
        SV16: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
        SON: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=16, rank=2)

        bh = gl.program_id(0)
        s = gl.program_id(1)
        b = bh // HKV
        h = bh % HKV

        k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, 64], SKV)
        v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, 64], SKV)
        v16a = gl.allocate_shared_memory(gl.bfloat16, [2, BN, 64], SV16)
        if LSUM == 1:
            ones_s = gl.allocate_shared_memory(gl.bfloat16, [BN, 8], SON, gl.full([BN, 8], 1.0, gl.bfloat16, gl.BlockedLayout([1, 8], [32, 1], [4, 1], [1, 0])))
        else:
            ones_s = v16a

        seq = gl.load(seq_ptr + b)
        kscale = gl.load(ks_ptr)
        vscale = gl.load(vs_ptr)
        sc = qk_mul * kscale
        chunk = gl.cdiv(gl.cdiv(seq, S), BN) * BN
        c0 = gl.minimum(s * chunk, seq)
        c1 = gl.minimum(c0 + chunk, seq)
        nt = gl.cdiv(c1 - c0, BN)

        rk = gl.arange(0, BN, layout=gl.SliceLayout(1, BLKV))
        ck = gl.arange(0, 64, layout=gl.SliceLayout(0, BLKV))
        ptb = pt_ptr + b * pt_stride
        for j in gl.static_range(STAGES - 1):
            tj = c0 + j * BN + rk
            pj = gl.load(ptb + tj // PAGE, mask=tj < c1, other=0)
            _x3__issue1(k_ring, v_ring, j, kc_ptr, vc_ptr, pj, tj, c1, h, rk, ck, KVW, PAGE)
        tn = c0 + (STAGES - 1) * BN + rk
        pn = gl.load(ptb + tn // PAGE, mask=tn < c1, other=0)

        rq = gl.arange(0, 64, layout=gl.SliceLayout(1, BLQ))
        dq = gl.arange(0, 64, layout=gl.SliceLayout(0, BLQ))
        qoff = (b * L + rq // G).to(gl.int64)[:, None] * ROW + (h * G + rq % G)[:, None] * 64 + dq[None, :]
        q0 = gl.convert_layout(_x3__e4m3(_x3__rms(gl.load(qkv_ptr + qoff).to(gl.float32))), QOP)

        if MMAV == 3:
            a0 = _x3_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
            if LSUM == 1:
                la0 = _x3_hop.warpgroup_mma_init(gl.zeros([64, 8], gl.float32, MO8))
            else:
                la0 = gl.zeros([64, 8], gl.float32, MO8)
        else:
            a0 = gl.zeros([64, 64], gl.float32, MO)
            la0 = gl.zeros([64, 8], gl.float32, MO8)
        p0b = gl.zeros([64, 64], gl.bfloat16, POP)
        l0 = gl.zeros([64], gl.float32, gl.SliceLayout(1, MS))
        nfull = (c1 - c0) // BN
        for i in range(nfull):
            a0, la0, p0b, l0, pn, tn = _x3__step1(i, q0, k_ring, v_ring, v16a, ones_s, a0, la0, p0b, l0, sc, c0, c1, pn, tn,
                                                  kc_ptr, vc_ptr, ptb, h, rk, ck, KVW, PAGE, STAGES, MS, MO, MO8, POP, POP8, BLV, LREF, 0, G, L, MMAV, LSUM, VBIT)
        if nfull < nt:
            a0, la0, p0b, l0, pn, tn = _x3__step1(nfull, q0, k_ring, v_ring, v16a, ones_s, a0, la0, p0b, l0, sc, c0, c1, pn, tn,
                                                  kc_ptr, vc_ptr, ptb, h, rk, ck, KVW, PAGE, STAGES, MS, MO, MO8, POP, POP8, BLV, LREF, 1, G, L, MMAV, LSUM, VBIT)
        _x3_hop.async_copy.wait_group(0)
        if s == S - 1:
            gl.barrier()
            nm = (rk < L)[:, None] & (ck[None, :] >= 0)
            ntok = (b * L + rk).to(gl.int64)[:, None] * ROW
            kx = gl.load(qkv_ptr + ntok + (HQ * 64 + h * 64) + ck[None, :], mask=nm, other=0.0).to(gl.float32)
            vx = gl.load(qkv_ptr + ntok + (HQ * 64 + HKV * 64 + h * 64) + ck[None, :], mask=nm, other=0.0).to(gl.float32)
            kn = _x3__e4m3(_x3__rms(kx) / kscale)
            vn = _x3__e4m3(vx / vscale)
            cloc = gl.load(loc_ptr + b * L + rk, mask=rk < L, other=0).to(gl.int64)
            dst = cloc[:, None] * KVW + h * 64 + ck[None, :]
            gl.store(kc_ptr + dst, kn, mask=nm)
            gl.store(vc_ptr + dst, vn, mask=nm)
            k_ring.index(0).store(kn)
            v_ring.index(0).store(vn)
            _x3_hop.fence_async_shared()
            gl.barrier()
            a0, la0, p0b, l0 = _x3__tile1(q0, k_ring.index(0), v_ring.index(0), v16a, nt % 2, ones_s, a0, la0, p0b, l0, sc, 0, 0,
                                          MS, MO, MO8, POP, POP8, BLV, LREF, 2, G, L, MMAV, LSUM, VBIT)
        if MMAV == 3:
            if LSUM == 1:
                a0, la0, p0b = _x3_hop.warpgroup_mma_wait(0, deps=[a0, la0, p0b])
            else:
                a0, p0b = _x3_hop.warpgroup_mma_wait(0, deps=[a0, p0b])
        if LSUM == 1:
            l0 = gl.convert_layout(gl.max(la0, axis=1), gl.SliceLayout(1, MS))
        A0 = gl.convert_layout(a0, BLQ)
        L0 = gl.convert_layout(l0, gl.SliceLayout(1, BLQ))
        GOFF: gl.constexpr = HQ * 64 + 2 * HKV * 64
        if VBIT:
            dp = (dq & 60) | ((dq & 1) << 1) | ((dq >> 1) & 1)
        else:
            dp = dq
        goff = (b * L + rq // G).to(gl.int64)[:, None] * ROW + (h * G + rq % G)[:, None] * 64 + dp[None, :]
        gt0 = gl.load(qkv_ptr + goff + GOFF).to(gl.float32)
        _x3__finish(A0, L0, gt0, s, bh, b, h, rq, dq, dp, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, BLQ, L, HQ, G, S, GSZ, NG)


def _x3__cap():
    if 'cap' not in _X3_STATE:
        try:
            _X3_STATE['cap'] = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() and (not _c3__INTERP_MODE) else None
        except Exception:
            raise NotImplementedError  # trim: path outside the launch census
    return _X3_STATE['cap']


def _x3__owns(cfg, dev):
    if not (_X3_OK and _X3_CFG['enable']) or (dev.type != 'cuda' and not _X3_CFG.get('trace')) or _c3__INTERP_MODE:
        raise NotImplementedError  # trim: path outside the launch census
    if _x3__cap() != 9 and not (_X3_CFG['any_cap'] and (_x3__cap() or 0) >= 9):
        return False
    if cfg['window'] or cfg['q_len'] != 8 or cfg['head_dim'] != 64 or cfg['num_q_heads'] // cfg['num_kv_heads'] != 8:
        raise NotImplementedError  # trim: path outside the launch census
    if cfg['num_kv_heads'] % 2:
        raise NotImplementedError  # trim: path outside the launch census
    return cfg['batch'] * cfg['num_kv_heads'] >= _c3_W5['red_max_groups']


def _x3__params(cfg, max_pages, sms):
    B, hkv = cfg['batch'], cfg['num_kv_heads']
    units = B * hkv // 2 if _X3_CFG['mode'] == 'pair' else B * hkv
    max_kv = max_pages * cfg['page_size']
    S = max(1, min(_X3_CFG['cps'] * sms // units, triton.cdiv(max_kv, _X3_CFG['min_chunk'])))
    gsz = min(_X3_CFG['group'], S)
    ng = triton.cdiv(S, gsz)
    return units, S, gsz, ng


def _x3_kernel_fn(data):
    cfg = data['config']
    qkv = data['qkv']
    dev = qkv.device
    if not _x3__owns(cfg, dev):
        raise NotImplementedError  # trim: path outside the launch census
    B, L = cfg['batch'], cfg['q_len']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    pt = data['page_table']
    assert qkv.is_contiguous() and data['k_cache'].is_contiguous() and data['v_cache'].is_contiguous() and pt.is_contiguous()
    units, S, gsz, ng = _x3__params(cfg, pt.shape[1], _c3__w5_num_sms(dev))
    groups = B * hkv
    key = (str(dev), B, L, hq, hkv, S, ng)
    ws = _X3_WS.get(key)
    if ws is None:
        ws = (torch.empty((groups * S * 64 * 64,), dtype=torch.float32, device=dev), torch.empty((groups * S * 64,), dtype=torch.float32, device=dev),
              torch.empty((groups * ng * 64 * 64,), dtype=torch.float32, device=dev), torch.empty((groups * ng * 64,), dtype=torch.float32, device=dev),
              torch.zeros((groups * (ng + 1),), dtype=torch.int32, device=dev))
        _X3_WS[key] = ws
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg['qk_scale_factor'] * cfg['sm_scale'] * _c3_LOG2E
    if _X3_CFG['mode'] == 'bal':
        raise NotImplementedError  # trim: path outside the launch census
    kern, grid = (_x3__ver, (S, units)) if _X3_CFG['mode'] == 'pair' else (_x3__ver1, (units, S))
    try:
        _X3_LAST = _x3__launch(kern, grid, data, qkv, pt, out, ws, qk_mul, cfg, L, hq, hkv, S, gsz, ng)
    except Exception as e:  # compile problem on an unexpected stack: record, disable, fall back to the seed kernel
        raise NotImplementedError  # trim: path outside the launch census
    return out


def _x3__launch(kern, grid, data, qkv, pt, out, ws, qk_mul, cfg, L, hq, hkv, S, gsz, ng):
    return kern[grid](qkv, data['cache_loc'], data['seq_lens'], pt, data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], out,
                                    ws[0], ws[1], ws[2], ws[3], ws[4], pt.stride(0), qk_mul,
                                    L=L, HQ=hq, HKV=hkv, G=hq // hkv, PAGE=cfg['page_size'], S=S, GSZ=gsz, NG=ng, LREF=_X3_CFG['lref'],
                                    STAGES=_X3_CFG['stages'], MMAV=3 if _x3__cap() == 9 else 2, LSUM=_X3_CFG['lsum'], VBIT=_X3_CFG['vbit'], **({'ORD': _X3_CFG['ord']} if kern is _x3__ver else {}), num_warps=4, **({'maxnreg': _X3_CFG['maxnreg']} if _X3_CFG.get('maxnreg') else {}))


# ================= vfx graft: full verify B*Hkv>=8 on sm_90 -> w3 Gluon kernel (H200 luk: 0.914/0.849 of v8b) =================
_vfx_base_kernel_fn = kernel_fn
_VFX_X3_MIN_GROUPS = 32       # H200 vsr: faster at B16/B24/B32 tp8 (groups 32-64) and dp B8 (128); slower at groups 8-14
_VFX_X3_MIN_KV_PER_SPLIT = 4096  # H200 vsr: dp B2 ctx 20K (S=16, 1.25K keys/split) slower 1.18x -> keep the base there


# (integ6) groups 32 (fv16) -> lead-0008 BN128 path: H200 tld fv16 123.46/123.07 vs Gluon 129.66/129.34 us (judge wkp 123.2 vs ckq 123.9);
# fv32 (groups 64) stays Gluon 227.2/228.1 vs 240.7. groups 48 (B24, unscored) kept on Gluon (hhy: Gluon v1 166.1 vs lead-0006 181.1).
def _vfx_x3_route(cfg, max_pages, sms=132):
    if cfg["head_dim"] != 64 or cfg["num_kv_heads"] % 2 or cfg["num_q_heads"] // cfg["num_kv_heads"] != 8:
        raise NotImplementedError  # trim: path outside the launch census
    groups = cfg["batch"] * cfg["num_kv_heads"]
    if groups < _VFX_X3_MIN_GROUPS:
        return False
    units, S, gsz, ng = _x3__params(cfg, max_pages, sms)
    return max_pages * cfg["page_size"] // S >= _VFX_X3_MIN_KV_PER_SPLIT


# ================= lat7-w1 (_l71_): sliding decode/verify critical-path surgery =================
# SPEC (idea 802): the first tile's page-table entries are loaded from the shape-predicted window
#   seq_pred = page_table.shape[1] * page - L (the table is sized for the longest request) in the SAME DRAM trip as
#   seq_lens; after seq arrives the CTA checks that its exact chunk bounds equal the predicted ones (exact: same
#   indices -> same entries) and otherwise reloads the exact entries (today's chain). 3 dependent trips -> 2.
# CNTL: the combine counter lives in the l-sum line (wl, 128-B line: 16 l values + counter at word 16), which every
#   CTA's l red.add has already pulled into L2 before its fence completes -> the counter atomic is an L2 hit instead of
#   a cold DRAM fill on the critical path.
# WARM: each CTA issues one fire-and-forget red.add(+0.0) to one of its group's workspace lines before the seq load.
@triton.jit
def _l71_redz(p, HW: tl.constexpr = HW_CVT):
    """fire-and-forget red.add.f32 +0.0 (bit-exact no-op on the value; brings the line into L2). GPU only."""
    if HW:
        tl.inline_asm_elementwise("red.relaxed.gpu.global.add.f32 [$1], $2;\n\tmov.u32 $0, 0;", "=r,l,f",
                                  [p.to(tl.int64), tl.zeros(p.shape, tl.float32)], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _l71_lidx(r):
    # l value of row r in the CNTL layout: 16 values per 128-B line, word 16 of line 0 = counter
    return (r // 16) * 32 + r % 16


@triton.jit
def _l71_warm(wa_ptr, wl_ptr, grp, s, NS: tl.constexpr, R: tl.constexpr, LST: tl.constexpr, WARM: tl.constexpr,
               WNP: tl.constexpr):
    if WARM:
        NAL: tl.constexpr = R * 2           # 128-B lines of this group's [R, 64] fp32 accumulator
        NLL: tl.constexpr = LST // 32       # lines of its l block
        NL: tl.constexpr = NAL + NLL
        i = s + NS * tl.arange(0, WNP)
        ia = tl.minimum(i, NAL - 1)
        il = tl.minimum(tl.maximum(i - NAL, 0), NLL - 1)
        pa = wa_ptr + grp.to(tl.int64) * (R * 64) + ia * 32
        pl = wl_ptr + grp.to(tl.int64) * LST + il * 32
        _l71_redz(tl.where(i < NAL, pa, pl))


@triton.jit
def _l71_combine(acc, l, m, grp, s, gt, ob, vscale, wa_ptr, wl_ptr, cnt_ptr, r, d,
                 NS: tl.constexpr, R: tl.constexpr, MREF: tl.constexpr, CPAD: tl.constexpr, LF: tl.constexpr,
                 CNTL: tl.constexpr, LST: tl.constexpr, FSIG: tl.constexpr, VRED: tl.constexpr = False,
                 PDLC: tl.constexpr = False):
    """fp32 fixed-reference red.add combine (seed's s2 path, NCP=1) + self-resetting counter; last arriver: epilogue.
    (sp-combine) PDLC: only the fp32 red.adds; the epilogue runs in the PDL-chained _spc_epi kernel."""
    f = tl.exp2(tl.minimum(m - MREF, 100.0))
    rw = grp.to(tl.int64) * R + r
    if CNTL:
        lp = wl_ptr + grp.to(tl.int64) * LST + _l71_lidx(r)
        cp = (wl_ptr + grp.to(tl.int64) * LST + 16).to(tl.pointer_type(tl.int32))
    else:
        lp = wl_ptr + rw
        cp = cnt_ptr + grp * CPAD
    ap = wa_ptr + rw[:, None] * 64 + d[None, :]
    if VRED:  # red.global.add.v4.f32: a quarter of the L2 atomic ops
        _w2_red4(wa_ptr, rw, acc * f[:, None], R)
    else:
        tl.atomic_add(ap, acc * f[:, None], sem="relaxed", scope="gpu")
    tl.atomic_add(lp, l * f, sem="relaxed", scope="gpu")
    if not PDLC:
        _rel_sync()
        if LF:
            arrived = tl.atomic_add(cp, 1, sem="acquire", scope="gpu")
        else:
            arrived = tl.atomic_add(cp, 1, sem="acq_rel", scope="gpu")
        if arrived == NS - 1:
            if LF:
                tl.debug_barrier()
            else:
                _acq_sync()
            A = tl.load(ap, cache_modifier=".cg")
            LS = tl.load(lp, cache_modifier=".cg")
            tl.debug_barrier()  # every thread's reads done before any reset
            tl.store(ap, tl.zeros([R, 64], tl.float32))
            tl.store(lp, tl.zeros([R], tl.float32))
            tl.store(cp, 0)
            _w2_epi(A, LS, vscale, gt, ob, FSIG)


@triton.jit
def _l71_sd_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
                 wa_ptr, wl_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr, npt, nkv,
                 HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
                 S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr, MREF: tl.constexpr,
                 QF: tl.constexpr = False, CPAD: tl.constexpr = 1, LF: tl.constexpr = False,
                 SPEC: tl.constexpr = 0, CNTL: tl.constexpr = False, WARM: tl.constexpr = False, WNP: tl.constexpr = 1, VRED: tl.constexpr = False,
                 PDLC: tl.constexpr = False,
                 QH: tl.constexpr = False):
    if PDLC:
        _spc_trigger()
    s = tl.program_id(0)
    bp = tl.program_id(1)
    NS: tl.constexpr = S + NEWSEP
    NPAIR: tl.constexpr = HKV // 2
    R: tl.constexpr = 2 * G
    LST: tl.constexpr = 2 * R if CNTL else R
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    KVROW: tl.constexpr = HKV * 64
    CH: tl.constexpr = TN * NT
    b = bp // NPAIR
    h0 = 2 * (bp % NPAIR)
    d = tl.arange(0, 64)
    c = tl.arange(0, 128)
    r = tl.arange(0, R)
    hh = r // G
    nn = tl.arange(0, TN)
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    if NS > 1:
        _l71_warm(wa_ptr, wl_ptr, bp, s, NS, R, LST, WARM, WNP)
    if SPEC:  # (802) predicted window of the longest request: page-table entries leave with the seq load
        sp = npt * PAGE - 1
        if SPEC == 3:  # (diagnostic) same loads at the head of the row instead of the predicted window
            lop = 0
        else:
            lop = tl.maximum(sp - (WINDOW - 1), 0)
        c0p = tl.minimum(lop + s * CH, sp)
        c1p = tl.minimum(c0p + CH, sp)
        tp = c0p + nn
        if PAGE == 1:
            php = tl.load(pt_ptr + b * pt_stride + tp, mask=tp < c1p, other=0).to(tl.int64)
        else:
            php = tl.load(pt_ptr + b * pt_stride + tp // PAGE, mask=tp < c1p, other=0).to(tl.int64) * PAGE + tp % PAGE
        if NT > 1:
            tp2 = tp + TN
            if PAGE == 1:
                php2 = tl.load(pt_ptr + b * pt_stride + tp2, mask=tp2 < c1p, other=0).to(tl.int64)
            else:
                php2 = tl.load(pt_ptr + b * pt_stride + tp2 // PAGE, mask=tp2 < c1p, other=0).to(tl.int64) * PAGE + tp2 % PAGE
    if QF:
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
        gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
        gt = tl.load(gp)
        ivd = tl.load(inv_ptr + tl.arange(0, 32))
        tl.debug_barrier()
    seq = tl.load(seq_ptr + b)
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    if SPEC == 2:  # K/V of the predicted chunk too: issued after the seq load, before the check. Entries outside the
        # cache (e.g. -1 = unused, shorter request) are masked: no out-of-bounds access; on a match they are all valid
        smk = (tp < c1p) & (php >= 0) & (php < nkv)
        kvs = php[:, None] * KVROW + h0 * 64 + c[None, :]
        k_s = tl.load(kc_ptr + kvs, mask=smk[:, None], other=0.0)
        v_s = tl.load(vc_ptr + kvs, mask=smk[:, None], other=0.0)
    if NEWSEP:
        is_new = s == S
    else:
        is_new = s == S - 1
    c0 = tl.minimum(lo + s * CH, seq)
    c1 = tl.minimum(c0 + CH, seq)
    t = c0 + nn
    tm = t < c1
    t2 = t + TN
    tm2 = t2 < c1
    if SPEC:
        if (c0 == c0p) & (c1 == c1p):
            phys = php
            if NT > 1:
                phys_n = php2
        else:
            if PAGE == 1:
                phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
            else:
                phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
            if NT > 1:
                if PAGE == 1:
                    phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
                else:
                    phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    else:
        if PAGE == 1:
            phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
        else:
            phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
        if NT > 1:
            if PAGE == 1:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
            else:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    if QH:  # (svph) q prologue in the chain shadow (q/pos/table loaded at t = 0 by QF), before the K/V loads
        tl.static_assert(QF, "QH needs QF (qx / pos / ivd loaded at t = 0)")
        cs, sn = _cos_sin(pos.to(tl.float32) * ivd)  # [32]
        csr = tl.broadcast_to(cs[None, :], (R, 32))
        snr = tl.broadcast_to(sn[None, :], (R, 32))
        qn = _w2_norm_rope(qx, csr, snr, R)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]  # [R, 2, 1]
        q8 = _to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
        qT = tl.trans(q8)
    if SPEC == 2:
        if (c0 == c0p) & (c1 == c1p):
            k_c = k_s
            v_c = v_s
        else:
            kvo = phys[:, None] * KVROW + h0 * 64 + c[None, :]
            k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
            v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
    else:
        kvo = phys[:, None] * KVROW + h0 * 64 + c[None, :]
        k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
        v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
    if not QF:
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
        gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
        gt = tl.load(gp)
    qk_scale = qk_mul * kscale
    if not QH:
        if QF:
            cs, sn = _cos_sin(pos.to(tl.float32) * ivd)
        else:
            cs, sn = _cos_sin(pos.to(tl.float32) * tl.load(inv_ptr + tl.arange(0, 32)))
        csr = tl.broadcast_to(cs[None, :], (R, 32))
        snr = tl.broadcast_to(sn[None, :], (R, 32))
        qn = _w2_norm_rope(qx, csr, snr, R)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]  # [R, 2, 1]
        q8 = _to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
        qT = tl.trans(q8)
    m = tl.full([R], -1e30, tl.float32)
    l = tl.zeros([R], tl.float32)
    accT = tl.zeros([128, R], tl.float32)
    if is_new:
        h2 = tl.arange(0, 2)
        kp = rowb + HQ * 64 + h0 * 64 + h2[:, None] * 64 + d[None, :]
        kx = tl.load(kp).to(tl.float32)
        vx = tl.load(kp + HKV * 64).to(tl.float32)
        loc = tl.load(loc_ptr + b).to(tl.int64)
        kn = _to_e4m3(_w2_norm_rope(kx, tl.broadcast_to(cs[None, :], (2, 32)), tl.broadcast_to(sn[None, :], (2, 32)), 2) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = loc * KVROW + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 128))
        m = tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale
        l = tl.full([R], 1.0, tl.float32)
        accT = tl.reshape(vn.to(tl.float32), (128, 1)) + tl.zeros([128, R], tl.float32)
    if c0 < c1:
        for it in tl.static_range(NT):
            k = k_c
            v = v_c
            tcur = c0 + it * TN + nn
            if it + 1 < NT:
                tmn = (tcur + TN) < c1
                kvo = phys_n[:, None] * KVROW + h0 * 64 + c[None, :]
                k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
                v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
                if it + 2 < NT:
                    t3 = tcur + 2 * TN
                    tm3 = t3 < c1
                    if PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
            sT = tl.dot(k, qT) * qk_scale  # [TN, R] fp32 scores
            sT = tl.where((tcur < c1)[:, None], sT, float("-inf"))
            m_new = tl.maximum(m, tl.max(sT, 0))
            alpha = tl.exp2(m - m_new)
            p = tl.exp2(sT - m_new[None, :])
            l = l * alpha + tl.sum(p, 0)  # fp32 row sums from unrounded P
            accT = accT * alpha[None, :] + tl.dot(tl.trans(v.to(tl.float16)), p.to(tl.float16))
            m = m_new
    acc = tl.trans(accT)
    o = tl.sum(tl.where(sel, tl.reshape(acc, (R, 2, 64)), 0.0), axis=1)  # [R, 64]
    ob = out_ptr + b.to(tl.int64) * (HQ * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
    if NS == 1:
        _w2_epi(o, l, vscale, gt, ob)
    else:
        _l71_combine(o, l, m, bp, s, gt, ob, vscale, wa_ptr, wl_ptr, cnt_ptr, r, d, NS, R, MREF, CPAD, LF, CNTL, LST, False, VRED, PDLC)


@triton.jit
def _l71_sv_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
                 wa_ptr, wl_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr, npt, nkv,
                 L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
                 WINDOW: tl.constexpr, S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr,
                 MREF: tl.constexpr, NRH: tl.constexpr = 1, ENEW: tl.constexpr = False, CSX: tl.constexpr = False,
                 FSIG: tl.constexpr = False, QF: tl.constexpr = 0, GH: tl.constexpr = False, CPAD: tl.constexpr = 1,
                 LF: tl.constexpr = False, SPEC: tl.constexpr = 0, CNTL: tl.constexpr = False,
                 WARM: tl.constexpr = False, WNP: tl.constexpr = 1, VRED: tl.constexpr = False,
                 PDLC: tl.constexpr = False,
                 QH: tl.constexpr = False):
    if PDLC:
        _spc_trigger()
    if GH:
        p0 = tl.program_id(0)
        s = p0 // HKV
        bh = tl.program_id(1) * HKV + p0 % HKV
    else:
        s = tl.program_id(0)
        bh = tl.program_id(1)
    NS: tl.constexpr = S + NEWSEP
    R: tl.constexpr = G * L // NRH
    LST: tl.constexpr = 2 * R if CNTL else R
    LL: tl.constexpr = L // NRH
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    KVROW: tl.constexpr = HKV * 64
    CH: tl.constexpr = TN * NT
    NB: tl.constexpr = 16
    bhh = bh // NRH
    rh = bh % NRH
    b = bhh // HKV
    h = bhh % HKV
    d = tl.arange(0, 64)
    r = tl.arange(0, R)
    nn = tl.arange(0, TN)
    lj = rh * LL + r // G
    qh = h * G + r % G
    tok = (b * L + lj).to(tl.int64)
    qp = qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]
    gp = qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]
    if NEWSEP:
        is_new = s == S
    else:
        is_new = s == S - 1
    if NS > 1:
        _l71_warm(wa_ptr, wl_ptr, bh, s, NS, R, LST, WARM, WNP)
    if SPEC:  # (802) predicted window of the longest request: page-table entries leave with the seq load
        sp = npt * PAGE - L
        if SPEC == 3:  # (diagnostic) same loads at the head of the row instead of the predicted window
            lop = 0
        else:
            lop = tl.maximum(sp - (WINDOW - 1), 0)
        c0p = tl.minimum(lop + s * CH, sp)
        c1p = tl.minimum(c0p + CH, sp)
        tp = c0p + nn
        if PAGE == 1:
            php = tl.load(pt_ptr + b * pt_stride + tp, mask=tp < c1p, other=0).to(tl.int64)
        else:
            php = tl.load(pt_ptr + b * pt_stride + tp // PAGE, mask=tp < c1p, other=0).to(tl.int64) * PAGE + tp % PAGE
        if NT > 1:
            tp2 = tp + TN
            if PAGE == 1:
                php2 = tl.load(pt_ptr + b * pt_stride + tp2, mask=tp2 < c1p, other=0).to(tl.int64)
            else:
                php2 = tl.load(pt_ptr + b * pt_stride + tp2 // PAGE, mask=tp2 < c1p, other=0).to(tl.int64) * PAGE + tp2 % PAGE
    if QF:
        if ENEW and (QF & 4):
            cie = tl.arange(0, NB)
            cve = (cie < L) & is_new
            ctoke = (b * L + cie).to(tl.int64)
            kbe = qkv_ptr + ctoke[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
            kx = tl.load(kbe, mask=cve[:, None], other=0.0).to(tl.float32)
            vx = tl.load(kbe + HKV * 64, mask=cve[:, None], other=0.0).to(tl.float32)
            cpos = tl.load(pos_ptr + b * L + cie, mask=cve, other=0)
            cloc = tl.load(loc_ptr + b * L + cie, mask=cve, other=0).to(tl.int64)
        if QF & 1:
            qx = tl.load(qp).to(tl.float32)
            posl = tl.load(pos_ptr + b * L + rh * LL + tl.arange(0, LL))
            kscale = tl.load(ks_ptr)
            vscale = tl.load(vs_ptr)
        if QF & 2:
            gt = tl.load(gp)
        tl.debug_barrier()
    seq = tl.load(seq_ptr + b)
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    if SPEC == 2:  # K/V of the predicted chunk too: issued after the seq load, before the check. Entries outside the
        # cache (e.g. -1 = unused, shorter request) are masked: no out-of-bounds access; on a match they are all valid
        smk = (tp < c1p) & (php >= 0) & (php < nkv)
        kvs = php[:, None] * KVROW + h * 64 + d[None, :]
        k_s = tl.load(kc_ptr + kvs, mask=smk[:, None], other=0.0)
        v_s = tl.load(vc_ptr + kvs, mask=smk[:, None], other=0.0)
    rstart = tl.maximum(seq + lj - (WINDOW - 1), 0)
    c0 = tl.minimum(lo + s * CH, seq)
    c1 = tl.minimum(c0 + CH, seq)
    t = c0 + nn
    tm = t < c1
    t2 = t + TN
    tm2 = t2 < c1
    if SPEC:
        if (c0 == c0p) & (c1 == c1p):
            phys = php
            if NT > 1:
                phys_n = php2
        else:
            if PAGE == 1:
                phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
            else:
                phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
            if NT > 1:
                if PAGE == 1:
                    phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
                else:
                    phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    else:
        if PAGE == 1:
            phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
        else:
            phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
        if NT > 1:
            if PAGE == 1:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
            else:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    if QH:  # (svph) q prologue in the chain shadow (q/positions loaded at t = 0 by QF & 1), before the K/V block
        tl.static_assert((QF & 1) == 1, "QH needs QF & 1 (qx / posl loaded at t = 0)")
        d2h = tl.arange(0, 32)
        ct, st = _cos_sin(posl.to(tl.float32)[:, None] * tl.load(inv_ptr + d2h)[None, :])  # [LL, 32]
        cq = tl.reshape(tl.broadcast_to(ct[:, None, :], (LL, G, 32)), (R, 32))
        sq = tl.reshape(tl.broadcast_to(st[:, None, :], (LL, G, 32)), (R, 32))
        q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, R))
    if SPEC == 2:
        if (c0 == c0p) & (c1 == c1p):
            k_c = k_s
            v_c = v_s
        else:
            kvo = phys[:, None] * KVROW + h * 64 + d[None, :]
            k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
            v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
    else:
        kvo = phys[:, None] * KVROW + h * 64 + d[None, :]
        k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
        v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
    if ENEW and not (QF & 4):
        cie = tl.arange(0, NB)
        cve = (cie < L) & is_new
        ctoke = (b * L + cie).to(tl.int64)
        kbe = qkv_ptr + ctoke[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
        kx = tl.load(kbe, mask=cve[:, None], other=0.0).to(tl.float32)
        vx = tl.load(kbe + HKV * 64, mask=cve[:, None], other=0.0).to(tl.float32)
        cpos = tl.load(pos_ptr + b * L + cie, mask=cve, other=0)
        cloc = tl.load(loc_ptr + b * L + cie, mask=cve, other=0).to(tl.int64)
    if not (QF & 1):
        qx = tl.load(qp).to(tl.float32)
        posl = tl.load(pos_ptr + b * L + rh * LL + tl.arange(0, LL))
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    if not (QF & 2):
        gt = tl.load(gp)
    d2 = tl.arange(0, 32)
    if not QH:
        if CSX:
            i1 = tl.arange(0, LL * 32)
            pe = tl.load(pos_ptr + b * L + rh * LL + i1 // 32)
            cx1, sx1 = _cos_sin(pe.to(tl.float32) * tl.load(inv_ptr + i1 % 32))
            ct = tl.reshape(_w2_opaque(cx1), (LL, 32))
            st = tl.reshape(_w2_opaque(sx1), (LL, 32))
        else:
            ct, st = _cos_sin(posl.to(tl.float32)[:, None] * tl.load(inv_ptr + d2)[None, :])  # [LL, 32]
        cq = tl.reshape(tl.broadcast_to(ct[:, None, :], (LL, G, 32)), (R, 32))
        sq = tl.reshape(tl.broadcast_to(st[:, None, :], (LL, G, 32)), (R, 32))
        q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, R))
    m = tl.full([R], -1e30, tl.float32)
    l = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, 64], tl.float32)
    if is_new:
        ci = tl.arange(0, NB)
        cv = ci < L
        if not ENEW:
            ctok = (b * L + ci).to(tl.int64)
            kb = qkv_ptr + ctok[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
            kx = tl.load(kb, mask=cv[:, None], other=0.0).to(tl.float32)
            vx = tl.load(kb + HKV * 64, mask=cv[:, None], other=0.0).to(tl.float32)
            cpos = tl.load(pos_ptr + b * L + ci, mask=cv, other=0)
            cloc = tl.load(loc_ptr + b * L + ci, mask=cv, other=0).to(tl.int64)
        cn, sn_ = _cos_sin(cpos.to(tl.float32)[:, None] * tl.load(inv_ptr + d2)[None, :])  # [NB, 32]
        kn = _to_e4m3(_w2_norm_rope(kx, cn, sn_, NB) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = cloc[:, None] * KVROW + h * 64 + d[None, :]
        smask = cv[:, None] & (rh == 0)  # one writer per new row
        tl.store(kc_ptr + dst, kn, mask=smask)
        tl.store(vc_ptr + dst, vn, mask=smask)
        sc = tl.dot(q8, tl.trans(kn)) * qk_scale  # fp32 scores
        sc = tl.where(cv[None, :] & (ci[None, :] <= lj[:, None]), sc, float("-inf"))
        m = tl.maximum(m, tl.max(sc, 1))
        p = tl.exp2(sc - m[:, None])
        l = tl.sum(p, 1)
        acc = tl.dot(p.to(tl.float16), vn.to(tl.float16))
    if c0 < c1:
        for it in tl.static_range(NT):
            tcur = c0 + it * TN + nn
            k = k_c
            v = v_c
            if it + 1 < NT:
                tmn = (tcur + TN) < c1
                kvo = phys_n[:, None] * KVROW + h * 64 + d[None, :]
                k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
                v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
                if it + 2 < NT:
                    t3 = tcur + 2 * TN
                    tm3 = t3 < c1
                    if PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
            sc = tl.dot(q8, tl.trans(k)) * qk_scale  # fp32 scores
            sc = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), sc, float("-inf"))
            m_new = tl.maximum(m, tl.max(sc, 1))
            alpha = tl.exp2(m - m_new)
            p = tl.exp2(sc - m_new[:, None])
            l = l * alpha + tl.sum(p, 1)  # fp32 row sums from unrounded P
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
            m = m_new
    ob = out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :]
    if NS == 1:
        _w2_epi(acc, l, vscale, gt, ob, FSIG)
    else:
        _l71_combine(acc, l, m, bh, s, gt, ob, vscale, wa_ptr, wl_ptr, cnt_ptr, r, d, NS, R, MREF, CPAD, LF, CNTL, LST, FSIG, VRED, PDLC)


# plan overlays on the seed's _s2_ choice (keyed by batch; only listed batches are owned)
_L71_SD = {1: dict(spec=1, cntl=0)}                       # B200 cfc/wgq: sd1 -0.8..-0.9 us
_L71_SV = {1: dict(spec=2, cntl=1)}  # (lat7 integ) sv16/sv32: SPEC=1 lives in _s2_sv_attn (plan key spec) with lat7-w3's l73 tiles  # wgq: sv1 -0.5, sv16 -1.1, sv32 -0.7
_L71_ALL = False  # testing: own every sliding shape the _s2_ path owns
_L71_WS = {}


def _l71_owns(cfg):
    if not _s2_owns(cfg):
        return False
    tab = _L71_SD if cfg["q_len"] == 1 else _L71_SV
    return _L71_ALL or cfg["batch"] in tab


def _l71_ws(key, nacc, nl, ncnt, dev):
    ws = _L71_WS.get(key)
    if ws is None:  # zeroed once; re-zeroed by the last arriver of every call
        ws = (torch.zeros((nacc,), dtype=torch.float32, device=dev), torch.zeros((nl,), dtype=torch.float32, device=dev),
              torch.zeros((max(1, ncnt),), dtype=torch.int32, device=dev))
        _L71_WS[key] = ws
    return ws


def _l71_plan(kind, data):
    B = data["config"]["batch"]
    pl = dict(_s2_auto(kind, data))
    tab = _L71_SD if kind == "sd" else _L71_SV
    pl.update(tab.get(B, tab.get(-1, {})))
    return pl


def _l71_sd_args(data, pl):
    cfg = data["config"]
    B = cfg["batch"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    TN, NT = pl["tn"], pl["nt"]
    window = cfg["window"]
    max_kv = min(window - 1, pt.shape[1] * cfg["page_size"])
    S = max(1, triton.cdiv(max_kv, TN * NT))
    NS = S + pl["newsep"]
    R = 2 * G
    ngrp = B * (hkv // 2)
    CPAD = int(pl.get("cpad", 1))
    CNTL = bool(pl.get("cntl", 0)) and R % 16 == 0
    LST = 2 * R if CNTL else R
    key = ("sd", str(dev), B, hkv, R, NS, CPAD, CNTL)
    ws = _l71_ws(key, ngrp * R * 64, ngrp * LST, 0 if CNTL else ngrp * CPAD, dev)
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq_table(cfg["rope_theta"], dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    args = (qkv, data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws[0], ws[1], ws[2], pt.stride(0), qk_mul, inv, pt.shape[1],
            data["k_cache"].shape[0] * cfg["page_size"])
    kw = dict(HQ=hq, HKV=hkv, G=G, PAGE=cfg["page_size"], WINDOW=window, S=S, NEWSEP=pl["newsep"], TN=TN, NT=NT,
              MREF=24.0, QF=bool(pl.get("qf", 0)), CPAD=CPAD, LF=bool(pl.get("lf", 0)),
              SPEC=int(pl.get("spec", 0)), CNTL=CNTL, WARM=bool(pl.get("warm", 0)) and CNTL,
              WNP=triton.next_power_of_2(triton.cdiv(2 * R + LST // 32, NS)),
              **({"QH": True} if (pl.get("qh", 0) and (pl.get("qf", 0) or int(pl.get("qfm", 0)) & 1)) else {}),  # (svph) only when set AND q loads at t = 0
              VRED=bool(pl.get("vred", 0)) and R * 16 >= 32 * pl["warps"],
              num_warps=pl["warps"], num_stages=1,
              **({"maxnreg": pl["maxnreg"]} if pl.get("maxnreg") and not _INTERP_MODE else {}))
    return (NS, ngrp), args, kw, out


def _l71_sv_args(data, pl):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    TN, NT = pl["tn"], pl["nt"]
    window = cfg["window"]
    max_kv = min(window - 1, pt.shape[1] * cfg["page_size"])
    S = max(1, triton.cdiv(max_kv, TN * NT))
    NS = S + pl["newsep"]
    NRH = pl.get("nrh", 1)
    R = G * L // NRH
    CPAD = int(pl.get("cpad", 1))
    GH = bool(pl.get("gh", 0)) and NRH == 1
    CNTL = bool(pl.get("cntl", 0)) and R % 16 == 0
    LST = 2 * R if CNTL else R
    ngrp = B * hkv * NRH
    key = ("sv", str(dev), B, hkv, R, NS, CPAD, CNTL, NRH)
    ws = _l71_ws(key, ngrp * R * 64, ngrp * LST, 0 if CNTL else ngrp * CPAD, dev)
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq_table(cfg["rope_theta"], dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    args = (qkv, data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws[0], ws[1], ws[2], pt.stride(0), qk_mul, inv, pt.shape[1],
            data["k_cache"].shape[0] * cfg["page_size"])
    kw = dict(L=L, HQ=hq, HKV=hkv, G=G, PAGE=cfg["page_size"], WINDOW=window, S=S, NEWSEP=pl["newsep"], TN=TN, NT=NT,
              MREF=24.0, NRH=NRH, ENEW=bool(pl.get("enew", 0)), CSX=bool(pl.get("csx", 0)), FSIG=bool(pl.get("fsig", 0)),
              QF=int(pl.get("qfm", 7 if pl.get("qf", 0) else 0)), GH=GH, CPAD=CPAD, LF=bool(pl.get("lf", 0)),
              SPEC=int(pl.get("spec", 0)), CNTL=CNTL, WARM=bool(pl.get("warm", 0)) and CNTL,
              WNP=triton.next_power_of_2(triton.cdiv(2 * R + LST // 32, NS)),
              **({"QH": True} if (pl.get("qh", 0) and (pl.get("qf", 0) or int(pl.get("qfm", 0)) & 1)) else {}),  # (svph) only when set AND q loads at t = 0
              VRED=bool(pl.get("vred", 0)) and R * 16 >= 32 * pl["warps"],
              num_warps=pl["warps"], num_stages=1,
              **({"maxnreg": pl["maxnreg"]} if pl.get("maxnreg") and not _INTERP_MODE else {}))
    if GH:
        raise NotImplementedError  # trim: path outside the launch census
    return (NS, ngrp), args, kw, out


_L71_ON = True  # (integ7) lat7 m2 B1 sliding block (sd1/sv1)


# ================= sp-combine (_spc_): split combine -> PDL-chained epilogue kernel (B1 sliding) =================
# Kernel 1 (_l71_sd_attn / _l71_sv_attn with PDLC=1) triggers griddepcontrol.launch_dependents at entry and ends after
# its fp32 red.adds (no fence, no counter, no last arriver). Kernel 2 (_spc_epi, launch_pdl=True: programmatic stream
# serialization -> programmatic graph edge under capture) loads gate / v_scale before griddepcontrol.wait (independent
# of kernel 1), then reads the fp32 (acc, l) accumulators (.cg), re-zeroes them (graph-replay safe: the next replay's
# kernel 1 is fully stream-ordered after this kernel) and runs rmsnorm(a) * sigmoid(gate) -> BF16. Same fp32 math.
@triton.jit
def _spc_trigger(HW: tl.constexpr = HW_CVT):
    if HW:
        tl.inline_asm_elementwise("griddepcontrol.launch_dependents;\n\tmov.u32 $0, 0;", "=r", [], dtype=tl.int32,
                                  is_pure=False, pack=1)


@triton.jit
def _spc_wait(HW: tl.constexpr = HW_CVT):
    if HW:
        tl.inline_asm_elementwise("griddepcontrol.wait;\n\tmov.u32 $0, 0;", "=r", [], dtype=tl.int32,
                                  is_pure=False, pack=1)


@triton.jit
def _spc_epi(qkv_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr,
             KIND: tl.constexpr, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
             NRH: tl.constexpr, R: tl.constexpr, LST: tl.constexpr, CNTL: tl.constexpr, FSIG: tl.constexpr,
             VSC: tl.constexpr = 1.0, RR: tl.constexpr = 0, NC: tl.constexpr = 1, NCA: tl.constexpr = 0, NCL: tl.constexpr = 0):
    grp = tl.program_id(0)
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    RB: tl.constexpr = R if RR == 0 else RR  # rows of this CTA (row slice program_id(1))
    r = tl.program_id(1) * RB + tl.arange(0, RB)
    d = tl.arange(0, 64)
    if KIND == 0:  # sliding decode: group = (b, kv-head pair), rows = 2 heads x G q heads
        NPAIR: tl.constexpr = HKV // 2
        b = grp // NPAIR
        qh = 2 * (grp % NPAIR) * G + r
        tok = (b + 0 * r).to(tl.int64)
    else:  # sliding verify: group = (b, kv head, row half), rows = LL tokens x G q heads
        LL: tl.constexpr = L // NRH
        bhh = grp // NRH
        rh = grp % NRH
        b = bhh // HKV
        h = bhh % HKV
        qh = h * G + r % G
        tok = (b * L + rh * LL + r // G).to(tl.int64)
    gt = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :])
    vscale = tl.load(vs_ptr) * VSC  # (L73D 2: V entered P.V as V * 2^-8)
    ob = out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :]
    ap = wa_ptr + (grp.to(tl.int64) * R + r)[:, None] * 64 + d[None, :]
    if CNTL:
        lp = wl_ptr + grp.to(tl.int64) * LST + _l71_lidx(r)
    else:
        lp = wl_ptr + grp.to(tl.int64) * R + r
    _spc_wait()
    A = tl.load(ap, cache_modifier=".cg")
    LS = tl.load(lp, cache_modifier=".cg")
    if NC > 1:  # (b1chain nc) sum the partial copies (copy stride NCA / NCL elements)
        for c in tl.static_range(1, NC):
            A += tl.load(ap + c * NCA, cache_modifier=".cg")
            LS += tl.load(lp + c * NCL, cache_modifier=".cg")
    tl.debug_barrier()  # every thread's reads done before any reset
    tl.store(ap, tl.zeros([RB, 64], tl.float32))
    tl.store(lp, tl.zeros([RB], tl.float32))
    if NC > 1:
        for c in tl.static_range(1, NC):
            tl.store(ap + c * NCA, tl.zeros([RB, 64], tl.float32))
            tl.store(lp + c * NCL, tl.zeros([RB], tl.float32))
    _w2_epi(A, LS, vscale, gt, ob, FSIG)


def _spc_rr(R):
    rr = min(int(_SPC_EPI_RR or R), R)
    return rr if R % rr == 0 else R


_SPC_EPI_RR = 8  # rows per _spc_epi CTA (B200 oka: fd1 rr8 -0.33/-0.38 vs rr0 +0.22/-0.22; sv1 / sd16 / sd32 RR-neutral)
_SPC_SD = ()     # sliding decode batches routed to the PDL two-node chain (B200 kfg/lrt: sd1 +0.5..+0.7 us -> off)
_SPC_SV2 = (16, 32)  # sliding verify batches on the _s2_sv_attn red.add path
_SPC_SV2_RR = 16
_SPC_SD2 = (16, 32)  # sliding decode batches on the _s2_sd_attn (16) / _s8c_sd_attn (32) red.add path (B200 qhk: sd16 -0.39/-0.56, sd32 -0.59/-0.56 us)
_SPC_FDL = (16,)  # full decode batches switched from the tree combine to red.add + PDL epilogue (B200 rfp: fd16 -1.1/-2.0 us; fd32 +1.2/-0.7 = noise -> off)
_SPC_FD = ()     # full decode B1 (_s4_fdx COMBINE==1 red.add class; H200 R1: fd1 -0.04/+0.14 us = neutral -> off)
_SPC_WARPS = 4
_SPC_PDL = True  # False: plain stream-ordered second node (A/B only)


def _spc_launch(kind, data):
    cfg = data["config"]
    if kind == "sd":
        raise NotImplementedError  # trim: path outside the launch census
    else:
        grid, args, kw, out = _l71_sv_args(data, _l71_plan("sv", data))
    NS, ngrp = grid if not kw.get("GH") else (grid[0] // cfg["num_kv_heads"], grid[1] * cfg["num_kv_heads"])
    if NS == 1 or kw.get("GH"):  # single split: kernel 1 does its own epilogue (no chain)
        raise NotImplementedError  # trim: path outside the launch census
    kw = dict(kw, PDLC=True, WARM=False)
    (_l71_sd_attn if kind == "sd" else _l71_sv_attn)[grid](*args, **kw)
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    if kind == "sd":
        raise NotImplementedError  # trim: path outside the launch census
    else:
        L, NRH = cfg["q_len"], kw["NRH"]
        R = G * L // NRH
    CNTL = kw["CNTL"]
    LST = 2 * R if CNTL else R
    pdl = {} if (_INTERP_MODE or not _SPC_PDL) else dict(launch_pdl=True)
    _spc_epi[(ngrp, R // _spc_rr(R))](data["qkv"], data["v_scale"], out, args[10], args[11], RR=_spc_rr(R),
                      KIND=0 if kind == "sd" else 1, L=L, HQ=hq, HKV=hkv, G=G, NRH=NRH, R=R, LST=LST, CNTL=CNTL,
                      FSIG=bool(kw.get("FSIG", False)), num_warps=_SPC_WARPS, num_stages=1, **pdl)
    return out


def _l71_kernel_fn(data):
    if data["config"]["q_len"] == 1:
        if data["config"]["batch"] in _SPC_SD:
            raise NotImplementedError  # trim: path outside the launch census
        grid, args, kw, out = _l71_sd_args(data, _l71_plan("sd", data))
        _l71_sd_attn[grid](*args, **kw)
    else:
        if data["config"]["batch"] in _SPC_SV:
            return _spc_launch("sv", data)
    return out


# (d2f6 integ-0005v) full verify with B*Hkv in [lo, hi) (tp8: B4..B23, i.e. fv16 = 32 groups) -> d2f6 `_w1_ver` FIX + EMU
# (fp32 QK scores, fp32 exponent argument, bf16 P operand only, fp32 row sums / partial slots) instead of Gluon x3 /
# _c3__w5_. Config-only dispatch. H200 (integ6 HYBRID.md tld): Gluon fv16 129.7 vs _w1_ 123.5 us; B200: FIX+EMU -10 % vs _w1_.
_D2F6_W1V_GROUPS = None  # (integ7) set by the H200 bench decision; integ-0005v used (8, 48)


def _d2f6_w1v_route(cfg):
    g = cfg["batch"] * cfg["num_kv_heads"]
    return (_D2F6_W1V_GROUPS is not None and cfg["q_len"] > 1 and not cfg["window"] and _w1_owns(cfg)
            and _D2F6_W1V_GROUPS[0] <= g < _D2F6_W1V_GROUPS[1])


def kernel_fn(data):
    cfg = data["config"]
    if _L8_ON and _l8_owns(cfg, data):
        return _l8_kernel_fn(data)  # fv8b: guarded Gluon full verify (page-id cp.async ring, paired finish)
    if _L71_ON and _l71_owns(cfg):
        return _l71_kernel_fn(data)  # lat7-w1 (integ7: _L71_ON switch)
    if _F3_ON and (cfg["batch"] <= 20 and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16) and _f3_owns(cfg, data):
        return _f3_kernel_fn(data)  # fv7 m1 (w3-0003)
    if _F4_ON and _f4_owns(cfg, data):
        raise NotImplementedError  # trim: path outside the launch census
    if _x7f_owns(cfg):  # (integ7) ctl-20-0006 FREF _w1_ full verify (off unless _X7F_GROUPS)
        raise NotImplementedError  # trim: path outside the launch census
    if _x7p_owns(cfg):  # (integ7) ctl-17-0005 FP32 PROP full verify (off unless _X7P_ON)
        raise NotImplementedError  # trim: path outside the launch census
    if _d2f6_w1v_route(cfg):
        raise NotImplementedError  # trim: path outside the launch census
    if (cfg["q_len"] == 8 and not cfg["window"] and _vfx_x3_route(cfg, data["page_table"].shape[1], _c3__w5_num_sms(data["qkv"].device))
            and _x3__owns(cfg, data["qkv"].device)):
        return _x3_kernel_fn(data)
    if cfg["q_len"] > 1 and not cfg["window"] and _c3__w5_owns(cfg):
        return _c3__w5_kernel_fn(data)  # (integ6-fp32) fp32 QK accumulation + fp32 slots (lead-0008 _w1_ tiles use fp16 QK)
    return _vfx_base_kernel_fn(data)


# ================= f3: item5-fv7-w3 — PLAIN TRITON strict full verify (prefix _f3_ / _F3_) =================
# One CTA = (request b, KV-head PAIR, split s); both heads' K/V halves of every gathered 128-B row are read by the
# same CTA (two [BN, 64] loads at +0 / +64 of the same line). Plain @triton.jit: tl.dot -> wgmma on sm_90, the
# Triton default MMA elsewhere (same source on the B200).
# Precision (strict, JUDGE_FAQ): S = FP8 E4M3 Q x FP8 E4M3 K^T with an FP32 accumulator; softmax in FP32 with a FIXED
# reference (no running max): q and k are rms-normalised, so |q.k * scale| <= ~67 (log2 units) and
# P = 2^S in [2^-67, 2^67] is exact-range FP32 (ex2.approx.ftz.f32); row sums l = tl.sum over the UNROUNDED FP32 P
# (FP32 adds); P rounded to bf16 ONLY as the P.V MMA operand (fp32 range: no overflow), V fp8 -> bf16 exact;
# O accumulator FP32; split partials (unnormalised acc, l) FP32 slots; fixed-order two-level merge by the last
# arriver (self-resetting counters); rmsnorm(a) * sigmoid(gate) -> BF16.
# The softmax scale qk_mul*k_scale is folded into the E4M3 query (q8 = e4m3(rms(q) * c)) when c in [0.5, 2]
# (same E4M3 relative precision as e4m3(rms(q)); scored k_scale 1 -> c = 0.987); otherwise S is multiplied by c.
# New tokens: the LAST split CTA of each (b, pair) normalises/rounds the block's L new K/V rows of both heads, stores
# them to the cache (single writer) and attends them from registers (causal in the block).
_F3_CFG = dict(enable=True, cps=4, block_n=64, stages=5, warps=4, maxnreg=128, lelt=False, vcvt=1, fold=1,
               group=4, min_chunk=64, gridt=True, nh=1, prop=False, unr=4, min_groups=32, min_kv_split=0, cpu=False)
_F3_ANYCAP = False
_F3_WS = {}
_F3_STATE = {}
try:
    _F3_INTERP = bool(triton.knobs.runtime.interpret)
except AttributeError:  # older Triton
    _F3_INTERP = not torch.cuda.is_available()
_F3_HWC = tl.constexpr(not _F3_INTERP)


@triton.jit
def _f3_fence(HW: tl.constexpr = _F3_HWC):
    if HW:
        tl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;', '=r', [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _f3_rel_sync():
    _f3_fence()
    tl.debug_barrier()


@triton.jit
def _f3_acq_sync():
    tl.debug_barrier()
    _f3_fence()


@triton.jit
def _f3_e4m3(x, HW: tl.constexpr = _F3_HWC):
    if HW:
        return x.to(tl.float8e4nv)  # cvt.rn.satfinite saturates to +-448 itself (same bits for non-NaN x)
    bits = x.to(tl.int32, bitcast=True)
    e = tl.maximum((bits >> 23 & 255) - 127, -6)
    step = (e + 124 << 23).to(tl.float32, bitcast=True)
    istep = (130 - e << 23).to(tl.float32, bitcast=True)
    r = x * istep
    f = tl.floor(r + 0.5)
    odd = f - 2.0 * tl.floor(f * 0.5) != 0.0
    f = tl.where((f - r == 0.5) & odd, f - 1.0, f)
    y = tl.minimum(tl.maximum(f * step, -448.0), 448.0)
    return y.to(tl.float8e4nv)


@triton.jit
def _f3_ex2(x, HW: tl.constexpr):
    if HW:
        return tl.inline_asm_elementwise('ex2.approx.ftz.f32 $0, $1;', '=r,r', [x], dtype=tl.float32, is_pure=True, pack=1)
    else:
        return tl.exp2(x)


@triton.jit
def _f3_rms(x):
    return x * tl.rsqrt(tl.sum(x * x, axis=1) / 64.0 + 1e-05)[:, None]


@triton.jit
def _f3_pv(p, v, acc, HW: tl.constexpr, VCVT: tl.constexpr):
    """P.V: P (fp32, unrounded) -> bf16 ONLY as the MMA operand (fp32 range); V fp8 -> bf16 exact; fp32 acc."""
    if HW:
        if VCVT == 1:
            vb = v.to(tl.float16).to(tl.float32).to(tl.bfloat16)
        elif VCVT == 3:
            # (ctl-29 e1) e4m3 -> bf16 = v * 2^-120 (exact incl. subnormals, natural order; PRMT byte+sign replicate, SHL 4,
            # AND 0x87F087F0); 2^120 restored once per split on the FP32 accumulator (_f3_body), P carries 2^30 (_f3_head)
            vb = tl.inline_asm_elementwise(
                "{\n.reg .b32 t, u;\nprmt.b32 t, $2, 0, 0x9180;\nprmt.b32 u, $2, 0, 0xB3A2;\n"
                "shl.b32 t, t, 4;\nshl.b32 u, u, 4;\nand.b32 $0, t, 0x87F087F0;\nand.b32 $1, u, 0x87F087F0;\n}",
                "=r,=r,r", [v.to(tl.uint8, bitcast=True)], dtype=tl.bfloat16, is_pure=True, pack=4)
        else:
            vb = v.to(tl.bfloat16)
        return tl.dot(p.to(tl.bfloat16), vb, acc)
    else:
        return tl.dot(p, v.to(tl.float32), acc)


@triton.jit
def _f3_head(q8, kp, vp, tv, c, l, acc, MASKED: tl.constexpr, MUL: tl.constexpr, LELT: tl.constexpr,
             HW: tl.constexpr, VCVT: tl.constexpr, ABL: tl.constexpr = 0):
    """one KV head of one key tile: S = q8 . k^T (FP8 x FP8 -> FP32 acc), P = 2^S (FP32), l += rowsum(P) (FP32),
    acc += bf16(P) . bf16(V) (FP32 acc)."""
    if MASKED:
        k = tl.load(kp, mask=tv[:, None], other=0.0)
    else:
        k = tl.load(kp)
    s = tl.dot(q8, tl.trans(k))
    if VCVT == 3:
        if MUL:
            s = s * c + 30.0  # (ctl-29 e1) P' = P * 2^30 (fixed reference -30)
        else:
            s = s + 30.0
    elif MUL:
        s = s * c
    if ABL == 2:  # ABLATION (timing only, wrong results): QK only - no exp / row sum / V gather / PV
        l = l + tl.max(s, 1)
    else:
        if MASKED:
            v = tl.load(vp, mask=tv[:, None], other=0.0)
        else:
            v = tl.load(vp)
        if ABL == 1:  # ABLATION (timing only, wrong results): no MUFU, P = S
            p = s
        else:
            p = _f3_ex2(s, HW)
        if MASKED:
            p = tl.where(tv[None, :], p, 0.0)
        if LELT:
            l = l + p
        else:
            l = l + tl.sum(p, 1)
        acc = _f3_pv(p, v, acc, HW, VCVT)
    return l, acc


@triton.jit
def _f3_tile(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t0, hi, h0, c, l0, a0, l1, a1,
             HKV: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr, MASKED: tl.constexpr, MUL: tl.constexpr,
             LELT: tl.constexpr, HW: tl.constexpr, VCVT: tl.constexpr, I64: tl.constexpr, NH: tl.constexpr,
             ABL: tl.constexpr = 0):
    D = tl.arange(0, 64)
    t = t0 + tl.arange(0, BLOCK_N)
    tv = t < hi
    if MASKED:
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tv, other=0)
    else:
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE)
    if I64:
        row = (phys.to(tl.int64) * PAGE + t % PAGE) * (HKV * 64) + h0 * 64
    else:
        row = (phys * PAGE + t % PAGE) * (HKV * 64) + h0 * 64
    kp = kc_ptr + row[:, None] + D[None, :]
    vp = vc_ptr + row[:, None] + D[None, :]
    l0, a0 = _f3_head(q0, kp, vp, tv, c, l0, a0, MASKED, MUL, LELT, HW, VCVT, ABL)
    if NH == 2:
        l1, a1 = _f3_head(q1, kp + 64, vp + 64, tv, c, l1, a1, MASKED, MUL, LELT, HW, VCVT, ABL)
    return l0, a0, l1, a1


@triton.jit
def _f3_l2pf(ptrs, ok):
    """L2 prefetch (prefetch.global.L2) of the line holding each pointer where ok != 0."""
    return tl.inline_asm_elementwise('{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }',
                                     '=r,l,r', [ptrs, ok], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _f3_range(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, c0, c1, h0, c,
              R: tl.constexpr, HKV: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr, STAGES: tl.constexpr,
              MUL: tl.constexpr, LELT: tl.constexpr, HW: tl.constexpr, VCVT: tl.constexpr, I64: tl.constexpr,
              NH: tl.constexpr, PF: tl.constexpr = 0, PFS: tl.constexpr = 1, ABL: tl.constexpr = 0):
    if LELT:
        l0 = tl.zeros([R, BLOCK_N], tl.float32)
        l1 = tl.zeros([R, BLOCK_N], tl.float32)
    else:
        l0 = tl.zeros([R], tl.float32)
        l1 = tl.zeros([R], tl.float32)
    a0 = tl.zeros([R, 64], tl.float32)
    a1 = tl.zeros([R, 64], tl.float32)
    mid_hi = c0 + (c1 - c0) // BLOCK_N * BLOCK_N
    if PF > 0:
        # L2 prefetch PF tiles ahead of the consumer (beyond Triton's cp.async pipeline): the page-table slice of the
        # tile PF ahead is loaded one iteration early (loop-carried registers, latency hidden), then every key's FULL
        # K and V row bytes this CTA will read (64 B per head, PFS prefetches per 64 B) go to L2 via prefetch.global.L2 (no smem,
        # no completion tracking, default eviction policy). Same call only (nothing survives across replays).
        tn = c0 + PF * BLOCK_N + tl.arange(0, BLOCK_N)
        phn = tl.load(pt_ptr + b * pt_stride + tn // PAGE, mask=tn < c1, other=0)
    for t0 in tl.range(c0, mid_hi, BLOCK_N, num_stages=STAGES):
        if PF > 0:
            tn = t0 + PF * BLOCK_N + tl.arange(0, BLOCK_N)
            rown = (phn.to(tl.int64) * PAGE + tn % PAGE) * (HKV * 64) + h0 * 64
            okn = (tn < c1).to(tl.int32)
            for hh in tl.static_range(NH):
                for ss in tl.static_range(PFS):
                    _f3_l2pf(kc_ptr + rown + (hh * 64 + ss * (64 // PFS)), okn)
                    _f3_l2pf(vc_ptr + rown + (hh * 64 + ss * (64 // PFS)), okn)
            tn2 = tn + BLOCK_N
            phn = tl.load(pt_ptr + b * pt_stride + tn2 // PAGE, mask=tn2 < c1, other=0)
        l0, a0, l1, a1 = _f3_tile(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t0, c1, h0, c, l0, a0, l1, a1,
                                  HKV, PAGE, BLOCK_N, False, MUL, LELT, HW, VCVT, I64, NH, ABL)
    if mid_hi < c1:
        l0, a0, l1, a1 = _f3_tile(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, mid_hi, c1, h0, c, l0, a0, l1, a1,
                                  HKV, PAGE, BLOCK_N, True, MUL, LELT, HW, VCVT, I64, NH, ABL)
    if LELT:
        return tl.sum(l0, 1), a0, tl.sum(l1, 1), a1
    else:
        return l0, a0, l1, a1


@triton.jit
def _f3_qptr(qkv_ptr, b, h, rows, d, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr):
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    tok = (b * L + rows // G).to(tl.int64)
    qh = h * G + rows % G
    return qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]


@triton.jit
def _f3_newtok(q8, qkv_ptr, loc_ptr, kc_ptr, vc_ptr, b, h, rows, d, cm, kscale, vscale, l, acc,
               L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HW: tl.constexpr, SH: tl.constexpr = 0.0):
    """the block's L new tokens of KV head h: rmsnorm/E4M3, single-writer cache store, attended from registers
    (causal inside the block), same fixed reference / fp32 softmax as the cached keys."""
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    kvrow: tl.constexpr = HKV * 64
    ci = tl.arange(0, 16)
    cvalid = ci < L
    ctok = b * L + ci
    cmask = cvalid[:, None]
    kb = qkv_ptr + ctok.to(tl.int64)[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
    kx = tl.load(kb, mask=cmask, other=0.0).to(tl.float32)
    vx = tl.load(kb + HKV * 64, mask=cmask, other=0.0).to(tl.float32)
    cloc = tl.load(loc_ptr + ctok, mask=cvalid, other=0).to(tl.int64)
    kn = _f3_e4m3(_f3_rms(kx) / kscale)
    vn = _f3_e4m3(vx / vscale)
    dst = cloc[:, None] * kvrow + h * 64 + d[None, :]
    tl.store(kc_ptr + dst, kn, mask=cmask)
    tl.store(vc_ptr + dst, vn, mask=cmask)
    nvalid = cvalid[None, :] & (ci[None, :] <= (rows // G)[:, None])
    scn = tl.dot(q8, tl.trans(kn)) * cm + SH
    pn = tl.where(nvalid, _f3_ex2(scn, HW), 0.0)
    return l + tl.sum(pn, axis=1), acc + tl.dot(pn, vn.to(tl.float32))


@triton.jit
def _f3_head_onl(q8, kp, vp, tv, c, m, l, acc, MASKED: tl.constexpr, HW: tl.constexpr, VCVT: tl.constexpr):
    """GUARD FALLBACK (exact online-max FP32 softmax) for one KV head of one key tile."""
    if MASKED:
        k = tl.load(kp, mask=tv[:, None], other=0.0)
        v = tl.load(vp, mask=tv[:, None], other=0.0)
    else:
        k = tl.load(kp)
        v = tl.load(vp)
    s = tl.dot(q8, tl.trans(k)) * c
    if MASKED:
        s = tl.where(tv[None, :], s, float('-inf'))
    mn = tl.maximum(m, tl.max(s, 1))
    alpha = _f3_ex2(m - mn, HW)
    p = _f3_ex2(s - mn[:, None], HW)
    l = l * alpha + tl.sum(p, 1)
    acc = _f3_pv(p, v, acc * alpha[:, None], HW, VCVT)
    return mn, l, acc


@triton.jit
def _f3_range_onl(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, c0, c1, h0, c,
                  R: tl.constexpr, HKV: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr,
                  HW: tl.constexpr, VCVT: tl.constexpr, I64: tl.constexpr, NH: tl.constexpr):
    """GUARD FALLBACK: keys [c0, c1) of the unit's heads with the exact online-max softmax (m, l, acc)."""
    m0 = tl.full([R], -1e30, tl.float32)
    m1 = tl.full([R], -1e30, tl.float32)
    l0 = tl.zeros([R], tl.float32)
    l1 = tl.zeros([R], tl.float32)
    a0 = tl.zeros([R, 64], tl.float32)
    a1 = tl.zeros([R, 64], tl.float32)
    D = tl.arange(0, 64)
    for t0 in tl.range(c0, c1, BLOCK_N, num_stages=2):
        t = t0 + tl.arange(0, BLOCK_N)
        tv = t < c1
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tv, other=0)
        row = (phys.to(tl.int64) * PAGE + t % PAGE) * (HKV * 64) + h0 * 64
        kp = kc_ptr + row[:, None] + D[None, :]
        vp = vc_ptr + row[:, None] + D[None, :]
        m0, l0, a0 = _f3_head_onl(q0, kp, vp, tv, c, m0, l0, a0, True, HW, VCVT)
        if NH == 2:
            m1, l1, a1 = _f3_head_onl(q1, kp + 64, vp + 64, tv, c, m1, l1, a1, True, HW, VCVT)
    return m0, l0, a0, m1, l1, a1


@triton.jit
def _f3_newtok_onl(q8, qkv_ptr, b, h, rows, d, cm, kscale, vscale, m, l, acc,
                   L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HW: tl.constexpr):
    """GUARD FALLBACK: the block's new tokens (already stored by the fixed path) attended with the online max."""
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    ci = tl.arange(0, 16)
    cvalid = ci < L
    ctok = b * L + ci
    cmask = cvalid[:, None]
    kb = qkv_ptr + ctok.to(tl.int64)[:, None] * ROW + (HQ * 64 + h * 64) + d[None, :]
    kx = tl.load(kb, mask=cmask, other=0.0).to(tl.float32)
    vx = tl.load(kb + HKV * 64, mask=cmask, other=0.0).to(tl.float32)
    kn = _f3_e4m3(_f3_rms(kx) / kscale)
    vn = _f3_e4m3(vx / vscale)
    nvalid = cvalid[None, :] & (ci[None, :] <= (rows // G)[:, None])
    scn = tl.where(nvalid, tl.dot(q8, tl.trans(kn)) * cm, float('-inf'))
    mn = tl.maximum(m, tl.max(scn, 1))
    alpha = _f3_ex2(m - mn, HW)
    pn = _f3_ex2(scn - mn[:, None], HW)
    return mn, l * alpha + tl.sum(pn, axis=1), acc * alpha[:, None] + tl.dot(pn, vn.to(tl.float32))


@triton.jit
def _f3_epi(A, LS, vscale, qkv_ptr, out_ptr, b, h, rows, d, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
            G: tl.constexpr):
    """rmsnorm(a) * sigmoid(gate) -> BF16 for the G*L rows of KV head h (row = token*G + g)."""
    gt = tl.load(_f3_qptr(qkv_ptr, b, h, rows, d, L, HQ, HKV, G) + (HQ * 64 + 2 * HKV * 64)).to(tl.float32)
    tok = (b * L + rows // G).to(tl.int64)
    qh = h * G + rows % G
    o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
    o = _f3_rms(o)
    o = o * tl.sigmoid(gt)
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], o.to(tl.bfloat16))


@triton.jit
def _f3_store(o_base, l_base, slot, hh, A, LS, M, rows, d, R: tl.constexpr, NH: tl.constexpr = 2):
    """FP32 partial slot of head hh: unnormalised acc [R, 64], row sums l [R] and the slot's softmax reference m [R]
    (0 on the fixed-reference path, the running max on the guard fallback)."""
    r0 = slot.to(tl.int64) * (NH * R) + hh * R + rows
    rl = slot.to(tl.int64) * (2 * NH * R) + hh * R + rows
    tl.store(o_base + r0[:, None] * 64 + d[None, :], A)
    tl.store(l_base + rl, LS)
    tl.store(l_base + rl + NH * R, M)


@triton.jit
def _f3_merge1(o_base, l_base, slot, ok, hh, rows, d, M, LS, A, R: tl.constexpr, NH: tl.constexpr):
    """add one FP32 slot (fixed order): reference-aware (factors 2^(m - M) are exactly 1 when every slot used the
    fixed reference 0, so the merge is then a plain FP32 sum); .cg = L2 (coherent)."""
    ri = slot.to(tl.int64) * (NH * R) + hh * R + rows
    rl = slot.to(tl.int64) * (2 * NH * R) + hh * R + rows
    ls = tl.load(l_base + rl, mask=ok & (rows >= 0), other=0.0, cache_modifier='.cg')
    ms = tl.load(l_base + rl + NH * R, mask=ok & (rows >= 0), other=-1e30, cache_modifier='.cg')
    os = tl.load(o_base + ri[:, None] * 64 + d[None, :], mask=ok & (rows >= 0)[:, None], other=0.0, cache_modifier='.cg')
    mn = tl.maximum(M, ms)
    fa = tl.exp2(M - mn)
    fb = tl.exp2(ms - mn)
    return mn, LS * fa + ls * fb, A * fa[:, None] + os * fb[:, None]


@triton.jit
def _f3_merge(o_base, l_base, first, count, hh, rows, d, R: tl.constexpr, GMAX: tl.constexpr, NH: tl.constexpr = 2):
    """fixed-order FP32 sum of `count` partial slots (first .. first+count-1) of head hh; .cg = L2 (coherent)."""
    M = tl.full([R], -1e30, tl.float32)
    LS = tl.zeros([R], tl.float32)
    A = tl.zeros([R, 64], tl.float32)
    for j in tl.static_range(GMAX):
        ok = j < count
        M, LS, A = _f3_merge1(o_base, l_base, first + j, ok, hh, rows, d, M, LS, A, R, NH)
    return M, LS, A


@triton.jit
def _f3_body(qkv_ptr, loc_ptr, pt_ptr, kc_ptr, vc_ptr, b, h0, c0, c1, last, kscale, vscale, c, pt_stride, rows, d,
             L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
             BLOCK_N: tl.constexpr, STAGES: tl.constexpr, HW: tl.constexpr, LELT: tl.constexpr, VCVT: tl.constexpr,
             FOLD: tl.constexpr, I64: tl.constexpr, NH: tl.constexpr, PF: tl.constexpr = 0,
             PFS: tl.constexpr = 1, ABL: tl.constexpr = 0, NTPF: tl.constexpr = 0):
    """q rmsnorm -> E4M3 (scale folded when c in [0.5, 2]), keys [c0, c1) of both heads, + the new tokens if last."""
    R: tl.constexpr = G * L
    if NTPF and HW:
        # (sp-newtok) the LAST split's new-token rows are consumed only after its key range: send their K / V lines
        # (128 B per token and head) and the cache rows to L2 now, so the tail's dependent loads hit L2, not HBM.
        NROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
        pfi = tl.arange(0, 16)
        pfok = ((pfi < L) & last).to(tl.int32)
        pft = (b * L + tl.minimum(pfi, L - 1)).to(tl.int64)
        for hh in tl.static_range(NH):
            pfk = qkv_ptr + pft * NROW + (HQ * 64 + (h0 + hh) * 64)
            _f3_l2pf(pfk, pfok)
            _f3_l2pf(pfk + HKV * 64, pfok)
        _f3_l2pf(loc_ptr + pft, pfok)
    qx0 = tl.load(_f3_qptr(qkv_ptr, b, h0, rows, d, L, HQ, HKV, G)).to(tl.float32)
    if NH == 2:
        qx1 = tl.load(_f3_qptr(qkv_ptr, b, h0 + 1, rows, d, L, HQ, HKV, G)).to(tl.float32)
    else:
        qx1 = qx0
    if FOLD:
        fold = (c >= 0.5) & (c <= 2.0)
        qs = tl.where(fold, c, 1.0)
        cm = tl.where(fold, 1.0, c)
        q0 = _f3_e4m3(_f3_rms(qx0) * qs)
        q1 = _f3_e4m3(_f3_rms(qx1) * qs)
        if fold:
            l0, a0, l1, a1 = _f3_range(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, c0, c1, h0, c, R, HKV, PAGE,
                                       BLOCK_N, STAGES, False, LELT, HW, VCVT, I64, NH, PF, PFS, ABL)
        else:
            l0, a0, l1, a1 = _f3_range(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, c0, c1, h0, c, R, HKV, PAGE,
                                       BLOCK_N, STAGES, True, LELT, HW, VCVT, I64, NH, PF, PFS, ABL)
    else:
        cm = c
        q0 = _f3_e4m3(_f3_rms(qx0))
        q1 = _f3_e4m3(_f3_rms(qx1))
        l0, a0, l1, a1 = _f3_range(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, c0, c1, h0, c, R, HKV, PAGE,
                                   BLOCK_N, STAGES, True, LELT, HW, VCVT, I64, NH, PF, PFS, ABL)
    SH: tl.constexpr = 30.0 if VCVT == 3 else 0.0
    if VCVT == 3:
        if HW:
            a0 = a0 * 1.329227995784916e+36  # (ctl-29 e1) x 2^120: undo the V bit-placement scale
            a1 = a1 * 1.329227995784916e+36
    if last:
        l0, a0 = _f3_newtok(q0, qkv_ptr, loc_ptr, kc_ptr, vc_ptr, b, h0, rows, d, cm, kscale, vscale, l0, a0,
                            L, HQ, HKV, G, HW, SH)
        if NH == 2:
            l1, a1 = _f3_newtok(q1, qkv_ptr, loc_ptr, kc_ptr, vc_ptr, b, h0 + 1, rows, d, cm, kscale, vscale, l1, a1,
                                L, HQ, HKV, G, HW, SH)
    # GUARD: the fixed reference is exact only while every row sum stays in [2^-60, 2^100] (P, bf16(P), acc finite and
    # normal). Any row outside (incl. NaN/Inf, l == 0 with keys) -> recompute this split with the exact online max.
    m0 = tl.zeros([R], tl.float32) - SH
    m1 = tl.zeros([R], tl.float32) - SH
    if VCVT == 3:
        # (ctl-29 e1) l' = l * 2^30: require l' >= nk (mean P >= 2^-30 -> the row max P' >= 1, every product it contributes
        # is an FP32 normal) and l' <= 2^100; else the exact online rerun (exact V conversion, VCVT 1)
        lo3 = tl.maximum((c1 - c0 + tl.where(last, L, 0)).to(tl.float32), 1.0)
        okr = (l0 >= lo3) & (l0 <= 1.2676506002282294e30)
        if NH == 2:
            okr = okr & (l1 >= lo3) & (l1 <= 1.2676506002282294e30)
    else:
        okr = (l0 >= 8.673617379884035e-19) & (l0 <= 1.2676506002282294e30)
        if NH == 2:
            okr = okr & (l1 >= 8.673617379884035e-19) & (l1 <= 1.2676506002282294e30)
    nbad = tl.sum(tl.where(okr, 0, 1), 0)
    if ((c1 > c0) | last) & (nbad > 0) & (ABL == 0):
        m0, l0, a0, m1, l1, a1 = _f3_range_onl(q0, q1, kc_ptr, vc_ptr, pt_ptr, b, pt_stride, c0, c1, h0, cm, R, HKV,
                                               PAGE, BLOCK_N, HW, 1 if VCVT == 3 else VCVT, I64, NH)
        if last:
            m0, l0, a0 = _f3_newtok_onl(q0, qkv_ptr, b, h0, rows, d, cm, kscale, vscale, m0, l0, a0, L, HQ, HKV, G, HW)
            if NH == 2:
                m1, l1, a1 = _f3_newtok_onl(q1, qkv_ptr, b, h0 + 1, rows, d, cm, kscale, vscale, m1, l1, a1,
                                            L, HQ, HKV, G, HW)
    return m0, l0, a0, m1, l1, a1


@triton.jit
def _f3_ver(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
            ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul,
            L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
            S: tl.constexpr, BLOCK_N: tl.constexpr, GSZ: tl.constexpr, NG: tl.constexpr, STAGES: tl.constexpr,
            HW: tl.constexpr, LELT: tl.constexpr, VCVT: tl.constexpr, FOLD: tl.constexpr, GRIDT: tl.constexpr,
            I64: tl.constexpr, NH: tl.constexpr = 2, PF: tl.constexpr = 0, PFS: tl.constexpr = 1,
            ABL: tl.constexpr = 0):
    if GRIDT:
        u = tl.program_id(0)
        s = tl.program_id(1)
    else:
        s = tl.program_id(0)
        u = tl.program_id(1)
    R: tl.constexpr = G * L
    NPAIR: tl.constexpr = HKV // NH
    b = u // NPAIR
    h0 = NH * (u % NPAIR)
    d = tl.arange(0, 64)
    rows = tl.arange(0, R)
    seq = tl.load(seq_ptr + b)
    kscale = tl.load(ks_ptr)
    vscale = tl.load(vs_ptr)
    c = qk_mul * kscale
    chunk = tl.cdiv(tl.cdiv(seq, S), BLOCK_N) * BLOCK_N
    c0 = tl.minimum(s * chunk, seq)
    c1 = tl.minimum(c0 + chunk, seq)
    m0, l0, a0, m1, l1, a1 = _f3_body(qkv_ptr, loc_ptr, pt_ptr, kc_ptr, vc_ptr, b, h0, c0, c1, s == S - 1, kscale, vscale, c,
                              pt_stride, rows, d, L, HQ, HKV, G, PAGE, BLOCK_N, STAGES, HW, LELT, VCVT, FOLD, I64, NH, PF, PFS, ABL)
    if S == 1:
        _f3_epi(a0, l0, vscale, qkv_ptr, out_ptr, b, h0, rows, d, L, HQ, HKV, G)
        if NH == 2:
            _f3_epi(a1, l1, vscale, qkv_ptr, out_ptr, b, h0 + 1, rows, d, L, HQ, HKV, G)
    else:
        slot = u * S + s
        _f3_store(ws_o_ptr, ws_l_ptr, slot, 0, a0, l0, m0, rows, d, R, NH)
        if NH == 2:
            _f3_store(ws_o_ptr, ws_l_ptr, slot, 1, a1, l1, m1, rows, d, R, NH)
        _f3_rel_sync()
        gi = s // GSZ
        gfirst = gi * GSZ
        gcount = tl.minimum(S - gfirst, GSZ)
        arrived = tl.atomic_add(cnt_ptr + u * (NG + 1) + gi, 1, sem='acq_rel', scope='gpu')
        if arrived == gcount - 1:
            _f3_acq_sync()
            tl.store(cnt_ptr + u * (NG + 1) + gi, 0)
            if NG == 1:
                M, LS, A = _f3_merge(ws_o_ptr, ws_l_ptr, u * S + gfirst, gcount, 0, rows, d, R, GSZ, NH)
                _f3_epi(A, LS, vscale, qkv_ptr, out_ptr, b, h0, rows, d, L, HQ, HKV, G)
                if NH == 2:
                    M, LS, A = _f3_merge(ws_o_ptr, ws_l_ptr, u * S + gfirst, gcount, 1, rows, d, R, GSZ, NH)
                    _f3_epi(A, LS, vscale, qkv_ptr, out_ptr, b, h0 + 1, rows, d, L, HQ, HKV, G)
            else:
                M, LS, A = _f3_merge(ws_o_ptr, ws_l_ptr, u * S + gfirst, gcount, 0, rows, d, R, GSZ, NH)
                _f3_store(ws2_o_ptr, ws2_l_ptr, u * NG + gi, 0, A, LS, M, rows, d, R, NH)
                if NH == 2:
                    M, LS, A = _f3_merge(ws_o_ptr, ws_l_ptr, u * S + gfirst, gcount, 1, rows, d, R, GSZ, NH)
                    _f3_store(ws2_o_ptr, ws2_l_ptr, u * NG + gi, 1, A, LS, M, rows, d, R, NH)
                _f3_rel_sync()
                arr2 = tl.atomic_add(cnt_ptr + u * (NG + 1) + NG, 1, sem='acq_rel', scope='gpu')
                if arr2 == NG - 1:
                    _f3_acq_sync()
                    tl.store(cnt_ptr + u * (NG + 1) + NG, 0)
                    M, LS, A = _f3_merge(ws2_o_ptr, ws2_l_ptr, u * NG, NG, 0, rows, d, R, NG, NH)
                    _f3_epi(A, LS, vscale, qkv_ptr, out_ptr, b, h0, rows, d, L, HQ, HKV, G)
                    if NH == 2:
                        M, LS, A = _f3_merge(ws2_o_ptr, ws2_l_ptr, u * NG, NG, 1, rows, d, R, NG, NH)
                        _f3_epi(A, LS, vscale, qkv_ptr, out_ptr, b, h0 + 1, rows, d, L, HQ, HKV, G)


@triton.jit
def _f3_mergen(o_base, l_base, first, count, hh, rows, d, R: tl.constexpr, UNR: tl.constexpr, NH: tl.constexpr = 2):
    """fixed-order FP32 sum of a RUNTIME number of partial slots (static UNR-way inner unroll, masked)."""
    M = tl.full([R], -1e30, tl.float32)
    LS = tl.zeros([R], tl.float32)
    A = tl.zeros([R, 64], tl.float32)
    for j0 in range(0, count, UNR):
        for jj in tl.static_range(UNR):
            ok = j0 + jj < count
            M, LS, A = _f3_merge1(o_base, l_base, first + j0 + jj, ok, hh, rows, d, M, LS, A, R, NH)
    return M, LS, A


@triton.jit
def _f3_unit(seq_ptr, t, U: tl.constexpr, UP: tl.constexpr, NPAIR: tl.constexpr, NC: tl.constexpr,
             BLOCK_N: tl.constexpr):
    """PROP map: CTA t -> (unit u, its CTA range [lo, hi), its tile count nt) from seq_lens (uniform)."""
    ui = tl.arange(0, UP)
    uval = ui < U
    sq = tl.load(seq_ptr + ui // NPAIR, mask=uval, other=0)
    ni = tl.where(uval, tl.maximum(tl.cdiv(sq, BLOCK_N), 1), 0)
    incl = tl.cumsum(ni, 0)
    NT = tl.sum(ni, 0)
    lo_v = ui + ((NC - U) * (incl - ni)) // NT
    hi_v = ui + 1 + ((NC - U) * incl) // NT
    hit = uval & (lo_v <= t) & (t < hi_v)
    u = tl.sum(tl.where(hit, ui, 0), 0)
    lo = tl.sum(tl.where(hit, lo_v, 0), 0)
    hi = tl.sum(tl.where(hit, hi_v, 0), 0)
    nt = tl.sum(tl.where(hit, ni, 0), 0)
    return u, lo, hi, nt


@triton.jit
def _f3_unit_s(seq_ptr, t, U: tl.constexpr, NPAIR: tl.constexpr, NC: tl.constexpr, BLOCK_N: tl.constexpr):
    """same map as _f3_unit with SCALAR uniform code (static loop over the units, no CTA-wide reductions)."""
    NT = 0
    for i in tl.static_range(U):
        NT += tl.maximum(tl.cdiv(tl.load(seq_ptr + i // NPAIR), BLOCK_N), 1)
    run = 0
    u = 0
    lo = 0
    hi = 1
    nt = 1
    for i in tl.static_range(U):
        ni = tl.maximum(tl.cdiv(tl.load(seq_ptr + i // NPAIR), BLOCK_N), 1)
        lo_i = i + ((NC - U) * run) // NT
        run += ni
        hi_i = i + 1 + ((NC - U) * run) // NT
        hit = (lo_i <= t) & (t < hi_i)
        u = tl.where(hit, i, u)
        lo = tl.where(hit, lo_i, lo)
        hi = tl.where(hit, hi_i, hi)
        nt = tl.where(hit, ni, nt)
    return u, lo, hi, nt


@triton.jit
def _f3_fdivf(a, n, rn):
    """(sp-newtok) EXACT floor(a / n) for 0 <= a < 2^31, n >= 1, quotient < 2^20: fp32 estimate (|error| < 1) + one
    integer correction step (r = a - q n in [0, n))."""
    q = (a.to(tl.float32) * rn).to(tl.int32)
    r = a - q * n
    q = tl.where(r >= n, q + 1, q)
    q = tl.where(r < 0, q - 1, q)
    return q


@triton.jit
def _f3_unit_f(seq_ptr, t, U: tl.constexpr, NC: tl.constexpr, BLOCK_N: tl.constexpr):
    """(sp-newtok) the seed's _f3_unit_s map (NPAIR = 1, PIL), identical values: lo_i = i + floor((NC-U) excl_i / NT),
    hi_i = i + 1 + floor((NC-U) incl_i / NT) = lo_(i+1); one exact fp32-reciprocal division per unit instead of two
    integer divisions."""
    NT = 0
    for i in tl.static_range(U):
        NT += tl.maximum(tl.cdiv(tl.load(seq_ptr + i), BLOCK_N), 1)
    rnt = 1.0 / NT.to(tl.float32)
    run = 0
    prev = 0
    u = 0
    lo = 0
    hi = 1
    nt = 1
    for i in tl.static_range(U):
        ni = tl.maximum(tl.cdiv(tl.load(seq_ptr + i), BLOCK_N), 1)
        run += ni
        cur = _f3_fdivf((NC - U) * run, NT, rnt)
        lo_i = i + prev
        hi_i = i + 1 + cur
        hit = (lo_i <= t) & (t < hi_i)
        u = tl.where(hit, i, u)
        lo = tl.where(hit, lo_i, lo)
        hi = tl.where(hit, hi_i, hi)
        nt = tl.where(hit, ni, nt)
        prev = cur
    return u, lo, hi, nt


@triton.jit
def _f3_verp(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
             ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul,
             L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
             B: tl.constexpr, NC: tl.constexpr, BLOCK_N: tl.constexpr, GSZ: tl.constexpr, NGMAX: tl.constexpr,
             UNR: tl.constexpr, STAGES: tl.constexpr, HW: tl.constexpr, LELT: tl.constexpr, VCVT: tl.constexpr,
             FOLD: tl.constexpr, I64: tl.constexpr, NH: tl.constexpr = 2, UP: tl.constexpr = 32,
             RECOMP: tl.constexpr = False, PIL: tl.constexpr = False, UPB: tl.constexpr = 16,
             PSC: tl.constexpr = False, PF: tl.constexpr = 0, PFS: tl.constexpr = 1, ABL: tl.constexpr = 0,
             NTB: tl.constexpr = 0, NTO: tl.constexpr = 0, NTPF: tl.constexpr = 0, QPF: tl.constexpr = 0, NMF: tl.constexpr = 0, PDLC: tl.constexpr = False):
    """PROP split: NC CTAs; unit u (= request b, KV-head pair p) owns CTAs [lo_u, hi_u) with
    lo_u = u + floor((NC-U) * prefix_u / NT), hi_u = u + 1 + floor((NC-U) * prefix_(u+1) / NT) (>= 1 CTA per unit,
    ranges partition [0, NC)); its n_u = max(ceil(seq_b / BLOCK_N), 1) tiles split evenly over them.
    Combine: slot = CTA id; two-level fixed-order merge (groups of GSZ consecutive CTAs of the unit, then the
    unit's ceil(S_u / GSZ) group results) by the last arrivers; counters self-reset by their consumers.
    (sp-combine) PDLC: slots only; the merge + epilogue run in the PDL-chained _spc_f3epi kernel."""
    if PDLC:
        _spc_trigger()
    t = tl.program_id(0)
    R: tl.constexpr = G * L
    NPAIR: tl.constexpr = HKV // NH
    U: tl.constexpr = B * NPAIR
    if QPF:
        if HW:
            QROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
            NQL: tl.constexpr = B * L * HQ  # 128-B lines of the q block (64 bf16 = 128 B per (token, q head))
            PER: tl.constexpr = (NQL + NC - 1) // NC
            jq = tl.arange(0, 16)
            lq = t * PER + jq
            okl = (jq < PER) & (lq < NQL)
            lqc = tl.minimum(lq, NQL - 1)
            qa = qkv_ptr + (lqc // HQ).to(tl.int64) * QROW + (lqc % HQ) * 64
            _f3_l2pf(qa, okl.to(tl.int32))
            if QPF >= 2:
                # + the gate block (read by every unit's last arriver in the epilogue: the kernel's critical tail) and
                # the two scale words (read right after the map)
                _f3_l2pf(qa + (HQ * 64 + 2 * HKV * 64), okl.to(tl.int32))
                sp = tl.where(jq == 0, ks_ptr, vs_ptr)
                _f3_l2pf(sp, (jq < 2).to(tl.int32))
    if PIL:
        # PROP over REQUESTS (NC/NPAIR CTA groups), the NPAIR head units of a request interleaved CTA by CTA, so the
        # CTAs reading the two 64-B halves of the same 128-B rows run side by side (nh=1); unit slots stay contiguous.
        tp = t // NPAIR
        pp = t % NPAIR
        if NMF:
            rb, lor, hir, nt = _f3_unit_f(seq_ptr, tp, B, NC // NPAIR, BLOCK_N)
        elif PSC:
            rb, lor, hir, nt = _f3_unit_s(seq_ptr, tp, B, 1, NC // NPAIR, BLOCK_N)
        else:
            rb, lor, hir, nt = _f3_unit(seq_ptr, tp, B, UPB, 1, NC // NPAIR, BLOCK_N)
        u = rb * NPAIR + pp
        su = hir - lor
        s = tp - lor
        lo = lor * NPAIR + pp * su
    else:
        if PSC:
            u, lo, hi, nt = _f3_unit_s(seq_ptr, t, U, NPAIR, NC, BLOCK_N)
        else:
            u, lo, hi, nt = _f3_unit(seq_ptr, t, U, UP, NPAIR, NC, BLOCK_N)
        su = hi - lo
        s = t - lo
    b = u // NPAIR
    h0 = NH * (u % NPAIR)
    d = tl.arange(0, 64)
    rows = tl.arange(0, R)
    seq = tl.load(seq_ptr + b)
    kscale = tl.load(ks_ptr)
    vscale = tl.load(vs_ptr)
    c = qk_mul * kscale
    if NTB == 0:
        c0 = tl.minimum((s * nt) // su * BLOCK_N, seq)
        c1 = tl.minimum(((s + 1) * nt) // su * BLOCK_N, seq)
    else:
        # (sp-newtok) the LAST split also builds/stores/attends the block's L new tokens: CEIL boundaries over nt + NTO
        # tiles (NTO virtual tiles = the new-token work, clamped at nt) so the remainder tiles land on the FIRST splits
        # and the last split gets the floor share (- NTO). Same partition of [0, seq) (contiguous, ascending, disjoint).
        ntv = nt + NTO
        c0 = tl.minimum(tl.minimum(tl.cdiv(s * ntv, su), nt) * BLOCK_N, seq)
        c1 = tl.minimum(tl.minimum(tl.cdiv((s + 1) * ntv, su), nt) * BLOCK_N, seq)
    m0, l0, a0, m1, l1, a1 = _f3_body(qkv_ptr, loc_ptr, pt_ptr, kc_ptr, vc_ptr, b, h0, c0, c1, s == su - 1, kscale, vscale, c,
                              pt_stride, rows, d, L, HQ, HKV, G, PAGE, BLOCK_N, STAGES, HW, LELT, VCVT, FOLD, I64, NH, PF, PFS, ABL,
                              NTPF)
    if RECOMP and not PIL:
        u, lo, hi, nt = _f3_unit(seq_ptr, t, U, UP, NPAIR, NC, BLOCK_N)
        b = u // NPAIR
        h0 = NH * (u % NPAIR)
        su = hi - lo
        s = t - lo
        vscale = tl.load(vs_ptr)
    if su == 1:
        _f3_epi(a0, l0, vscale, qkv_ptr, out_ptr, b, h0, rows, d, L, HQ, HKV, G)
        if NH == 2:
            _f3_epi(a1, l1, vscale, qkv_ptr, out_ptr, b, h0 + 1, rows, d, L, HQ, HKV, G)
    else:
        _f3_store(ws_o_ptr, ws_l_ptr, lo + s, 0, a0, l0, m0, rows, d, R, NH)
        if NH == 2:
            _f3_store(ws_o_ptr, ws_l_ptr, lo + s, 1, a1, l1, m1, rows, d, R, NH)
        if not PDLC:
            _f3_rel_sync()
            ngu = tl.cdiv(su, GSZ)
            gi = s // GSZ
            gfirst = gi * GSZ
            gcount = tl.minimum(su - gfirst, GSZ)
            cb = cnt_ptr + u * (NGMAX + 1)
            arrived = tl.atomic_add(cb + gi, 1, sem='acq_rel', scope='gpu')
            if arrived == gcount - 1:
                _f3_acq_sync()
                tl.store(cb + gi, 0)
                if ngu == 1:
                    M, LS, A = _f3_mergen(ws_o_ptr, ws_l_ptr, lo, su, 0, rows, d, R, UNR, NH)
                    _f3_epi(A, LS, vscale, qkv_ptr, out_ptr, b, h0, rows, d, L, HQ, HKV, G)
                    if NH == 2:
                        M, LS, A = _f3_mergen(ws_o_ptr, ws_l_ptr, lo, su, 1, rows, d, R, UNR, NH)
                        _f3_epi(A, LS, vscale, qkv_ptr, out_ptr, b, h0 + 1, rows, d, L, HQ, HKV, G)
                else:
                    M, LS, A = _f3_mergen(ws_o_ptr, ws_l_ptr, lo + gfirst, gcount, 0, rows, d, R, UNR, NH)
                    _f3_store(ws2_o_ptr, ws2_l_ptr, u * NGMAX + gi, 0, A, LS, M, rows, d, R, NH)
                    if NH == 2:
                        M, LS, A = _f3_mergen(ws_o_ptr, ws_l_ptr, lo + gfirst, gcount, 1, rows, d, R, UNR, NH)
                        _f3_store(ws2_o_ptr, ws2_l_ptr, u * NGMAX + gi, 1, A, LS, M, rows, d, R, NH)
                    _f3_rel_sync()
                    arr2 = tl.atomic_add(cb + NGMAX, 1, sem='acq_rel', scope='gpu')
                    if arr2 == ngu - 1:
                        _f3_acq_sync()
                        tl.store(cb + NGMAX, 0)
                        M, LS, A = _f3_mergen(ws2_o_ptr, ws2_l_ptr, u * NGMAX, ngu, 0, rows, d, R, UNR, NH)
                        _f3_epi(A, LS, vscale, qkv_ptr, out_ptr, b, h0, rows, d, L, HQ, HKV, G)
                        if NH == 2:
                            M, LS, A = _f3_mergen(ws2_o_ptr, ws2_l_ptr, u * NGMAX, ngu, 1, rows, d, R, UNR, NH)
                            _f3_epi(A, LS, vscale, qkv_ptr, out_ptr, b, h0 + 1, rows, d, L, HQ, HKV, G)


def _f3_cap():
    if 'cap' not in _F3_STATE:
        try:
            _F3_STATE['cap'] = torch.cuda.get_device_capability() if torch.cuda.is_available() and not _F3_INTERP else None
        except Exception:
            raise NotImplementedError  # trim: path outside the launch census
    return _F3_STATE['cap']


def _f3_num_sms(dev):
    if dev.type != 'cuda':
        raise NotImplementedError  # trim: path outside the launch census
    k = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _F3_STATE.get(('sms', k))
    if n is None:
        n = torch.cuda.get_device_properties(k).multi_processor_count
        _F3_STATE[('sms', k)] = n
    return n


def _f3_params(cfg, max_pages, sms):
    B, hkv = cfg['batch'], cfg['num_kv_heads']
    units = B * hkv // _F3_CFG['nh']
    max_kv = max_pages * cfg['page_size']
    S = max(1, min(_F3_CFG['cps'] * sms // units, triton.cdiv(max_kv, _F3_CFG['min_chunk'])))
    gsz = min(_F3_CFG['group'], S)
    ng = triton.cdiv(S, gsz)
    return units, S, gsz, ng


def _f3_owns(cfg, data):
    if not _F3_CFG.get('enable'):
        raise NotImplementedError  # trim: path outside the launch census
    dev = data['qkv'].device
    if _F3_INTERP or dev.type != 'cuda':
        if not _F3_CFG.get('cpu'):
            return False
    else:
        cap = _f3_cap()
        if cap is None or not (tuple(cap) == (9, 0) or (_F3_ANYCAP and cap[0] >= 9)):
            return False
    if cfg['window'] or cfg['q_len'] != 8 or cfg['head_dim'] != 64 or cfg['num_q_heads'] // cfg['num_kv_heads'] != 8:
        return False
    if cfg['num_kv_heads'] % _F3_CFG['nh']:
        raise NotImplementedError  # trim: path outside the launch census
    if cfg['batch'] * cfg['num_kv_heads'] < _F3_CFG['min_groups']:
        return False
    if _F3_CFG.get('min_kv_split'):
        raise NotImplementedError  # trim: path outside the launch census
    return True


def _f3_kernel_fn(data):
    cfg = data['config']
    B, L = cfg['batch'], cfg['q_len']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    qkv = data['qkv']
    dev = qkv.device
    pt = data['page_table']
    kc, vc = data['k_cache'], data['v_cache']
    assert qkv.is_contiguous() and kc.is_contiguous() and vc.is_contiguous() and pt.is_contiguous()
    units, S, gsz, ng = _f3_params(cfg, pt.shape[1], _f3_num_sms(dev))
    R = (hq // hkv) * L
    NHW = _F3_CFG['nh']
    key = (str(dev), B, L, hq, hkv, S, ng, NHW)
    ws = _F3_WS.get(key)
    if ws is None:
        ws = (torch.empty((units * S * NHW * R * 64,), dtype=torch.float32, device=dev),
              torch.empty((units * S * 2 * NHW * R,), dtype=torch.float32, device=dev),
              torch.empty((units * ng * NHW * R * 64,), dtype=torch.float32, device=dev),
              torch.empty((units * ng * 2 * NHW * R,), dtype=torch.float32, device=dev),
              torch.zeros((units * (ng + 1),), dtype=torch.int32, device=dev))
        _F3_WS[key] = ws
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg['qk_scale_factor'] * cfg['sm_scale'] * 1.4426950408889634
    hw = dev.type == 'cuda' and not _F3_INTERP
    i64 = kc.numel() >= (1 << 31) - 4096
    opts = dict(num_warps=_F3_CFG['warps'])
    if hw and _F3_CFG.get('maxnreg'):
        opts['maxnreg'] = _F3_CFG['maxnreg']
    if _F3_CFG.get('prop') and pt.shape[1] * cfg['page_size'] >= int(_F3_CFG.get('prop_min_kv', 16384)):
        return _f3_prop_fn(data, cfg, qkv, dev, pt, kc, vc, out, B, L, hq, hkv, R, qk_mul, hw, i64, opts)
    grid = (units, S) if _F3_CFG['gridt'] else (S, units)
    _F3_LAST = _f3_ver[grid](qkv, data['cache_loc'], data['seq_lens'], pt, kc, vc, data['k_scale'], data['v_scale'], out,
                             ws[0], ws[1], ws[2], ws[3], ws[4], pt.stride(0), qk_mul,
                             L=L, HQ=hq, HKV=hkv, G=hq // hkv, PAGE=cfg['page_size'], S=S, BLOCK_N=_F3_CFG['block_n'],
                             GSZ=gsz, NG=ng, STAGES=_F3_CFG['stages'], HW=hw, LELT=bool(_F3_CFG['lelt']),
                             VCVT=_F3_CFG['vcvt'], FOLD=bool(_F3_CFG['fold']), GRIDT=bool(_F3_CFG['gridt']), I64=i64, NH=_F3_CFG['nh'],
                             PF=int(_F3_CFG.get('pf', 0)) if hw else 0, PFS=int(_F3_CFG.get('pfs', 1)),
                             ABL=int(_F3_CFG.get('abl', 0)), **opts)
    return out


_SPC_F3 = (16,)  # full-verify batches on the _f3_verp PROP path routed to the PDL two-node chain


def _f3_prop_fn(data, cfg, qkv, dev, pt, kc, vc, out, B, L, hq, hkv, R, qk_mul, hw, i64, opts):
    U = B * hkv // _F3_CFG['nh']
    NHW = _F3_CFG['nh']
    NC = max(int(_F3_CFG['cps'] * _f3_num_sms(dev)), U)
    pil = bool(_F3_CFG.get('pil')) and (hkv // NHW) > 1
    if pil:
        NC = NC // (hkv // NHW) * (hkv // NHW)
    gsz = int(_F3_CFG['group'])
    ngmax = triton.cdiv(NC - U + 1, gsz)
    key = ('prop', str(dev), B, L, hq, hkv, NC, gsz, NHW, pil)
    spc = B in _SPC_F3 and not _F3_CFG.get('recomp')
    ws = _F3_WS.get(key)
    if ws is None:
        ws = (torch.empty((NC * NHW * R * 64,), dtype=torch.float32, device=dev),
              torch.empty((NC * 2 * NHW * R,), dtype=torch.float32, device=dev),
              torch.empty((U * ngmax * NHW * R * 64,), dtype=torch.float32, device=dev),
              torch.empty((U * ngmax * 2 * NHW * R,), dtype=torch.float32, device=dev),
              torch.zeros((U * (ngmax + 1),), dtype=torch.int32, device=dev))
        _F3_WS[key] = ws
    _F3_LAST = _f3_verp[(NC,)](qkv, data['cache_loc'], data['seq_lens'], pt, kc, vc, data['k_scale'], data['v_scale'], out,
                               ws[0], ws[1], ws[2], ws[3], ws[4], pt.stride(0), qk_mul,
                               L=L, HQ=hq, HKV=hkv, G=hq // hkv, PAGE=cfg['page_size'], B=B, NC=NC,
                               BLOCK_N=_F3_CFG['block_n'], GSZ=gsz, NGMAX=ngmax, UNR=int(_F3_CFG.get('unr', 4)),
                               STAGES=_F3_CFG['stages'], HW=hw, LELT=bool(_F3_CFG['lelt']), VCVT=_F3_CFG['vcvt'],
                               FOLD=bool(_F3_CFG['fold']), I64=i64, NH=_F3_CFG['nh'], UP=max(16, triton.next_power_of_2(U)),
                               RECOMP=bool(_F3_CFG.get('recomp')), PIL=pil,
                               UPB=max(16, triton.next_power_of_2(B)), PSC=bool(_F3_CFG.get('psc')),
                               PF=int(_F3_CFG.get('pf', 0)) if hw else 0, PFS=int(_F3_CFG.get('pfs', 1)),
                             ABL=int(_F3_CFG.get('abl', 0)), NTB=int(_F3_CFG.get('ntb', 0)), NTO=int(_F3_CFG.get('nto', 0)),
                             NTPF=int(_F3_CFG.get('ntpf', 0)) if hw else 0, QPF=int(_F3_CFG.get('qpf', 0)),
                             NMF=int(_F3_CFG.get('nmf', 0)) if pil else 0, PDLC=spc, **opts)
    if spc:
        raise NotImplementedError  # trim: path outside the launch census
    return out


# ================= f4: item5-fv7-w4 — strict Gluon full verify, prefix _f4_ (derived from the seed's _x3_ pair kernel) =========
# Changes vs _x3__ver (pair mode, ord=1, lsum=0, bf16 P/V; strict): (1) the 5.47/8*log2e query factor is folded into the E4M3
# query rounding; (2) runtime in-kernel branch on k_scale == 1: the score tile then comes out of the FP8 wgmma directly in log2
# units and P = 2^S (fixed reference 0, range-safe for unit-RMS q/k exactly like the seed's reference 16) -> no per-element FFMA;
# k_scale != 1 runs the seed's P = 2^(S*k_scale - 16).  FP32 S, FP32 exp (MUFU ex2.f32), FP32 row sums of the unrounded P, P bf16
# only as the P.V operand, FP32 O; split partials o = A/l and weight l*2^(ref-16), both FP32; fixed-order merges (seed logic).
try:
    from triton.experimental.gluon import language as _f4_gl
    _F4_OK = True
except Exception:  # pragma: no cover
    _F4_OK = False

_F4_CFG = dict(enable=True, cps=2, stages=4, vbuf=2, maxnreg=None, group=12, min_chunk=64, lref=16.0, kfast=True, batches=(16, 32))
_F4_ANYCAP = False
_F4_STATE = {}

if _F4_OK:
    gl = _f4_gl


def _f4__cap():
    if 'cap' not in _F4_STATE:
        try:
            _F4_STATE['cap'] = torch.cuda.get_device_capability() if torch.cuda.is_available() and (not _c3__INTERP_MODE) else None
        except Exception:
            raise NotImplementedError  # trim: path outside the launch census
    return _F4_STATE['cap']


def _f4_owns(cfg, data):
    if not (_F4_OK and _F4_CFG['enable']) or _c3__INTERP_MODE:
        return False
    dev = data['qkv'].device
    if dev.type != 'cuda':
        raise NotImplementedError  # trim: path outside the launch census
    cap = _f4__cap()
    if cap is None:
        raise NotImplementedError  # trim: path outside the launch census
    if not (tuple(cap) == (9, 0) or _F4_ANYCAP):
        return False
    if cfg['window'] or cfg['q_len'] != 8 or cfg['head_dim'] != 64 or cfg['num_kv_heads'] % 2:
        return False
    if cfg['num_q_heads'] // cfg['num_kv_heads'] != 8 or cfg['num_q_heads'] % cfg['num_kv_heads']:
        raise NotImplementedError  # trim: path outside the launch census
    return cfg['num_kv_heads'] == 2 and cfg['num_q_heads'] == 16 and cfg['batch'] in _F4_CFG['batches']


# (fv7 merge) per-shape defaults
_F3_ON = True  # (integ7) switches for the H200 pick bench
_F4_ON = True
# (integ7) fd16/fd32: fd7's H200 same-job A/B (item5-1026141904-ztn) measured the d2f6 flat partition SLOWER than the seed's
# _s4_ path (fd16 91.8 vs 89.4, fd32 170.8 vs 168.0 us) -> _FD_FLAT False restores the seed's W3_FULL_DEC exactly (no flat, no xlarge).
_FD_FLAT = False
if not _FD_FLAT:
    W3_FULL_DEC.pop("xlarge", None)
    W3_FULL_DEC["large"] = {"cta_per_sm": 2, "block_n": 64, "warps": 4, "stages": 7, "maxnreg": None, "swap": False, "lean": True,
                            "x": True, "vx": True, "kx": False, "fixch": True, "npf": 2}
_F3_CFG.update(nh=1, cps=4, maxnreg=128, prop=True, pil=True, psc=True, unr=2)
_F4_CFG.update(kfast=False, batches=(32,))


# ================= f4: item5-fv7-w4 — strict Gluon full verify, prefix _l8_ (derived from the seed's _x3_ pair kernel) =========
# Changes vs _x3__ver (pair mode, ord=1, lsum=0, bf16 P/V; strict): (1) the 5.47/8*log2e query factor is folded into the E4M3
# query rounding; (2) runtime in-kernel branch on k_scale == 1: the score tile then comes out of the FP8 wgmma directly in log2
# units and P = 2^S (fixed reference 0, range-safe for unit-RMS q/k exactly like the seed's reference 16) -> no per-element FFMA;
# k_scale != 1 runs the seed's P = 2^(S*k_scale - 16).  FP32 S, FP32 exp (MUFU ex2.f32), FP32 row sums of the unrounded P, P bf16
# only as the P.V operand, FP32 O; split partials o = A/l and weight l*2^(ref-16), both FP32; fixed-order merges (seed logic).
try:
    from triton.experimental import gluon as _l8_gluon
    from triton.experimental.gluon import language as _l8_gl
    from triton.experimental.gluon.language.nvidia import hopper as _l8_hop
    _L8_OK = True
except Exception:  # pragma: no cover
    _L8_OK = False

_CTL30_PV0E = tl.constexpr(0)
_RA_MB = tl.constexpr(1)  # (N16) 1: the V16 fence/barrier B3 doubles as the next tile's cp.async publish barrier (2 bar.sync per tile)  # (ctl30 E2) l8 tile schedule: PV(h0) before softmax(h1)
_L8D = tl.constexpr(75)  # (l8diet) steady-loop instruction diet: bit0 MR uniform-remainder row mask, bit1 PV4 permuted page-id ring (LDS.128)
_L8_CFG = dict(enable=True, cps=2, stages=4, vbuf=2, maxnreg=None, group=12, min_chunk=64, lref=0.0, kfast=-1, batches=(32,),
               ptd=0, ptr=8, abl=0, fin2=True, guard=True, bal=False, scap=32,
               tope=True, tord=6, i32=True, nm=False)  # (l8spill) steady-loop issue: int32 offsets / no row mask  # (fvsched+fvsplit) TOP-E allocation + full-slot split-first diagonal, PAGE1 only
_L8_ANYCAP = False
_L8_ON = True  # (fv8b) one module-level switch for the integrator
_L8_TS = [None]  # diagnostic: an int64 cuda tensor [units*S*8] -> per-CTA %globaltimer trace (bench only)
_L8_WS = {}
_L8_STATE = {}

if _L8_OK:
    gl = _l8_gl

    @_l8_gluon.jit
    def _l8__ex2(x):
        return gl.inline_asm_elementwise('ex2.approx.ftz.f32 $0, $1;', '=r,r', [x], dtype=gl.float32, is_pure=True, pack=1)

    @_l8_gluon.jit
    def _l8__cpwait(N: gl.constexpr):
        # (ctl30 E8) cp.async.wait_group N only (no CTA barrier); N is a compile-time constant
        if N == 1:
            gl.inline_asm_elementwise('cp.async.wait_group 1;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        elif N == 2:
            gl.inline_asm_elementwise('cp.async.wait_group 2;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        elif N == 3:
            gl.inline_asm_elementwise('cp.async.wait_group 3;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        elif N == 4:
            gl.inline_asm_elementwise('cp.async.wait_group 4;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        elif N == 5:
            gl.inline_asm_elementwise('cp.async.wait_group 5;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        else:
            gl.inline_asm_elementwise('cp.async.wait_group 6;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)

    @_l8_gluon.jit
    def _l8__fence_gpu():
        gl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)

    @_l8_gluon.jit
    def _l8__now():
        return gl.inline_asm_elementwise('mov.u64 $0, %globaltimer;', '=l', [], dtype=gl.int64, is_pure=False, pack=1)

    @_l8_gluon.jit
    def _l8__smid():
        return gl.inline_asm_elementwise('mov.u32 $0, %smid;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)

    @_l8_gluon.jit
    def _l8__rms(x):
        return x * gl.rsqrt(gl.sum(x * x, axis=1) / 64.0 + 1e-05)[:, None]

    @_l8_gluon.jit
    def _l8__e4m3(x):
        return gl.minimum(gl.maximum(x, -448.0), 448.0).to(gl.float8e4nv)

    @_l8_gluon.jit
    def _l8__issue(k_ring, v_ring, st, kc_ptr, vc_ptr, phys, t, c1, h0, rk, ck, KVW: gl.constexpr, PAGE: gl.constexpr,
                   I32: gl.constexpr = False, NM: gl.constexpr = False):
        # (l8spill) I32 (= 'pb'): steady-loop issue as per-thread column base + 64-bit row offset (int64 math, no size limit);
        # NM (diag, NEGATIVE on B200: masked rows -> one hot row): no row mask
        roff = (phys.to(gl.int64) * PAGE + t % PAGE) * KVW + h0 * 64
        if NM:
            # per-thread column bases (loop-invariant) + the row offset: one IMAD.WIDE per row per cache
            kb = kc_ptr + (h0 * 64 + ck)
            vb = vc_ptr + (h0 * 64 + ck)
            ro = (phys.to(gl.int64) * PAGE + t % PAGE) * KVW
            _l8_hop.async_copy.async_load(k_ring.index(st), kb[None, :] + ro[:, None])
            _l8_hop.async_copy.async_load(v_ring.index(st), vb[None, :] + ro[:, None])
        elif I32:
            # (l8spill pb) steady loop, masked: per-thread column bases + row offset -> one IMAD.WIDE per row per cache
            kb = kc_ptr + (h0 * 64 + ck)
            vb = vc_ptr + (h0 * 64 + ck)
            ro = (phys.to(gl.int64) * PAGE + t % PAGE) * KVW
            tv = t < c1
            m = tv[:, None] & (ck[None, :] >= 0)
            _l8_hop.async_copy.async_load(k_ring.index(st), kb[None, :] + ro[:, None], mask=m)
            _l8_hop.async_copy.async_load(v_ring.index(st), vb[None, :] + ro[:, None], mask=m)
        else:
            off = roff[:, None] + ck[None, :]
            tv = t < c1
            m = tv[:, None] & (ck[None, :] >= 0)
            _l8_hop.async_copy.async_load(k_ring.index(st), kc_ptr + off, mask=m)
            _l8_hop.async_copy.async_load(v_ring.index(st), vc_ptr + off, mask=m)
        _l8_hop.async_copy.commit_group()

    @_l8_gluon.jit
    def _l8__issue_mr(k_ring, v_ring, st, kc_ptr, vc_ptr, phys, t, rem, h0, rk, ck, KVW: gl.constexpr, PAGE: gl.constexpr):
        # (l8diet MR) = _l8__issue I32 form with the row mask t < c1 written as rk < rem, rem = c1 - (tile base) (uniform scalar):
        # t = base + rk exactly, so the predicate is identical; one ISETP per row against a uniform register, no per-row VIADD
        kb = kc_ptr + (h0 * 64 + ck)
        vb = vc_ptr + (h0 * 64 + ck)
        ro = (phys.to(gl.int64) * PAGE + t % PAGE) * KVW
        if (_L8D // 8) % 2 == 1 and PAGE == 1:
            m = (gl.zeros_like(rk) < rem)[:, None] & (ck[None, :] >= 0)
        else:
            m = (rk < rem)[:, None] & (ck[None, :] >= 0)
        _l8_hop.async_copy.async_load(k_ring.index(st), kb[None, :] + ro[:, None], mask=m)
        _l8_hop.async_copy.async_load(v_ring.index(st), vb[None, :] + ro[:, None], mask=m)
        _l8_hop.async_copy.commit_group()

    @_l8_gluon.jit
    def _l8__pids(ring, slot):
        # page ids of the issued tile, in SliceLayout(1, BLKV) (thread rows r, r+16, r+32, r+48)
        if (_L8D // 2) % 2 == 1:
            # (l8diet PV4) slot position 4a + k holds the id of row 16k + a: each thread's 4 ids are contiguous (one LDS.128)
            x = ring.index(slot).reshape([16, 4]).load(gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0]))
            y = gl.reshape(gl.permute(x, (1, 0)), [64])
            return gl.convert_layout(y, gl.SliceLayout(1, gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])))
        else:
            return ring.index(slot).load(gl.SliceLayout(1, gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])))

    @_l8_gluon.jit
    def _l8__pperm(e):
        # ring position e -> tile row whose page id it stores (identity unless PV4)
        if (_L8D // 2) % 2 == 1:
            return (e % 4) * 16 + e // 4
        else:
            return e

    @_l8_gluon.jit
    def _l8__v16(v8):
        # (ctl-29 d1) e4m3 -> bf16 = v * 2^-120 by bit placement (natural column order; 6 integer ops per 4 values:
        # PRMT byte + sign-replicate, SHL 4, AND 0x87F087F0 -> sign | eeeemmm into the low exponent / high mantissa bits).
        # The 2^120 is restored ONCE per split on the FP32 accumulators (_l8__run); the fixed reference is lowered by
        # 30 (P' = P * 2^30, _L8_CFG['lref'] = -30) so that every product a split's row max contributes stays an FP32
        # normal (>= 2^-90 |v|). Seed: F2FP e4m3->f16, HADD2 f16->f32 x2, F2FP f32->bf16 (4 instr per 2 values -> 3).
        return gl.inline_asm_elementwise(
            "{\n.reg .b32 t, u;\n"
            "prmt.b32 t, $2, 0, 0x9180;\nprmt.b32 u, $2, 0, 0xB3A2;\n"
            "shl.b32 t, t, 4;\nshl.b32 u, u, 4;\n"
            "and.b32 $0, t, 0x87F087F0;\nand.b32 $1, u, 0x87F087F0;\n}",
            "=r,=r,r", [v8.to(gl.uint8, bitcast=True)], dtype=gl.bfloat16, is_pure=True, pack=4)

    @_l8_gluon.jit
    def _l8__ex3(x, KF: gl.constexpr):
        if KF < 0:
            return x
        else:
            return _l8__ex2(x)

    @_l8_gluon.jit
    def _l8__lpb(l, p, POP: gl.constexpr, KF: gl.constexpr):
        # (LGc) KF < 0: PRMT packs the low 16 bits of two y as BF16 P; l is not summed (L = max|A| at chunk end)
        if KF < 0:
            return (l, gl.convert_layout(gl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x5410;', '=r,r,r', [p], dtype=gl.bfloat16,
                                                                   is_pure=True, pack=2), POP))
        else:
            return (l + gl.sum(gl.reshape(p, [64, 8, 8]), axis=1), gl.convert_layout(p.to(gl.bfloat16), POP))

    @_l8_gluon.jit
    def _l8__p(s, sc, lref, t0, c1, MS: gl.constexpr, MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, KF: gl.constexpr,
               RR: gl.constexpr):
        # FP32 P.  KF=1 (k_scale == 1, runtime branch): the E4M3 query carries 5.47/8*log2e, so s IS the score in log2 units and
        # P = 2^s (fixed reference 0: |s| <= |q||k| ~ 64 for unit-RMS q, k -> P, l, O stay inside the FP32/BF16 range);
        # KF=0: P = 2^(s*k_scale - lref) (the seed's fixed reference)
        z = 0.0
        if KF < 0:
            # (LGc) y = 2^23 - 6 + 128 (x + 127): the BF16 code of 2^x (Mitchell, centred) in its low 16 bits
            x = s * (sc * 128.0) + ((127.0 - lref) * 128.0 + 8388602.0)
            z = 8388608.0
        elif KF == 1:
            x = s
        elif RR == 1:
            # (fv8b guard rerun) per-row FP32 reference = the exact row max of s*k_scale over the split -> every P <= 1
            x = s * sc - lref[:, None]
        else:
            x = s * sc - lref
        if MODE == 2:
            cols = gl.arange(0, 64, layout=gl.SliceLayout(0, MS))
            rows = gl.arange(0, 64, layout=gl.SliceLayout(1, MS))
            ok = (cols[None, :] <= (rows // G)[:, None]) & (cols[None, :] < L)
            p = gl.where(ok, _l8__ex3(x, KF), z)
        elif MODE == 1:
            cols = gl.arange(0, 64, layout=gl.SliceLayout(0, MS))
            p = gl.where((t0 + cols < c1)[None, :], _l8__ex3(x, KF), z)
        else:
            p = _l8__ex3(x, KF)
        return p

    @_l8_gluon.jit
    def _l8__tile(q0, q1, kst, vst, v16a, v16b, vb, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, t0, c1,
                  MS: gl.constexpr, MO: gl.constexpr, POP: gl.constexpr, BLV: gl.constexpr,
                  MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, MMAV: gl.constexpr, KF: gl.constexpr, VBUF: gl.constexpr,
                  RR: gl.constexpr):
        # the seed's x3 ORD=1 schedule: QK(h0) async | retire PV(i-1) | V e4m3->bf16 into smem | QK(h1) async | softmax(h0) |
        # softmax(h1) | PV(h0), PV(h1) async (left in flight into the next step, retired by its wait(1))
        if MMAV == 3 and _CTL30_PV0E:
            # (ctl30 E2) same math, PV(h0) issued right after softmax(h0) so it runs under softmax(h1); the V16 fence + CTA
            # barrier move from before the PVs to right after the V16 stores (same count per step)
            vd0 = v16a.index(vb)
            vd1 = v16b.index(vb)
            zs = gl.zeros([64, 64], gl.float32, MS)
            s0 = _l8_hop.warpgroup_mma(q0, kst.slice(0, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
            if VBUF == 1:
                a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(1, deps=[a0, a1, p0b, p1b])
                gl.barrier()
            elif _CTL30_PV0E == 1:
                a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(1, deps=[a0, a1, p0b, p1b])
            # (ctl30 E3, _CTL30_PV0E == 2) VBUF 2: the V16 buffer written now was last read by PV(i-2) (retired one step ago), so
            # PV(i-1) is retired by the in-order wait(0) for QK(h0) below instead -> the V convert overlaps PV(i-1)'s tail
            vd0.store(_l8__v16(vst.slice(0, 64, 1).load(BLV)))
            vd1.store(_l8__v16(vst.slice(64, 64, 1).load(BLV)))
            if _CTL30_PV0E >= 4:
                # (ctl30 E9) QK(h1) issued BEFORE the V16 fence + barrier: every read of this K stage precedes the barrier, so
                # Triton's shared-memory barrier analysis needs no extra bar.sync before the next refill of the stage
                s1 = _l8_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                _l8_hop.fence_async_shared()
                gl.barrier()
                s0, a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(1, deps=[s0, a0, a1, p0b, p1b])
            else:
                _l8_hop.fence_async_shared()
                gl.barrier()
                s0, a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(0, deps=[s0, a0, a1, p0b, p1b])
                s1 = _l8_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
            p0 = _l8__p(s0, sc, r0, t0, c1, MS, MODE, G, L, KF, RR)
            l0, p0b = _l8__lpb(l0, p0, POP, KF)
            a0 = _l8_hop.warpgroup_mma(p0b, vd0, a0, is_async=True)
            s1 = _l8_hop.warpgroup_mma_wait(1, deps=[s1])
            p1 = _l8__p(s1, sc, r1, t0, c1, MS, MODE, G, L, KF, RR)
            l1, p1b = _l8__lpb(l1, p1, POP, KF)
            a1 = _l8_hop.warpgroup_mma(p1b, vd1, a1, is_async=True)
        else:
            vd0 = v16a.index(vb)
            vd1 = v16b.index(vb)
            if MMAV == 3:
                zs = gl.zeros([64, 64], gl.float32, MS)
                s0 = _l8_hop.warpgroup_mma(q0, kst.slice(0, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                if (_L8D // 128) % 2 == 1 or ((_L8D // 256) % 2 == 1 and VBUF == 2):
                    # (l8diet Q1E-2) QK(h1) right behind QK(h0); wait(2) retires PV(i-1) only
                    s1 = _l8_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                if (_L8D // 32) % 2 == 1 and VBUF == 1 and MODE != 2:
                    pass  # (l8diet VM) PV(i-1) already retired before the step's CTA barrier (_l8__step)
                elif (_L8D // 256) % 2 == 1 and VBUF == 2:
                    pass  # (l8diet Q1E-3) PV(i-1) retired by the wait(1) after the V16 stores
                elif (_L8D // 128) % 2 == 1:
                    a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(2, deps=[a0, a1, p0b, p1b])
                    if VBUF == 1:
                        gl.barrier()
                else:
                    a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(1, deps=[a0, a1, p0b, p1b])
                    if VBUF == 1:
                        # single V buffer: every warp's share of PV(i-1) (which reads it) must retire before anyone overwrites it
                        gl.barrier()
                vd0.store(_l8__v16(vst.slice(0, 64, 1).load(BLV)))
                vd1.store(_l8__v16(vst.slice(64, 64, 1).load(BLV)))
                if (_L8D // 256) % 2 == 1 and VBUF == 2:
                    s0, a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(1, deps=[s0, a0, a1, p0b, p1b])
                elif (_L8D // 128) % 2 == 1:
                    s0 = _l8_hop.warpgroup_mma_wait(1, deps=[s0])
                elif (_L8D // 64) % 2 == 1:
                    # (l8diet Q1E-1) QK(h1) issued before the wait that retires QK(h0)
                    s1 = _l8_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                    s0 = _l8_hop.warpgroup_mma_wait(1, deps=[s0])
                else:
                    s0 = _l8_hop.warpgroup_mma_wait(0, deps=[s0])
                    s1 = _l8_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                p0 = _l8__p(s0, sc, r0, t0, c1, MS, MODE, G, L, KF, RR)
                s1 = _l8_hop.warpgroup_mma_wait(0, deps=[s1])
                p1 = _l8__p(s1, sc, r1, t0, c1, MS, MODE, G, L, KF, RR)
            else:
                KOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MS, k_width=4)
                zs = gl.zeros([64, 64], gl.float32, MS)
                s0 = _l8_hop.mma_v2(q0, kst.slice(0, 64, 1).permute((1, 0)).load(KOP), zs)
                s1 = _l8_hop.mma_v2(q1, kst.slice(64, 64, 1).permute((1, 0)).load(KOP), zs)
                vd0.store(_l8__v16(vst.slice(0, 64, 1).load(BLV)))
                vd1.store(_l8__v16(vst.slice(64, 64, 1).load(BLV)))
                p0 = _l8__p(s0, sc, r0, t0, c1, MS, MODE, G, L, KF, RR)
                p1 = _l8__p(s1, sc, r1, t0, c1, MS, MODE, G, L, KF, RR)
            # FP32 row sums of the unrounded FP32 P (CUDA-core FADDs), thread-local: wgmma acc column = 8*j + 2*(lane%4) + e, so the
            # sum over j stays inside the thread; the cross-lane (quad) reduction happens once after the loop
            l0, p0b = _l8__lpb(l0, p0, POP, KF)
            l1, p1b = _l8__lpb(l1, p1, POP, KF)
            if MMAV == 3:
                _l8_hop.fence_async_shared()
                gl.barrier()
                a0 = _l8_hop.warpgroup_mma(p0b, vd0, a0, is_async=True)
                a1 = _l8_hop.warpgroup_mma(p1b, vd1, a1, is_async=True)
            else:
                VOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MO, k_width=2)
                gl.barrier()
                a0 = _l8_hop.mma_v2(p0b, vd0.load(VOP), a0)
                a1 = _l8_hop.mma_v2(p1b, vd1.load(VOP), a1)
        return a0, a1, p0b, p1b, l0, l1

    @_l8_gluon.jit
    def _l8__step(i, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                  kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR: gl.constexpr, KVW: gl.constexpr, PAGE: gl.constexpr, STAGES: gl.constexpr, VBUF: gl.constexpr,
                  MS: gl.constexpr, MO: gl.constexpr, POP: gl.constexpr, BLV: gl.constexpr,
                  MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, MMAV: gl.constexpr, KF: gl.constexpr,
                  PTD: gl.constexpr, ABL: gl.constexpr, RR: gl.constexpr, I32: gl.constexpr = False, NM: gl.constexpr = False):
        # refill the stage freed by tile i-1 (all its readers passed the barrier inside _l8__tile).
        # (fv8b) page indices are prefetched PTD tiles ahead of this issue (register ring p1..pPTD; p1 = this issue's tile):
        # the page-table round trip is off the per-step dependency chain (was 1 step ahead = one DRAM latency per step).
        if PTD == 0:
            # (fv8b PM ring) page ids of the tile issued now come from the smem id ring (landed with an older cp.async group,
            # made visible by the previous step's wait + barrier); ids for the tile PTR-1 issues ahead are fetched by cp.async
            # IN THE SAME commit group as this tile's K/V -> no LDG in the steady loop (a MEMBAR.ALL.CTA in fence_async_shared
            # would wait for it), the page-table round trip overlaps PTR-1 steps.
            pc = _l8__pids(pt_ring, (i + STAGES - 1) % PTR)
            if _L8D % 2 == 1 and I32 and not NM:
                _l8__issue_mr(k_ring, v_ring, (i + STAGES - 1) % STAGES, kc_ptr, vc_ptr, pc, tn, c1 - (c0 + (i + STAGES - 1) * 64), h0, rk, ck, KVW, PAGE)
            else:
                _l8__issue(k_ring, v_ring, (i + STAGES - 1) % STAGES, kc_ptr, vc_ptr, pc, tn, c1, h0, rk, ck, KVW, PAGE, I32, NM)
            tn = tn + 64
        else:
            _l8__issue(k_ring, v_ring, (i + STAGES - 1) % STAGES, kc_ptr, vc_ptr, p1, tn, c1, h0, rk, ck, KVW, PAGE)
            tn = tn + 64
            tf = tn + (PTD - 1) * 64
            pf = gl.load(ptb + tf // PAGE, mask=tf < c1, other=0)
        if PTD == 0:
            pass
        elif PTD == 1:
            p1 = pf
        elif PTD == 2:
            p1 = p2
            p2 = pf
        elif PTD == 3:
            p1 = p2
            p2 = p3
            p3 = pf
        else:
            p1 = p2
            p2 = p3
            p3 = p4
            p4 = pf
        if (_L8D // 32) % 2 == 1 and VBUF == 1 and MMAV == 3 and ABL == 0:
            # (l8diet VM) retire PV(i-1) (the only reader of the single V16 buffer) before the barrier below
            a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(0, deps=[a0, a1, p0b, p1b])
        if True:  # (ctl30 W) seed tile schedule + barrier-free cp.async wait
            # (ctl30 E8) per-thread cp.async.wait_group WITHOUT Gluon's implied bar.sync: wait own groups -> proxy fence ->
            # ONE CTA barrier (the CUTLASS cp_async_wait + fence_view_async_shared + __syncthreads pattern); 2 bar.sync/step, not 3
            _l8__cpwait(STAGES - 1)
        else:
            _l8_hop.async_copy.wait_group(STAGES - 1)
        # each thread makes its completed cp.async bytes visible to the async proxy BEFORE the CTA barrier
        _l8_hop.fence_async_shared()
        gl.barrier()
        if PTD == 0:
            # ids of tile i+STAGES-1+PD (PD = PTR-1), written into the slot read by the previous step's issue (that read is
            # ordered by the barrier just passed); committed with the NEXT step's K/V group, complete >= 1 step before use
            # (needs PTR >= STAGES + 2). Placed after the barrier so no extra CTA barrier is needed for the slot reuse.
            PD: gl.constexpr = PTR - 1
            LP: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
            tq = c0 + (i + STAGES - 1 + PD) * 64 + _l8__pperm(gl.arange(0, 64, layout=LP))
            if (_L8D // 8) % 2 == 1 and PAGE == 1:
                _l8_hop.async_copy.async_load(pt_ring.index((i + STAGES - 1 + PD) % PTR), ptb + gl.minimum(tq, gl.maximum(c1 - 1, 0)))
            else:
                _l8_hop.async_copy.async_load(pt_ring.index((i + STAGES - 1 + PD) % PTR), ptb + tq // PAGE, mask=tq < c1)
        st = i % STAGES
        if ABL == 0:
            a0, a1, p0b, p1b, l0, l1 = _l8__tile(q0, q1, k_ring.index(st), v_ring.index(st), v16a, v16b, i % VBUF,
                                                 a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0 + i * 64, c1, MS, MO, POP, BLV, MODE, G, L, MMAV, KF, VBUF, RR)
        else:
            # timing ablation (wrong output by design): consume one byte per stage so the ring wait stays real
            l0 = l0 + k_ring.index(st).slice(0, 8, 1).load(gl.BlockedLayout([1, 8], [32, 1], [4, 1], [1, 0])).to(gl.float32).sum(axis=1).sum(axis=0) * 0.0
            gl.barrier()
        return a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn

    @_l8_gluon.jit
    def _l8__newk(qkv_ptr, b, h0, rk, ck, kscale, L: gl.constexpr, ROW: gl.constexpr, HQ: gl.constexpr):
        # the block's L new K rows of both heads: per-head rmsnorm (FP32) -> / k_scale -> E4M3 (exactly the stored values)
        # rk = arange(0, L): an EXACT [L, 128] tile (no dead rows: a 64-row masked tile let ptxas pack the dead rows' E4M3 bytes with
        # F2FP ...MERGE_C from an unrelated register -> garbage / possible NaN bytes in smem; item13-mtv16 finding)
        kx = gl.load(qkv_ptr + (b * L + rk).to(gl.int64)[:, None] * ROW + (HQ * 64 + h0 * 64) + ck[None, :]).to(gl.float32)
        sq = kx * kx
        ss0 = gl.sum(gl.where(ck[None, :] < 64, sq, 0.0), axis=1)
        ss1 = gl.sum(gl.where(ck[None, :] >= 64, sq, 0.0), axis=1)  # (integ7) per-head sum: no (total - head0) cancellation
        r0 = gl.rsqrt(ss0 / 64.0 + 1e-05)
        r1 = gl.rsqrt(ss1 / 64.0 + 1e-05)
        return _l8__e4m3(kx * gl.where(ck[None, :] < 64, r0[:, None], r1[:, None]) / kscale)

    @_l8_gluon.jit
    def _l8__rowmax(s, m, sc, t0, c1, MS: gl.constexpr, MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr):
        x = s * sc
        cols = gl.arange(0, 64, layout=gl.SliceLayout(0, MS))
        if MODE == 2:
            rows = gl.arange(0, 64, layout=gl.SliceLayout(1, MS))
            ok = (cols[None, :] <= (rows // G)[:, None]) & (cols[None, :] < L)
        else:
            ok = (t0 + cols < c1)[None, :] & (x == x)
        return gl.maximum(m, gl.max(gl.where(ok, x, float('-inf')), axis=1))

    @_l8_gluon.jit
    def _l8__maxpass(qkv_ptr, kc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, k_ring, sc, kscale,
                     L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S,
                     MMAV: gl.constexpr, MS: gl.constexpr, ALIAS: gl.constexpr = False):
        # (fv8b guard) exact FP32 row max of s * k_scale over every key of this split (+ the new tokens on the last split),
        # same FP8 QK MMA as the main pass. Plain one-stage loop (runs only when the range guard trips).
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        KVW: gl.constexpr = HKV * 64
        BLKV: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
        rk = gl.arange(0, BN, layout=gl.SliceLayout(1, BLKV))
        ck = gl.arange(0, 128, layout=gl.SliceLayout(0, BLKV))
        m0 = gl.full([64], float('-inf'), gl.float32, gl.SliceLayout(1, MS))
        m1 = gl.full([64], float('-inf'), gl.float32, gl.SliceLayout(1, MS))
        zs = gl.zeros([64, 64], gl.float32, MS)
        if ALIAS:
            kst = k_ring.index(0).slice(0, 64, 0)
        else:
            kst = k_ring.index(0)
        for i in range(nt):
            t = c0 + i * BN + rk
            tv = t < c1
            pg = gl.load(ptb + t // PAGE, mask=tv, other=0)
            roff = (pg.to(gl.int64) * PAGE + t % PAGE) * KVW + h0 * 64
            kt = gl.load(kc_ptr + roff[:, None] + ck[None, :], mask=tv[:, None] & (ck[None, :] >= 0), other=0.0)
            gl.barrier()
            kst.store(kt)
            _l8_hop.fence_async_shared()
            gl.barrier()
            if MMAV == 3:
                s0 = _l8_hop.warpgroup_mma(q0, kst.slice(0, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                s0 = _l8_hop.warpgroup_mma_wait(0, deps=[s0])
                s1 = _l8_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                s1 = _l8_hop.warpgroup_mma_wait(0, deps=[s1])
            else:
                KOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MS, k_width=4)
                s0 = _l8_hop.mma_v2(q0, kst.slice(0, 64, 1).permute((1, 0)).load(KOP), zs)
                s1 = _l8_hop.mma_v2(q1, kst.slice(64, 64, 1).permute((1, 0)).load(KOP), zs)
            m0 = _l8__rowmax(s0, m0, sc, c0 + i * BN, c1, MS, 1, G, L)
            m1 = _l8__rowmax(s1, m1, sc, c0 + i * BN, c1, MS, 1, G, L)
        if s == S - 1:
            rk8 = gl.arange(0, L, layout=gl.SliceLayout(1, BLKV))
            kn = _l8__newk(qkv_ptr, b, h0, rk8, ck, kscale, L, ROW, HQ)
            gl.barrier()
            kst.slice(0, L, 0).store(kn)  # rows >= L keep finite stale cache data (masked to -inf in the row max)
            _l8_hop.fence_async_shared()
            gl.barrier()
            if MMAV == 3:
                s0 = _l8_hop.warpgroup_mma(q0, kst.slice(0, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                s0 = _l8_hop.warpgroup_mma_wait(0, deps=[s0])
                s1 = _l8_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
                s1 = _l8_hop.warpgroup_mma_wait(0, deps=[s1])
            else:
                KOP2: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MS, k_width=4)
                s0 = _l8_hop.mma_v2(q0, kst.slice(0, 64, 1).permute((1, 0)).load(KOP2), zs)
                s1 = _l8_hop.mma_v2(q1, kst.slice(64, 64, 1).permute((1, 0)).load(KOP2), zs)
            m0 = _l8__rowmax(s0, m0, sc, 0, 0, MS, 2, G, L)
            m1 = _l8__rowmax(s1, m1, sc, 0, 0, MS, 2, G, L)
        gl.barrier()
        # rows whose every score is non-finite keep a finite reference (their P is NaN/0 anyway; the merge stays finite)
        m0 = gl.where((m0 > float('-inf')) & (m0 < float('inf')), m0, 0.0)
        m1 = gl.where((m1 > float('-inf')) & (m1 < float('inf')), m1, 0.0)
        return m0, m1

    @_l8_gluon.jit
    def _l8__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, k_ring, v_ring, v16a, v16b, pt_ring, sc, kscale, vscale, r0, r1,
                 L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S,
                 STAGES: gl.constexpr, VBUF: gl.constexpr, MMAV: gl.constexpr, KF: gl.constexpr,
                 PTD: gl.constexpr, ABL: gl.constexpr, RR: gl.constexpr, PTR: gl.constexpr, I32: gl.constexpr = False, NM: gl.constexpr = False,
                 QH: gl.constexpr = False, DS: gl.constexpr = False):
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        KVW: gl.constexpr = HKV * 64
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        BLKV: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
        BLV: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
        if MMAV == 3:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
        else:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
        POP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MO, k_width=2)
        rk = gl.arange(0, BN, layout=gl.SliceLayout(1, BLKV))
        ck = gl.arange(0, 128, layout=gl.SliceLayout(0, BLKV))
        if PTD == 0:
            # id-ring prologue: group A = ids of tiles STAGES-1 .. STAGES-2+PTR-1 (consumed by steps 0 .. PTR-2); needs PTR >= STAGES + 2
            LPp: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
            for j in gl.static_range(PTR - 1):
                tq = c0 + (STAGES - 1 + j) * BN + _l8__pperm(gl.arange(0, 64, layout=LPp))
                if (_L8D // 8) % 2 == 1 and PAGE == 1:
                    _l8_hop.async_copy.async_load(pt_ring.index((STAGES - 1 + j) % PTR), ptb + gl.minimum(tq, gl.maximum(c1 - 1, 0)))
                else:
                    _l8_hop.async_copy.async_load(pt_ring.index((STAGES - 1 + j) % PTR), ptb + tq // PAGE, mask=tq < c1)
            _l8_hop.async_copy.commit_group()
        for j in gl.static_range(STAGES - 1):
            tj = c0 + j * BN + rk
            pj = gl.load(ptb + tj // PAGE, mask=tj < c1, other=0)
            _l8__issue(k_ring, v_ring, j, kc_ptr, vc_ptr, pj, tj, c1, h0, rk, ck, KVW, PAGE)
        if QH:
            # (fvmemgap QH) q prologue AFTER the first K/V tiles are issued: q0/q1 arrive as the raw bf16 query rows (loaded at
            # CTA entry); rmsnorm -> E4M3 -> wgmma A registers now, in the shadow of the K/V round trip (same values as the seed)
            QOPH: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
            q0 = gl.convert_layout(_l8__e4m3(_l8__rms(q0.to(gl.float32))), QOPH)
            q1 = gl.convert_layout(_l8__e4m3(_l8__rms(q1.to(gl.float32))), QOPH)
        if PTD == 0:
            # group A (issued first) has landed once at most STAGES-1 groups are pending; the barrier publishes it CTA-wide
            _l8_hop.async_copy.wait_group(STAGES - 1)
            gl.barrier()
        tn = c0 + (STAGES - 1) * BN + rk
        if PTD == 0:
            p1 = gl.zeros_like(rk)
        else:
            p1 = gl.load(ptb + tn // PAGE, mask=tn < c1, other=0)
        p2 = p1
        p3 = p1
        p4 = p1
        if PTD >= 2:
            p2 = gl.load(ptb + (tn + BN) // PAGE, mask=tn + BN < c1, other=0)
        if PTD >= 3:
            p3 = gl.load(ptb + (tn + 2 * BN) // PAGE, mask=tn + 2 * BN < c1, other=0)
        if PTD >= 4:
            p4 = gl.load(ptb + (tn + 3 * BN) // PAGE, mask=tn + 3 * BN < c1, other=0)
        if MMAV == 3:
            a0 = _l8_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
            a1 = _l8_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
        else:
            a0 = gl.zeros([64, 64], gl.float32, MO)
            a1 = gl.zeros([64, 64], gl.float32, MO)
        p0b = gl.zeros([64, 64], gl.bfloat16, POP)
        p1b = gl.zeros([64, 64], gl.bfloat16, POP)
        l0 = gl.sum(gl.reshape(gl.zeros([64, 64], gl.float32, MS), [64, 8, 8]), axis=1)
        l1 = gl.sum(gl.reshape(gl.zeros([64, 64], gl.float32, MS), [64, 8, 8]), axis=1)
        nfull = (c1 - c0) // BN
        if (_L8D // 4) % 2 == 1 and I32:
            # (l8diet U2) same steps in the same order, two per trip: ring indices i % VBUF are constants, i % STAGES / i % PTR half-known
            for i2 in range(nfull // 2):
                a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(2 * i2, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                             kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 0, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
                a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(2 * i2 + 1, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                             kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 0, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
            if nfull % 2 == 1:
                a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(nfull - 1, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                             kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 0, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
        else:
            for i in range(nfull):
                a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(i, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                             kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 0, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
        if nfull < nt:
            a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(nfull, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                         kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 1, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
        if PTD == 0:
            _l8_hop.async_copy.commit_group()  # the last step's id copies (never consumed) retire before the ring is reused
        _l8_hop.async_copy.wait_group(0)
        if s == S - 1:
            # the block's own L new tokens: rmsnorm/E4M3, single-writer cache store, one extra causal tile from smem
            gl.barrier()
            # exact [L, 128] new-token tile (no dead rows -> no MERGE_C garbage packing); rows >= L of stage 0 keep the finite
            # cache bytes of an earlier tile: their K columns are masked (P = 0) and their V rows meet P = 0 (finite x 0 = 0)
            rk8 = gl.arange(0, L, layout=gl.SliceLayout(1, BLKV))
            vx = gl.load(qkv_ptr + (b * L + rk8).to(gl.int64)[:, None] * ROW + (HQ * 64 + HKV * 64 + h0 * 64) + ck[None, :]).to(gl.float32)
            kn = _l8__newk(qkv_ptr, b, h0, rk8, ck, kscale, L, ROW, HQ)
            vn = _l8__e4m3(vx / vscale)
            cloc = gl.load(loc_ptr + b * L + rk8).to(gl.int64)
            dst = cloc[:, None] * KVW + h0 * 64 + ck[None, :]
            gl.store(kc_ptr + dst, kn)
            gl.store(vc_ptr + dst, vn)
            k_ring.index(0).slice(0, L, 0).store(kn)
            v_ring.index(0).slice(0, L, 0).store(vn)
            _l8_hop.fence_async_shared()
            gl.barrier()
            a0, a1, p0b, p1b, l0, l1 = _l8__tile(q0, q1, k_ring.index(0), v_ring.index(0), v16a, v16b, nt % VBUF,
                                                 a0, a1, p0b, p1b, l0, l1, sc, r0, r1, 0, 0, MS, MO, POP, BLV, 2, G, L, MMAV, KF, VBUF, RR)
        if MMAV == 3:
            a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(0, deps=[a0, a1, p0b, p1b])
        if DS:  # (fvmemgap DS) accumulators stay in the wgmma layout: the partial store writes them directly (no smem round trip)
            A0 = a0 * 1.329227995784916e+36
            A1 = a1 * 1.329227995784916e+36
        else:
            A0 = gl.convert_layout(a0, BLQ) * 1.329227995784916e+36  # (ctl-29 d1) x 2^120: undo the V bit-placement scale
            A1 = gl.convert_layout(a1, BLQ) * 1.329227995784916e+36
        if KF < 0:
            L0 = gl.convert_layout(gl.max(gl.abs(A0), axis=1) * 1.52587890625e-05, gl.SliceLayout(1, BLQ))
            L1 = gl.convert_layout(gl.max(gl.abs(A1), axis=1) * 1.52587890625e-05, gl.SliceLayout(1, BLQ))
        else:
            L0 = gl.convert_layout(gl.sum(l0, axis=1), gl.SliceLayout(1, BLQ))
            L1 = gl.convert_layout(gl.sum(l1, axis=1), gl.SliceLayout(1, BLQ))
        # (fv8b) LOG-DOMAIN split weights lw = log2(l) + reference (FP32; -inf for an empty split): the merge subtracts the max,
        # so splits with different references (fixed 16 vs a guard rerun's per-row max) combine without overflow
        if KF == 1:
            W0 = gl.log2(L0)
            W1 = gl.log2(L1)
        elif RR == 1:
            W0 = gl.log2(L0) + gl.convert_layout(r0, gl.SliceLayout(1, BLQ))
            W1 = gl.log2(L1) + gl.convert_layout(r1, gl.SliceLayout(1, BLQ))
        else:
            W0 = gl.log2(L0) + r0
            W1 = gl.log2(L1) + r1
        if QH:
            return A0, L0, W0, A1, L1, W1, q0, q1
        else:
            return A0, L0, W0, A1, L1, W1

    # ================= (N16 ring-alias, item37-fresh-ringalias) FP8 K|V stage ring, BF16 V16 written INTO the dead stage =========
    # Storage: STAGES (even) stages of 16 KiB, split by tile parity into two allocations kvA (even tiles) / kvB (odd tiles), each
    # [STAGES/2, 128, 128] e4m3 (NVMMA 128B swizzle, 8-bit); tile j lives in alloc j % 2, index (j % STAGES) // 2 (S even -> the
    # parity of j % STAGES is the parity of j). Stage rows 0..63 = K8 tile (one token per row, cols 0..63 head h0, 64..127 head h0+1),
    # rows 64..127 = V8 tile (same meaning). After QK(h0), QK(h1) of the tile RETIRED in every warp and every warp holds the whole V8
    # tile in registers (CTA barrier B2), the stage is dead and is re-typed (ttg.memdesc_reinterpret, no pointer arithmetic) as
    # V16[128, 64] bf16 (NVMMA 128B swizzle, 16-bit): rows 0..63 = V16 head h0 (over the old K8 bytes), rows 64..127 = V16 head h0+1
    # (over the old V8 bytes). Every V16 write and every V16 read (PV wgmma B operand) goes through that SAME view, so only the byte
    # FOOTPRINT (16 KiB = the stage, 1 KiB swizzle-atom aligned halves) matters, not an FP8<->BF16 element correspondence.
    # Lifetime per tile i (alloc X = i % 2, stage st):
    #   B1  cp.async.wait_group(STAGES-2) (tile i landed: own groups) -> fence.proxy.async -> bar.sync; page-id copy (ids ring)
    #   QK(h0), QK(h1) async (read K8 rows); LDS V8 both heads -> regs; wait(1): QK(h0) + PV(i-1) retired -> P(h0) FP32; wait(0): QK(h1)
    #   B2  bar.sync: in EVERY warp QK(i) and PV(i-1) retired and V8(i) is in registers
    #       -> refill stage (i-1) % STAGES (other alloc) with tile i+STAGES-1: every reader of tile i-1 (QK, LDS, PV) has retired
    #       -> STS V16(i) through the alias view into stage st (no FP8 byte of stage st is read any more)
    #   P(h1) FP32; fence.proxy.async; B3 bar.sync; PV(h0), PV(h1) async (B = alias view); they are retired by wait(1) of tile i+1,
    #   i.e. before B2 of tile i+1, i.e. before stage st is refilled (step i+1). No stage is rewritten while a K/V/P read is in flight.
    # The parity split keeps Triton's shared-memory analysis from seeing the refill (other alloc) and the V16 stores (this alloc) as a
    # WAW pair: 3 bar.sync per tile (B1, B2, B3), every one required by the protocol above.
    # New-token tile: stage nt % STAGES (never (nt-1) % STAGES, which PV(nt-1) may still read). Guard rerun: wait(0) + barriers, then
    # a fresh prologue (ring fully re-initialised).
    @_l8_gluon.jit
    def _ra__idload(i, c0, c1, ptb, pt_ring, PTR: gl.constexpr, PAGE: gl.constexpr, STAGES: gl.constexpr):
        PD: gl.constexpr = PTR - 1
        LP: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        tq = c0 + (i + STAGES - 1 + PD) * 64 + _l8__pperm(gl.arange(0, 64, layout=LP))
        if (_L8D // 8) % 2 == 1 and PAGE == 1:
            _l8_hop.async_copy.async_load(pt_ring.index((i + STAGES - 1 + PD) % PTR), ptb + gl.minimum(tq, gl.maximum(c1 - 1, 0)))
        else:
            _l8_hop.async_copy.async_load(pt_ring.index((i + STAGES - 1 + PD) % PTR), ptb + tq // PAGE, mask=tq < c1)

    @_l8_gluon.jit
    def _l8s_q(A: gl.constexpr, a, b=0, c=0, d=0):
        # (x8-attn L8S) one impure int32 inline-asm statement A over up to 4 int32 operands ($1..$4; $0 = the result)
        return gl.inline_asm_elementwise(A, '=r,r,r,r,r', [a, a * 0 + b, a * 0 + c, a * 0 + d], dtype=gl.int32, is_pure=False, pack=1)

    @_l8_gluon.jit
    def _l8s_b(c0, SRT: gl.constexpr):
        # (L8S) shared address of the sort region = the last 512 + 4096 NCH bytes of the dynamic smem (the launcher adds them)
        # PURE asm (hoisted out of the loop): as an impure asm it re-reads %dynamic_smem_size in every step and every list refill
        # (board j17: l8 87.0 vs 84.8 us)
        return gl.inline_asm_elementwise('{.reg .u32 t;mov.u32 t,%dynamic_smem_size;mov.u32 $0,global_smem;add.u32 $0,$0,t;sub.u32 $0,$0,$1;}',
                                         '=r,r', [c0 * 0 + 512 + 4096 * ((SRT // 32) % 32)], dtype=gl.int32, is_pure=True, pack=1)

    @_l8_gluon.jit
    def _l8s_ids(c0, c1, i, rk, SRT: gl.constexpr, STAGES: gl.constexpr):
        # (L8S) page ids of tile i + STAGES - 1 >= U from the sorted list; rows past the split's end read the pad
        U: gl.constexpr = SRT // 1024
        return _l8s_q('ld.shared.u32 $0,[$1];', _l8s_b(c0, SRT) + 256 + gl.minimum((i + STAGES - 1 - U) * 64 + rk, gl.maximum(c1 - c0 - U * 64, 0) + 63) * 4)

    @_l8_gluon.jit
    def _l8s_ph(i, stg, c0, c1, SRT: gl.constexpr):
        # (L8S) one phase of the counting sort per steady step: count chunk i (i < N), scan (i = N), scatter chunk i - N - 1
        SH: gl.constexpr = SRT % 32
        N: gl.constexpr = (SRT // 32) % 32
        LG: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        ns = gl.maximum(c1 - c0 - (SRT // 1024) * 64, 0)
        cb = _l8s_b(c0, SRT)
        if i < N:
            e = i * 1024 + gl.arange(0, 1024, layout=LG)
            x = stg.index(i).load(LG)
            _l8s_q('{.reg .pred p;setp.ne.s32 p,$2,0;@p red.shared.add.u32 [$1],1;mov.u32 $0,0;}', cb + ((x >> SH) & 31) * 4,
                   (e < ns).to(gl.int32))
        elif i == N:
            jz = gl.arange(0, 32, layout=LG)
            cv = _l8s_q('ld.shared.u32 $0,[$1];', cb + jz * 4)
            _l8s_q('st.shared.u32 [$1],$2;mov.u32 $0,0;', cb + 128 + jz * 4, gl.associative_scan(cv, 0, _l8__add) - cv)
        elif i <= 2 * N:
            e = (i - N - 1) * 1024 + gl.arange(0, 1024, layout=LG)
            x = stg.index(i - N - 1).load(LG)
            _l8s_q('{.reg .pred p;.reg .u32 t;setp.ne.s32 p,$4,0;@p atom.shared.add.u32 t,[$1],1;@p mad.lo.u32 t,t,4,$2;'
                   '@p st.shared.u32 [t],$3;mov.u32 $0,0;}', cb + 128 + ((x >> SH) & 31) * 4, cb + 256, x, (e < ns).to(gl.int32))

    @_l8_gluon.jit
    def _ra__issue(kv, st, kc_ptr, vc_ptr, phys, t, c1, h0, rk, ck, KVW: gl.constexpr, PAGE: gl.constexpr, I32: gl.constexpr = False):
        kd = kv.index(st).slice(0, 64, 0)
        vd = kv.index(st).slice(64, 64, 0)
        if I32:
            kb = kc_ptr + (h0 * 64 + ck)
            vb = vc_ptr + (h0 * 64 + ck)
            ro = (phys.to(gl.int64) * PAGE + t % PAGE) * KVW
            tv = t < c1
            m = tv[:, None] & (ck[None, :] >= 0)
            _l8_hop.async_copy.async_load(kd, kb[None, :] + ro[:, None], mask=m)
            _l8_hop.async_copy.async_load(vd, vb[None, :] + ro[:, None], mask=m)
        else:
            roff = (phys.to(gl.int64) * PAGE + t % PAGE) * KVW + h0 * 64
            off = roff[:, None] + ck[None, :]
            tv = t < c1
            m = tv[:, None] & (ck[None, :] >= 0)
            _l8_hop.async_copy.async_load(kd, kc_ptr + off, mask=m)
            _l8_hop.async_copy.async_load(vd, vc_ptr + off, mask=m)
        _l8_hop.async_copy.commit_group()

    @_l8_gluon.jit
    def _ra__issue_mr(kv, st, kc_ptr, vc_ptr, phys, t, rem, h0, rk, ck, KVW: gl.constexpr, PAGE: gl.constexpr):
        # = _l8__issue_mr (same predicates / addresses) into the K8 / V8 halves of one stage
        kd = kv.index(st).slice(0, 64, 0)
        vd = kv.index(st).slice(64, 64, 0)
        kb = kc_ptr + (h0 * 64 + ck)
        vb = vc_ptr + (h0 * 64 + ck)
        ro = (phys.to(gl.int64) * PAGE + t % PAGE) * KVW
        if (_L8D // 8) % 2 == 1 and PAGE == 1:
            m = (gl.zeros_like(rk) < rem)[:, None] & (ck[None, :] >= 0)
        else:
            m = (rk < rem)[:, None] & (ck[None, :] >= 0)
        _l8_hop.async_copy.async_load(kd, kb[None, :] + ro[:, None], mask=m)
        _l8_hop.async_copy.async_load(vd, vb[None, :] + ro[:, None], mask=m)
        _l8_hop.async_copy.commit_group()

    @_l8_gluon.jit
    def _ra__tile(i, q0, q1, kvc, st, kvo, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, t0, c1, c0, tn,
                  kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring,
                  REFILL: gl.constexpr, PTR: gl.constexpr, KVW: gl.constexpr, PAGE: gl.constexpr, STAGES: gl.constexpr,
                  MS: gl.constexpr, MO: gl.constexpr, POP: gl.constexpr, BLV: gl.constexpr,
                  MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, MMAV: gl.constexpr, KF: gl.constexpr, RR: gl.constexpr,
                  I32: gl.constexpr, SRT: gl.constexpr = 0, stg=None):
        # caller made tile i (alloc kvc, index st) visible: cp.async wait + fence.proxy.async + bar.sync (B1)
        SV16: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
        kvst = kvc.index(st)
        kst = kvst.slice(0, 64, 0)
        vst = kvst.slice(64, 64, 0)
        zs = gl.zeros([64, 64], gl.float32, MS)
        if MMAV == 3:
            s0 = _l8_hop.warpgroup_mma(q0, kst.slice(0, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
            s1 = _l8_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
            v0 = vst.slice(0, 64, 1).load(BLV)
            v1 = vst.slice(64, 64, 1).load(BLV)
            # in-order groups PV0(i-1), PV1(i-1), QK0(i), QK1(i): wait(1) retires all but QK1(i)
            s0, a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(1, deps=[s0, a0, a1, p0b, p1b])
            p0 = _l8__p(s0, sc, r0, t0, c1, MS, MODE, G, L, KF, RR)
            s1 = _l8_hop.warpgroup_mma_wait(0, deps=[s1])
        else:
            KOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MS, k_width=4)
            s0 = _l8_hop.mma_v2(q0, kst.slice(0, 64, 1).permute((1, 0)).load(KOP), zs)
            s1 = _l8_hop.mma_v2(q1, kst.slice(64, 64, 1).permute((1, 0)).load(KOP), zs)
            v0 = vst.slice(0, 64, 1).load(BLV)
            v1 = vst.slice(64, 64, 1).load(BLV)
            p0 = _l8__p(s0, sc, r0, t0, c1, MS, MODE, G, L, KF, RR)
        # FP32 row sums of the unrounded FP32 P; P -> bf16 only as the PV operand
        l0, p0b = _l8__lpb(l0, p0, POP, KF)
        # B2: every warp's QK(i) + PV(i-1) retired and V8(i) in registers -> stage st dead, stage (i-1) % STAGES free
        gl.barrier()
        if REFILL:
            if SRT == 0:
                pc = _l8__pids(pt_ring, (i + STAGES - 1) % PTR)
            elif i + STAGES - 1 < SRT // 1024:  # (L8S) tiles < U: the seed's id ring
                pc = _l8__pids(pt_ring, (i + STAGES - 1) % PTR)
            else:
                pc = _l8s_ids(c0, c1, i, rk, SRT, STAGES)
            if _L8D % 2 == 1 and I32:
                _ra__issue_mr(kvo, ((i + STAGES - 1) % STAGES) // 2, kc_ptr, vc_ptr, pc, tn, c1 - (c0 + (i + STAGES - 1) * 64), h0, rk, ck, KVW, PAGE)
            else:
                _ra__issue(kvo, ((i + STAGES - 1) % STAGES) // 2, kc_ptr, vc_ptr, pc, tn, c1, h0, rk, ck, KVW, PAGE, I32)
            if SRT > 0:
                _l8s_ph(i, stg, c0, c1, SRT)  # (L8S) sort phase i (steps 0 .. 2 NCH)
        vv = kvst._reinterpret(gl.bfloat16, [128, 64], SV16)
        vd0 = vv.slice(0, 64, 0)
        vd1 = vv.slice(64, 64, 0)
        vd0.store(_l8__v16(v0))
        vd1.store(_l8__v16(v1))
        p1 = _l8__p(s1, sc, r1, t0, c1, MS, MODE, G, L, KF, RR)
        l1, p1b = _l8__lpb(l1, p1, POP, KF)
        if _RA_MB == 1:
            # (MB) B3 also serves as B1 of step i+1: committed groups = [A] + tiles 0 .. i+STAGES-1 -> wait for tile i+1 here
            _l8__cpwait(STAGES - 2)
        if MMAV == 3:
            _l8_hop.fence_async_shared()
            gl.barrier()  # B3 (+ B1 of the next step when _RA_MB)
            if _RA_MB == 1 and REFILL:
                # ids of tile i+STAGES-1+PD -> joins step i+1's refill group (tile i+STAGES), complete at B3 of step i+STAGES-1,
                # first read at step i+PD after B2 -> needs PD >= STAGES (PTR >= STAGES + 1); slot last read at step i-1 (after B2)
                if SRT == 0:
                    _ra__idload(i, c0, c1, ptb, pt_ring, PTR, PAGE, STAGES)
                elif i + STAGES + PTR - 2 < SRT // 1024:  # (L8S) the ring serves tiles < U only
                    _ra__idload(i, c0, c1, ptb, pt_ring, PTR, PAGE, STAGES)
            a0 = _l8_hop.warpgroup_mma(p0b, vd0, a0, is_async=True)
            a1 = _l8_hop.warpgroup_mma(p1b, vd1, a1, is_async=True)
        else:
            VOP: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MO, k_width=2)
            if _RA_MB == 1:
                _l8_hop.fence_async_shared()
            gl.barrier()  # B3
            if _RA_MB == 1 and REFILL:
                if SRT == 0:
                    _ra__idload(i, c0, c1, ptb, pt_ring, PTR, PAGE, STAGES)
                elif i + STAGES + PTR - 2 < SRT // 1024:  # (L8S) the ring serves tiles < U only
                    _ra__idload(i, c0, c1, ptb, pt_ring, PTR, PAGE, STAGES)
            a0 = _l8_hop.mma_v2(p0b, vd0.load(VOP), a0)
            a1 = _l8_hop.mma_v2(p1b, vd1.load(VOP), a1)
        return a0, a1, p0b, p1b, l0, l1

    @_l8_gluon.jit
    def _ra__step(i, q0, q1, kvA, kvB, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, tn,
                  kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR: gl.constexpr, KVW: gl.constexpr, PAGE: gl.constexpr, STAGES: gl.constexpr,
                  MS: gl.constexpr, MO: gl.constexpr, POP: gl.constexpr, BLV: gl.constexpr,
                  MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, MMAV: gl.constexpr, KF: gl.constexpr, RR: gl.constexpr,
                  I32: gl.constexpr, P: gl.constexpr, SRT: gl.constexpr = 0, stg=None):
        # P = i % 2 (compile-time): tile i lives in kvA (P = 0) or kvB (P = 1); its refill target tile i+STAGES-1 in the other
        if _RA_MB == 0:
            # B1: committed groups = [ids A] + tiles 0 .. i+STAGES-2 -> all but the newest STAGES-2 complete = tile i landed (own copies);
            # fence.proxy.async + bar.sync publish every thread's copies to the async proxy (wgmma) CTA-wide
            _l8__cpwait(STAGES - 2)
            _l8_hop.fence_async_shared()
            gl.barrier()
            # ids of tile i+STAGES-1+PD (PD = PTR-1) -> slot (.) % PTR, last read by the refill of step i-1 (after B2(i-1); ordered by
            # B3(i-1) and this B1); joins THIS step's refill group (tile i+STAGES-1): complete at B1 of step i+STAGES-1, first read by
            # the refill of step i+PD (after its B2) -> needs PD >= STAGES-1, i.e. PTR >= STAGES. Between B1 and B2: no analysis barrier.
            _ra__idload(i, c0, c1, ptb, pt_ring, PTR, PAGE, STAGES)
        if P == 2:
            # runtime parity: one copy of the tile per allocation, selected by a warp-uniform branch
            if i % 2 == 0:
                a0, a1, p0b, p1b, l0, l1 = _ra__tile(i, q0, q1, kvA, (i % STAGES) // 2, kvB, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0 + i * 64, c1, c0, tn,
                                                     kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, True, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                     MODE, G, L, MMAV, KF, RR, I32, SRT, stg)
            else:
                a0, a1, p0b, p1b, l0, l1 = _ra__tile(i, q0, q1, kvB, (i % STAGES) // 2, kvA, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0 + i * 64, c1, c0, tn,
                                                     kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, True, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                     MODE, G, L, MMAV, KF, RR, I32, SRT, stg)
        elif P == 0:
            a0, a1, p0b, p1b, l0, l1 = _ra__tile(i, q0, q1, kvA, (i % STAGES) // 2, kvB, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0 + i * 64, c1, c0, tn,
                                                 kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, True, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                 MODE, G, L, MMAV, KF, RR, I32, SRT, stg)
        else:
            a0, a1, p0b, p1b, l0, l1 = _ra__tile(i, q0, q1, kvB, (i % STAGES) // 2, kvA, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0 + i * 64, c1, c0, tn,
                                                 kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, True, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                 MODE, G, L, MMAV, KF, RR, I32, SRT, stg)
        return a0, a1, p0b, p1b, l0, l1, tn + 64

    @_l8_gluon.jit
    def _ra__newtile(nt, q0, q1, kv, X, kn, vn, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, tn,
                     kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR: gl.constexpr, KVW: gl.constexpr, PAGE: gl.constexpr, STAGES: gl.constexpr,
                     MS: gl.constexpr, MO: gl.constexpr, POP: gl.constexpr, BLV: gl.constexpr,
                     G: gl.constexpr, L: gl.constexpr, MMAV: gl.constexpr, KF: gl.constexpr, RR: gl.constexpr, I32: gl.constexpr):
        # rows >= L of the K8 / V8 halves keep older stage bytes (FP8 cache bytes or old V16 bits; any e4m3 pattern): their K columns
        # are masked (P = where(ok, ., 0) = 0 exactly), their V rows convert to FINITE bf16 by bit placement (exponent field <= 15) and
        # meet P = 0 -> contribute exactly 0
        kv.index(X).slice(0, L, 0).store(kn)
        kv.index(X).slice(64, L, 0).store(vn)
        _l8_hop.fence_async_shared()
        gl.barrier()
        return _ra__tile(nt, q0, q1, kv, X, kv, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, 0, 0, c0, tn,
                         kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, False, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                         2, G, L, MMAV, KF, RR, I32)

    @_l8_gluon.jit
    def _ra__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, kvA, kvB, pt_ring, sc, kscale, vscale, r0, r1,
                 L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S,
                 STAGES: gl.constexpr, MMAV: gl.constexpr, KF: gl.constexpr, RR: gl.constexpr, PTR: gl.constexpr, I32: gl.constexpr = False,
                 QH: gl.constexpr = False, DS: gl.constexpr = False, RAU: gl.constexpr = 0, SRT: gl.constexpr = 0):
        gl.static_assert(STAGES % 2 == 0)
        gl.static_assert(PTR >= STAGES + _RA_MB)
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        KVW: gl.constexpr = HKV * 64
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        BLKV: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
        BLV: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
        if MMAV == 3:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
        else:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
        POP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MO, k_width=2)
        rk = gl.arange(0, BN, layout=gl.SliceLayout(1, BLKV))
        ck = gl.arange(0, 128, layout=gl.SliceLayout(0, BLKV))
        # id-ring prologue (group A): ids of tiles STAGES-1 .. STAGES-2+PTR-1, consumed by the refills of steps 0 .. PTR-2
        # (after B2 of step 0; B1 of step 0 completes tile 0 and the OLDER group A)
        LPp: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        for j in gl.static_range(PTR - 1):
            tq = c0 + (STAGES - 1 + j) * BN + _l8__pperm(gl.arange(0, 64, layout=LPp))
            if (_L8D // 8) % 2 == 1 and PAGE == 1:
                _l8_hop.async_copy.async_load(pt_ring.index((STAGES - 1 + j) % PTR), ptb + gl.minimum(tq, gl.maximum(c1 - 1, 0)))
            else:
                _l8_hop.async_copy.async_load(pt_ring.index((STAGES - 1 + j) % PTR), ptb + tq // PAGE, mask=tq < c1)
        stg = None
        if SRT > 0:
            # (L8S) the split's ids from tile U on join group A (Gluon smem [NCH, 1024], clamped to c1 - 1); 32 zeroed counters;
            # the pad after the ns sorted ids = 64 x the id at c1 - 1
            N: gl.constexpr = (SRT // 32) % 32
            stg = gl.allocate_shared_memory(gl.int32, [N, 1024], gl.SwizzledSharedLayout(1, 1, 1, [0]))
            for j in gl.static_range(N):
                _l8_hop.async_copy.async_load(stg.index(j), ptb + gl.minimum(c0 + (SRT // 1024) * BN + j * 1024 + gl.arange(0, 1024, layout=LPp), gl.maximum(c1 - 1, 0)))
            cb = _l8s_b(c0, SRT)
            jz = gl.arange(0, 64, layout=LPp)
            _l8s_q('st.shared.u32 [$1],$2;mov.u32 $0,0;', cb + (jz % 32) * 4)
            _l8s_q('st.shared.u32 [$1],$2;mov.u32 $0,0;', cb + 256 + (gl.maximum(c1 - c0 - (SRT // 1024) * BN, 0) + jz) * 4, gl.load(ptb + gl.maximum(c1 - 1, 0)))
        _l8_hop.async_copy.commit_group()
        # tiles 0 .. STAGES-2 (stage STAGES-1 is filled by step 0)
        for j in gl.static_range(STAGES - 1):
            tj = c0 + j * BN + rk
            pj = gl.load(ptb + tj // PAGE, mask=tj < c1, other=0)
            if j % 2 == 0:
                _ra__issue(kvA, j // 2, kc_ptr, vc_ptr, pj, tj, c1, h0, rk, ck, KVW, PAGE)
            else:
                _ra__issue(kvB, j // 2, kc_ptr, vc_ptr, pj, tj, c1, h0, rk, ck, KVW, PAGE)
        if QH:
            QOPH: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
            q0 = gl.convert_layout(_l8__e4m3(_l8__rms(q0.to(gl.float32))), QOPH)
            q1 = gl.convert_layout(_l8__e4m3(_l8__rms(q1.to(gl.float32))), QOPH)
        tn = c0 + (STAGES - 1) * BN + rk
        if MMAV == 3:
            a0 = _l8_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
            a1 = _l8_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
        else:
            a0 = gl.zeros([64, 64], gl.float32, MO)
            a1 = gl.zeros([64, 64], gl.float32, MO)
        p0b = gl.zeros([64, 64], gl.bfloat16, POP)
        p1b = gl.zeros([64, 64], gl.bfloat16, POP)
        l0 = gl.sum(gl.reshape(gl.zeros([64, 64], gl.float32, MS), [64, 8, 8]), axis=1)
        l1 = gl.sum(gl.reshape(gl.zeros([64, 64], gl.float32, MS), [64, 8, 8]), axis=1)
        nfull = (c1 - c0) // BN
        if _RA_MB == 1:
            # initial B1 (later steps are published by the previous step's B3): tile 0 and the older group A landed
            _l8__cpwait(STAGES - 2)
            _l8_hop.fence_async_shared()
            gl.barrier()
        if RAU == 1:
            # same steps in the same order, two per trip (tile parity = allocation is compile-time inside the trip)
            for i2 in range(nfull // 2):
                a0, a1, p0b, p1b, l0, l1, tn = _ra__step(2 * i2, q0, q1, kvA, kvB, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, tn,
                                                         kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                         0, G, L, MMAV, KF, RR, I32, 0, SRT, stg)
                a0, a1, p0b, p1b, l0, l1, tn = _ra__step(2 * i2 + 1, q0, q1, kvA, kvB, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, tn,
                                                         kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                         0, G, L, MMAV, KF, RR, I32, 1, SRT, stg)
            if nfull % 2 == 1:
                a0, a1, p0b, p1b, l0, l1, tn = _ra__step(nfull - 1, q0, q1, kvA, kvB, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, tn,
                                                         kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                         0, G, L, MMAV, KF, RR, I32, 0, SRT, stg)
        else:
            for i in range(nfull):
                a0, a1, p0b, p1b, l0, l1, tn = _ra__step(i, q0, q1, kvA, kvB, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, tn,
                                                         kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                         0, G, L, MMAV, KF, RR, I32, 2, SRT, stg)
        if nfull < nt:
            a0, a1, p0b, p1b, l0, l1, tn = _ra__step(nfull, q0, q1, kvA, kvB, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, tn,
                                                     kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                     1, G, L, MMAV, KF, RR, I32, 2, SRT, stg)
        _l8_hop.async_copy.commit_group()  # the last step's id copies (never consumed) retire before the ring is reused
        _l8_hop.async_copy.wait_group(0)
        if s == S - 1:
            # the block's own L new tokens: rmsnorm/E4M3, single-writer cache store, one extra causal tile from stage X = nt % STAGES
            # (PV(nt-1) may still read stage (nt-1) % STAGES; every older reader of X retired before B2 of step nt-1)
            gl.barrier()
            rk8 = gl.arange(0, L, layout=gl.SliceLayout(1, BLKV))
            vx = gl.load(qkv_ptr + (b * L + rk8).to(gl.int64)[:, None] * ROW + (HQ * 64 + HKV * 64 + h0 * 64) + ck[None, :]).to(gl.float32)
            kn = _l8__newk(qkv_ptr, b, h0, rk8, ck, kscale, L, ROW, HQ)
            vn = _l8__e4m3(vx / vscale)
            cloc = gl.load(loc_ptr + b * L + rk8).to(gl.int64)
            dst = cloc[:, None] * KVW + h0 * 64 + ck[None, :]
            gl.store(kc_ptr + dst, kn)
            gl.store(vc_ptr + dst, vn)
            X = (nt % STAGES) // 2
            if nt % 2 == 0:
                a0, a1, p0b, p1b, l0, l1 = _ra__newtile(nt, q0, q1, kvA, X, kn, vn, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, tn,
                                                        kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                        G, L, MMAV, KF, RR, I32)
            else:
                a0, a1, p0b, p1b, l0, l1 = _ra__newtile(nt, q0, q1, kvB, X, kn, vn, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, tn,
                                                        kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, MS, MO, POP, BLV,
                                                        G, L, MMAV, KF, RR, I32)
        if MMAV == 3:
            a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(0, deps=[a0, a1, p0b, p1b])
        gl.barrier()  # every warp's last PV retired before any later writer (guard max pass / rerun prologue) touches the ring
        if DS:
            A0 = a0 * 1.329227995784916e+36
            A1 = a1 * 1.329227995784916e+36
        else:
            A0 = gl.convert_layout(a0, BLQ) * 1.329227995784916e+36  # x 2^120: undo the V bit-placement scale (once per split)
            A1 = gl.convert_layout(a1, BLQ) * 1.329227995784916e+36
        if KF < 0:
            L0 = gl.convert_layout(gl.max(gl.abs(A0), axis=1) * 1.52587890625e-05, gl.SliceLayout(1, BLQ))
            L1 = gl.convert_layout(gl.max(gl.abs(A1), axis=1) * 1.52587890625e-05, gl.SliceLayout(1, BLQ))
        else:
            L0 = gl.convert_layout(gl.sum(l0, axis=1), gl.SliceLayout(1, BLQ))
            L1 = gl.convert_layout(gl.sum(l1, axis=1), gl.SliceLayout(1, BLQ))
        if KF == 1:
            W0 = gl.log2(L0)
            W1 = gl.log2(L1)
        elif RR == 1:
            W0 = gl.log2(L0) + gl.convert_layout(r0, gl.SliceLayout(1, BLQ))
            W1 = gl.log2(L1) + gl.convert_layout(r1, gl.SliceLayout(1, BLQ))
        else:
            W0 = gl.log2(L0) + r0
            W1 = gl.log2(L1) + r1
        if QH:
            return A0, L0, W0, A1, L1, W1, q0, q1
        else:
            return A0, L0, W0, A1, L1, W1

    @_l8_gluon.jit
    def _l8__epi(A, LS, vscale, gt, out_ptr, b, h, rows, d, L: gl.constexpr, HQ: gl.constexpr, G: gl.constexpr):
        tok = (b * L + rows // G).to(gl.int64)
        qh = h * G + rows % G
        o = A * (vscale / gl.where(LS > 0, LS, 1.0))[:, None]
        o = _l8__rms(o)
        o = o / (1.0 + gl.exp(-gt))
        gl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], o.to(gl.bfloat16))

    @_l8_gluon.jit
    def _l8__store_part(o_base, l_base, slot, A, LS, LW, rows, d):
        # FP32 slot: normalised partial o = A / l and its LOG2 weight lw = log2(l) + reference (-inf for an empty split)
        r0 = slot.to(gl.int64) * 64 + rows
        gl.store(o_base + r0[:, None] * 64 + d[None, :], A / gl.where(LS > 0, LS, 1.0)[:, None])
        gl.store(l_base + r0, LW)

    @_l8_gluon.jit
    def _l8__store_part_mma(o_base, l_base, slot, A, LS, LW, rows, MMAV: gl.constexpr):
        # (fvmemgap DS) = _l8__store_part with o = A / l written straight from the wgmma accumulator layout (same FP32 values/slots)
        if MMAV == 3:
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
        else:
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
        rm = gl.arange(0, 64, layout=gl.SliceLayout(1, MO))
        dm = gl.arange(0, 64, layout=gl.SliceLayout(0, MO))
        lsm = gl.convert_layout(LS, gl.SliceLayout(1, MO))
        r0 = slot.to(gl.int64) * 64 + rm
        gl.store(o_base + r0[:, None] * 64 + dm[None, :], A / gl.where(lsm > 0, lsm, 1.0)[:, None])
        gl.store(l_base + slot.to(gl.int64) * 64 + rows, LW)

    @_l8_gluon.jit
    def _l8__mslot(o_base, l_base, slot, ok, M, rows, d, BL: gl.constexpr):
        # one slot's weighted partial: o_j * 2^(lw_j - M) (rows of an invalid slot contribute 0)
        ri = slot.to(gl.int64) * 64 + rows
        lw = gl.load(l_base + ri, mask=ok & (rows >= 0), other=float('-inf'), cache_modifier='.cg')
        os = gl.load(o_base + ri[:, None] * 64 + d[None, :], mask=(ok & (rows >= 0))[:, None] & (d[None, :] >= 0), other=0.0, cache_modifier='.cg')
        w = _l8__ex2(lw - M)
        return os * w[:, None], w

    @_l8_gluon.jit
    def _l8__mfold(o_base, l_base, first, gfirst, count, rows, d, chunk, lts, seq, S, BL: gl.constexpr, GMAX: gl.constexpr,
                   VAL: gl.constexpr):
        # (fv8b) fixed-order FP32 merge in the LOG domain with batched loads: pass 1 = all GMAX log-weights (tiny, one round trip),
        # pass 2 = the slots in straight-line batches of 4 (4 x 16 KB in flight per batch instead of one dependent load per slot).
        # M = max_j lw_j; w_j = 2^(lw_j - M); A = sum_j o_j w_j (j ascending); LS = sum_j w_j; returns (LS, A, log2(LS) + M).
        # VAL: validity from the split geometry (first level: empty splits skipped).
        M = gl.full([64], float('-inf'), gl.float32, gl.SliceLayout(1, BL))
        for j in gl.static_range(GMAX):
            ok = j < count
            if VAL:
                sj = gfirst + j
                cc0 = gl.minimum(gl.minimum(sj * chunk, lts), seq)
                cc1 = gl.minimum(gl.minimum((sj + 1) * chunk, lts), seq)
                ok = ok & ((cc1 > cc0) | (sj == S - 1))
            ri = (first + j).to(gl.int64) * 64 + rows
            M = gl.maximum(M, gl.load(l_base + ri, mask=ok & (rows >= 0), other=float('-inf'), cache_modifier='.cg'))
        M = gl.where(M > float('-inf'), M, 0.0)
        LS = gl.zeros([64], gl.float32, gl.SliceLayout(1, BL))
        A = gl.zeros([64, 64], gl.float32, BL)
        NB: gl.constexpr = (GMAX + 3) // 4
        for jb in gl.static_range(NB):
            j0 = jb * 4
            oks0 = j0 < count
            oks1 = j0 + 1 < count
            oks2 = j0 + 2 < count
            oks3 = j0 + 3 < count
            if VAL:
                s0 = gfirst + j0
                oks0 = oks0 & ((gl.minimum(gl.minimum((s0 + 1) * chunk, lts), seq) > gl.minimum(gl.minimum(s0 * chunk, lts), seq)) | (s0 == S - 1))
                oks1 = oks1 & ((gl.minimum(gl.minimum((s0 + 2) * chunk, lts), seq) > gl.minimum(gl.minimum((s0 + 1) * chunk, lts), seq)) | (s0 + 1 == S - 1))
                oks2 = oks2 & ((gl.minimum(gl.minimum((s0 + 3) * chunk, lts), seq) > gl.minimum(gl.minimum((s0 + 2) * chunk, lts), seq)) | (s0 + 2 == S - 1))
                oks3 = oks3 & ((gl.minimum(gl.minimum((s0 + 4) * chunk, lts), seq) > gl.minimum(gl.minimum((s0 + 3) * chunk, lts), seq)) | (s0 + 3 == S - 1))
            # slots >= count (incl. >= GMAX) are fully masked: no memory access, zero contribution
            x0, w0 = _l8__mslot(o_base, l_base, first + j0, oks0, M, rows, d, BL)
            x1, w1 = _l8__mslot(o_base, l_base, first + j0 + 1, oks1, M, rows, d, BL)
            x2, w2 = _l8__mslot(o_base, l_base, first + j0 + 2, oks2, M, rows, d, BL)
            x3, w3 = _l8__mslot(o_base, l_base, first + j0 + 3, oks3, M, rows, d, BL)
            A = A + x0
            A = A + x1
            A = A + x2
            A = A + x3
            LS = LS + w0
            LS = LS + w1
            LS = LS + w2
            LS = LS + w3
        return LS, A, gl.log2(LS) + M

    @_l8_gluon.jit
    def _l8__merge(o_base, l_base, first, count, rows, d, BL: gl.constexpr, GMAX: gl.constexpr):
        return _l8__mfold(o_base, l_base, first, 0, count, rows, d, 0, 0, 0, 1, BL, GMAX, False)

    @_l8_gluon.jit
    def _l8__merge_v(o_base, l_base, first, gfirst, count, rows, d, chunk, lts, seq, S, BL: gl.constexpr, GMAX: gl.constexpr):
        return _l8__mfold(o_base, l_base, first, gfirst, count, rows, d, chunk, lts, seq, S, BL, GMAX, True)

    @_l8_gluon.jit
    def _l8__finish(A, LS, LW, gt, s, bh, b, h, rows, d, dp, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq,
                    BL: gl.constexpr, L: gl.constexpr, HQ: gl.constexpr, G: gl.constexpr, S: gl.constexpr, GSZ: gl.constexpr, NG: gl.constexpr):
        if S == 1:
            _l8__epi(A, LS, vscale, gt, out_ptr, b, h, rows, dp, L, HQ, G)
        else:
            _l8__store_part(ws_o_ptr, ws_l_ptr, bh * S + s, A, LS, LW, rows, d)
            _l8__fence_gpu()
            gl.barrier()
            gi = s // GSZ
            gfirst = gi * GSZ
            gcount = gl.minimum(S - gfirst, GSZ)
            arrived = gl.atomic_add(cnt_ptr + bh * (NG + 1) + gi, 1, sem='acq_rel', scope='gpu')
            if arrived == gcount - 1:
                gl.barrier()
                _l8__fence_gpu()
                gl.store(cnt_ptr + bh * (NG + 1) + gi, 0)
                LS2, A2, LW2 = _l8__merge_v(ws_o_ptr, ws_l_ptr, bh * S + gfirst, gfirst, gcount, rows, d, chunk, lts, seq, S, BL, GSZ)
                if NG == 1:
                    _l8__epi(A2, LS2, vscale, gt, out_ptr, b, h, rows, dp, L, HQ, G)
                else:
                    _l8__store_part(ws2_o_ptr, ws2_l_ptr, bh * NG + gi, A2, LS2, LW2, rows, d)
                    _l8__fence_gpu()
                    gl.barrier()
                    arr2 = gl.atomic_add(cnt_ptr + bh * (NG + 1) + NG, 1, sem='acq_rel', scope='gpu')
                    if arr2 == NG - 1:
                        gl.barrier()
                        _l8__fence_gpu()
                        gl.store(cnt_ptr + bh * (NG + 1) + NG, 0)
                        LS3, A3, LW3 = _l8__merge(ws2_o_ptr, ws2_l_ptr, bh * NG, NG, rows, d, BL, NG)
                        _l8__epi(A3, LS3, vscale, gt, out_ptr, b, h, rows, dp, L, HQ, G)

    @_l8_gluon.jit
    def _l8__finish2(A0, LS0, LW0, A1, LS1, LW1, gt_ptr0, s, Sb, bh0, b, h0, rows, d, dp, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr,
                     cnt_ptr, chunk, lts, seq, BL: gl.constexpr, L: gl.constexpr, HQ: gl.constexpr, G: gl.constexpr, SCAP: gl.constexpr,
                     GSZ: gl.constexpr, NGMAX: gl.constexpr, PDLC: gl.constexpr = False, MMAV: gl.constexpr = 3, DS: gl.constexpr = False):
        # (fv8b) both KV heads of the pair finish TOGETHER: both partial slots stored, ONE fence + ONE counter per (request, pair,
        # group) (head 0's counter row; head 1's counters stay 0), both heads merged by the same last arriver -> half the dependent
        # store->fence->atomic->load round trips of two serial finishes. Sb = this unit's split count (runtime: balanced split),
        # slots bh*SCAP + s, level-1 groups of GSZ, ng = cdiv(Sb, GSZ) <= NGMAX level-2 slots. Fixed merge order, FP32.
        # gt_ptr0: gate rows of head 0 (head 1 = +G*64); loaded only by the CTA that writes the output.
        if Sb == 1:
            if DS:
                _l8__epi(gl.convert_layout(A0, BL), LS0, vscale, gl.load(gt_ptr0).to(gl.float32), out_ptr, b, h0, rows, dp, L, HQ, G)
                _l8__epi(gl.convert_layout(A1, BL), LS1, vscale, gl.load(gt_ptr0 + G * 64).to(gl.float32), out_ptr, b, h0 + 1, rows, dp, L, HQ, G)
            else:
                _l8__epi(A0, LS0, vscale, gl.load(gt_ptr0).to(gl.float32), out_ptr, b, h0, rows, dp, L, HQ, G)
                _l8__epi(A1, LS1, vscale, gl.load(gt_ptr0 + G * 64).to(gl.float32), out_ptr, b, h0 + 1, rows, dp, L, HQ, G)
        else:
            ng = gl.cdiv(Sb, GSZ)
            if DS:
                _l8__store_part_mma(ws_o_ptr, ws_l_ptr, bh0 * SCAP + s, A0, LS0, LW0, rows, MMAV)
                _l8__store_part_mma(ws_o_ptr, ws_l_ptr, (bh0 + 1) * SCAP + s, A1, LS1, LW1, rows, MMAV)
            else:
                _l8__store_part(ws_o_ptr, ws_l_ptr, bh0 * SCAP + s, A0, LS0, LW0, rows, d)
                _l8__store_part(ws_o_ptr, ws_l_ptr, (bh0 + 1) * SCAP + s, A1, LS1, LW1, rows, d)
            if not PDLC:
                _l8__fence_gpu()
                gl.barrier()
                gi = s // GSZ
                gfirst = gi * GSZ
                gcount = gl.minimum(Sb - gfirst, GSZ)
                arrived = gl.atomic_add(cnt_ptr + bh0 * (NGMAX + 1) + gi, 1, sem='acq_rel', scope='gpu')
                if arrived == gcount - 1:
                    gl.barrier()
                    _l8__fence_gpu()
                    gl.store(cnt_ptr + bh0 * (NGMAX + 1) + gi, 0)
                    if ng == 1:
                        # gate rows issued before the merge loads (independent; off the dependent chain)
                        ga = gl.load(gt_ptr0)
                        gb = gl.load(gt_ptr0 + G * 64)
                        LSa, Aa, LWa = _l8__merge_v(ws_o_ptr, ws_l_ptr, bh0 * SCAP + gfirst, gfirst, gcount, rows, d, chunk, lts, seq, Sb, BL, GSZ)
                        _l8__epi(Aa, LSa, vscale, ga.to(gl.float32), out_ptr, b, h0, rows, dp, L, HQ, G)
                        LSb, Ab, LWb = _l8__merge_v(ws_o_ptr, ws_l_ptr, (bh0 + 1) * SCAP + gfirst, gfirst, gcount, rows, d, chunk, lts, seq, Sb, BL, GSZ)
                        _l8__epi(Ab, LSb, vscale, gb.to(gl.float32), out_ptr, b, h0 + 1, rows, dp, L, HQ, G)
                    else:
                        LSa, Aa, LWa = _l8__merge_v(ws_o_ptr, ws_l_ptr, bh0 * SCAP + gfirst, gfirst, gcount, rows, d, chunk, lts, seq, Sb, BL, GSZ)
                        _l8__store_part(ws2_o_ptr, ws2_l_ptr, bh0 * NGMAX + gi, Aa, LSa, LWa, rows, d)
                        LSb, Ab, LWb = _l8__merge_v(ws_o_ptr, ws_l_ptr, (bh0 + 1) * SCAP + gfirst, gfirst, gcount, rows, d, chunk, lts, seq, Sb, BL, GSZ)
                        _l8__store_part(ws2_o_ptr, ws2_l_ptr, (bh0 + 1) * NGMAX + gi, Ab, LSb, LWb, rows, d)
                        _l8__fence_gpu()
                        gl.barrier()
                        arr2 = gl.atomic_add(cnt_ptr + bh0 * (NGMAX + 1) + NGMAX, 1, sem='acq_rel', scope='gpu')
                        if arr2 == ng - 1:
                            gl.barrier()
                            _l8__fence_gpu()
                            gl.store(cnt_ptr + bh0 * (NGMAX + 1) + NGMAX, 0)
                            gc = gl.load(gt_ptr0)
                            gd = gl.load(gt_ptr0 + G * 64)
                            LS3, A3, LW3 = _l8__merge(ws2_o_ptr, ws2_l_ptr, bh0 * NGMAX, ng, rows, d, BL, NGMAX)
                            _l8__epi(A3, LS3, vscale, gc.to(gl.float32), out_ptr, b, h0, rows, dp, L, HQ, G)
                            LS4, A4, LW4 = _l8__merge(ws2_o_ptr, ws2_l_ptr, (bh0 + 1) * NGMAX, ng, rows, d, BL, NGMAX)
                            _l8__epi(A4, LS4, vscale, gd.to(gl.float32), out_ptr, b, h0 + 1, rows, dp, L, HQ, G)

    @_l8_gluon.jit
    def _l8__add(x, y):
        return x + y

    @_l8_gluon.jit
    def _l8__body(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul, lref,
                  b, h0, s, Sb, k_ring, v_ring, v16a, v16b, pt_ring, tsb,
                  L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S: gl.constexpr,
                  GSZ: gl.constexpr, NG: gl.constexpr, STAGES: gl.constexpr, VBUF: gl.constexpr, MMAV: gl.constexpr, KFAST: gl.constexpr,
                  PTD: gl.constexpr, ABL: gl.constexpr, FIN2: gl.constexpr, GUARD: gl.constexpr, PTR: gl.constexpr, GFORCE: gl.constexpr,
                  TSON: gl.constexpr, PDLC: gl.constexpr = False, I32: gl.constexpr = False, NM: gl.constexpr = False, QH: gl.constexpr = False, DS: gl.constexpr = False,
                  ALIAS: gl.constexpr = False, RSPB: gl.constexpr = False, cht=0, SRT: gl.constexpr = 0):
        if KFAST < 0:
            FK: gl.constexpr = KFAST
        else:
            FK: gl.constexpr = 0
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        if MMAV == 3:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
        else:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
        QOP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
        seq = gl.load(seq_ptr + b)
        kscale = gl.load(ks_ptr)
        vscale = gl.load(vs_ptr)
        # the seed's split geometry: the LAST split always holds the final (possibly partial) tile
        if RSPB:  # (rsp) splits of cht tiles (the caller's per-unit plan), the last one = the remainder
            chunk = cht * BN
        else:
            chunk = gl.cdiv(gl.cdiv(seq, Sb), BN) * BN
        lts = (gl.maximum(seq - 1, 0) // BN) * BN
        c0 = gl.minimum(gl.minimum(s * chunk, lts), seq)
        c1 = gl.where(s == Sb - 1, seq, gl.minimum(gl.minimum((s + 1) * chunk, lts), seq))
        nt = gl.cdiv(c1 - c0, BN)
        ptb = pt_ptr + b * pt_stride

        # queries (both heads): rmsnorm * (5.47 / 8 * log2 e) -> E4M3 -> wgmma A registers (scores come out in log2 units)
        rq = gl.arange(0, 64, layout=gl.SliceLayout(1, BLQ))
        dq = gl.arange(0, 64, layout=gl.SliceLayout(0, BLQ))
        qoff = (b * L + rq // G).to(gl.int64)[:, None] * ROW + (h0 * G + rq % G)[:, None] * 64 + dq[None, :]
        # (fv8b, w2 finding) E4M3 rounds the NORMALISED query exactly like the reference ("FP8 rounds the normalized query, before
        # qk_scale_factor"); the softmax scale qk_mul (5.47/8*log2 e) is applied in FP32 in the score FFMA (sc = k_scale * qk_mul)
        if (_L8D // 16) % 2 == 1 and MMAV == 3:
            # (l8diet QS) same E4M3 values, stored once per CTA into a 64B-swizzled smem tile per head: wgmma reads A from smem
            # (SS form) -> 16 fewer live registers in the key loop
            SQ: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
            q_s = gl.allocate_shared_memory(gl.float8e4nv, [2, 64, 64], SQ)
            q_s.index(0).store(_l8__e4m3(_l8__rms(gl.load(qkv_ptr + qoff).to(gl.float32))))
            q_s.index(1).store(_l8__e4m3(_l8__rms(gl.load(qkv_ptr + qoff + G * 64).to(gl.float32))))
            _l8_hop.fence_async_shared()
            gl.barrier()
            q0 = q_s.index(0)
            q1 = q_s.index(1)
        elif QH:  # (fvmemgap QH) raw query rows only (issued at entry); norm/E4M3 inside _l8__run after the K/V issue
            q0 = gl.load(qkv_ptr + qoff)
            q1 = gl.load(qkv_ptr + qoff + G * 64)
        else:
            q0 = gl.convert_layout(_l8__e4m3(_l8__rms(gl.load(qkv_ptr + qoff).to(gl.float32))), QOP)
            q1 = gl.convert_layout(_l8__e4m3(_l8__rms(gl.load(qkv_ptr + qoff + G * 64).to(gl.float32))), QOP)
        sck = kscale * qk_mul

        if TSON:
            gl.store(tsb + 1, _l8__now())
            gl.store(tsb + 7, nt.to(gl.int64))
        if ALIAS:
            if QH:
                A0, L0, W0, A1, L1, W1, q0, q1 = _ra__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, k_ring, v_ring, pt_ring,
                                                          sck, kscale, vscale, lref, lref, L, HQ, HKV, G, PAGE, Sb, STAGES, MMAV, FK, 0, PTR, I32, True, DS, SRT=SRT)
            else:
                A0, L0, W0, A1, L1, W1 = _ra__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, k_ring, v_ring, pt_ring,
                                                  sck, kscale, vscale, lref, lref, L, HQ, HKV, G, PAGE, Sb, STAGES, MMAV, FK, 0, PTR, I32, False, DS, SRT=SRT)
        elif QH:
            A0, L0, W0, A1, L1, W1, q0, q1 = _l8__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, k_ring, v_ring, v16a, v16b, pt_ring,
                                                      sck, kscale, vscale, lref, lref, L, HQ, HKV, G, PAGE, Sb, STAGES, VBUF, MMAV, FK, PTD, ABL, 0, PTR, I32, NM, True, DS)
        else:
            A0, L0, W0, A1, L1, W1 = _l8__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, k_ring, v_ring, v16a, v16b, pt_ring,
                                              sck, kscale, vscale, lref, lref, L, HQ, HKV, G, PAGE, Sb, STAGES, VBUF, MMAV, FK, PTD, ABL, 0, PTR, I32, NM, False, DS)
        if GUARD:
            # (fv8b) same-launch RANGE + TAIL GUARD for the fixed reference (P = 2^(s*k_scale - lref), lref 0 by default): a live split
            # whose FP32 row sum l (either head, any row) is non-finite, > 2^100 (P / PV overflow risk) or < nk * 2^-30 (nk = keys of
            # the split: then max P >= l / nk >= 2^-30, so ex2.ftz only drops keys whose weight is < 2^-96 of the row max -> no
            # tail/numerator loss) is recomputed exactly: FP32 row-max pass, then the same pass with the per-row reference (P <= 1,
            # l >= 1). CTA-uniform branch (block reduction). Scored inputs (lref 0): min l ~ 2^1.5 vs threshold ~ 2^-17.7 -> no trips.
            nk = (c1 - c0 + gl.where(s == Sb - 1, L, 0)).to(gl.float32)
            lo_l = gl.maximum(nk, 1.0) * 9.313225746154785e-10 * gl.exp2(-lref)  # (ctl-29 d1) l' = l * 2^-lref
            okr = (L0 >= lo_l) & (L0 <= 1.2676506002282294e+30) & (L1 >= lo_l) & (L1 <= 1.2676506002282294e+30)
            if KFAST < 0:
                okr = (L0 >= 9.094947017729282e-13) & (L0 <= 1.9342813113834067e+25) & (L1 >= 9.094947017729282e-13) & (L1 <= 1.9342813113834067e+25)
            nbad = gl.max(gl.where(okr, 0, 1), axis=0)
            if GFORCE:
                nbad = nbad + 1  # validation build: every split takes the exact rerun path
            live = (c1 > c0) | (s == Sb - 1)
            if live & (nbad > 0):
                gl.barrier()
                # (l8spill gx) opaque zero (volatile reload of seq_lens[b]): the rerun's geometry is not CSE-able with the first run's
                zr = gl.load(seq_ptr + b, volatile=True) - seq
                c0r = c0 + zr
                c1r = c1 + zr
                ntr = nt + zr
                ptbr = ptb + zr
                m0, m1 = _l8__maxpass(qkv_ptr, kc_ptr, ptbr, b, h0, s, c0r, c1r, ntr, q0, q1, k_ring, sck, kscale,
                                      L, HQ, HKV, G, PAGE, Sb, MMAV, MS, ALIAS)
                if ALIAS:
                    A0, L0, W0, A1, L1, W1 = _ra__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptbr, b, h0, s, c0r, c1r, ntr, q0, q1, k_ring, v_ring, pt_ring,
                                                      sck, kscale, vscale, m0 + lref, m1 + lref, L, HQ, HKV, G, PAGE, Sb, STAGES, MMAV, 0, 1, PTR, DS=DS)
                else:
                  A0, L0, W0, A1, L1, W1 = _l8__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptbr, b, h0, s, c0r, c1r, ntr, q0, q1, k_ring, v_ring, v16a, v16b, pt_ring,
                                                  sck, kscale, vscale, m0 + lref, m1 + lref, L, HQ, HKV, G, PAGE, Sb, STAGES, VBUF, MMAV, 0, PTD, ABL, 1, PTR, DS=DS)

        if TSON:
            gl.store(tsb + 2, _l8__now())
        GOFF: gl.constexpr = HQ * 64 + 2 * HKV * 64
        goff = (b * L + rq // G).to(gl.int64)[:, None] * ROW + (h0 * G + rq % G)[:, None] * 64 + dq[None, :]
        if FIN2:
            _l8__finish2(A0, L0, W0, A1, L1, W1, qkv_ptr + goff + GOFF, s, Sb, b * HKV + h0, b, h0, rq, dq, dq, vscale, out_ptr, ws_o_ptr, ws_l_ptr,
                         ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq, BLQ, L, HQ, G, S, GSZ, NG, PDLC, MMAV, DS)
            if TSON:
                gl.store(tsb + 3, _l8__now())
        else:
            gt0 = gl.load(qkv_ptr + goff + GOFF).to(gl.float32)
            _l8__finish(A0, L0, W0, gt0, s, b * HKV + h0, b, h0, rq, dq, dq, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq,
                        BLQ, L, HQ, G, S, GSZ, NG)
            if TSON:
                gl.store(tsb + 3, _l8__now())
            gt1 = gl.load(qkv_ptr + goff + (GOFF + G * 64)).to(gl.float32)
            _l8__finish(A1, L1, W1, gt1, s, b * HKV + h0 + 1, b, h0 + 1, rq, dq, dq, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq,
                        BLQ, L, HQ, G, S, GSZ, NG)
        if TSON:
            gl.store(tsb + 4, _l8__now())


    @_l8_gluon.jit
    def _l8__ver(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul,
                 lref,
                 L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S: gl.constexpr,
                 GSZ: gl.constexpr, NG: gl.constexpr, STAGES: gl.constexpr, VBUF: gl.constexpr, MMAV: gl.constexpr, KFAST: gl.constexpr,
                 PTD: gl.constexpr, ABL: gl.constexpr, FIN2: gl.constexpr, GUARD: gl.constexpr, PTR: gl.constexpr = 8, GFORCE: gl.constexpr = False,
                 BAL: gl.constexpr = False, NC: gl.constexpr = 1, UMAX: gl.constexpr = 1, NU: gl.constexpr = 1, ts_ptr=None, TSON: gl.constexpr = False,
                 TOPE: gl.constexpr = 0, TORD: gl.constexpr = 0,
                 PDLC: gl.constexpr = False, I32: gl.constexpr = False, NM: gl.constexpr = False, QH: gl.constexpr = False, DS: gl.constexpr = False,
                 ALIAS: gl.constexpr = False, RSP: gl.constexpr = 0, NCR: gl.constexpr = 1, SRT: gl.constexpr = 0):
        if PDLC:  # (sp-combine) let the PDL-chained merge kernel launch now (it waits on griddepcontrol.wait)
            gl.inline_asm_elementwise('griddepcontrol.launch_dependents;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        NPAIR: gl.constexpr = HKV // 2
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        if MMAV == 3:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
        else:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
        QOP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
        SKV: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
        SV16: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)


        if ALIAS:
            # (N16) stage = K8 rows 0..63 | V8 rows 64..127 (16 KiB); V16 lives in the dead stage (no v16a/v16b). Even tiles in
            # k_ring (= kvA), odd tiles in v_ring (= kvB), STAGES/2 stages each
            k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES // 2, 2 * BN, 128], SKV)
            v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES // 2, 2 * BN, 128], SKV)
            v16a = k_ring
            v16b = k_ring
        else:
            k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, 128], SKV)
            v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, 128], SKV)
            v16a = gl.allocate_shared_memory(gl.bfloat16, [VBUF, BN, 64], SV16)
            v16b = gl.allocate_shared_memory(gl.bfloat16, [VBUF, BN, 64], SV16)
        SPT: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])
        pt_ring = gl.allocate_shared_memory(gl.int32, [PTR, BN], SPT)

        if BAL:
            # (fv8b, ported from fv8b-w3 _g3_) balanced min-makespan split, device-side from seq_lens (graph-safe, no host sync):
            # smallest per-CTA tile budget T with sum_u min(ceil(w_u / T), S) <= NC (binary search, w_u = tiles of unit u);
            # S_u = min(ceil(w_u / T), S) CTAs for unit u; CTA c serves the unit u with st_u <= c < st_u + S_u; leftover CTAs idle.
            # S (constexpr) = the per-unit split cap = slot stride; NG = cdiv(S, GSZ) = level-2 slot stride.
            U: gl.constexpr = NU
            c = gl.program_id(0)
            BL1: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
            uid = gl.arange(0, UMAX, layout=BL1)
            uval = uid < U
            sqv = gl.load(seq_ptr + uid // NPAIR, mask=uval, other=0)
            wv = gl.where(uval, gl.maximum(gl.cdiv(sqv, BN), 1), 0)
            Wt = gl.sum(wv, axis=0)
            lo = gl.cdiv(Wt, NC)
            hi = gl.cdiv(Wt, NC - U) + 1
            for it in gl.static_range(16):
                mid = (lo + hi) // 2
                need = gl.sum(gl.minimum(gl.cdiv(wv, mid), S), axis=0)
                okn = need <= NC
                hi = gl.where(okn, mid, hi)
                lo = gl.where(okn, lo, mid + 1)
            Su = gl.where(uval, gl.minimum(gl.cdiv(wv, hi), S), 0)
            ends = gl.associative_scan(Su, 0, _l8__add)
            u0 = gl.sum(((ends <= c) & uval).to(gl.int32), axis=0)
            u = gl.minimum(u0, U - 1)
            Sb = gl.sum(gl.where(uid == u, Su, 0), axis=0)
            s = c - gl.sum(gl.where(uid == u, ends - Su, 0), axis=0)
            b = u // NPAIR
            h0 = 2 * (u % NPAIR)
            tsb = ts_ptr
            if TSON:
                tsb = ts_ptr + c.to(gl.int64) * 8
                gl.store(tsb + 0, _l8__now())
                gl.store(tsb + 6, _l8__smid().to(gl.int64))
            if u0 < U:
                _l8__body(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr,
                          pt_stride, qk_mul, lref, b, h0, s, Sb, k_ring, v_ring, v16a, v16b, pt_ring, tsb, L, HQ, HKV, G, PAGE, S, GSZ, NG,
                          STAGES, VBUF, MMAV, KFAST, PTD, ABL, FIN2, GUARD, PTR, GFORCE, TSON)
        else:
            s = gl.program_id(0)
            bp = gl.program_id(1)
            b = bp // NPAIR
            h0 = 2 * (bp % NPAIR)
            tsb = ts_ptr
            if TSON:  # (fv8b) per-CTA %globaltimer trace (diagnostic build only)
                tsb = ts_ptr + (bp * S + s).to(gl.int64) * 8
                gl.store(tsb + 0, _l8__now())
                gl.store(tsb + 6, _l8__smid().to(gl.int64))
            if TOPE > 0 and RSP > 0:
                # (rsp) remainder splits. Every CTA computes the same integer plan from seq_lens: tile budget
                # T = cdiv(sum_u w_u, NCR) (w_u = 64-key tiles of unit u, NCR = co-resident CTAs); unit u: n_u = min(cdiv(w_u, T), S)
                # splits of l_u = max(T, cdiv(w_u, S)) tiles (the last one the remainder, it also holds the new tokens);
                # slots n_u .. S-1 are empty (no work, never read: _spc_l8epi uses the same n_u). Program (s, bp) -> linear id
                # -> full splits first, then the remainder splits largest first, then the empty slots, so the per-CTA work of
                # the first co-resident wave is T tiles and the short remainders fill the slots that free up.
                lin = gl.program_id(0) + S * gl.program_id(1)
                BLT: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
                BL2: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
                uid = gl.arange(0, UMAX, layout=BLT)
                uval = uid < NU
                sqv = gl.load(seq_ptr + uid // NPAIR, mask=uval, other=0)
                wv = gl.where(uval, gl.cdiv(gl.maximum(sqv, 1), BN), 0)
                Tt = gl.maximum(gl.cdiv(gl.sum(wv, axis=0), NCR), 1)
                nu = gl.where(uval, gl.minimum(gl.cdiv(wv, Tt), S), 0)
                lu = gl.maximum(Tt, gl.cdiv(wv, S))
                na = gl.maximum(nu - 1, 0)
                pa = gl.associative_scan(na, 0, _l8__add)
                A = gl.sum(na, axis=0)
                hasr = nu > 0
                # (attn-full) n_u capped at S: (S - 1) chunks of cdiv(w_u, S) tiles can overshoot w_u -> clamp (unique ranks)
                rem = gl.where(hasr, gl.maximum(wv - (nu - 1) * lu, 0), -1)
                NR = gl.sum(gl.where(hasr, 1, 0), axis=0)
                ne = gl.where(uval, S - nu, 0)
                pc = gl.associative_scan(ne, 0, _l8__add)
                uA = gl.sum(gl.where(pa <= lin, 1, 0), axis=0)
                jA = lin - gl.sum(gl.where(uid == uA, pa - na, 0), axis=0)
                kk = lin - A
                remc = gl.convert_layout(rem, gl.SliceLayout(0, BL2))
                remr = gl.convert_layout(rem, gl.SliceLayout(1, BL2))
                uidc = gl.arange(0, UMAX, layout=gl.SliceLayout(0, BL2))
                uidr = gl.arange(0, UMAX, layout=gl.SliceLayout(1, BL2))
                bef = ((remc[None, :] > remr[:, None]) | ((remc[None, :] == remr[:, None]) & (uidc[None, :] < uidr[:, None]))) & (remc[None, :] >= 0)
                rank = gl.convert_layout(gl.sum(gl.where(bef, 1, 0), axis=1), BLT)
                uB = gl.sum(gl.where(hasr & (rank == kk), uid, 0), axis=0)
                jB = gl.sum(gl.where(uid == uB, nu - 1, 0), axis=0)
                k2 = lin - A - NR
                uC = gl.sum(gl.where(pc <= k2, 1, 0), axis=0)
                jC = gl.sum(gl.where(uid == uC, nu - pc + ne, 0), axis=0) + k2
                inA = lin < A
                inB = (lin >= A) & (kk < NR)
                bp = gl.where(inA, uA, gl.where(inB, uB, uC))
                s = gl.where(inA, jA, gl.where(inB, jB, jC))
                Sb = gl.sum(gl.where(uid == bp, nu, 0), axis=0)
                cht = gl.sum(gl.where(uid == bp, lu, 0), axis=0)
                b = bp // NPAIR
                h0 = 2 * (bp % NPAIR)
                if s < Sb:
                    _l8__body(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr,
                              pt_stride, qk_mul, lref, b, h0, s, Sb, k_ring, v_ring, v16a, v16b, pt_ring, tsb, L, HQ, HKV, G, PAGE, S, GSZ, NG,
                              STAGES, VBUF, MMAV, KFAST, PTD, ABL, FIN2, GUARD, PTR, GFORCE, TSON, PDLC, I32, NM, QH, DS, ALIAS, True, cht)
            elif TOPE > 0:
                # (fvsplit TOP-E split) grid (S, units) with S = S0 + 1 = slot stride; the TOPE = NC - units*S0 LONGEST units
                # (rank by seq_lens, ties by unit id; identical integer plan in every CTA) run S0 + 1 splits, all others S0;
                # program (0, bp) is re-mapped to split S0 of unit bp (the candidate extra splits launch first, so the
                # ones that are not needed exit within the first wave); the rest map to splits 0..S0-1 in the seed order.
                # TORD bit 0: request-first diagonal order of the regular splits (fvsched mode 2, grid (units, S));
                # TORD bit 1: candidate extra splits launched LAST instead of first
                if TORD == 4:
                    lin = gl.program_id(0) + NU * gl.program_id(1)
                elif TORD == 5:
                    lin = s + S * bp
                elif TORD % 2 == 1:
                    lin = gl.program_id(0) + NU * gl.program_id(1)
                else:
                    lin = s + S * bp
                if TORD >= 2:
                    xtra = lin >= NU * (S - 1)
                    lin2 = gl.minimum(lin, NU * (S - 1) - 1)
                    xi = lin - NU * (S - 1)
                else:
                    xtra = lin < NU
                    lin2 = gl.maximum(lin - NU, 0)
                    xi = lin
                if TORD == 4:
                    # diagonal over all S = S0 + 1 logical splits (fvsched mode 2); logical split S0 is the candidate extra
                    bp = gl.program_id(0)
                    s = (gl.program_id(1) + bp) % S
                elif TORD == 5:
                    bp = gl.program_id(1)
                    s = gl.program_id(0)
                elif TORD == 6:
                    # (fvsched+fvsplit) fixed-grid permutation BEFORE runtime-Sb eligibility.
                    bp = gl.program_id(1)
                    s = (gl.program_id(0) + bp) % S
                elif TORD % 2 == 1:
                    bp = gl.where(xtra, xi, lin2 % NU)
                    s = gl.where(xtra, S - 1, (lin2 // NU + lin2 % NU) % (S - 1))
                else:
                    bp = gl.where(xtra, xi, lin2 // (S - 1))
                    s = gl.where(xtra, S - 1, lin2 % (S - 1))
                b = bp // NPAIR
                h0 = 2 * (bp % NPAIR)
                BLT: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
                uid = gl.arange(0, UMAX, layout=BLT)
                uval = uid < NU
                sqv = gl.load(seq_ptr + uid // NPAIR, mask=uval, other=0)
                sqm = gl.load(seq_ptr + b)
                ahead = uval & ((sqv > sqm) | ((sqv == sqm) & (uid < bp)))
                rank = gl.sum(gl.where(ahead, 1, 0), axis=0)
                Sb = gl.where(rank < TOPE, S, S - 1)
                if s < Sb:
                    _l8__body(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr,
                              pt_stride, qk_mul, lref, b, h0, s, Sb, k_ring, v_ring, v16a, v16b, pt_ring, tsb, L, HQ, HKV, G, PAGE, S, GSZ, NG,
                              STAGES, VBUF, MMAV, KFAST, PTD, ABL, FIN2, GUARD, PTR, GFORCE, TSON, PDLC, I32, NM, QH, DS, ALIAS, SRT=SRT)
            else:
                _l8__body(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr,
                          pt_stride, qk_mul, lref, b, h0, s, S, k_ring, v_ring, v16a, v16b, pt_ring, tsb, L, HQ, HKV, G, PAGE, S, GSZ, NG,
                          STAGES, VBUF, MMAV, KFAST, PTD, ABL, FIN2, GUARD, PTR, GFORCE, TSON, PDLC, I32, NM, QH, DS, ALIAS, SRT=SRT)


def _l8__cap():
    if 'cap' not in _L8_STATE:
        try:
            _L8_STATE['cap'] = torch.cuda.get_device_capability() if torch.cuda.is_available() and (not _c3__INTERP_MODE) else None
        except Exception:
            raise NotImplementedError  # trim: path outside the launch census
    return _L8_STATE['cap']


def _l8__params(cfg, max_pages, sms):
    B, hkv = cfg['batch'], cfg['num_kv_heads']
    units = B * hkv // 2
    max_kv = max_pages * cfg['page_size']
    if _L8_CFG.get('bal'):
        # balanced split: S = per-unit split cap (slot stride); the kernel picks S_u <= S per unit from seq_lens
        raise NotImplementedError  # trim: path outside the launch census
    else:
        S = max(1, min(_L8_CFG['cps'] * sms // units, triton.cdiv(max_kv, _L8_CFG['min_chunk'])))
    gsz = min(_L8_CFG['group'], S)
    ng = triton.cdiv(S, gsz)
    return units, S, gsz, ng


def _l8__tope(cfg, max_pages, sms):
    if not _L8_CFG.get('tope') or _L8_CFG.get('bal') or not _L8_CFG.get('fin2'):
        raise NotImplementedError  # trim: path outside the launch census
    B, hkv = cfg['batch'], cfg['num_kv_heads']
    units = B * hkv // 2
    nc = _L8_CFG['cps'] * sms
    S0 = nc // units
    E = nc - units * S0
    if S0 < 1 or E <= 0 or S0 + 1 > triton.cdiv(max_pages * cfg['page_size'], _L8_CFG['min_chunk']):
        return None, 0
    return S0 + 1, E


def _l8__i32(cfg, data):
    kw = {}
    if _L8_CFG.get('i32'):
        kw['I32'] = True  # (pb form: int64 offsets, valid for any cache size)
    if _L8_CFG.get('nm') and cfg['page_size'] == 1 and int(_L8_CFG['ptd']) == 0:
        raise NotImplementedError  # trim: path outside the launch census
    return kw


def _l8_owns(cfg, data):
    if not (_L8_OK and _L8_CFG['enable']) or _c3__INTERP_MODE:
        return False
    dev = data['qkv'].device
    if dev.type != 'cuda':
        raise NotImplementedError  # trim: path outside the launch census
    cap = _l8__cap()
    if cap is None:
        raise NotImplementedError  # trim: path outside the launch census
    if not (tuple(cap) == (9, 0) or _L8_ANYCAP):
        return False
    if cfg['window'] or cfg['q_len'] != 8 or cfg['head_dim'] != 64 or cfg['num_kv_heads'] % 2:
        return False
    if cfg['num_q_heads'] // cfg['num_kv_heads'] != 8 or cfg['num_q_heads'] % cfg['num_kv_heads']:
        raise NotImplementedError  # trim: path outside the launch census
    return cfg['num_kv_heads'] == 2 and cfg['num_q_heads'] == 16 and cfg['batch'] in _L8_CFG['batches']


@triton.jit
def _spc_l8ex2(x, HW: tl.constexpr = HW_CVT):
    if HW:
        return tl.inline_asm_elementwise('ex2.approx.ftz.f32 $0, $1;', '=r,r', [x], dtype=tl.float32, is_pure=True, pack=1)
    else:
        return tl.exp2(x)


@triton.jit
def _spc_l8epi(qkv_ptr, seq_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr,
               L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, S: tl.constexpr, RR: tl.constexpr,
               TOPE: tl.constexpr = 0, NU: tl.constexpr = 1, UMAX: tl.constexpr = 32, VEC: tl.constexpr = False,
               SP: tl.constexpr = 16, PRE: tl.constexpr = True, RSP: tl.constexpr = 0, NCR: tl.constexpr = 1):
    """(sp-combine) PDL merge + epilogue of the _l8__ver paired finish (non-balanced split, FIN2): CTA (b*HKV + h, row
    slice). Slots (b*HKV + h) * S + s hold o_s = A_s / l_s and lw_s = log2(l_s) + ref; the same validity rule as
    _l8__merge_v (the split geometry from seq), the same fixed ascending order and the same LOG-domain weights."""
    bh = tl.program_id(0)
    rs = tl.program_id(1)
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    BN: tl.constexpr = 64
    rows = rs * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    b = bh // HKV
    h = bh % HKV
    tok = (b * L + rows // G).to(tl.int64)
    qh = h * G + rows % G
    seq = tl.load(seq_ptr + b)
    gt = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    vscale = tl.load(vs_ptr)
    if TOPE > 0:  # (fvsplit TOP-E) the unit's split count Sb in {S - 1, S}: the TOPE longest units (ties by unit id) get S
        NPAIR: tl.constexpr = HKV // 2
        bp = b * NPAIR + h // 2
        uid = tl.arange(0, UMAX)
        uval = uid < NU
        sqv = tl.load(seq_ptr + uid // NPAIR, mask=uval, other=0)
        ahead = uval & ((sqv > seq) | ((sqv == seq) & (uid < bp)))
        rank = tl.sum(tl.where(ahead, 1, 0), axis=0)
        Sb = tl.where(rank < TOPE, S, S - 1)
        chunk = tl.cdiv(tl.cdiv(seq, Sb), BN) * BN
        if RSP > 0:  # (rsp) = _l8__ver's remainder-split plan for this unit
            wv = tl.where(uval, tl.cdiv(tl.maximum(sqv, 1), BN), 0)
            Tt = tl.maximum(tl.cdiv(tl.sum(wv, axis=0), NCR), 1)
            wu = tl.cdiv(tl.maximum(seq, 1), BN)
            Sb = tl.minimum(tl.cdiv(wu, Tt), S)
            chunk = tl.maximum(Tt, tl.cdiv(wu, S)) * BN
    else:
        Sb = S
        chunk = tl.cdiv(tl.cdiv(seq, Sb), BN) * BN
    lts = (tl.maximum(seq - 1, 0) // BN) * BN
    _spc_wait()
    if PRE:
        # Load all FP32 slots before the log-weight max; keep the seed's ascending arithmetic and row layout.
        lws = ()
        oss = ()
        for j in tl.static_range(S):
            cc0 = tl.minimum(tl.minimum(j * chunk, lts), seq)
            cc1 = tl.minimum(tl.minimum((j + 1) * chunk, lts), seq)
            ok = (j < Sb) & ((cc1 > cc0) | (j == Sb - 1))
            ri = (bh * S + j).to(tl.int64) * 64 + rows
            lws += (tl.load(ws_l_ptr + ri, mask=ok & (rows >= 0), other=float('-inf'), cache_modifier='.cg'),)
            oss += (tl.load(ws_o_ptr + ri[:, None] * 64 + d[None, :], mask=(ok & (rows >= 0))[:, None], other=0.0, cache_modifier='.cg'),)
        tl.debug_barrier()
        M = tl.full([RR], float('-inf'), tl.float32)
        for j in tl.static_range(S):
            M = tl.maximum(M, lws[j])
        M = tl.where(M > float('-inf'), M, 0.0)
        LS = tl.zeros([RR], tl.float32)
        A = tl.zeros([RR, 64], tl.float32)
        for j in tl.static_range(S):
            w = _spc_l8ex2(lws[j] - M)
            A = A + oss[j] * w[:, None]
            LS = LS + w
    elif VEC:
        # (sp2 f3tope) ONE L2 round trip: the S slots' log-weights AND partial outputs as one masked [SP, RR(, 64)] load
        # (the two static loops below issue all lw loads, wait for M, then all os loads = two round trips). Same rule /
        # LOG-domain weights; FP32 tree sums instead of the ascending order.
        jv = tl.arange(0, SP)
        cv0 = tl.minimum(tl.minimum(jv * chunk, lts), seq)
        cv1 = tl.minimum(tl.minimum((jv + 1) * chunk, lts), seq)
        okv = (jv < S) & (jv < Sb) & ((cv1 > cv0) | (jv == Sb - 1))
        rv = (bh * S + jv).to(tl.int64)[:, None] * 64 + rows[None, :]
        ok2 = okv[:, None] & (rows >= 0)[None, :]
        lwv = tl.load(ws_l_ptr + rv, mask=ok2, other=float('-inf'), cache_modifier='.cg')
        osv = tl.load(ws_o_ptr + rv[:, :, None] * 64 + d[None, None, :], mask=ok2[:, :, None], other=0.0, cache_modifier='.cg')
        M = tl.max(lwv, axis=0)
        M = tl.where(M > float('-inf'), M, 0.0)
        wv = _spc_l8ex2(lwv - M[None, :])
        A = tl.sum(osv * wv[:, :, None], axis=0)
        LS = tl.sum(wv, axis=0)
    else:
      M = tl.full([RR], float('-inf'), tl.float32)
      for j in tl.static_range(S):
        cc0 = tl.minimum(tl.minimum(j * chunk, lts), seq)
        cc1 = tl.minimum(tl.minimum((j + 1) * chunk, lts), seq)
        ok = (j < Sb) & ((cc1 > cc0) | (j == Sb - 1))
        ri = (bh * S + j).to(tl.int64) * 64 + rows
        M = tl.maximum(M, tl.load(ws_l_ptr + ri, mask=ok & (rows >= 0), other=float('-inf'), cache_modifier='.cg'))
      M = tl.where(M > float('-inf'), M, 0.0)
      LS = tl.zeros([RR], tl.float32)
      A = tl.zeros([RR, 64], tl.float32)
      for j in tl.static_range(S):
        cc0 = tl.minimum(tl.minimum(j * chunk, lts), seq)
        cc1 = tl.minimum(tl.minimum((j + 1) * chunk, lts), seq)
        ok = (j < Sb) & ((cc1 > cc0) | (j == Sb - 1))
        ri = (bh * S + j).to(tl.int64) * 64 + rows
        lw = tl.load(ws_l_ptr + ri, mask=ok & (rows >= 0), other=float('-inf'), cache_modifier='.cg')
        os = tl.load(ws_o_ptr + ri[:, None] * 64 + d[None, :], mask=(ok & (rows >= 0))[:, None] & (d[None, :] >= 0), other=0.0,
                     cache_modifier='.cg')
        w = _spc_l8ex2(lw - M)
        A = A + os * w[:, None]
        LS = LS + w
    o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
    o = o * tl.rsqrt(tl.sum(o * o, axis=1) / 64.0 + 1e-05)[:, None]
    o = o / (1.0 + tl.exp(-gt))
    if RSP > 0:  # (attn-full) Sb == 1: _l8__ver's single split already wrote this unit's output (no partial slot)
        tl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], o.to(tl.bfloat16), mask=(Sb > 1) & (d[None, :] >= 0))
    else:
        tl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], o.to(tl.bfloat16))


_SPC_L8 = (16, 32)  # (ctl30: +16) full-verify batches on the _l8__ver (non-balanced, FIN2) path routed to the PDL two-node chain
_SPC_L8_VEC = True  # (sp2 f3tope) one-round-trip vectorised slot merge in _spc_l8epi (False: the two static loops)
_SPC_L8_SERIAL = {32}  # (integ12) batches whose _spc_l8epi keeps the seed's two-loop serial merge (PRE/VEC off; H200 rrk: PRE fv32 +0.36)
_SPC_L8_RR = 4  # rows per merge CTA (B200 dzd fv32 [MMAv2 build]: rr4 -13.9/-13.5, rr2 -12.0/-13.7, rr8 -12.6/-13.0 us)



_L8S_CFG = {16: 5}  # (x8-attn L8S) batch -> NCH (chunks of 1024 sorted page ids per split); {} = off
_L8S_U = 14  # (L8S) unsorted head tiles served by the seed's id ring (>= 2 NCH + STAGES)
_L8S_CK = {}


def _l8s_call(grid, cfg, data, nS, tope, rsp, *args, **kw):
    """_l8__ver[grid](*args, **kw), with SRT = SHIFT + 32 NCH + 1024 U and the sort's extra dynamic smem where the plan allows."""
    n = _L8S_CFG.get(cfg['batch'])
    # a split holds <= cdiv(width, S - 1) ids: the head grows past _L8S_U until the sorted tail fits NCH chunks (B=32: the last
    # 1024 NCH ids of each split are sorted)
    U = max(_L8S_U, (triton.cdiv(data['page_table'].shape[1], max(nS - 1, 1)) - 1024 * (n or 0) + 63) // 64)
    if n and not (_c3__INTERP_MODE or cfg['page_size'] != 1 or not tope or rsp or _L8_TS[0] is not None or not _L8_CFG.get('alias')
                  or U < 2 * n + _L8_CFG['stages']):
        rows = data['k_cache'].shape[0] * data['k_cache'].shape[1]
        kw['SRT'] = max(0, (rows - 1).bit_length() - 5) + 32 * n + 1024 * U
        ck = _l8__ver.warmup(*args, grid=grid, **kw)
        ck._init_handles()
        shared = (ck.metadata.shared + 127) // 128 * 128 + 512 + 4096 * n
        okey = (id(ck), shared)
        if okey not in _L8S_CK:  # sets MAX_DYNAMIC_SHARED_SIZE (as _dr_kernel_fn); 2 CTAs/SM or the seed's path
            _L8S_CK[okey] = shared <= 113 * 1024 and triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(ck.function, shared, 1) >= 0
        if _L8S_CK[okey]:
            sig = __import__('inspect').signature(_l8__ver.fn).parameters
            vals = [args[i] if i < len(args) else kw[nm] if nm in kw else sig[nm].default for i, nm in enumerate(_l8__ver.arg_names)]
            return ck.run(grid[0], grid[1], 1, torch.cuda.current_stream(args[0].device).cuda_stream, ck.function, (4, 1, shared),
                          None, None, None, *vals)
        kw['SRT'] = 0
    _l8__ver[grid](*args, **kw)


def _l8_kernel_fn(data):
    cfg = data['config']
    qkv = data['qkv']
    dev = qkv.device
    B, L = cfg['batch'], cfg['q_len']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    pt = data['page_table']
    assert qkv.is_contiguous() and data['k_cache'].is_contiguous() and data['v_cache'].is_contiguous() and pt.is_contiguous()
    units, S, gsz, ng = _l8__params(cfg, pt.shape[1], _c3__w5_num_sms(dev))
    St, tope = _l8__tope(cfg, pt.shape[1], _c3__w5_num_sms(dev))
    rsp = int(_L8_CFG.get('rsp', 0)) if (tope and B in _SPC_L8 and B in _L8_CFG.get('rsp_b', (16, 32)) and _L8_TS[0] is None) else 0
    if rsp:
        St = St - 1 + rsp  # (rsp) S0 + rsp slots per unit
    if tope:
        S = St
        gsz = min(_L8_CFG['group'], S)
        ng = triton.cdiv(S, gsz)
    assert _L8_CFG['ptd'] != 0 or _L8_CFG['ptr'] >= _L8_CFG['stages'] + 2, 'page-id ring needs ptr >= stages + 2'
    groups = B * hkv
    key = (str(dev), B, L, hq, hkv, S, ng)
    ws = _L8_WS.get(key)
    if ws is None:
        ws = (torch.empty((groups * S * 64 * 64,), dtype=torch.float32, device=dev), torch.empty((groups * S * 64,), dtype=torch.float32, device=dev),
              torch.empty((groups * ng * 64 * 64,), dtype=torch.float32, device=dev), torch.empty((groups * ng * 64,), dtype=torch.float32, device=dev),
              torch.zeros((groups * (ng + 1),), dtype=torch.int32, device=dev))
        _L8_WS[key] = ws
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg['qk_scale_factor'] * cfg['sm_scale'] * _c3_LOG2E
    mmav = 3 if tuple(_l8__cap()) == (9, 0) else 2
    extra = {'maxnreg': _L8_CFG['maxnreg']} if _L8_CFG.get('maxnreg') else {}
    bal = bool(_L8_CFG.get('bal'))
    nc = _L8_CFG['cps'] * _c3__w5_num_sms(dev)
    tord = int(_L8_CFG.get('tord', 0)) if tope else 0
    if cfg['page_size'] != 1 and tord in (4, 6):
        tord = 0  # preserve TOP-E's original PAGE64 ordering, not the PAGE1 scheduling hypothesis
    if bal:
        raise NotImplementedError  # trim: path outside the launch census
    elif tope and tord in (1, 3, 4):
        raise NotImplementedError  # trim: path outside the launch census
    else:
        grid = (S, units)
    spc = (B in _SPC_L8 and not bal and bool(_L8_CFG['fin2']) and S > 1 and _L8_TS[0] is None)
    if spc:
        extra = dict(extra, PDLC=True)
    if _L8_CFG.get('qh'):
        extra = dict(extra, QH=True)  # (fvmemgap QH) q prologue after the first K/V issue
    if _L8_CFG.get('ds') and _L8_CFG['fin2']:
        extra = dict(extra, DS=True)  # (fvmemgap DS) partial slots stored straight from the wgmma layout
    if _L8_CFG.get('alias'):
        extra = dict(extra, ALIAS=True)  # (N16 ring-alias) one K|V stage ring, V16 in the dead stage
    if rsp:
        extra = dict(extra, RSP=rsp, NCR=max(1, nc - int(_L8_CFG.get('rspn', {}).get(B, 0))))
    _l8s_call(grid, cfg, data, S, tope, rsp, qkv, data['cache_loc'], data['seq_lens'], pt, data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], out,
                         ws[0], ws[1], ws[2], ws[3], ws[4], pt.stride(0), qk_mul, float(_L8_CFG['lref']),
                         L=L, HQ=hq, HKV=hkv, G=hq // hkv, PAGE=cfg['page_size'], S=S, GSZ=gsz, NG=ng, STAGES=_L8_CFG['stages'],
                         VBUF=_L8_CFG['vbuf'], MMAV=mmav, KFAST=int(_L8_CFG['kfast']), PTD=int(_L8_CFG['ptd']), ABL=int(_L8_CFG['abl']), FIN2=bool(_L8_CFG['fin2']), GUARD=bool(_L8_CFG['guard']), PTR=int(_L8_CFG['ptr']), GFORCE=bool(_L8_CFG.get('gforce', False)), BAL=bal, NC=nc, UMAX=max(32, triton.next_power_of_2(units)), NU=units, ts_ptr=_L8_TS[0], TSON=_L8_TS[0] is not None, TOPE=tope, TORD=tord, num_warps=4, **_l8__i32(cfg, data), **extra)
    if spc:
        RR = min(_L8_CFG.get('epi_rr_by_batch', {}).get(B, _SPC_L8_RR), 64)
        pdl = {} if (_c3__INTERP_MODE or not _SPC_PDL) else dict(launch_pdl=True)
        _spc_l8epi[(groups, 64 // RR)](qkv, data['seq_lens'], data['v_scale'], out, ws[0], ws[1], L=L, HQ=hq, HKV=hkv, G=hq // hkv,
                                       S=S, RR=RR, TOPE=tope, NU=units, UMAX=max(32, triton.next_power_of_2(units)),
                                       VEC=bool(_SPC_L8_VEC) and B not in _SPC_L8_SERIAL, SP=triton.next_power_of_2(S),
                                       PRE=B not in _SPC_L8_SERIAL, RSP=rsp, NCR=max(1, nc - int(_L8_CFG.get('rspn', {}).get(B, 0))), num_warps=_L8_CFG.get('ew') or 4, num_stages=1, **pdl,
                                       **({'maxnreg': _L8_CFG['emr']} if _L8_CFG.get('emr') else {}))
    return out


# ================= s8c: item5-sl8-w3 CHAIN — sliding decode B32 (prefix _s8c_ / _S8C_) =================
# Measured (B200 globaltimer/clock64 stage timeline of the seed, H200 plan forced; /shared/item5/agent-sl8/agent-sl8-w3/BUDGET.md):
# at sd32 the seed's plan (tn128 nt1 newsep0, 512 CTAs) puts the new token into the LAST cached split of every (b, head
# pair); that split is the group's last arriver in 84 % of the groups (critical path = cached split + new-token work).
# (s8c PACK) the new-token-only split (s == S, NEWSEP = 1 semantics: no cached keys) of NNU = 2 consecutive groups runs
#   in each of NNEW = 16 extra programs placed FIRST in the grid: 16 + 16 x 32 = 528 programs = exactly one H200 wave at
#   4 CTAs/SM (maxnreg 128; sm_90 123 regs, 0 spills); the packed programs skip the seq load (NEWONLY: c0 = c1 = 0, no
#   page-table / K-V loads, no dependent DRAM trip), finish within ~3 us and add their fp32 partial (+ counter
#   arrival) to the same zeroed workspace; the 512 cached splits are now uniform. Packing only if the grid fits one
#   wave of 4 CTAs/SM on this GPU (else the seed's unpacked plan).
# (s8c QF2 = 2) the seq-independent loads (q rows, position, scales, gate rows, RoPE table) are issued right AFTER the
#   seq load, followed by a CTA barrier so ptxas cannot sink them below the page-table load: they ride in the seq trip's
#   shadow instead of leaving after the page-table trip (seed) — the seq load itself is not delayed (seed QF puts them
#   BEFORE the seq load). q and gate stay bf16 in registers until the seed's use points.
# Same tiles, same strict precision as the seed (_s2_sd_attn body copied: fp32 scores, fp32 row sums of unrounded P,
# fp16 P only as the P.V operand, fp32 red.add partials, self-resetting last-arriver counter). No spin-waits.
# B200 (INST=3, d_first vs seed#0, us): sd32 PACK -0.95 (ujb) / -0.75 (ymq); PACK+QF2(2) -1.01 (ymq); QF2(2) alone -0.49.
_S8C_CFG = {"batches": (32,), "pack": (32,), "nnew": 16, "qf2": {32: 2}}


def _s8c_owns(cfg):
    return cfg["q_len"] == 1 and cfg["batch"] in _S8C_CFG["batches"] and _s2_owns(cfg)


def _s8c_kernel_fn(data):
    cfg = data["config"]
    B = cfg["batch"]
    plan = _s2_auto("sd", data)
    ngrp = B * (cfg["num_kv_heads"] // 2)
    nnew = int(globals().get("_SDPF_NNEW%d" % B, _S8C_CFG.get("nnew_b", {}).get(B, _S8C_CFG["nnew"])))  # (sdpf) per-batch packed-program count
    pack = B in _S8C_CFG["pack"] and ngrp % nnew == 0
    if pack:
        S = max(1, triton.cdiv(min(cfg["window"] - 1, data["page_table"].shape[1] * cfg["page_size"]), plan["tn"] * plan["nt"]))
        dev = data["qkv"].device
        if dev.type == "cuda" and not _INTERP_MODE and nnew + S * ngrp > 4 * _w2_sms(dev):
            raise NotImplementedError  # trim: path outside the launch census
    if pack:
        plan = dict(plan, newsep=1)
    grid, args, kw, out = _s2_sd_args(data, plan)
    kw = dict(kw, QF2=int(_S8C_CFG["qf2"].get(B, 0)), LSTR=args[11].numel() // (ngrp * kw["NCP"]), LOFF=0)
    if pack:
        kw.update(NNEW=nnew, NNU=ngrp // nnew)
        if ngrp // nnew > 1 and globals().get("_SDPF_NPF%d" % B, 0):
            kw["NPF"] = 2  # (sdpf) L2 prefetch of the later packed units' qkv rows
        if not _INTERP_MODE:
            kw["maxnreg"] = 128  # 4 CTAs/SM: NNEW + S * groups = 528 = one H200 wave (132 SMs x 4)
        grid = (nnew + kw["S"] * ngrp,)
    if (B in _SPC_SD2 and kw["NCP"] == 1 and kw["BRED"] == 0 and not kw["GLATE"] and kw["LSTR"] == 2 * kw["G"]
            and kw["LOFF"] == 0 and kw["S"] + kw["NEWSEP"] > 1):
        _s8c_sd_attn[grid](*args, **kw, PDLC=True)
        pdl = {} if (_INTERP_MODE or not _SPC_PDL) else dict(launch_pdl=True)
        R = 2 * kw["G"]
        _spc_epi[(ngrp, R // _spc_rr(R))](data["qkv"], data["v_scale"], out, args[10], args[11], KIND=0, L=1, HQ=kw["HQ"], HKV=kw["HKV"], RR=_spc_rr(R),
                          G=kw["G"], NRH=1, R=R, LST=R, CNTL=False, FSIG=False,
                          VSC=256.0 if kw["L73D"] == 2 else 1.0, num_warps=_SPC_WARPS, num_stages=1, **pdl)
        return out


@triton.jit
def _s8c_sd_body(s, bp, qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
                wa_ptr, wl_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr,
                HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
                S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr, MREF: tl.constexpr,
                GLATE: tl.constexpr = False, FREF: tl.constexpr = False, QF: tl.constexpr = False,
                CPAD: tl.constexpr = 1, BRED: tl.constexpr = 0, NCP: tl.constexpr = 1, VRED: tl.constexpr = False,
                LF: tl.constexpr = False, L73D: tl.constexpr = 0,
                LSTR: tl.constexpr = 16, LOFF: tl.constexpr = 0, QF2: tl.constexpr = False, NEWONLY: tl.constexpr = False,
                PDLC: tl.constexpr = False):
    NS: tl.constexpr = S + NEWSEP
    NPAIR: tl.constexpr = HKV // 2
    R: tl.constexpr = 2 * G
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    KVROW: tl.constexpr = HKV * 64
    CH: tl.constexpr = TN * NT
    b = bp // NPAIR
    h0 = 2 * (bp % NPAIR)
    d = tl.arange(0, 64)
    c = tl.arange(0, 128)
    r = tl.arange(0, R)
    hh = r // G
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    if QF:  # (r6c) seq-independent loads (q rows, position, scales, gate, RoPE table) before the seq load + barrier
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
        gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
        if not GLATE:
            gt = tl.load(gp)
        ivd = tl.load(inv_ptr + tl.arange(0, 32))
        tl.debug_barrier()
    # ---- dependent chain first: seq -> page table -> first K/V tile ----
    if NEWONLY:
        seq = pt_stride * 0
    else:
        seq = tl.load(seq_ptr + b)
    if QF2:  # (s8c) every seq-independent load leaves right AFTER the seq load, in its shadow (no barrier; the bf16 q/gate
        # registers are only consumed after the K/V loads are issued, so nothing waits on them before the page-table load)
        qraw = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :])
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
        gt = tl.load(rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :])
        ivd = tl.load(inv_ptr + tl.arange(0, 32))
        if QF2 == 2:  # scheduling fence: keeps the loads above in the seq shadow (ptxas otherwise sinks them below the pt load)
            tl.debug_barrier()
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    if NEWSEP:
        is_new = s == S
    else:
        is_new = s == S - 1
    c0 = tl.minimum(lo + s * CH, seq)
    c1 = tl.minimum(c0 + CH, seq)
    nn = tl.arange(0, TN)
    t = c0 + nn
    tm = t < c1
    if PAGE == 1:
        phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
    else:
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
    kvo = phys[:, None] * KVROW + h0 * 64 + c[None, :]
    k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
    v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
    if NT > 1:
        t2 = t + TN
        tm2 = t2 < c1
        if PAGE == 1:
            phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
        else:
            phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    # ---- independent loads ----
    if QF2:
        qx = qraw.to(tl.float32)
    elif not QF:
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
    if GLATE:
        if is_new:
            _w2_l2_prefetch(rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r) * 64)
    elif not QF and not QF2:
        gt = tl.load(gp)
    # ---- q prologue: rmsnorm + RoPE (one position) -> block-diagonal [R, 128] E4M3 ----
    d2 = tl.arange(0, 32)
    if QF or QF2:
        cs, sn = _cos_sin(pos.to(tl.float32) * ivd)  # [32]
    else:
        cs, sn = _cos_sin(pos.to(tl.float32) * tl.load(inv_ptr + d2))  # [32]
    csr = tl.broadcast_to(cs[None, :], (R, 32))
    snr = tl.broadcast_to(sn[None, :], (R, 32))
    qn = _w2_norm_rope(qx, csr, snr, R)
    sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]  # [R, 2, 1]
    q8 = _to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
    qT = tl.trans(q8)
    m = tl.full([R], -1e30, tl.float32)
    l = tl.zeros([R], tl.float32)
    accT = tl.zeros([128, R], tl.float32)
    # ---- new token: both heads' k/v, norm/RoPE/E4M3, single-writer store, attend from registers ----
    if is_new:
        h2 = tl.arange(0, 2)
        kp = rowb + HQ * 64 + h0 * 64 + h2[:, None] * 64 + d[None, :]
        kx = tl.load(kp).to(tl.float32)
        vx = tl.load(kp + HKV * 64).to(tl.float32)
        loc = tl.load(loc_ptr + b).to(tl.int64)
        kn = _to_e4m3(_w2_norm_rope(kx, tl.broadcast_to(cs[None, :], (2, 32)), tl.broadcast_to(sn[None, :], (2, 32)), 2) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = loc * KVROW + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 128))
        sc = tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale
        if FREF:  # (r1c) fixed reference 0 (QK-norm bounds |score| <= ~73 in log2 units)
            pn = tl.exp2(sc)
            l = pn
            accT = tl.reshape(vn.to(tl.float32), (128, 1)) * pn[None, :]
        elif L73D > 0:  # (l73) every P carries the common factor 2^8 (P = 2^(s - m + 8)): the new key's P is 256 (L73D 2: V * 2^-8)
            m = sc
            l = tl.full([R], 256.0, tl.float32)
            accT = tl.reshape(vn.to(tl.float32) * (1.0 if L73D == 2 else 256.0), (128, 1)) + tl.zeros([128, R], tl.float32)
        else:
            m = sc
            l = tl.full([R], 1.0, tl.float32)
            accT = tl.reshape(vn.to(tl.float32), (128, 1)) + tl.zeros([128, R], tl.float32)
    # ---- cached keys ----
    if c0 < c1:
        for it in tl.static_range(NT):
            k = k_c
            v = v_c
            tcur = c0 + it * TN + nn
            if it + 1 < NT:
                tmn = (tcur + TN) < c1
                kvo = phys_n[:, None] * KVROW + h0 * 64 + c[None, :]
                k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
                v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
                if it + 2 < NT:
                    t3 = tcur + 2 * TN
                    tm3 = t3 < c1
                    if PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
            if L73D > 0:  # (l73) fp32 scores; scale folded into the exp FFMA; mask only on a partial chunk
                raw = tl.dot(k, qT)  # [TN, R] fp32
                if c0 + (it + 1) * TN > c1:
                    raw = tl.where((tcur < c1)[:, None], raw, float("-inf"))
                m_new = tl.maximum(m, tl.max(raw, 0) * qk_scale)
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(raw * qk_scale - (m_new - 8.0)[None, :])  # fp32 P in [0, 256]
                l = l * alpha + tl.sum(p, 0)  # fp32 row sums of the unrounded P
                if L73D == 2:  # fp16 P . (V * 2^-8 by ALU bit moves; 2^8 folded into vscale)
                    accT = accT * alpha[None, :] + tl.dot(tl.trans(_l73_v16(v, 2)), p.to(tl.float16))
                elif L73D == 3:  # E4M3 P (as FA3's FP8 P.V; P <= 256 < 448) . E4M3 V: no V conversion
                    accT = accT * alpha[None, :] + tl.dot(tl.trans(v), _to_e4m3(p))
                else:
                    accT = accT * alpha[None, :] + tl.dot(tl.trans(v.to(tl.float16)), p.to(tl.float16))
                m = m_new
            elif FREF:
                sT = tl.dot(k, qT) * qk_scale  # [TN, R]
                p = tl.where((tcur < c1)[:, None], tl.exp2(sT), 0.0)
                l = l + tl.sum(p, 0)
                accT = accT + _r1_pv(tl.trans(v), p)
            else:
                sT = tl.dot(k, qT) * qk_scale  # [TN, R]
                sT = tl.where((tcur < c1)[:, None], sT, float("-inf"))
                m_new = tl.maximum(m, tl.max(sT, 0))
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(sT - m_new[None, :])
                l = l * alpha + tl.sum(p, 0)
                accT = accT * alpha[None, :] + tl.dot(tl.trans(v.to(tl.float16)), p.to(tl.float16))
                m = m_new
    if L73D == 2:
        vscale = vscale * 256.0  # V entered P.V as V * 2^-8 (exact)
    acc = tl.trans(accT)  # [R, 128]: each row keeps its own head's half
    o = tl.sum(tl.where(sel, tl.reshape(acc, (R, 2, 64)), 0.0), axis=1)  # [R, 64]
    ob = out_ptr + b.to(tl.int64) * (HQ * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
    if NS == 1:
        if GLATE:
            gt = tl.load(gp)
        _w2_epi(o, l, vscale, gt, ob)
    else:
        rr = bp.to(tl.int64) * R + r
        if FREF:
            f = tl.full([R], 1.0, tl.float32)
        else:
            f = tl.exp2(tl.minimum(m - MREF, 100.0))
        # (s2) NCP accumulator copies (split s -> copy s % NCP), BRED bf16 accumulator, CPAD counter stride
        rw = (bp.to(tl.int64) * NCP + s % NCP) * R + r
        r0 = bp.to(tl.int64) * NCP * R + r
        wab = wa_ptr.to(tl.pointer_type(tl.bfloat16))
        tl.static_assert(BRED == 0, "strict: fp32 partials only")  # (s8c) the seed's bf16 accumulator branches removed
        if VRED:
            _w2_red4(wa_ptr, rw, o * f[:, None], R)
        else:
            tl.atomic_add(wa_ptr + rw[:, None] * 64 + d[None, :], o * f[:, None], sem="relaxed", scope="gpu")
        rwl = (bp.to(tl.int64) * NCP + s % NCP) * LSTR + LOFF + r  # (s8c) l slots: LSTR-float stride per (b, pair)
        tl.atomic_add(wl_ptr + rwl, l * f, sem="relaxed", scope="gpu")  # Triton masks the replicated l lanes
        if not PDLC:
            _rel_sync()
            if LF:  # (s2) lean fences: release = every thread's fence + CTA barrier (threadFenceReduction pattern), so the
                # counter atomic itself is acquire-only (no 2nd MEMBAR before it) and the last arriver's loads follow it through
                # the CTA barrier (no 3rd MEMBAR); the .cg loads read L2
                arrived = tl.atomic_add(cnt_ptr + bp * CPAD, 1, sem="acquire", scope="gpu")
            else:
                arrived = tl.atomic_add(cnt_ptr + bp * CPAD, 1, sem="acq_rel", scope="gpu")
            if arrived == NS - 1:
                if LF:
                    tl.debug_barrier()
                else:
                    _acq_sync()
                if BRED:
                    A = tl.load(wab + r0[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                else:
                    A = tl.load(wa_ptr + r0[:, None] * 64 + d[None, :], cache_modifier=".cg")
                r0l = bp.to(tl.int64) * NCP * LSTR + LOFF + r
                LS = tl.load(wl_ptr + r0l, cache_modifier=".cg")
                for cc in tl.static_range(1, NCP):
                    if BRED:
                        A += tl.load(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                    else:
                        A += tl.load(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg")
                    LS += tl.load(wl_ptr + r0l + cc * LSTR, cache_modifier=".cg")
                if GLATE:
                    gt = tl.load(gp)
                tl.debug_barrier()  # all reads done before any reset (LS replicated across threads)
                for cc in tl.static_range(NCP):
                    if BRED:
                        tl.store(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.bfloat16))
                    else:
                        tl.store(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.float32))
                    tl.store(wl_ptr + r0l + cc * LSTR, tl.zeros([R], tl.float32))
                tl.store(cnt_ptr + bp * CPAD, 0)
                _w2_epi(A, LS, vscale, gt, ob)


@triton.jit
def _s8c_sd_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
                wa_ptr, wl_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr,
                HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
                S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr, MREF: tl.constexpr,
                GLATE: tl.constexpr = False, FREF: tl.constexpr = False, QF: tl.constexpr = False,
                CPAD: tl.constexpr = 1, BRED: tl.constexpr = 0, NCP: tl.constexpr = 1, VRED: tl.constexpr = False,
                LF: tl.constexpr = False, L73D: tl.constexpr = 0,
                LSTR: tl.constexpr = 16, LOFF: tl.constexpr = 0, QF2: tl.constexpr = False,
       NNEW: tl.constexpr = 0, NNU: tl.constexpr = 1, NPF: tl.constexpr = 0, PDLC: tl.constexpr = False):
    if PDLC:
        _spc_trigger()
    # (s8c PACK) programs [0, NNEW): each runs the new-token-only split (s == S, NEWSEP = 1) of NNU consecutive groups
    # (no cached keys: it never waits for the page-table/K-V chain of a split and finishes long before them);
    # programs [NNEW, NNEW + S * groups): the S cached-key splits, uniform work (no straggling new-token split).
    pid = tl.program_id(0)
    if NNEW == 0:  # not packed: the seed's grid and program mapping
        _s8c_sd_body(tl.program_id(0), tl.program_id(1), qkv_ptr=qkv_ptr, pos_ptr=pos_ptr, loc_ptr=loc_ptr, seq_ptr=seq_ptr, pt_ptr=pt_ptr, kc_ptr=kc_ptr, vc_ptr=vc_ptr, ks_ptr=ks_ptr, vs_ptr=vs_ptr, out_ptr=out_ptr, wa_ptr=wa_ptr, wl_ptr=wl_ptr, cnt_ptr=cnt_ptr, pt_stride=pt_stride, qk_mul=qk_mul, inv_ptr=inv_ptr, HQ=HQ, HKV=HKV, G=G, PAGE=PAGE, WINDOW=WINDOW, S=S, NEWSEP=NEWSEP, TN=TN, NT=NT, MREF=MREF, GLATE=GLATE, FREF=FREF, QF=QF, CPAD=CPAD, BRED=BRED, NCP=NCP, VRED=VRED, LF=LF, L73D=L73D, LSTR=LSTR, LOFF=LOFF, QF2=QF2, PDLC=PDLC)
    elif pid < NNEW:
        if NPF == 2:  # (sdpf) sliding decode: L2 prefetch, at program start, of the qkv rows of units 1.. (NPAIR groups per
            # token; unit u = group pid * NNU + u) + their cache_loc / position entries, so the later units' loads hit L2
            # instead of queuing behind the K/V gather traffic of the cached splits
            ROWD: tl.constexpr = (2 * HQ + 2 * HKV) * 64
            NLD: tl.constexpr = ROWD // 64
            NPR: tl.constexpr = HKV // 2
            i_ = tl.minimum(tl.arange(0, 256), (NNU - 1) * NLD - 1)
            tk_ = (pid * NNU + 1 + i_ // NLD) // NPR
            _w2_l2_prefetch(qkv_ptr + tk_.to(tl.int64) * ROWD + (i_ % NLD) * 64)
            _w2_l2_prefetch(loc_ptr + (pid * NNU + 1) // NPR)
            _w2_l2_prefetch(pos_ptr + (pid * NNU + 1) // NPR)
        elif NPF:  # (s8c) L2 prefetch of the whole qkv rows of this program's tokens: units 2.. hit L2
            ROWE: tl.constexpr = (2 * HQ + 2 * HKV) * 64
            NLN: tl.constexpr = ROWE // 64
            NTK: tl.constexpr = (NNU * L) // HKV
            i_ = tl.minimum(tl.arange(0, 1024), NTK * NLN - 1)
            _w2_l2_prefetch(qkv_ptr + ((pid * NNU // HKV) * L + i_ // NLN).to(tl.int64) * ROWE + (i_ % NLN) * 64)
        for u_ in tl.static_range(NNU):
            _s8c_sd_body(S, pid * NNU + u_, qkv_ptr=qkv_ptr, pos_ptr=pos_ptr, loc_ptr=loc_ptr, seq_ptr=seq_ptr, pt_ptr=pt_ptr, kc_ptr=kc_ptr, vc_ptr=vc_ptr, ks_ptr=ks_ptr, vs_ptr=vs_ptr, out_ptr=out_ptr, wa_ptr=wa_ptr, wl_ptr=wl_ptr, cnt_ptr=cnt_ptr, pt_stride=pt_stride, qk_mul=qk_mul, inv_ptr=inv_ptr, HQ=HQ, HKV=HKV, G=G, PAGE=PAGE, WINDOW=WINDOW, S=S, NEWSEP=NEWSEP, TN=TN, NT=NT, MREF=MREF, GLATE=GLATE, FREF=FREF, QF=QF, CPAD=CPAD, BRED=BRED, NCP=NCP, VRED=VRED, LF=LF, L73D=L73D, LSTR=LSTR, LOFF=LOFF, QF2=QF2, NEWONLY=True, PDLC=PDLC)
    else:
        q_ = pid - NNEW
        _s8c_sd_body(q_ % S, q_ // S, qkv_ptr=qkv_ptr, pos_ptr=pos_ptr, loc_ptr=loc_ptr, seq_ptr=seq_ptr, pt_ptr=pt_ptr, kc_ptr=kc_ptr, vc_ptr=vc_ptr, ks_ptr=ks_ptr, vs_ptr=vs_ptr, out_ptr=out_ptr, wa_ptr=wa_ptr, wl_ptr=wl_ptr, cnt_ptr=cnt_ptr, pt_stride=pt_stride, qk_mul=qk_mul, inv_ptr=inv_ptr, HQ=HQ, HKV=HKV, G=G, PAGE=PAGE, WINDOW=WINDOW, S=S, NEWSEP=NEWSEP, TN=TN, NT=NT, MREF=MREF, GLATE=GLATE, FREF=FREF, QF=QF, CPAD=CPAD, BRED=BRED, NCP=NCP, VRED=VRED, LF=LF, L73D=L73D, LSTR=LSTR, LOFF=LOFF, QF2=QF2, PDLC=PDLC)


# ================= integ8 (cycle 08) per-shape picks: H200 same-job pick bench item5-1026212514-juy =================
# sliding verify: FP32 vector reductions (red.global.add.v4.f32) of the split partials at these plan keys (item10-xfer H200 xrn;
# integ8 h9). Strict: FP32 partials unchanged, only the atomic width.
_I8_VRED = (16,32,)
for _i8k in _I8_VRED:
    _S2_PLAN_MRG[_i8k]["vred"] = 1
# (attn-int7 DPW2) large-work plan key 128 (B * num_kv_heads / 2 >= 81; scored keys 1 / 16 / 32 unchanged): sd = 128-key splits,
# multi-wave (fixed: no one-wave occupancy search, which ended at 8 chained tiles x 2 splits per group); sv = 8 x 64-key tiles.
_S2_BIGW = True
if _S2_BIGW:
    for _t in (_S2_DPLAN_MRG, _S2_DPLAN_SVX):
        _t[128] = dict(tn=128, nt=1, newsep=1, warps=4, cpad=32, bred=0, lf=1, fixed=True)
    for _t in (_S2_PLAN_MRG, _S2_PLAN_SVX):
        _t[128] = dict(_S2_PLAN_MRG[32], nt=8, newsep=0, fixed=True)
    S2_MODE[128] = "mrg"
    S2_DMODE[128] = "mrg"
# fv16 _f3_: E4M3 rounds the NORMALISED query exactly like the reference (scale qk_mul*k_scale applied to S in FP32) (item21 c8d)
_F3_CFG['fold'] = 0

# sd1: one KV head per split CTA; padding rows never store or contribute FP32 atomics.
@triton.jit
def _sd1_head_epi(A, LS, vscale, gt, ob, mask):
    o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
    o = o * tl.rsqrt(tl.sum(o * o, axis=1) / 64.0 + 1e-5)[:, None]
    o = o * tl.sigmoid(gt.to(tl.float32))
    tl.store(ob, o.to(tl.bfloat16), mask=mask[:,None])

@triton.jit
def _sd1_head_combine(acc, l, m, grp, s, gt, ob, vscale, wa_ptr, wl_ptr, cnt_ptr, r, d,
                 NS: tl.constexpr, R: tl.constexpr, MREF: tl.constexpr, CPAD: tl.constexpr, LF: tl.constexpr,
                 CNTL: tl.constexpr, LST: tl.constexpr, FSIG: tl.constexpr, VRED: tl.constexpr = False, G: tl.constexpr = 8):
    """fp32 fixed-reference red.add combine (seed's s2 path, NCP=1) + self-resetting counter; last arriver: epilogue."""
    f = tl.exp2(tl.minimum(m - MREF, 100.0))
    rw = grp.to(tl.int64) * R + r
    if CNTL:
        lp = wl_ptr + grp.to(tl.int64) * LST + _l71_lidx(r)
        cp = (wl_ptr + grp.to(tl.int64) * LST + 16).to(tl.pointer_type(tl.int32))
    else:
        lp = wl_ptr + rw
        cp = cnt_ptr + grp * CPAD
    ap = wa_ptr + rw[:, None] * 64 + d[None, :]
    if VRED:  # red.global.add.v4.f32: a quarter of the L2 atomic ops
        _w2_red4(wa_ptr, rw, acc * f[:, None], R)
    else:
        tl.atomic_add(ap, acc * f[:, None], mask=(r < G)[:,None], sem="relaxed", scope="gpu")
    tl.atomic_add(lp, l * f, mask=r < G, sem="relaxed", scope="gpu")
    _rel_sync()
    if LF:
        arrived = tl.atomic_add(cp, 1, sem="acquire", scope="gpu")
    else:
        arrived = tl.atomic_add(cp, 1, sem="acq_rel", scope="gpu")
    if arrived == NS - 1:
        if LF:
            tl.debug_barrier()
        else:
            _acq_sync()
        A = tl.load(ap, mask=(r < G)[:,None], other=0., cache_modifier=".cg")
        LS = tl.load(lp, mask=r < G, other=0., cache_modifier=".cg")
        tl.debug_barrier()  # every thread's reads done before any reset
        tl.store(ap, tl.zeros([R, 64], tl.float32), mask=(r < G)[:,None])
        tl.store(lp, tl.zeros([R], tl.float32), mask=r < G)
        tl.store(cp, 0)
        _sd1_head_epi(A, LS, vscale, gt, ob, r < G)


@triton.jit
def _sd1_head_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
                 wa_ptr, wl_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr, npt, nkv,
                 HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
                 S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr, MREF: tl.constexpr,
                 QF: tl.constexpr = False, CPAD: tl.constexpr = 1, LF: tl.constexpr = False,
                 SPEC: tl.constexpr = 0, CNTL: tl.constexpr = False, WARM: tl.constexpr = False, WNP: tl.constexpr = 1, VRED: tl.constexpr = False):
    s = tl.program_id(0)
    bp = tl.program_id(1)
    NS: tl.constexpr = S + NEWSEP
    NPAIR: tl.constexpr = HKV
    R: tl.constexpr = 16
    LST: tl.constexpr = 2 * R if CNTL else R
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    KVROW: tl.constexpr = HKV * 64
    CH: tl.constexpr = TN * NT
    b = bp // NPAIR
    h0 = bp % NPAIR
    d = tl.arange(0, 64)
    c = tl.arange(0, 64)
    r = tl.arange(0, R)
    hh = r // G
    nn = tl.arange(0, TN)
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    if NS > 1:
        _l71_warm(wa_ptr, wl_ptr, bp, s, NS, R, LST, WARM, WNP)
    if SPEC:  # (802) predicted window of the longest request: page-table entries leave with the seq load
        sp = npt * PAGE - 1
        if SPEC == 3:  # (diagnostic) same loads at the head of the row instead of the predicted window
            lop = 0
        else:
            lop = tl.maximum(sp - (WINDOW - 1), 0)
        c0p = tl.minimum(lop + s * CH, sp)
        c1p = tl.minimum(c0p + CH, sp)
        tp = c0p + nn
        if PAGE == 1:
            php = tl.load(pt_ptr + b * pt_stride + tp, mask=tp < c1p, other=0).to(tl.int64)
        else:
            php = tl.load(pt_ptr + b * pt_stride + tp // PAGE, mask=tp < c1p, other=0).to(tl.int64) * PAGE + tp % PAGE
        if NT > 1:
            tp2 = tp + TN
            if PAGE == 1:
                php2 = tl.load(pt_ptr + b * pt_stride + tp2, mask=tp2 < c1p, other=0).to(tl.int64)
            else:
                php2 = tl.load(pt_ptr + b * pt_stride + tp2 // PAGE, mask=tp2 < c1p, other=0).to(tl.int64) * PAGE + tp2 % PAGE
    if QF:
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :], mask=(r < G)[:,None], other=0.0).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
        gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
        gt = tl.load(gp, mask=(r < G)[:,None], other=0.0)
        ivd = tl.load(inv_ptr + tl.arange(0, 32))
        tl.debug_barrier()
    seq = tl.load(seq_ptr + b)
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    if SPEC == 2:  # K/V of the predicted chunk too: issued after the seq load, before the check. Entries outside the
        # cache (e.g. -1 = unused, shorter request) are masked: no out-of-bounds access; on a match they are all valid
        smk = (tp < c1p) & (php >= 0) & (php < nkv)
        kvs = php[:, None] * KVROW + h0 * 64 + c[None, :]
        k_s = tl.load(kc_ptr + kvs, mask=smk[:, None], other=0.0)
        v_s = tl.load(vc_ptr + kvs, mask=smk[:, None], other=0.0)
    if NEWSEP:
        is_new = s == S
    else:
        is_new = s == S - 1
    c0 = tl.minimum(lo + s * CH, seq)
    c1 = tl.minimum(c0 + CH, seq)
    t = c0 + nn
    tm = t < c1
    t2 = t + TN
    tm2 = t2 < c1
    if SPEC:
        if (c0 == c0p) & (c1 == c1p):
            phys = php
            if NT > 1:
                phys_n = php2
        else:
            if PAGE == 1:
                phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
            else:
                phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
            if NT > 1:
                if PAGE == 1:
                    phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
                else:
                    phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    else:
        if PAGE == 1:
            phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
        else:
            phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
        if NT > 1:
            if PAGE == 1:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
            else:
                phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    if SPEC == 2:
        if (c0 == c0p) & (c1 == c1p):
            k_c = k_s
            v_c = v_s
        else:
            kvo = phys[:, None] * KVROW + h0 * 64 + c[None, :]
            k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
            v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
    else:
        kvo = phys[:, None] * KVROW + h0 * 64 + c[None, :]
        k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
        v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
    if not QF:
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :], mask=(r < G)[:,None], other=0.0).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
        gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
        gt = tl.load(gp, mask=(r < G)[:,None], other=0.0)
    qk_scale = qk_mul * kscale
    if QF:
        cs, sn = _cos_sin(pos.to(tl.float32) * ivd)
    else:
        cs, sn = _cos_sin(pos.to(tl.float32) * tl.load(inv_ptr + tl.arange(0, 32)))
    csr = tl.broadcast_to(cs[None, :], (R, 32))
    snr = tl.broadcast_to(sn[None, :], (R, 32))
    qn = _w2_norm_rope(qx, csr, snr, R)
    q8 = _to_e4m3(qn)
    qT = tl.trans(q8)
    m = tl.full([R], -1e30, tl.float32)
    l = tl.zeros([R], tl.float32)
    accT = tl.zeros([64, R], tl.float32)
    if is_new:
        h2 = tl.arange(0, 1)
        kp = rowb + HQ * 64 + h0 * 64 + h2[:, None] * 64 + d[None, :]
        kx = tl.load(kp).to(tl.float32)
        vx = tl.load(kp + HKV * 64).to(tl.float32)
        loc = tl.load(loc_ptr + b).to(tl.int64)
        kn = _to_e4m3(_w2_norm_rope(kx, tl.broadcast_to(cs[None, :], (1, 32)), tl.broadcast_to(sn[None, :], (1, 32)), 1) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = loc * KVROW + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 64))
        m = tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale
        l = tl.full([R], 1.0, tl.float32)
        accT = tl.reshape(vn.to(tl.float32), (64, 1)) + tl.zeros([64, R], tl.float32)
    if c0 < c1:
        for it in tl.static_range(NT):
            k = k_c
            v = v_c
            tcur = c0 + it * TN + nn
            if it + 1 < NT:
                tmn = (tcur + TN) < c1
                kvo = phys_n[:, None] * KVROW + h0 * 64 + c[None, :]
                k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
                v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
                if it + 2 < NT:
                    t3 = tcur + 2 * TN
                    tm3 = t3 < c1
                    if PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
            sT = tl.dot(k, qT) * qk_scale  # [TN, R] fp32 scores
            sT = tl.where((tcur < c1)[:, None], sT, float("-inf"))
            m_new = tl.maximum(m, tl.max(sT, 0))
            alpha = tl.exp2(m - m_new)
            p = tl.exp2(sT - m_new[None, :])
            l = l * alpha + tl.sum(p, 0)  # fp32 row sums from unrounded P
            accT = accT * alpha[None, :] + tl.dot(tl.trans(v.to(tl.float16)), p.to(tl.float16))
            m = m_new
    o = tl.trans(accT)
    ob = out_ptr + b.to(tl.int64) * (HQ * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
    if NS == 1:
        _sd1_head_epi(o, l, vscale, gt, ob, r < G)
    else:
        _sd1_head_combine(o, l, m, bp, s, gt, ob, vscale, wa_ptr, wl_ptr, cnt_ptr, r, d, NS, R, MREF, CPAD, LF, CNTL, LST, False, VRED, G)


def _sd1_head_args(data, pl):
    cfg = data["config"]
    B = cfg["batch"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    TN, NT = pl["tn"], pl["nt"]
    window = cfg["window"]
    max_kv = min(window - 1, pt.shape[1] * cfg["page_size"])
    S = max(1, triton.cdiv(max_kv, TN * NT))
    NS = S + pl["newsep"]
    R = 16
    ngrp = B * hkv
    CPAD = int(pl.get("cpad", 1))
    CNTL = bool(pl.get("cntl", 0)) and R % 16 == 0
    LST = 2 * R if CNTL else R
    key = ("sd1-head", str(dev), B, hkv, R, NS, CPAD, CNTL)
    ws = _l71_ws(key, ngrp * R * 64, ngrp * LST, 0 if CNTL else ngrp * CPAD, dev)
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq_table(cfg["rope_theta"], dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    args = (qkv, data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws[0], ws[1], ws[2], pt.stride(0), qk_mul, inv, pt.shape[1],
            data["k_cache"].shape[0] * cfg["page_size"])
    kw = dict(HQ=hq, HKV=hkv, G=G, PAGE=cfg["page_size"], WINDOW=window, S=S, NEWSEP=pl["newsep"], TN=TN, NT=NT,
              MREF=24.0, QF=bool(pl.get("qf", 0)), CPAD=CPAD, LF=bool(pl.get("lf", 0)),
              SPEC=int(pl.get("spec", 0)), CNTL=CNTL, WARM=bool(pl.get("warm", 0)) and CNTL,
              WNP=triton.next_power_of_2(triton.cdiv(2 * R + LST // 32, NS)),
              VRED=bool(pl.get("vred", 0)) and R * 16 >= 32 * pl["warps"],
              num_warps=pl["warps"], num_stages=1,
              **({"maxnreg": pl["maxnreg"]} if pl.get("maxnreg") and not _INTERP_MODE else {}))
    return (NS, ngrp), args, kw, out


_SD1_HEAD_OLD = kernel_fn
_SD1_HEAD_PLAN = {}
def kernel_fn(data):
    cfg=data['config']
    if cfg['batch']==1 and cfg['q_len']==1 and cfg['num_q_heads']==16 and cfg['num_kv_heads']==2 and cfg['window']>0:
        pl=_l71_plan('sd',data)
        pl.update(_SD1_HEAD_PLAN)
        grid,args,kw,out=_sd1_head_args(data,pl)
        _sd1_head_attn[grid](*args,**kw)
        return out
    return _SD1_HEAD_OLD(data)

# sdg8: exact N8 head geometry (one head/CTA, no padded query rows).
from triton.experimental import gluon as _sdg
from triton.experimental.gluon import language as _sdg_gl
from triton.experimental.gluon.language.nvidia import hopper as _sdg_hop

@_sdg.jit
def _sdg_cs(ang):
    k = _sdg_gl.floor(ang * 0.15915493667125702 + 0.5)
    r = _sdg_gl.fma(-k, 6.28125, ang)
    r = _sdg_gl.fma(-k, 0.0019353071693331003, r)
    r = _sdg_gl.fma(-k, 1.0253131677018246e-11, r)
    z = r*r
    sp = -7.647163731819816e-13
    sp = _sdg_gl.fma(sp,z,1.6059043836821613e-10)
    sp = _sdg_gl.fma(sp,z,-2.505210838544172e-08)
    sp = _sdg_gl.fma(sp,z,2.755731922398589e-06)
    sp = _sdg_gl.fma(sp,z,-0.0001984126984126984)
    sp = _sdg_gl.fma(sp,z,0.008333333333333333)
    sp = _sdg_gl.fma(sp,z,-0.16666666666666666)
    sn = _sdg_gl.fma(sp*z,r,r)
    cp = 4.779477332387385e-14
    cp = _sdg_gl.fma(cp,z,-1.1470745597729725e-11)
    cp = _sdg_gl.fma(cp,z,2.08767569878681e-09)
    cp = _sdg_gl.fma(cp,z,-2.755731922398589e-07)
    cp = _sdg_gl.fma(cp,z,2.48015873015873e-05)
    cp = _sdg_gl.fma(cp,z,-0.001388888888888889)
    cp = _sdg_gl.fma(cp,z,0.041666666666666664)
    cp = _sdg_gl.fma(cp,z,-0.5)
    return _sdg_gl.fma(cp,z,1.),sn


@_sdg.jit
def _sdg_cs32(pos,inv_ptr,BQ:_sdg_gl.constexpr):
    # 32 angles once/warp; duplicate the partners AFTER polynomial evaluation.
    A32:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1],[32],[4],[0])
    C2:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,2],[32,1],[4,1],[0,1])
    j=_sdg_gl.arange(0,32,layout=A32)
    cs,sn=_sdg_cs(pos.to(_sdg_gl.float32)*_sdg_gl.load(inv_ptr+j))
    cs=_sdg_gl.convert_layout(cs,_sdg_gl.SliceLayout(1,C2))
    sn=_sdg_gl.convert_layout(sn,_sdg_gl.SliceLayout(1,C2))
    z=_sdg_gl.full((32,2),0.,_sdg_gl.float32,C2)
    cs=_sdg_gl.reshape(cs[:,None]+z,(64,))
    sn=_sdg_gl.reshape(sn[:,None]+z,(64,))
    cs=_sdg_gl.convert_layout(cs,_sdg_gl.SliceLayout(0,BQ))
    sn=_sdg_gl.convert_layout(sn,_sdg_gl.SliceLayout(0,BQ))
    return cs,sn

@_sdg.jit
def _sdg_cs32v(pos,iv,BQ:_sdg_gl.constexpr):
    # (b1chain qf) = _sdg_cs32 with the 32 inv_freq values already loaded (A32 layout)
    C2:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,2],[32,1],[4,1],[0,1])
    cs,sn=_sdg_cs(pos.to(_sdg_gl.float32)*iv)
    cs=_sdg_gl.convert_layout(cs,_sdg_gl.SliceLayout(1,C2))
    sn=_sdg_gl.convert_layout(sn,_sdg_gl.SliceLayout(1,C2))
    z=_sdg_gl.full((32,2),0.,_sdg_gl.float32,C2)
    cs=_sdg_gl.reshape(cs[:,None]+z,(64,))
    sn=_sdg_gl.reshape(sn[:,None]+z,(64,))
    cs=_sdg_gl.convert_layout(cs,_sdg_gl.SliceLayout(0,BQ))
    sn=_sdg_gl.convert_layout(sn,_sdg_gl.SliceLayout(0,BQ))
    return cs,sn

@_sdg.jit
def _sdg_norm(x,xp,d,cs,sn):
    rr=_sdg_gl.rsqrt(_sdg_gl.sum(x*x,1)/64.+1e-5)
    sign=_sdg_gl.where(d%2==0,-1.,1.)
    return (x*rr[:,None])*cs[None,:]+sign[None,:]*(xp*rr[:,None])*sn[None,:]

@_sdg.jit
def _sdg_round(x):
    return _sdg_gl.minimum(_sdg_gl.maximum(x,-448.),448.).to(_sdg_gl.float8e4nv)

@_sdg.jit
def _sdg_mma(a,b,TYPE:_sdg_gl.constexpr,HOP:_sdg_gl.constexpr):
    if HOP:
        ML:_sdg_gl.constexpr=_sdg_gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,8,32 if TYPE==8 else 16])
        SA:_sdg_gl.constexpr=_sdg_gl.NVMMASharedLayout(swizzle_byte_width=64 if TYPE==8 else 128,element_bitwidth=TYPE,rank=2)
        SB:_sdg_gl.constexpr=_sdg_gl.NVMMASharedLayout(swizzle_byte_width=64 if TYPE==8 else 128,element_bitwidth=TYPE,rank=2,transposed=True)
        ad=_sdg_gl.allocate_shared_memory(a.dtype,(64,64),SA,a)
        bd=_sdg_gl.allocate_shared_memory(b.dtype,(64,8),SB,b)
        _sdg_gl.barrier()
        _sdg_hop.fence_async_shared()
        return _sdg_hop.warpgroup_mma(ad,bd,_sdg_gl.full((64,8),0,_sdg_gl.float32,ML),use_acc=False)
    else:
        ML:_sdg_gl.constexpr=_sdg_gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8])
        aa=_sdg_gl.convert_layout(a,_sdg_gl.DotOperandLayout(0,ML,4 if TYPE==8 else 2))
        bb=_sdg_gl.convert_layout(b,_sdg_gl.DotOperandLayout(1,ML,4 if TYPE==8 else 2))
        return _sdg_hop.mma_v2(aa,bb,_sdg_gl.full((64,8),0,_sdg_gl.float32,ML))

@_sdg.jit
def _sdg_pvt(v16,pt,N:_sdg_gl.constexpr,HOP:_sdg_gl.constexpr):
    # (ctl35 vt) V^T P^T with V stored as loaded ([64 keys, 64 d], d contiguous) and the wgmma reading its transposed view
    if HOP:
        ML:_sdg_gl.constexpr=_sdg_gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,N,16])
        SV:_sdg_gl.constexpr=_sdg_gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
        SB:_sdg_gl.constexpr=_sdg_gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2,transposed=True)
        vd=_sdg_gl.allocate_shared_memory(v16.dtype,(64,64),SV,v16)
        bd=_sdg_gl.allocate_shared_memory(pt.dtype,(64,N),SB,pt)
        _sdg_gl.barrier()
        _sdg_hop.fence_async_shared()
        return _sdg_hop.warpgroup_mma(vd.permute((1,0)),bd,_sdg_gl.full((64,N),0,_sdg_gl.float32,ML),use_acc=False)
    else:
        ML2:_sdg_gl.constexpr=_sdg_gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8])
        aa=_sdg_gl.convert_layout(_sdg_gl.permute(v16,(1,0)),_sdg_gl.DotOperandLayout(0,ML2,2))
        bb=_sdg_gl.convert_layout(pt,_sdg_gl.DotOperandLayout(1,ML2,2))
        return _sdg_hop.mma_v2(aa,bb,_sdg_gl.full((64,N),0,_sdg_gl.float32,ML2))

@_sdg.jit
def _sdg_attn(qkv_ptr,pos_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,wa_ptr,wl_ptr,cnt_ptr,
              pt_stride,qk_mul,inv_ptr,npt,nkv,HQ:_sdg_gl.constexpr,HKV:_sdg_gl.constexpr,S:_sdg_gl.constexpr,
              PAGE:_sdg_gl.constexpr,WINDOW:_sdg_gl.constexpr,HOP:_sdg_gl.constexpr,PDLC:_sdg_gl.constexpr=0,QF:_sdg_gl.constexpr=0):
    # Exact one64-key cached tile/CTA plus separate new-token CTA (same seed policy).
    s=_sdg_gl.program_id(0);bh=_sdg_gl.program_id(1)
    if PDLC:  # (b1chain pdl) let the PDL-chained epilogue kernel launch now
        _sdg_gl.inline_asm_elementwise('griddepcontrol.launch_dependents;\n\tmov.u32 $0,0;','=r',[],dtype=_sdg_gl.int32,is_pure=False,pack=1)
    b=bh//HKV;h=bh%HKV
    ROW:_sdg_gl.constexpr=(2*HQ+2*HKV)*64
    KVROW:_sdg_gl.constexpr=HKV*64
    BQ:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,4],[4,8],[4,1],[1,0])
    # N8 Q/K and P/V result encoding; every accumulator column is a real query.
    if HOP:
        MM:_sdg_gl.constexpr=_sdg_gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,8,32])
    else:
        MM:_sdg_gl.constexpr=_sdg_gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8])
    qr=_sdg_gl.arange(0,8,layout=_sdg_gl.SliceLayout(1,BQ))
    d=_sdg_gl.arange(0,64,layout=_sdg_gl.SliceLayout(0,BQ))
    n=_sdg_gl.arange(0,64,layout=_sdg_gl.SliceLayout(1,BQ))
    # Shape prediction is checked; mismatches fall back to exact page table rows.
    pred=npt*PAGE-1;plo=_sdg_gl.maximum(pred-(WINDOW-1),0)
    pc0=_sdg_gl.minimum(plo+s*64,pred);pc1=_sdg_gl.minimum(pc0+64,pred)
    tp=pc0+n
    pp=_sdg_gl.load(pt_ptr+b*pt_stride+tp//PAGE,mask=tp<pc1,other=0).to(_sdg_gl.int64)*PAGE+tp%PAGE
    seq=_sdg_gl.load(seq_ptr+b)
    if QF:  # (b1chain qf) every load that does not depend on seq / the page table leaves at t=0
        row=qkv_ptr+b.to(_sdg_gl.int64)*ROW
        qp=row+(h*8+qr)[:,None]*64+d[None,:]
        qx=_sdg_gl.load(qp)
        qxp=_sdg_gl.load(qp+((d^1)-d)[None,:])
        gt=_sdg_gl.load(row+(HQ*64+2*HKV*64)+(h*8+qr)[:,None]*64+d[None,:])
        pos=_sdg_gl.load(pos_ptr+b);ks=_sdg_gl.load(ks_ptr);vs=_sdg_gl.load(vs_ptr)
        iv=_sdg_gl.load(inv_ptr+_sdg_gl.arange(0,32,layout=_sdg_gl.BlockedLayout([1],[32],[4],[0])))
        if QF==3:  # new-token row too (masked to the new-token CTA s==S): its K/V/loc leave at t=0 as well
            nr0=_sdg_gl.arange(0,1,layout=_sdg_gl.SliceLayout(1,BQ))
            kp0=row+HQ*64+h*64+nr0[:,None]*64+d[None,:]
            nm0=(_sdg_gl.full((1,64),0,_sdg_gl.int32,BQ)+(s==S).to(_sdg_gl.int32))>0
            kx0=_sdg_gl.load(kp0,mask=nm0,other=0.);kxp0=_sdg_gl.load(kp0+((d^1)-d)[None,:],mask=nm0,other=0.)
            vx0=_sdg_gl.load(kp0+HKV*64,mask=nm0,other=0.)
            loc0=_sdg_gl.load(loc_ptr+b)
        if QF>=2:
            _sdg_gl.barrier()
    lo=_sdg_gl.maximum(seq-(WINDOW-1),0);c0=_sdg_gl.minimum(lo+s*64,seq);c1=_sdg_gl.minimum(c0+64,seq)
    t=c0+n
    if (c0==pc0)&(c1==pc1):phys=pp
    else:phys=_sdg_gl.load(pt_ptr+b*pt_stride+t//PAGE,mask=t<c1,other=0).to(_sdg_gl.int64)*PAGE+t%PAGE
    ko=phys[:,None]*KVROW+h*64+d[None,:]
    k=_sdg_gl.load(kc_ptr+ko,mask=(t<c1)[:,None],other=0.)
    v=_sdg_gl.load(vc_ptr+ko,mask=(t<c1)[:,None],other=0.)
    if QF:
        qx=qx.to(_sdg_gl.float32);qxp=qxp.to(_sdg_gl.float32);gt=gt.to(_sdg_gl.float32)
        cs,sn=_sdg_cs32v(pos,iv,BQ)
    else:
        row=qkv_ptr+b.to(_sdg_gl.int64)*ROW
        qp=row+(h*8+qr)[:,None]*64+d[None,:]
        qx=_sdg_gl.load(qp).to(_sdg_gl.float32)
        qxp=_sdg_gl.load(qp+((d^1)-d)[None,:]).to(_sdg_gl.float32)
        gt=_sdg_gl.load(row+(HQ*64+2*HKV*64)+(h*8+qr)[:,None]*64+d[None,:]).to(_sdg_gl.float32)
        pos=_sdg_gl.load(pos_ptr+b);ks=_sdg_gl.load(ks_ptr);vs=_sdg_gl.load(vs_ptr)
        cs,sn=_sdg_cs32(pos,inv_ptr,BQ)
    q8=_sdg_round(_sdg_norm(qx,qxp,d,cs,sn))
    scale=qk_mul*ks
    # Use one explicit canonical [8,64] normal/epilogue layout across both architectures.
    m=_sdg_gl.full((8,),-1e30,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ))
    l=_sdg_gl.full((8,),0.,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ))
    acc=_sdg_gl.full((8,64),0.,_sdg_gl.float32,BQ)
    if s==S:
        nr=_sdg_gl.arange(0,1,layout=_sdg_gl.SliceLayout(1,BQ))
        if QF==3:
            kx=kx0.to(_sdg_gl.float32);kxp=kxp0.to(_sdg_gl.float32);vx=vx0.to(_sdg_gl.float32)
            loc=loc0.to(_sdg_gl.int64)
        else:
            kp=row+HQ*64+h*64+nr[:,None]*64+d[None,:]
            kx=_sdg_gl.load(kp).to(_sdg_gl.float32);kxp=_sdg_gl.load(kp+((d^1)-d)[None,:]).to(_sdg_gl.float32)
            vx=_sdg_gl.load(kp+HKV*64).to(_sdg_gl.float32)
            loc=_sdg_gl.load(loc_ptr+b).to(_sdg_gl.int64)
        kn=_sdg_round(_sdg_norm(kx,kxp,d,cs,sn)/ks);vn=_sdg_round(vx/vs)
        dst=loc*KVROW+h*64+nr[:,None]*64+d[None,:]
        _sdg_gl.store(kc_ptr+dst,kn);_sdg_gl.store(vc_ptr+dst,vn)
        m=_sdg_gl.sum(q8.to(_sdg_gl.float32)*kn.to(_sdg_gl.float32),1)*scale
        l=_sdg_gl.full((8,),1.,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ))
        acc=vn.to(_sdg_gl.float32)+_sdg_gl.full((8,64),0.,_sdg_gl.float32,BQ)
    elif c0<c1:
        st=_sdg_mma(k,_sdg_gl.permute(q8,(1,0)),8,HOP)*scale
        st=_sdg_gl.convert_layout(_sdg_gl.permute(st,(1,0)),BQ)
        tm=_sdg_gl.convert_layout(t<c1,_sdg_gl.SliceLayout(0,BQ))
        st=_sdg_gl.where(tm[None,:],st,float('-inf'))
        m=_sdg_gl.max(st,1)
        p=_sdg_gl.exp2(st-m[:,None])
        l=_sdg_gl.sum(p,1) # FP32 sum from unrounded P.
        pv=_sdg_pvt(v.to(_sdg_gl.float16),_sdg_gl.permute(p.to(_sdg_gl.float16),(1,0)),8,HOP)  # (ctl35 vt, sd1 only; H200 ppm sd1 -0.13)
        acc=_sdg_gl.convert_layout(_sdg_gl.permute(pv,(1,0)),BQ)
    f=_sdg_gl.exp2(_sdg_gl.minimum(m-24.,100.))
    ap=wa_ptr+(bh.to(_sdg_gl.int64)*8+qr)[:,None]*64+d[None,:]
    lp=wl_ptr+bh*8+qr;cp=cnt_ptr+bh*32
    _sdg_gl.atomic_add(ap,acc*f[:,None],sem='relaxed',scope='gpu')
    _sdg_gl.atomic_add(lp,l*f,sem='relaxed',scope='gpu')
    if not PDLC:
        _sdg_gl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0,0;','=r',[],dtype=_sdg_gl.int32,is_pure=False,pack=1)
        _sdg_gl.barrier()
        arrived=_sdg_gl.atomic_add(cp,1,sem='acquire',scope='gpu')
        if arrived==S:
            _sdg_gl.barrier()
            A=_sdg_gl.load(ap,cache_modifier='.cg');LS=_sdg_gl.load(lp,cache_modifier='.cg')
            _sdg_gl.barrier()
            _sdg_gl.store(ap,_sdg_gl.full((8,64),0.,_sdg_gl.float32,BQ))
            _sdg_gl.store(lp,_sdg_gl.full((8,),0.,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ)))
            _sdg_gl.store(cp,0)
            o=A*(vs/_sdg_gl.where(LS>0,LS,1.))[:,None]
            o=o*_sdg_gl.rsqrt(_sdg_gl.sum(o*o,1)/64.+1e-5)[:,None]
            o=o/(1.+_sdg_gl.exp(-gt))
            _sdg_gl.store(out_ptr+b.to(_sdg_gl.int64)*HQ*64+(h*8+qr)[:,None]*64+d[None,:],o.to(_sdg_gl.bfloat16))

_SDG8_OLD=kernel_fn
_SDG8_WS={}
def kernel_fn(data):
    cfg=data['config']
    own=(cfg['batch']==1 and cfg['q_len']==1 and cfg['num_q_heads']==16 and cfg['num_kv_heads']==2 and cfg['window']>0)
    if own and not _INTERP_MODE:
        dev=data['qkv'].device
        pt=data['page_table']
        page=cfg['page_size']
        S=max(1,triton.cdiv(min(cfg['window']-1,pt.shape[1]*page),64))
        key=(str(dev),S)
        ws=_SDG8_WS.get(key)
        if ws is None:
            ws=(torch.zeros(2*8*64,dtype=torch.float32,device=dev),torch.zeros(2*8,dtype=torch.float32,device=dev),torch.zeros(64,dtype=torch.int32,device=dev))
            _SDG8_WS[key]=ws
        out=torch.empty((1,1,16*64),dtype=torch.bfloat16,device=dev)
        args=(data['qkv'],data['positions'],data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,*ws,pt.stride(0),cfg['qk_scale_factor']*cfg['sm_scale']*LOG2E,_inv_freq_table(cfg['rope_theta'],dev),pt.shape[1],data['k_cache'].shape[0]*page)
        _sdg_attn[(S+1,2)](*args,HQ=16,HKV=2,S=S,PAGE=page,WINDOW=cfg['window'],HOP=torch.cuda.get_device_capability(dev)[0]==9,num_warps=4,num_stages=1,**({'QF':_SDG_QF} if _SDG_QF else {}),**({'PDLC':1} if _SDG_PDL else {}))
        if _SDG_PDL:  # (b1chain pdl) PDL-chained split epilogue (seed's _spc_epi, sliding decode KIND 0)
            RR=_SDG_PDL_RR
            _spc_epi[(1,16//RR)](data['qkv'],data['v_scale'],out,ws[0],ws[1],KIND=0,L=1,HQ=16,HKV=2,G=8,NRH=1,R=16,LST=16,CNTL=False,
                                 FSIG=False,RR=RR,num_warps=_SPC_WARPS,num_stages=1,launch_pdl=True)
        return out
    return _SDG8_OLD(data)
_SDG_PDL=1  # (b1chain) sd1: _sdg_attn red.adds only + PDL-chained _spc_epi (0 = seed fence/counter/last-arriver)
_SDG_PDL_RR=8  # rows per epilogue CTA (16 rows total)
_SDG_QF=0  # (b1chain) sd1 _sdg_attn: 1 = q/gate/pos/scales/inv_freq loads at t=0, 2 = same + CTA barrier pin, 0 = seed


# ================= integ9 C3 per-shape picks (H200 batched sprint rounds) =================
_X6FD_ON = True  # (integ9 R1b wgq / R2b bbe LOO: fd1 -0.32 us)
_SPC_SV = (1,)  # (integ9 R2b bbe: combine r3 RR8 sv1 -0.54 us [-0.59,-0.49])

# (sp-newtok graft) fv16 _f3_ PROP prologue: ceil split boundaries + exact fp32 CTA map + q-block L2 prefetch
_F3_CFG.update(ntb=1, nmf=1, qpf=1)


# ================= svph: item5-sp-svprologue — sliding-verify q prologue hidden in the page-table shadow =================
# Seed SASS (sv16/sv32, sm_90a): the q prologue (CSX cos/sin, rmsnorm, RoPE, E4M3: ~400 instr/warp + 6 CTA barriers of layout
# conversion) is scheduled after the K/V shared stores, i.e. between K/V arrival and the first QK wgmma, in EVERY split
# (B200: a free prologue = -1.07 us sv16 / -0.74 us sv32). QH moves it between the page-table load issue and the K/V
# loads (which wait for the page table anyway), with q/positions/RoPE table issued at t = 0 (QF & 1). Same math/values.
_SVPH_BATCHES = ()
for _k in _SVPH_BATCHES:
    if _S2_PLAN_MRG[_k].get("csx", 0) and not _S2_PLAN_MRG[_k].get("qfm", 0) and not _S2_PLAN_MRG[_k].get("qf", 0):
        _S2_PLAN_MRG[_k].update(qh=1, qfm=1)  # precondition of QH: CSX on, q loads not already re-ordered by another QF mode


# (ctl-29 d1) _l8_ V bit placement without the 2^120 multiply; fixed reference lowered by 30 (P' = P * 2^30)
_L8_CFG['lref'] = -30.0
if (_L8D.value // 32) % 2 == 1:
    _L8_CFG['vbuf'] = 1  # (l8diet VM) single V16 buffer, PV(i-1) retired before the step barrier


# (ctl-29 e1) fv16 _f3_: V bit placement without the 2^120 multiply, fixed reference -30 (VCVT 3)
_F3_CFG['vcvt'] = 3
# (svph2) decode B16 / decode B1 / verify B1: q prologue in the chain shadow
# (integ10 C7b) svph2 sd16 plan line removed: sdpf pk routes sd16 to _s8c_sd_attn (no QH param); R2b pk_nnew16 -0.78 > svph2 sd16
_L71_SV[1].update(qh=1, qfm=1)


# ===== (b1lat) switches =====
_C3_W5_BAL = True


# fd1spc: x6fd FP32 two-node split combine, independent gate/vscale loads before PDL wait.
# Existing sp-combine mechanism; paired-head, NC-copy workspace indexing reimplemented here.
_FD1SPC_CFG = dict(pdlc=True, pdl=True, rr=8, warps=4, split_mult=1.0, core={})

@triton.jit
def _fd1spc_epi(qkv_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr,
                 HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, NC: tl.constexpr, RR: tl.constexpr):
    bp = tl.program_id(0)
    R: tl.constexpr = 2 * G
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    r = tl.program_id(1) * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    b = bp // (HKV // 2)
    qh = (bp % (HKV // 2)) * R + r
    gt = tl.load(qkv_ptr + b.to(tl.int64) * ROW + HQ * 64 + 2 * HKV * 64 + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    vscale = tl.load(vs_ptr)
    _spc_wait()
    ci = tl.arange(0, NC)
    ri = (bp.to(tl.int64) * NC + ci)[:, None] * R + r[None, :]
    ap = wa_ptr + ri[:, :, None] * 64 + d[None, None, :]
    lp = wl_ptr + ri
    A3 = tl.load(ap, cache_modifier=".cg")
    L3 = tl.load(lp, cache_modifier=".cg")
    A = tl.sum(A3, 0)
    LS = tl.sum(L3, 0)
    tl.debug_barrier()
    tl.store(ap, tl.zeros([NC, RR, 64], tl.float32))
    tl.store(lp, tl.zeros([NC, RR], tl.float32))
    o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
    o *= tl.rsqrt(tl.sum(o * o, 1) / 64.0 + 1e-5)[:, None]
    o *= tl.sigmoid(gt)
    tl.store(out_ptr + b.to(tl.int64) * HQ * 64 + qh[:, None] * 64 + d[None, :], o.to(tl.bfloat16))

_FD1SPC_CFG['core'] = {'nc': 4}


# ================= ctl30 ring plan overrides (production configuration) =================
_CTL30_L8B = {16: {'tord': 2}}
_CTL30_ANYCAP = False
if _CTL30_ANYCAP:
    _L8_ANYCAP = True
if _CTL30_L8B:
    _L8_CFG['batches'] = tuple(sorted(set(_L8_CFG['batches']) | set(_CTL30_L8B)))
_ctl30_l8_kfn0 = _l8_kernel_fn
def _l8_kernel_fn(data):
    ov = _CTL30_L8B.get(data['config']['batch'], {})
    old = {k: _L8_CFG.get(k) for k in ov}
    _L8_CFG.update(ov)
    try:
        return _ctl30_l8_kfn0(data)
    finally:
        _L8_CFG.update(old)


# ================= b1chain: sv1 = sp-sd1 svg core + C3 PDL split combine =================
@_sdg.jit
def _svg_trig(ang):
    # Credit item5-sp-rope / item5-sp-sd1 (svgmu): seed range reduction, hardware trig on [-pi,pi].
    k=_sdg_gl.floor(ang*0.15915493667125702+0.5)
    r=_sdg_gl.fma(-k,6.28125,ang)
    r=_sdg_gl.fma(-k,0.0019353071693331003,r)
    r=_sdg_gl.fma(-k,1.0253131677018246e-11,r)
    cs=_sdg_gl.inline_asm_elementwise('cos.approx.ftz.f32 $0,$1;','=f,f',[r],dtype=_sdg_gl.float32,is_pure=True,pack=1)
    sn=_sdg_gl.inline_asm_elementwise('sin.approx.ftz.f32 $0,$1;','=f,f',[r],dtype=_sdg_gl.float32,is_pure=True,pack=1)
    return cs,sn

# svg: sliding verify B1, key-M/query-N32 geometry (no WGMMA M32 query padding).
@_sdg.jit
def _svg_cs(pos_ptr,base,T:_sdg_gl.constexpr,R:_sdg_gl.constexpr,G:_sdg_gl.constexpr,VALID:_sdg_gl.constexpr,inv_ptr,BQ:_sdg_gl.constexpr,MU:_sdg_gl.constexpr=1):
    BT:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,1],[1,32],[4,1],[1,0])
    r=_sdg_gl.arange(0,T,layout=_sdg_gl.SliceLayout(1,BT))
    j=_sdg_gl.arange(0,32,layout=_sdg_gl.SliceLayout(0,BT))
    pos=_sdg_gl.load(pos_ptr+base+r,mask=r<VALID,other=0).to(_sdg_gl.float32)
    ang=pos[:,None]*_sdg_gl.load(inv_ptr+j)[None,:]
    if MU:
        cs,sn=_svg_trig(ang)
    else:
        cs,sn=_sdg_cs(ang)
    cs=_sdg_gl.convert_layout(cs,BQ);sn=_sdg_gl.convert_layout(sn,BQ)
    if G>1:
        qr=_sdg_gl.arange(0,R,layout=_sdg_gl.SliceLayout(1,BQ))
        ix=qr[:,None]//G+_sdg_gl.full((R,32),0,_sdg_gl.int32,BQ)
        cs=_sdg_gl.gather(cs,ix,0);sn=_sdg_gl.gather(sn,ix,0)
    B3:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,4,2],[4,8,1],[4,1,1],[1,2,0])
    cs=_sdg_gl.convert_layout(cs,_sdg_gl.SliceLayout(2,B3))
    sn=_sdg_gl.convert_layout(sn,_sdg_gl.SliceLayout(2,B3))
    z=_sdg_gl.full((R,32,2),0.,_sdg_gl.float32,B3)
    cs=_sdg_gl.reshape(cs[:,:,None]+z,(R,64))
    sn=_sdg_gl.reshape(sn[:,:,None]+z,(R,64))
    return _sdg_gl.convert_layout(cs,BQ),_sdg_gl.convert_layout(sn,BQ)

@_sdg.jit
def _svg_csv(pos,iv,R:_sdg_gl.constexpr,G:_sdg_gl.constexpr,BQ:_sdg_gl.constexpr,MU:_sdg_gl.constexpr=1):
    ang=pos.to(_sdg_gl.float32)[:,None]*iv[None,:]
    if MU:
        cs,sn=_svg_trig(ang)
    else:
        cs,sn=_sdg_cs(ang)
    cs=_sdg_gl.convert_layout(cs,BQ);sn=_sdg_gl.convert_layout(sn,BQ)
    if G>1:
        qr=_sdg_gl.arange(0,R,layout=_sdg_gl.SliceLayout(1,BQ))
        ix=qr[:,None]//G+_sdg_gl.full((R,32),0,_sdg_gl.int32,BQ)
        cs=_sdg_gl.gather(cs,ix,0);sn=_sdg_gl.gather(sn,ix,0)
    B3:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,4,2],[4,8,1],[4,1,1],[1,2,0])
    cs=_sdg_gl.convert_layout(cs,_sdg_gl.SliceLayout(2,B3))
    sn=_sdg_gl.convert_layout(sn,_sdg_gl.SliceLayout(2,B3))
    z=_sdg_gl.full((R,32,2),0.,_sdg_gl.float32,B3)
    cs=_sdg_gl.reshape(cs[:,:,None]+z,(R,64))
    sn=_sdg_gl.reshape(sn[:,:,None]+z,(R,64))
    return _sdg_gl.convert_layout(cs,BQ),_sdg_gl.convert_layout(sn,BQ)

@_sdg.jit
def _svg_norm(x,xp,d,cs,sn):
    r=_sdg_gl.rsqrt(_sdg_gl.sum(x*x,1)/64.+1e-5)
    return x*r[:,None]*cs+_sdg_gl.where(d%2==0,-1.,1.)[None,:]*(xp*r[:,None])*sn

@_sdg.jit
def _svg_mma(a,b,M:_sdg_gl.constexpr,N:_sdg_gl.constexpr,K:_sdg_gl.constexpr,TYPE:_sdg_gl.constexpr,HOP:_sdg_gl.constexpr):
    if HOP:
        ML:_sdg_gl.constexpr=_sdg_gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,N,32 if TYPE==8 else 16])
        SA:_sdg_gl.constexpr=_sdg_gl.NVMMASharedLayout(swizzle_byte_width=64 if TYPE==8 else 128,element_bitwidth=TYPE,rank=2)
        SB:_sdg_gl.constexpr=_sdg_gl.NVMMASharedLayout(swizzle_byte_width=64 if TYPE==8 else 128,element_bitwidth=TYPE,rank=2,transposed=True)
        ad=_sdg_gl.allocate_shared_memory(a.dtype,(M,K),SA,a)
        bd=_sdg_gl.allocate_shared_memory(b.dtype,(K,N),SB,b)
        _sdg_gl.barrier();_sdg_hop.fence_async_shared()
        return _sdg_hop.warpgroup_mma(ad,bd,_sdg_gl.full((M,N),0.,_sdg_gl.float32,ML),use_acc=False)
    else:
        ML:_sdg_gl.constexpr=_sdg_gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[2,2],instr_shape=[16,8])
        aa=_sdg_gl.convert_layout(a,_sdg_gl.DotOperandLayout(0,ML,4 if TYPE==8 else 2))
        bb=_sdg_gl.convert_layout(b,_sdg_gl.DotOperandLayout(1,ML,4 if TYPE==8 else 2))
        return _sdg_hop.mma_v2(aa,bb,_sdg_gl.full((M,N),0.,_sdg_gl.float32,ML))

@_sdg.jit
def _svg_attn(qkv_ptr,pos_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,wa_ptr,wl_ptr,cnt_ptr,
              pt_stride,qk_mul,inv_ptr,npt,HQ:_sdg_gl.constexpr,HKV:_sdg_gl.constexpr,S:_sdg_gl.constexpr,PAGE:_sdg_gl.constexpr,
              WINDOW:_sdg_gl.constexpr,HOP:_sdg_gl.constexpr,PDLC:_sdg_gl.constexpr=0,MU:_sdg_gl.constexpr=1,SQF:_sdg_gl.constexpr=0,NC:_sdg_gl.constexpr=1):
    s=_sdg_gl.program_id(0);bp=_sdg_gl.program_id(1)
    if PDLC:  # (b1chain) let the PDL-chained _spc_epi launch now
        _sdg_gl.inline_asm_elementwise('griddepcontrol.launch_dependents;\n\tmov.u32 $0,0;','=r',[],dtype=_sdg_gl.int32,is_pure=False,pack=1)
    b=bp//(HKV*2);h=(bp//2)%HKV;rh=bp%2
    ROW:_sdg_gl.constexpr=(2*HQ+2*HKV)*64
    KVROW:_sdg_gl.constexpr=HKV*64
    BQ:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,4],[4,8],[4,1],[1,0])
    qr=_sdg_gl.arange(0,32,layout=_sdg_gl.SliceLayout(1,BQ))
    d=_sdg_gl.arange(0,64,layout=_sdg_gl.SliceLayout(0,BQ))
    n=_sdg_gl.arange(0,64,layout=_sdg_gl.SliceLayout(1,BQ))
    lj=rh*4+qr//8;qh=h*8+qr%8;tok=(b*8+lj).to(_sdg_gl.int64)
    qp=qkv_ptr+tok[:,None]*ROW+qh[:,None]*64+d[None,:]
    qx=_sdg_gl.load(qp).to(_sdg_gl.float32);qxp=_sdg_gl.load(qp+((d^1)-d)[None,:]).to(_sdg_gl.float32)
    gt=_sdg_gl.load(qkv_ptr+tok[:,None]*ROW+(HQ*64+2*HKV*64)+qh[:,None]*64+d[None,:]).to(_sdg_gl.float32)
    ks=_sdg_gl.load(ks_ptr);vs=_sdg_gl.load(vs_ptr);scale=qk_mul*ks
    pred=npt*PAGE-8;plo=_sdg_gl.maximum(pred-(WINDOW-1),0)
    pc0=_sdg_gl.minimum(plo+s*64,pred);pc1=_sdg_gl.minimum(pc0+64,pred);tp=pc0+n
    pp=_sdg_gl.load(pt_ptr+b*pt_stride+tp//PAGE,mask=tp<pc1,other=0).to(_sdg_gl.int64)*PAGE+tp%PAGE
    seq=_sdg_gl.load(seq_ptr+b);lo=_sdg_gl.maximum(seq-(WINDOW-1),0)
    if SQF:  # (b1chain) RoPE positions + inv_freq at t=0 (pinned): the q rmsnorm/RoPE then runs in the K/V gather shadow
        BT0:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,1],[1,32],[4,1],[1,0])
        r40=_sdg_gl.arange(0,4,layout=_sdg_gl.SliceLayout(1,BT0));r160=_sdg_gl.arange(0,16,layout=_sdg_gl.SliceLayout(1,BT0))
        iv0=_sdg_gl.load(inv_ptr+_sdg_gl.arange(0,32,layout=_sdg_gl.SliceLayout(0,BT0)))
        pq0=_sdg_gl.load(pos_ptr+b*8+rh*4+r40)
        pn0=_sdg_gl.load(pos_ptr+b*8+r160,mask=(r160<8)&(s==S),other=0)
        if SQF==2:  # new-token CTA's 8 new K/V rows + cache locations at t=0 too (masked to s==S)
            ci0=_sdg_gl.arange(0,16,layout=_sdg_gl.SliceLayout(1,BQ));cv0=(ci0<8)&(s==S)
            kp0=qkv_ptr+(b*8+ci0).to(_sdg_gl.int64)[:,None]*ROW+HQ*64+h*64+d[None,:]
            kx0=_sdg_gl.load(kp0,mask=cv0[:,None],other=0.);kxp0=_sdg_gl.load(kp0+((d^1)-d)[None,:],mask=cv0[:,None],other=0.)
            vx0=_sdg_gl.load(kp0+HKV*64,mask=cv0[:,None],other=0.)
            loc0=_sdg_gl.load(loc_ptr+b*8+ci0,mask=cv0,other=0)
        _sdg_gl.barrier()
    rstart=_sdg_gl.maximum(seq+lj-(WINDOW-1),0)
    c0=_sdg_gl.minimum(lo+s*64,seq);c1=_sdg_gl.minimum(c0+64,seq);t=c0+n
    if (c0==pc0)&(c1==pc1):phys=pp
    else:phys=_sdg_gl.load(pt_ptr+b*pt_stride+t//PAGE,mask=t<c1,other=0).to(_sdg_gl.int64)*PAGE+t%PAGE
    ko=phys[:,None]*KVROW+h*64+d[None,:]
    k=_sdg_gl.load(kc_ptr+ko,mask=(t<c1)[:,None],other=0.)
    v=_sdg_gl.load(vc_ptr+ko,mask=(t<c1)[:,None],other=0.)
    if SQF:
        cs,sn=_svg_csv(pq0,iv0,32,8,BQ,MU)
    else:
        cs,sn=_svg_cs(pos_ptr,b*8+rh*4,4,32,8,4,inv_ptr,BQ,MU)
    q8=_sdg_round(_svg_norm(qx,qxp,d,cs,sn))
    m=_sdg_gl.full((32,),-1e30,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ))
    l=_sdg_gl.full((32,),0.,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ))
    acc=_sdg_gl.full((32,64),0.,_sdg_gl.float32,BQ)
    if s==S:
        ci=_sdg_gl.arange(0,16,layout=_sdg_gl.SliceLayout(1,BQ));cv=ci<8
        ctok=(b*8+ci).to(_sdg_gl.int64)
        kp=qkv_ptr+ctok[:,None]*ROW+HQ*64+h*64+d[None,:]
        if SQF==2:
            kx=kx0.to(_sdg_gl.float32);kxp=kxp0.to(_sdg_gl.float32);vx=vx0.to(_sdg_gl.float32)
        else:
            kx=_sdg_gl.load(kp,mask=cv[:,None],other=0.).to(_sdg_gl.float32)
            kxp=_sdg_gl.load(kp+((d^1)-d)[None,:],mask=cv[:,None],other=0.).to(_sdg_gl.float32)
            vx=_sdg_gl.load(kp+HKV*64,mask=cv[:,None],other=0.).to(_sdg_gl.float32)
        if SQF:
            cn,sn0=_svg_csv(pn0,iv0,16,1,BQ,MU)
        else:
            cn,sn0=_svg_cs(pos_ptr,b*8,16,16,1,8,inv_ptr,BQ,MU)
        kn=_sdg_round(_svg_norm(kx,kxp,d,cn,sn0)/ks);vn=_sdg_round(vx/vs)
        if SQF==2:
            loc=loc0.to(_sdg_gl.int64)
        else:
            loc=_sdg_gl.load(loc_ptr+b*8+ci,mask=cv,other=0).to(_sdg_gl.int64)
        dst=loc[:,None]*KVROW+h*64+d[None,:]
        _sdg_gl.store(kc_ptr+dst,kn,mask=cv[:,None]&(rh==0));_sdg_gl.store(vc_ptr+dst,vn,mask=cv[:,None]&(rh==0))
        # Small new-token causal block: legacy FP8 M32/N16 + FP16 M32/N64 (not padded M64 wgmma).
        sc=_svg_mma(q8,_sdg_gl.permute(kn,(1,0)),32,16,64,8,False)*scale
        sc=_sdg_gl.convert_layout(sc,BQ)
        cc=_sdg_gl.arange(0,16,layout=_sdg_gl.SliceLayout(0,BQ))
        ok=(cc[None,:]<8)&(cc[None,:]<=lj[:,None])&((seq+cc[None,:])>=rstart[:,None])
        sc=_sdg_gl.where(ok,sc,float('-inf'))
        m=_sdg_gl.maximum(_sdg_gl.max(sc,1),-1e30);p=_sdg_gl.exp2(sc-m[:,None]);l=_sdg_gl.sum(p,1)
        acc=_svg_mma(p.to(_sdg_gl.float16),vn.to(_sdg_gl.float16),32,64,16,16,False)
        acc=_sdg_gl.convert_layout(acc,BQ)
    elif c0<c1:
        st=_svg_mma(k,_sdg_gl.permute(q8,(1,0)),64,32,64,8,HOP)*scale
        st=_sdg_gl.convert_layout(_sdg_gl.permute(st,(1,0)),BQ)
        tt=_sdg_gl.convert_layout(t,_sdg_gl.SliceLayout(0,BQ))
        st=_sdg_gl.where((tt[None,:]<c1)&(tt[None,:]>=rstart[:,None]),st,float('-inf'))
        m=_sdg_gl.maximum(_sdg_gl.max(st,1),-1e30);p=_sdg_gl.exp2(st-m[:,None]);l=_sdg_gl.sum(p,1)
        pv=_svg_mma(_sdg_gl.permute(v.to(_sdg_gl.float16),(1,0)),_sdg_gl.permute(p.to(_sdg_gl.float16),(1,0)),64,32,64,16,HOP)
        acc=_sdg_gl.convert_layout(_sdg_gl.permute(pv,(1,0)),BQ)
    f=_sdg_gl.exp2(_sdg_gl.minimum(m-24.,100.))
    ap=wa_ptr+(bp.to(_sdg_gl.int64)*32+qr)[:,None]*64+d[None,:]
    if NC>1:  # (b1chain nc) split s accumulates into partial copy s % NC
        ap=ap+(s%NC).to(_sdg_gl.int64)*(4*32*64)
    lp=wl_ptr+bp*32+qr;cp=cnt_ptr+bp*32
    if NC>1:
        lp=lp+(s%NC)*(4*32)
    _sdg_gl.atomic_add(ap,acc*f[:,None],sem='relaxed',scope='gpu');_sdg_gl.atomic_add(lp,l*f,sem='relaxed',scope='gpu')
    if not PDLC:
        _sdg_gl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0,0;','=r',[],dtype=_sdg_gl.int32,is_pure=False,pack=1)
        _sdg_gl.barrier();arr=_sdg_gl.atomic_add(cp,1,sem='acquire',scope='gpu')
        if arr==S:
            _sdg_gl.barrier();A=_sdg_gl.load(ap,cache_modifier='.cg');LS=_sdg_gl.load(lp,cache_modifier='.cg')
            _sdg_gl.barrier();_sdg_gl.store(ap,_sdg_gl.full((32,64),0.,_sdg_gl.float32,BQ))
            _sdg_gl.store(lp,_sdg_gl.full((32,),0.,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ)));_sdg_gl.store(cp,0)
            o=A*(vs/_sdg_gl.where(LS>0,LS,1.))[:,None]
            o=o*_sdg_gl.rsqrt(_sdg_gl.sum(o*o,1)/64.+1e-5)[:,None];o=o/(1.+_sdg_gl.exp(-gt))
            _sdg_gl.store(out_ptr+tok[:,None]*HQ*64+qh[:,None]*64+d[None,:],o.to(_sdg_gl.bfloat16))

_B1C_SVG_OLD=kernel_fn
_SVG_WS={}
def kernel_fn(data):
    cfg=data['config']
    dev=data['qkv'].device
    own=_SVG_ON and cfg['batch']==1 and cfg['q_len']==8 and cfg['num_q_heads']==16 and cfg['num_kv_heads']==2 and cfg['window']>0
    if own and not _INTERP_MODE:
        pt=data['page_table']
        page=cfg['page_size']
        S=max(1,triton.cdiv(min(cfg['window']-1,pt.shape[1]*page),64))
        key=(str(dev),S,_SVG_NC)
        ws=_SVG_WS.get(key)
        if ws is None:
            ws=(torch.zeros(_SVG_NC*4*32*64,dtype=torch.float32,device=dev),torch.zeros(_SVG_NC*4*32,dtype=torch.float32,device=dev),torch.zeros(4*32,dtype=torch.int32,device=dev))
            _SVG_WS[key]=ws
        out=torch.empty((1,8,16*64),dtype=torch.bfloat16,device=dev)
        args=(data['qkv'],data['positions'],data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,*ws,pt.stride(0),cfg['qk_scale_factor']*cfg['sm_scale']*LOG2E,_inv_freq_table(cfg['rope_theta'],dev),pt.shape[1])
        _svg_attn[(S+1,4)](*args,HQ=16,HKV=2,S=S,PAGE=page,WINDOW=cfg['window'],HOP=torch.cuda.get_device_capability(dev)[0]==9,num_warps=4,num_stages=1,
                           **({'PDLC':1} if _SVG_PDL else {}),**({} if _SVG_MU else {'MU':0}),**({'SQF':_SVG_QF} if _SVG_QF else {}),**({'NC':_SVG_NC} if (_SVG_NC>1 and _SVG_PDL) else {}))
        if _SVG_PDL:  # (b1chain) PDL-chained split epilogue = C3's sv1 _spc_epi (KIND 1: group = (b, kv head, row half), 32 rows)
            RR=_SVG_PDL_RR
            _spc_epi[(4,32//RR)](data['qkv'],data['v_scale'],out,ws[0],ws[1],KIND=1,L=8,HQ=16,HKV=2,G=8,NRH=2,R=32,LST=32,CNTL=False,
                                 FSIG=False,RR=RR,num_warps=_SPC_WARPS,num_stages=1,launch_pdl=True,
                                 **({'NC':_SVG_NC,'NCA':4*32*64,'NCL':4*32} if _SVG_NC>1 else {}))
        return out
    return _B1C_SVG_OLD(data)
_SVG_ON=1  # (b1chain) sv1 -> sp-sd1 _svg_attn core
_SVG_PDL=1  # 1: red.adds only + PDL-chained _spc_epi (C3 sv1 combine); 0: svg's own fence/counter/last-arriver
_SVG_PDL_RR=8  # rows per epilogue CTA (32 rows per group, 4 groups)
_SVG_MU=1  # 1: MUFU sin/cos (svgmu), 0: seed polynomial
_SVG_QF=1  # 1: RoPE positions / inv_freq at t=0 + CTA barrier pin
_SVG_NC=2  # (b1chain nc) partial copies for the sv1 PDL red.adds (1 = one copy)

_C3_W5_NTB = 1  # (sp2-fv1tail) fv1 BAL new-token placement: 0 = s == S-1 (base), 1 = last chunk owner, 2 = base+base SM


# ===================== sp2-dramorder `_dr_` (item5 sprint 2): DRAM/TLB-friendly key order, fd16 / fd32 =====================
# Softmax over a split is order-invariant (fixed-reference softmax = plain FP32 sums), so each _s4_fdx split may visit its
# chunk [c0, c1) of the page-table row in ANY order. H200 zero-cost emulations (svx-w3 mtz, fd7 bvb): when every CTA visits
# its chunk bucketed by 2-MB stripe of the physical row (all CTAs sweep the pools in the same order), fd16 -3.5 %, fd32 -4.5 %.
# This block does the bucketing IN the kernel, list in SHARED memory (extra dynamic smem above Triton's own allocation):
#   pass 1: the chunk's page-table entries (one wide load per segment, registers) -> red.shared.add histogram per bucket
#   prefix: NB counters -> exclusive offsets (smem)
#   pass 2: atom.shared.add on the bucket offset -> slot; st.shared row -> list (exact multiset; order inside a bucket free)
#   loop  : the seed's FIXCH tile loop, row ids from ld.shared (no page-table global loads in the loop)
# Bucket = (row >> SHIFT) & (NB - 1), SHIFT = log2(2 MB / (HKV * 64 B)) (2-MB stripes of the K / V pools).
# Generic (any page table, duplicates allowed: one slot per entry), CUDA-graph safe (no host sync; counters re-zeroed by
# every CTA at entry), sm_90a / sm_100 inline PTX; the CPU interpreter runs the seed's logical order (HW = False).
# Dispatch: page 1, _s4_owns class "large" (fd16 / fd32), list fits the extra smem (2 CTA/SM kept). Else: the seed.
# ==============================================================================================================
AI_FDX_HD = {16: 0, 32: 1}  # (attn-int r1) dl-attn HD for d16f/d32f (0 = old SEG-wide head store)
def TH_GUARD_(pl):
    return bool(pl.get('th', 0))
_DR_CFG = {16: dict(nb=32, seg=4096, nseg=2, seg1=2048, st=4, npf=2, lf1=1, wm=6, qf=1, sb=1, am=1), 32: dict(nb=32, seg=8192, nseg=2, seg1=4096, st=4, npf=2, lf1=1, wm=7, sb=1, am=0)}  # (sp3-fdsort2 d16st4: fd16 = dr2_c fd16 plan at stages 4)  # batch -> plan (None = seed path)
_DR_TS = [None]  # diagnostic: per-CTA globaltimer stamps (None = off)
_DR_DBG = [None]  # diagnostic: list dump buffer (None = off)
_DR_SMEM_CAP = 113 * 1024  # per-CTA smem budget at 2 CTA/SM (228 KB - 2 x 1 KB reserved)


@triton.jit
def _dr_base(EXTRA: tl.constexpr):
    """32-bit shared address of the extra region: the last EXTRA bytes of the dynamic shared memory."""
    return tl.inline_asm_elementwise(
        "{\n\t.reg .u32 t;\n\tmov.u32 t, %dynamic_smem_size;\n\tmov.u32 $0, global_smem;\n\tadd.u32 $0, $0, t;\n\t"
        "sub.u32 $0, $0, $1;\n\t}", "=r,r", [tl.full([], EXTRA, tl.int32)], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _dr_st(addr, x):
    return tl.inline_asm_elementwise("st.shared.u32 [$1], $2;\n\tmov.u32 $0, 0;", "=r,r,r", [addr, x], dtype=tl.int32,
                                     is_pure=False, pack=1)


@triton.jit
def _dr_ld(addr):
    return tl.inline_asm_elementwise("ld.shared.u32 $0, [$1];", "=r,r", [addr], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _dr_ldp(addr):
    """pure form (the pipeliner may speculate it): callers keep addr inside the region and derive it from _dr_after."""
    return tl.inline_asm_elementwise("ld.shared.u32 $0, [$1];", "=r,r", [addr], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _dr_after(x):
    """identity with a side effect: values derived from it cannot be hoisted above the preceding CTA barrier."""
    return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [x], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _dr_stp(addr, x, m):
    return tl.inline_asm_elementwise(
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t@p st.shared.u32 [$1], $2;\n\tmov.u32 $0, 0;\n\t}",
        "=r,r,r,r", [addr, x, m], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _dr_lane(x):
    return tl.inline_asm_elementwise("mov.u32 $0, %laneid;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _dr_tid(x):
    return tl.inline_asm_elementwise("mov.u32 $0, %tid.x;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _dr_li(x, NL: tl.constexpr):
    """counter column: lane (NL 32) or thread (NL 128, private counters)."""
    if NL == 128:
        return _dr_tid(x)
    else:
        return _dr_lane(x)


@triton.jit
def _dr_slot_pv(oaddr, m):
    """private counter (this thread only): slot = c; c = slot + 1 (plain ld / st, no atomic)."""
    return tl.inline_asm_elementwise(
        "{\n\t.reg .pred p;\n\t.reg .u32 t;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.u32 $0, 0;\n\t"
        "@p ld.shared.u32 $0, [$1];\n\t@p add.u32 t, $0, 1;\n\t@p st.shared.u32 [$1], t;\n\t}",
        "=r,r,r", [oaddr, m], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _dr_red(addr, m):
    return tl.inline_asm_elementwise(
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\t@p red.shared.add.u32 [$1], 1;\n\tmov.u32 $0, 0;\n\t}",
        "=r,r,r", [addr, m], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _dr_rank_st(oaddr, lbase, m, row):
    """slot = atomicAdd(off[bucket], 1); list[slot] = row (predicated on m)."""
    return tl.inline_asm_elementwise(
        "{\n\t.reg .pred p;\n\t.reg .u32 o;\n\tsetp.ne.s32 p, $3, 0;\n\tmov.u32 $0, 0;\n\t"
        "@p atom.shared.add.u32 o, [$1], 1;\n\t@p shl.b32 o, o, 2;\n\t@p add.u32 o, o, $2;\n\t@p st.shared.u32 [o], $4;\n\t}",
        "=r,r,r,r,r", [oaddr, lbase, m, row], dtype=tl.int32, is_pure=False, pack=1)


def _dr_rank_asm(nbits):
    a = ("{\n\t.reg .pred p, q, b;\n\t.reg .u32 pe, t, bl, ln, r, c, ld, o, a;\n\t"
         "setp.ne.s32 p, $4, 0;\n\tvote.sync.ballot.b32 pe, p, -1;\n\t")
    for j in range(nbits):
        a += ("and.b32 t, $2, %d;\n\tsetp.ne.u32 b, t, 0;\n\tvote.sync.ballot.b32 bl, b, -1;\n\t"
              "@!b not.b32 bl, bl;\n\tand.b32 pe, pe, bl;\n\t") % (1 << j)
    a += ("mov.u32 ln, %lanemask_lt;\n\tand.b32 r, pe, ln;\n\tpopc.b32 r, r;\n\tpopc.b32 c, pe;\n\t"
          "bfind.u32 ld, pe;\n\tmov.u32 ln, %laneid;\n\tsetp.eq.u32 q, ln, ld;\n\tand.pred q, q, p;\n\t"
          "mov.u32 o, 0;\n\t@q atom.shared.add.u32 o, [$1], c;\n\tshfl.sync.idx.b32 o, o, ld, 31, -1;\n\t"
          "add.u32 o, o, r;\n\tshl.b32 a, o, 2;\n\tadd.u32 a, a, $3;\n\t@p st.shared.u32 [a], $5;\n\tmov.u32 $0, 0;\n\t}")
    return a


_DR_RA1 = tl.constexpr(_dr_rank_asm(1))
_DR_RA2 = tl.constexpr(_dr_rank_asm(2))
_DR_RA3 = tl.constexpr(_dr_rank_asm(3))
_DR_RA4 = tl.constexpr(_dr_rank_asm(4))


@triton.jit
def _dr_rank_bal(oaddr, bk, lbase, m, row, NB: tl.constexpr):
    if NB == 2:
        A: tl.constexpr = _DR_RA1
    elif NB == 4:
        A: tl.constexpr = _DR_RA2
    elif NB == 8:
        A: tl.constexpr = _DR_RA3
    else:
        A: tl.constexpr = _DR_RA4
    return tl.inline_asm_elementwise(A, "=r,r,r,r,r,r", [oaddr, bk, lbase, m, row], dtype=tl.int32, is_pure=False, pack=1)


def _dr_hist_asm(nbits):
    a = "{\n\t.reg .pred p, b;\n\t.reg .u32 ln, cs, t, bl, ms, c, a;\n\tmov.u32 ln, %laneid;\n\tmov.u32 cs, 0;\n\t"
    for e in range(4):
        a += "setp.ne.s32 p, $%d, 0;\n\tvote.sync.ballot.b32 ms, p, -1;\n\t" % (12 + e)
        for j in range(nbits):
            a += ("and.b32 t, $%d, %d;\n\tsetp.ne.u32 b, t, 0;\n\tvote.sync.ballot.b32 bl, b, -1;\n\t"
                  "and.b32 t, ln, %d;\n\tsetp.eq.u32 b, t, 0;\n\t@b not.b32 bl, bl;\n\tand.b32 ms, ms, bl;\n\t") % (8 + e, 1 << j, 1 << j)
        a += "popc.b32 c, ms;\n\tadd.u32 cs, cs, c;\n\t"
    a += ("setp.lt.u32 p, ln, %d;\n\tshl.b32 a, ln, 2;\n\tadd.u32 a, a, $4;\n\t@p red.shared.add.u32 [a], cs;\n\t"
          "mov.u32 $0, 0;\n\tmov.u32 $1, 0;\n\tmov.u32 $2, 0;\n\tmov.u32 $3, 0;\n\t}") % (1 << nbits)
    return a


_DR_HA1 = tl.constexpr(_dr_hist_asm(1))
_DR_HA2 = tl.constexpr(_dr_hist_asm(2))
_DR_HA3 = tl.constexpr(_dr_hist_asm(3))
_DR_HA4 = tl.constexpr(_dr_hist_asm(4))


@triton.jit
def _dr_hist_bal(cb, bk, m, NB: tl.constexpr):
    if NB == 2:
        A: tl.constexpr = _DR_HA1
    elif NB == 4:
        A: tl.constexpr = _DR_HA2
    elif NB == 8:
        A: tl.constexpr = _DR_HA3
    else:
        A: tl.constexpr = _DR_HA4
    return tl.inline_asm_elementwise(A, "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r", [cb, bk, m], dtype=tl.int32,
                                     is_pure=False, pack=4)


def _dr_slot_asm(nbits):
    a = ("{\n\t.reg .pred p, q, b;\n\t.reg .u32 pe, t, bl, ln, r, c, ld, o;\n\t"
         "setp.ne.s32 p, $3, 0;\n\tvote.sync.ballot.b32 pe, p, -1;\n\t")
    for j in range(nbits):
        a += ("and.b32 t, $2, %d;\n\tsetp.ne.u32 b, t, 0;\n\tvote.sync.ballot.b32 bl, b, -1;\n\t"
              "@!b not.b32 bl, bl;\n\tand.b32 pe, pe, bl;\n\t") % (1 << j)
    a += ("mov.u32 ln, %lanemask_lt;\n\tand.b32 r, pe, ln;\n\tpopc.b32 r, r;\n\tpopc.b32 c, pe;\n\t"
          "bfind.u32 ld, pe;\n\tmov.u32 ln, %laneid;\n\tsetp.eq.u32 q, ln, ld;\n\tand.pred q, q, p;\n\t"
          "mov.u32 o, 0;\n\t@q atom.shared.add.u32 o, [$1], c;\n\tshfl.sync.idx.b32 o, o, ld, 31, -1;\n\t"
          "add.u32 $0, o, r;\n\t}")
    return a


_DR_SA1 = tl.constexpr(_dr_slot_asm(1))
_DR_SA2 = tl.constexpr(_dr_slot_asm(2))
_DR_SA3 = tl.constexpr(_dr_slot_asm(3))
_DR_SA4 = tl.constexpr(_dr_slot_asm(4))


@triton.jit
def _dr_slot_bal(oaddr, bk, m, NB: tl.constexpr):
    if NB == 2:
        A: tl.constexpr = _DR_SA1
    elif NB == 4:
        A: tl.constexpr = _DR_SA2
    elif NB == 8:
        A: tl.constexpr = _DR_SA3
    else:
        A: tl.constexpr = _DR_SA4
    return tl.inline_asm_elementwise(A, "=r,r,r,r", [oaddr, bk, m], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _dr_slot_at(oaddr, m):
    return tl.inline_asm_elementwise(
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $2, 0;\n\tmov.u32 $0, 0;\n\t@p atom.shared.add.u32 $0, [$1], 1;\n\t}",
        "=r,r,r", [oaddr, m], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _dr_rank_wm(oaddr, bk, lbase, m, row):
    """warp-aggregated rank (CUB BlockRadixRankMatch idea, re-implemented): lanes with the same bucket (match.any) take
    consecutive slots; ONE atom.shared per (warp, bucket) group (highest lane), base broadcast by shfl; list[slot] = row.
    Invalid lanes (m == 0) form their own group (bucket key -1) and neither add nor store."""
    return tl.inline_asm_elementwise(
        "{\n\t.reg .pred p, q;\n\t.reg .u32 k, mk, r, c, ld, o, a, ln;\n\t"
        "setp.ne.s32 p, $4, 0;\n\tselp.b32 k, $2, -1, p;\n\t"
        "match.any.sync.b32 mk, k, -1;\n\tmov.u32 ln, %lanemask_lt;\n\tand.b32 r, mk, ln;\n\tpopc.b32 r, r;\n\t"
        "popc.b32 c, mk;\n\tbfind.u32 ld, mk;\n\tmov.u32 ln, %laneid;\n\tsetp.eq.u32 q, ln, ld;\n\tand.pred q, q, p;\n\t"
        "mov.u32 o, 0;\n\t@q atom.shared.add.u32 o, [$1], c;\n\tshfl.sync.idx.b32 o, o, ld, 31, -1;\n\t"
        "add.u32 o, o, r;\n\tshl.b32 a, o, 2;\n\tadd.u32 a, a, $3;\n\t@p st.shared.u32 [a], $5;\n\tmov.u32 $0, 0;\n\t}",
        "=r,r,r,r,r,r", [oaddr, bk, lbase, m, row], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _dr_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t, hi, h0, c, c64, qk_scale, lT, acc_e, acc_o,
             lbase, HKV: tl.constexpr, LREF: tl.constexpr, HW: tl.constexpr, maxkv, c0, CH: tl.constexpr):
    """_x_tile MASKED 2 (FIXCH) with the row ids from the shared-memory list: t = chunk-local list index, valid t < hi
    (hi = c1 - c0). HW = False (interpreter): the seed's logical order from the page table (index c0 + t)."""
    if HW:
        phys = _dr_ldp(lbase + tl.minimum(t, CH - 1) * 4).to(tl.int64)
    else:
        phys = tl.load(pt_ptr + b * pt_stride + tl.minimum(c0 + t, maxkv - 1)).to(tl.int64)
    phys = tl.maximum(phys, 0)
    row = phys * (HKV * 64) + h0 * 64
    kvm = (t < hi)[:, None]
    k = tl.load(kc_ptr + row[:, None] + c[None, :], mask=kvm, other=0.0)
    sc = tl.dot(qop, tl.trans(k))
    p = tl.exp2(sc * qk_scale - LREF)
    p = tl.where((t < hi)[None, :], p, 0.0)
    lT += p
    if HW:
        v16 = tl.load(vc16_ptr + (phys * (HKV * 32) + h0 * 32)[:, None] + c64[None, :], mask=kvm, other=0)
        ve, vo = _x_v_split(v16)
        pb = p.to(tl.bfloat16)
        acc_e = tl.dot(pb, ve, acc_e)
        acc_o = tl.dot(pb, vo, acc_o)
    else:
        ve = tl.load(vc_ptr + row[:, None] + 2 * c64[None, :], mask=kvm, other=0.0).to(tl.float32)
        vo = tl.load(vc_ptr + row[:, None] + 2 * c64[None, :] + 1, mask=kvm, other=0.0).to(tl.float32)
        acc_e = tl.dot(p, ve, acc_e)
        acc_o = tl.dot(p, vo, acc_o)
    return lT, acc_e, acc_o


@triton.jit
def _dr_seg_hist_va(pt_ptr, ab, lim4, OFF: tl.constexpr, SZ: tl.constexpr):
    """16-B aligned vector loads: ab and lim4 are multiples of 4 (mask constant per 4-group -> LDG.128)."""
    ta = OFF + tl.arange(0, SZ)
    return tl.load(pt_ptr + tl.multiple_of(ab, 4) + ta, mask=ta < lim4, other=0)


@triton.jit
def _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, OFF: tl.constexpr, SZ: tl.constexpr):
    ti = OFF + tl.arange(0, SZ)
    m = ti < n
    ph = tl.load(pt_ptr + b * pt_stride + c0 + ti, mask=m, other=0)
    return ph


@triton.jit
def _dr_seg_count(ph, n, cbase, lbase, k: tl.constexpr, OFF: tl.constexpr, SZ: tl.constexpr, NB: tl.constexpr,
                  SHIFT: tl.constexpr, HEAD: tl.constexpr, BH: tl.constexpr = False, NL: tl.constexpr = 1,
                  DG: tl.constexpr = 0):
    """histogram of the entries HEAD <= t < n; the HEAD first entries go to list[t] in logical order (prefetched)."""
    ti = OFF + tl.arange(0, SZ)
    m = (ti < n) & (ti >= HEAD)
    if DG == 1:  # diagnostic: labels not from the loads (atomics without the load wait)
        bk = ti & (NB - 1)
    else:
        bk = (ph >> SHIFT) & (NB - 1)
    if BH:
        _dr_hist_bal(cbase + (k * 2 * NB) * 4 + tl.zeros([SZ], tl.int32), bk, m.to(tl.int32), NB)
    else:
        if NL > 1:  # per-(bucket, lane) counters: no intra-warp address conflicts
            _dr_red(cbase + (k * 2 * NB * NL) * 4 + (bk * NL + _dr_li(bk, NL)) * 4, m.to(tl.int32))
        else:
            _dr_red(cbase + (k * 2 * NB) * 4 + bk * 4, m.to(tl.int32))
    if HEAD > 0 and k == 0:
        hm = (ti < n) & (ti < HEAD)
        _dr_stp(lbase + tl.minimum(ti, HEAD - 1) * 4, ph, hm.to(tl.int32))


@triton.jit
def _dr_seg_scatter(ph, n, cbase, lbase, k: tl.constexpr, OFF: tl.constexpr, SZ: tl.constexpr, NB: tl.constexpr,
                    SHIFT: tl.constexpr, HEAD: tl.constexpr, WM: tl.constexpr, NL: tl.constexpr = 1,
                    IP: tl.constexpr = False):
    ti = OFF + tl.arange(0, SZ)
    m = (ti < n) & (ti >= HEAD)
    bk = (ph >> SHIFT) & (NB - 1)
    if NL > 1:
        oa = cbase + (k * 2 * NB * NL + (0 if IP else NB * NL)) * 4 + (bk * NL + _dr_li(bk, NL)) * 4
        if WM == 5:
            slot = _dr_slot_pv(oa, m.to(tl.int32))
            _dr_stp(lbase + slot * 4, ph, m.to(tl.int32))
        elif WM == 4:
            slot = _dr_slot_at(oa, m.to(tl.int32))
            _dr_stp(lbase + slot * 4, ph, m.to(tl.int32))
        else:
            _dr_rank_st(oa, lbase + tl.zeros([SZ], tl.int32), m.to(tl.int32), ph)
    elif WM == 4:
        slot = _dr_slot_at(cbase + (k * 2 * NB + NB) * 4 + bk * 4, m.to(tl.int32))
        _dr_stp(lbase + slot * 4, ph, m.to(tl.int32))
    elif WM == 3:
        slot = _dr_slot_bal(cbase + (k * 2 * NB + NB) * 4 + bk * 4, bk, m.to(tl.int32), NB)
        _dr_stp(lbase + slot * 4, ph, m.to(tl.int32))
    elif WM == 2:
        _dr_rank_bal(cbase + (k * 2 * NB + NB) * 4 + bk * 4, bk, lbase + tl.zeros([SZ], tl.int32), m.to(tl.int32), ph, NB)
    elif WM == 1:
        _dr_rank_wm(cbase + (k * 2 * NB + NB) * 4 + bk * 4, bk, lbase + tl.zeros([SZ], tl.int32), m.to(tl.int32), ph)
    else:
        _dr_rank_st(cbase + (k * 2 * NB + NB) * 4 + bk * 4, lbase + tl.zeros([SZ], tl.int32), m.to(tl.int32), ph)


@triton.jit
def _dr_seg_thist(ph, n, cbase, lbase, k: tl.constexpr, OFF: tl.constexpr, SZ: tl.constexpr, NB: tl.constexpr,
                  SHIFT: tl.constexpr, HEAD: tl.constexpr):
    """tl.histogram (warp ballots, Triton's own smem reduction) of the entries HEAD <= t < n -> exclusive offsets of
    segment k written straight to its NB offset counters (no zeroing, no counting atomics); head entries -> list[t]."""
    ti = OFF + tl.arange(0, SZ)
    m = (ti < n) & (ti >= HEAD)
    bk = (ph >> SHIFT) & (NB - 1)
    h = tl.histogram(bk, NB, mask=m)
    ex = tl.cumsum(h, 0) - h + (OFF if k > 0 else HEAD)
    jj = tl.arange(0, NB)
    _dr_st(cbase + (k * 2 * NB + NB) * 4 + jj * 4, ex)
    if HEAD > 0 and k == 0:
        hm = (ti < n) & (ti < HEAD)
        _dr_stp(lbase + tl.minimum(ti, HEAD - 1) * 4, ph, hm.to(tl.int32))


@triton.jit
def _dr_seg_prefix(n, cbase, k: tl.constexpr, OFF: tl.constexpr, NB: tl.constexpr, HEAD: tl.constexpr,
                   NL: tl.constexpr = 1, IP: tl.constexpr = False):
    """exclusive prefix (bucket-major, then lane) of segment k's NB x NL counts + its list base (OFF; segment 0 after
    the HEAD entries) -> the offset counters."""
    jj = tl.arange(0, NB * NL)
    cv = _dr_ld(cbase + (k * 2 * NB * NL) * 4 + jj * 4)
    ex = tl.cumsum(cv, 0) - cv + (OFF if k > 0 else HEAD)
    if IP:  # in place: every thread's loads precede the scan's internal CTA barrier, hence these stores
        _dr_st(cbase + (k * 2 * NB * NL) * 4 + jj * 4, ex)
    else:
        _dr_st(cbase + (k * 2 * NB * NL + NB * NL) * 4 + jj * 4, ex)


@triton.jit
def _dr_seg_rank1(ph, n, cbase, lbase, k: tl.constexpr, OFF: tl.constexpr, SZ: tl.constexpr, NB: tl.constexpr,
                  SHIFT: tl.constexpr, HEAD: tl.constexpr, o=0, HD: tl.constexpr = False):
    """(one-atomic-pass) local rank = atomicAdd(count[bucket], 1) (counts = the histogram); head entries -> list[t].
    o: the segment tensor starts o entries before the chunk (16-B aligned loads); valid t in [0, n)."""
    ti = OFF + tl.arange(0, SZ) - o
    m = (ti < n) & (ti >= HEAD)
    bk = (ph >> SHIFT) & (NB - 1)
    slot = _dr_slot_at(cbase + (k * 2 * NB) * 4 + bk * 4, m.to(tl.int32))
    if HEAD > 0 and k == 0 and not HD:  # (HD) the caller already wrote the head entries
        hm = (ti < n) & (ti < HEAD) & (ti >= 0)
        _dr_stp(lbase + tl.minimum(tl.maximum(ti, 0), HEAD - 1) * 4, ph, hm.to(tl.int32))
    return slot


@triton.jit
def _dr_seg_place(ph, slot, n, cbase, lbase, k: tl.constexpr, OFF: tl.constexpr, SZ: tl.constexpr, NB: tl.constexpr,
                  SHIFT: tl.constexpr, HEAD: tl.constexpr, o=0):
    """list[off[bucket] + local rank] = row (off = exclusive prefix, read-only now: broadcast reads, no atomics)."""
    ti = OFF + tl.arange(0, SZ) - o
    m = (ti < n) & (ti >= HEAD)
    bk = (ph >> SHIFT) & (NB - 1)
    pos = _dr_ld(cbase + (k * 2 * NB + NB) * 4 + bk * 4) + slot
    _dr_stp(lbase + pos * 4, ph, m.to(tl.int32))


@triton.jit
def _dr_seg_count2(ph, n, hd, cbase, k: tl.constexpr, OFF: tl.constexpr, SZ: tl.constexpr, NB: tl.constexpr,
                   SHIFT: tl.constexpr, NL: tl.constexpr):
    """(stagger) histogram of the entries hd <= t < n (runtime head hd already streamed)."""
    ti = OFF + tl.arange(0, SZ)
    m = (ti < n) & (ti >= hd)
    bk = (ph >> SHIFT) & (NB - 1)
    if NL > 1:
        _dr_red(cbase + (k * 2 * NB * NL) * 4 + (bk * NL + _dr_lane(bk)) * 4, m.to(tl.int32))
    else:
        _dr_red(cbase + (k * 2 * NB) * 4 + bk * 4, m.to(tl.int32))


@triton.jit
def _dr_seg_prefix2(cbase, k: tl.constexpr, base, NB: tl.constexpr, NL: tl.constexpr):
    jj = tl.arange(0, NB * NL)
    cv = _dr_ld(cbase + (k * 2 * NB * NL) * 4 + jj * 4)
    ex = tl.cumsum(cv, 0) - cv + base
    _dr_st(cbase + (k * 2 * NB * NL + NB * NL) * 4 + jj * 4, ex)


@triton.jit
def _dr_seg_scatter2(ph, n, hd, cbase, lbase, k: tl.constexpr, OFF: tl.constexpr, SZ: tl.constexpr, NB: tl.constexpr,
                     SHIFT: tl.constexpr, WM: tl.constexpr, NL: tl.constexpr):
    ti = OFF + tl.arange(0, SZ)
    m = (ti < n) & (ti >= hd)
    bk = (ph >> SHIFT) & (NB - 1)
    if NL > 1:
        oa = cbase + (k * 2 * NB * NL + NB * NL) * 4 + (bk * NL + _dr_lane(bk)) * 4
    else:
        oa = cbase + (k * 2 * NB + NB) * 4 + bk * 4
    if WM == 4:
        slot = _dr_slot_at(oa, m.to(tl.int32))
        _dr_stp(lbase + slot * 4, ph, m.to(tl.int32))
    else:
        _dr_rank_st(oa, lbase + tl.zeros([SZ], tl.int32), m.to(tl.int32), ph)


@triton.jit
def _dr_q(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, b, h0, s, qk_mul, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
          S: tl.constexpr):
    """the seed _s4_fdx query / gate / new-token prologue (unchanged math)."""
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    R: tl.constexpr = 2 * G
    r = tl.arange(0, R)
    hh = r // G
    d = tl.arange(0, 64)
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
    last = s == S - 1
    h2 = tl.arange(0, 2)
    kp = rowb + HQ * 64 + h0 * 64 + h2[:, None] * 64 + d[None, :]
    lm = (h2[:, None] >= 0) & last
    kx = tl.load(kp, mask=lm, other=0.0).to(tl.float32)
    vx = tl.load(kp + HKV * 64, mask=lm, other=0.0).to(tl.float32)
    loc = tl.load(loc_ptr + b).to(tl.int64)
    kscale = tl.load(ks_ptr)
    vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    gt2 = tl.load(rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
    cs0 = tl.zeros([1, 64], tl.float32)
    sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]
    qn = _norm_rope_x(qx, qx, d, False, cs0, cs0)
    q8 = _to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
    return q8, kx, vx, loc, kscale, vscale, qk_scale, gt2


@triton.jit
def _dr_fdx(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr,
            out_ptr, ws_o_ptr, ws_ml_ptr, ws2_o_ptr, ws2_ml_ptr, cnt_ptr, vc16_ptr,
            pt_stride, qk_mul, maxkv,
            HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
            S: tl.constexpr, BLOCK_N: tl.constexpr, GSZ: tl.constexpr, NG: tl.constexpr, SB: tl.constexpr,
            LREF: tl.constexpr, HW: tl.constexpr, CH: tl.constexpr = 0, LF: tl.constexpr = True,
            NB: tl.constexpr = 16, SEG: tl.constexpr = 8192, NSEG: tl.constexpr = 1, SEG1: tl.constexpr = 0,
            SHIFT: tl.constexpr = 14,
            EXTRA: tl.constexpr = 0, NPF: tl.constexpr = 0, WM: tl.constexpr = 0, TH: tl.constexpr = False, BH: tl.constexpr = False,
            LF1: tl.constexpr = False, QF: tl.constexpr = False, NL: tl.constexpr = 1, HB: tl.constexpr = 0, RL: tl.constexpr = False, IP: tl.constexpr = False, DG: tl.constexpr = 0, VA: tl.constexpr = False, ptn=0, SBND: tl.constexpr = False, HD: tl.constexpr = False, ts_ptr=None, TSON: tl.constexpr = False, dbg_ptr=None, DBG: tl.constexpr = False,
            AM: tl.constexpr = False, amo_ptr=None, aml_ptr=None):
    """_s4_fdx (FIXCH, PAGE 1, COMBINE 0 tree merge, VX, no KX, NPF 0) with the in-kernel bucketed visit order."""
    s = tl.program_id(0)
    bp = tl.program_id(1)
    if TSON:
        cid = (bp * S + s).to(tl.int64) * 8
        tl.store(ts_ptr + cid, _s4_now(s))
        tl.store(ts_ptr + cid + 4, _s4_smid(s).to(tl.int64))
    NPAIR: tl.constexpr = HKV // 2
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    R: tl.constexpr = 2 * G
    RPV: tl.constexpr = G
    kvrow: tl.constexpr = HKV * 64
    b = bp // NPAIR
    pair = bp % NPAIR
    h0 = 2 * pair
    seq = tl.load(seq_ptr + b)
    c0 = s * CH
    c1 = tl.minimum(c0 + CH, seq)
    n = c1 - c0  # valid chunk entries (<= 0: none)
    if HB > 0:
        # STAGGER: odd splits first stream HB logical tiles straight from the page table (the seed's tile loop) and sort
        # the rest afterwards; even splits sort first. Half the GPU always streams while the other half sorts, so DRAM
        # is not left idle by the in-kernel sort; both halves then sweep the pools in the same bucket order.
        q8, kx, vx, loc, kscale, vscale, qk_scale, gt2 = _dr_q(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, b, h0, s, qk_mul,
                                                               HQ, HKV, G, S)
        odd = (s % 2) == 1
        hd = tl.where(odd, HB * BLOCK_N, 0)
        r = tl.arange(0, R)
        hh = r // G
        c = tl.arange(0, 128)
        c64 = tl.arange(0, 64)
        d = tl.arange(0, 64)
        last = s == S - 1
        h2 = tl.arange(0, 2)
        cs0 = tl.zeros([1, 64], tl.float32)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]
        nn = tl.arange(0, BLOCK_N)
        lT = tl.zeros([R, BLOCK_N], tl.float32)
        acc_e = tl.zeros([R, 64], tl.float32)
        acc_o = tl.zeros([R, 64], tl.float32)
        qop = q8
        qks = qk_scale
        if HW:
            if odd:
                tp = c0 + tl.arange(0, 2 * BLOCK_N)
                phh = tl.load(pt_ptr + b * pt_stride + tl.minimum(tp, maxkv - 1))
                phh = tl.maximum(phh, 0).to(tl.int64) * kvrow + h0 * 64
                _x_prefetch(kc_ptr + phh, HW)
                _x_prefetch(vc_ptr + phh, HW)
            for t0 in range(c0, c0 + hd, BLOCK_N):  # head tiles (odd splits), seed tile code, masked at c1
                lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c,
                                           c64, qks, lT, acc_e, acc_o, HKV, 1, 2, LREF, HW, True, False, maxkv)
            if TSON:
                tl.store(ts_ptr + cid + 1, _s4_now(s))
            cbase = _dr_base(EXTRA)
            lbase = cbase + NSEG * 2 * NB * NL * 4
            jz = tl.arange(0, NB * NL)
            for k in tl.static_range(NSEG):
                _dr_st(cbase + (k * 2 * NB * NL) * 4 + jz * 4, tl.zeros([NB * NL], tl.int32))
            tl.debug_barrier()
            if RL:  # registers: one segment live at a time; pass 2 re-reads the (L2-hot) page-table slice
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
                _dr_seg_count2(ph0, n, hd, cbase, 0, 0, SEG, NB, SHIFT, NL)
                if NSEG > 1:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
                    _dr_seg_count2(ph1, n, hd, cbase, 1, SEG, SEG1, NB, SHIFT, NL)
            else:
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
                if NSEG > 1:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
                _dr_seg_count2(ph0, n, hd, cbase, 0, 0, SEG, NB, SHIFT, NL)
                if NSEG > 1:
                    _dr_seg_count2(ph1, n, hd, cbase, 1, SEG, SEG1, NB, SHIFT, NL)
            tl.debug_barrier()
            if TSON:
                tl.store(ts_ptr + cid + 6, _s4_now(s))
            _dr_seg_prefix2(cbase, 0, 0, NB, NL)
            if NSEG > 1:
                _dr_seg_prefix2(cbase, 1, SEG - hd, NB, NL)
            tl.debug_barrier()
            if RL:
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
            _dr_seg_scatter2(ph0, n, hd, cbase, lbase, 0, 0, SEG, NB, SHIFT, WM, NL)
            if NSEG > 1:
                if RL:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
                _dr_seg_scatter2(ph1, n, hd, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, WM, NL)
            tl.debug_barrier()
            if TSON:
                tl.store(ts_ptr + cid + 7, _s4_now(s))
            if DBG:
                for u in range(0, CH, 1024):
                    tu = u + tl.arange(0, 1024)
                    tl.store(dbg_ptr + (bp * S + s).to(tl.int64) * CH + tu, _dr_ld(lbase + tl.minimum(tu, CH - 1) * 4),
                             mask=tu < CH)
            lbase = _dr_after(lbase)
            for t0 in range(0, CH - hd, BLOCK_N):  # sorted list, runtime trip count
                lT, acc_e, acc_o = _dr_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, n - hd, h0, c,
                                            c64, qks, lT, acc_e, acc_o, lbase, HKV, LREF, HW, maxkv, c0, CH)
        else:
            for t0 in range(0, CH, BLOCK_N):
                lT, acc_e, acc_o = _dr_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, n, h0, c, c64,
                                            qks, lT, acc_e, acc_o, 0, HKV, LREF, HW, maxkv, c0, CH)
    else:
        HEAD: tl.constexpr = NPF * BLOCK_N
        if QF:  # q / gate / new-token loads + q-norm before the sort (their latency overlaps the page-table loads)
            q8, kx, vx, loc, kscale, vscale, qk_scale, gt2 = _dr_q(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, b, h0, s, qk_mul,
                                                                   HQ, HKV, G, S)
        vo = 0
        nv = n
        if HW and (TH or LF1):  # wide page-table loads first (their DRAM latency overlaps the head prefetch below)
            if VA:  # 16-B aligned window [ab, ab + lim4) covering the chunk; chunk entry t = window index - vo
                gb = b * pt_stride + c0
                vo = gb % 4
                ab = (gb // 4) * 4
                lim4 = tl.minimum(((vo + n + 3) // 4) * 4, (ptn // 4) * 4 - ab)
                nv = tl.minimum(n, lim4 - vo)  # entries [nv, n) (<= 3, only at the very end of the table): tail below
                ph0 = _dr_seg_hist_va(pt_ptr, ab, lim4, 0, SEG)
                if NSEG > 1:
                    ph1 = _dr_seg_hist_va(pt_ptr, ab, lim4, SEG, SEG1)
            elif SBND:  # shape-based load bound: the page-table slice loads do not wait for seq_lens (validity later)
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, maxkv - c0, 0, SEG)
                if NSEG > 1:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, maxkv - c0, SEG, SEG1)
            else:
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
                if NSEG > 1:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
        if TSON and DG == 4:  # diagnostic stamp: all wide page-table loads returned (the stamp depends on their sum)
            xs = tl.sum(ph0, 0)
            if NSEG > 1:
                xs += tl.sum(ph1, 0)
            tl.store(ts_ptr + cid + 5, _s4_now(xs))
        if NPF > 0:  # (seed d2f-r2b) L2 prefetch of the first NPF logical tiles: they stay first in the list (logical order)
            tp = c0 + tl.arange(0, NPF * BLOCK_N)
            tpc = tl.minimum(tp, maxkv - 1)
            phr = tl.load(pt_ptr + b * pt_stride + tpc)
            phh = tl.maximum(phr, 0).to(tl.int64) * kvrow + h0 * 64
            _x_prefetch(kc_ptr + phh, HW)
            _x_prefetch(vc_ptr + phh, HW)
        if HW:
            cbase = _dr_base(EXTRA)
            lbase = cbase + NSEG * 2 * NB * NL * 4
            if TH:
                _dr_seg_thist(ph0, n, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD)
                if NSEG > 1:
                    _dr_seg_thist(ph1, n, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD)
                tl.debug_barrier()
                if TSON:
                    tl.store(ts_ptr + cid + 6, _s4_now(s))
            else:
                jz = tl.arange(0, NB * NL)
                for k in tl.static_range(NSEG):
                    _dr_st(cbase + (k * 2 * NB * NL) * 4 + jz * 4, tl.zeros([NB * NL], tl.int32))
                tl.debug_barrier()
                if not LF1:
                    ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
                    if NSEG > 1:
                        ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
                if VA:  # tail entries [nv, n) at their logical slots (scalar loads, <= 3 entries)
                    tt = nv + tl.arange(0, 4)
                    tmk = (tt < n) & (tt >= 0)
                    tph = tl.load(pt_ptr + b * pt_stride + c0 + tl.maximum(tt, 0), mask=tmk, other=0)
                    _dr_stp(lbase + tl.minimum(tl.maximum(tt, 0), CH - 1) * 4, tph, tmk.to(tl.int32))
                if HD and NPF > 0 and not VA and (WM == 6 or WM == 7):  # (attn-int r1, dl-attn HD) head entries in one HEAD-wide store
                    th = tl.arange(0, NPF * BLOCK_N)
                    _dr_stp(lbase + th * 4, phr, (th < n).to(tl.int32))
                if WM == 7:  # segment-sequential one-atomic-pass: rank / prefix / place per segment (fewer live registers)
                    sl0 = _dr_seg_rank1(ph0, nv, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, vo, HD and NPF > 0 and not VA)
                    tl.debug_barrier()
                    _dr_seg_prefix(n, cbase, 0, 0, NB, HEAD, NL)
                    tl.debug_barrier()
                    _dr_seg_place(ph0, sl0, nv, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, vo)
                    if NSEG > 1:
                        sl1 = _dr_seg_rank1(ph1, nv, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, vo)
                elif WM == 6:
                    sl0 = _dr_seg_rank1(ph0, nv, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, vo, HD and NPF > 0 and not VA)
                    if NSEG > 1:
                        sl1 = _dr_seg_rank1(ph1, nv, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, vo)
                else:
                    if DG != 3:
                        _dr_seg_count(ph0, n, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, BH, NL, DG)
                        if NSEG > 1:
                            _dr_seg_count(ph1, n, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, BH, NL, DG)
                tl.debug_barrier()
                if TSON:
                    tl.store(ts_ptr + cid + 6, _s4_now(s))
                if WM != 7:
                    _dr_seg_prefix(n, cbase, 0, 0, NB, HEAD, NL)
                if NSEG > 1:
                    if VA:  # segment 1 starts after segment 0's valid entries (window offset vo)
                        _dr_seg_prefix2(cbase, 1, tl.minimum(SEG - vo, nv), NB, NL)
                    else:
                        _dr_seg_prefix(n, cbase, 1, SEG, NB, HEAD, NL)
                tl.debug_barrier()
            if WM == 6 or WM == 7:
                if WM == 6:
                    _dr_seg_place(ph0, sl0, nv, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, vo)
                if NSEG > 1:
                    _dr_seg_place(ph1, sl1, nv, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, vo)
            else:
                if DG == 3:  # diagnostic: loads + plain stores only
                    ti0 = tl.arange(0, SEG)
                    _dr_stp(lbase + ti0 * 4, ph0, (ti0 < n).to(tl.int32))
                    if NSEG > 1:
                        ti1 = SEG + tl.arange(0, SEG1)
                        _dr_stp(lbase + tl.minimum(ti1, CH - 1) * 4, ph1, (ti1 < n).to(tl.int32))
                else:
                    _dr_seg_scatter(ph0, n, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, WM, NL)
                    if NSEG > 1:
                        _dr_seg_scatter(ph1, n, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, WM, NL)
            tl.debug_barrier()
            if TSON:
                tl.store(ts_ptr + cid + 7, _s4_now(s))
            if DBG:
                for u in range(0, CH, 1024):
                    tu = u + tl.arange(0, 1024)
                    tl.store(dbg_ptr + (bp * S + s).to(tl.int64) * CH + tu, _dr_ld(lbase + tl.minimum(tu, CH - 1) * 4), mask=tu < CH)
            lbase = _dr_after(lbase)
        else:
            lbase = 0
        if not QF:
            q8, kx, vx, loc, kscale, vscale, qk_scale, gt2 = _dr_q(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, b, h0, s, qk_mul,
                                                                   HQ, HKV, G, S)
        r = tl.arange(0, R)
        hh = r // G
        c = tl.arange(0, 128)
        c64 = tl.arange(0, 64)
        d = tl.arange(0, 64)
        last = s == S - 1
        h2 = tl.arange(0, 2)
        cs0 = tl.zeros([1, 64], tl.float32)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]
        nn = tl.arange(0, BLOCK_N)
        lT = tl.zeros([R, BLOCK_N], tl.float32)
        acc_e = tl.zeros([R, 64], tl.float32)
        acc_o = tl.zeros([R, 64], tl.float32)
        qop = q8
        qks = qk_scale
        if TSON:
            tl.store(ts_ptr + cid + 1, _s4_now(s))
            if DG != 4:
                tl.store(ts_ptr + cid + 5, ((c1 - c0 + BLOCK_N - 1) // BLOCK_N).to(tl.int64))
        CHL: tl.constexpr = CH if (DG == 0 or DG == 4) else 0  # (diagnostics DG != 0 skip the loop: prologue stamps only)
        for t0 in range(0, CHL, BLOCK_N):  # trip count = CH / BLOCK_N (shape): masked, pipelined
            lT, acc_e, acc_o = _dr_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, n, h0, c, c64,
                                        qks, lT, acc_e, acc_o, lbase, HKV, LREF, HW, maxkv, c0, CH)
    l = tl.sum(lT, 1)
    if TSON:
        tl.store(ts_ptr + cid + 2, _s4_now(s))
    acc = tl.reshape(tl.join(acc_e, acc_o), (R, 128))
    if last:
        kn = _to_e4m3(_norm_rope_x(kx, kx, d, False, cs0, cs0) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = loc * kvrow + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 128))
        vf = tl.reshape(vn.to(tl.float32), (1, 128))
        pn = tl.exp2(tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale - LREF)
        l = l + pn
        acc = acc + pn[:, None] * vf
    o = tl.sum(tl.where(sel, tl.reshape(acc, (R, 2, 64)), 0.0), axis=1)
    m = tl.full([R], LREF, tl.float32)
    if AM:  # (NG == 1) fixed-reference partials add up: red.add (o, l) into the request's fp32 sums;
        # the last arriver reads + re-zeroes them and runs the epilogue (no partial slots, no S-slot merge)
        _atomic_combine2(o, l, m, amo_ptr, aml_ptr, cnt_ptr + bp * (NG + 1), bp, tl.arange(0, R), d, vscale,
                         gt2, out_ptr, b, h0, S, RPV, LREF, 1, HQ, HKV, G)
    else:
        _store_partial2(ws_o_ptr, ws_ml_ptr, bp * S + s, o, l, m, d, RPV)
        _rel_sync()
        gi = s // GSZ
        gfirst = gi * GSZ
        gcount = tl.minimum(S - gfirst, GSZ)
        if LF:
            arrived = tl.atomic_add(cnt_ptr + bp * (NG + 1) + gi, 1, sem="acquire", scope="gpu")
        else:
            arrived = tl.atomic_add(cnt_ptr + bp * (NG + 1) + gi, 1, sem="acq_rel", scope="gpu")
        if arrived == gcount - 1:
            if LF:
                tl.debug_barrier()
            else:
                _acq_sync()
            tl.store(cnt_ptr + bp * (NG + 1) + gi, 0)
            M, LS, A = _merge(ws_o_ptr, ws_ml_ptr, bp * S + gfirst, gcount, d, RPV, SB)
            if NG == 1:
                _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)
            else:
                _store_partial2(ws2_o_ptr, ws2_ml_ptr, bp * NG + gi, A, LS, M, d, RPV)
                _rel_sync()
                if LF:
                    arr2 = tl.atomic_add(cnt_ptr + bp * (NG + 1) + NG, 1, sem="acquire", scope="gpu")
                else:
                    arr2 = tl.atomic_add(cnt_ptr + bp * (NG + 1) + NG, 1, sem="acq_rel", scope="gpu")
                if arr2 == NG - 1:
                    if LF:
                        tl.debug_barrier()
                    else:
                        _acq_sync()
                    tl.store(cnt_ptr + bp * (NG + 1) + NG, 0)
                    M, LS, A = _merge(ws2_o_ptr, ws2_ml_ptr, bp * NG, NG, d, RPV, SB)
                    _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)
    if TSON:
        tl.store(ts_ptr + cid + 3, _s4_now(s))


_DR_WS = {}
_DR_CK = {}
_DR_AMW = {}


def _dr_am_ws(dev, rows):
    """(am) per-request fp32 (o, l) sums, zero; each request's last arriver re-zeroes its rows."""
    w = _DR_AMW.get((str(dev), rows))
    if w is None:
        w = (torch.zeros((rows * 64,), dtype=torch.float32, device=dev),
             torch.zeros((rows,), dtype=torch.float32, device=dev))
        _DR_AMW[(str(dev), rows)] = w
    return w


def _dr_plan(cfg, pt):
    if _DR_CFG is None or not _s4_owns(cfg) or cfg["page_size"] != 1 or _w3_cls(cfg) != "large":
        return None
    pl = _DR_CFG.get(cfg["batch"])
    if pl is None:
        return None
    fd = W3_FULL_DEC["large"]
    if S4_CPS and S4_CPS.get("large"):
        raise NotImplementedError  # trim: path outside the launch census
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    groups = cfg["batch"] * (hkv // 2)
    BN = fd["block_n"]
    max_kv = pt.shape[1]
    ctas = max(1, int(fd["cta_per_sm"] * _w3_num_sms(pt.device)))
    S = max(1, min(ctas // groups, triton.cdiv(max_kv, BN)))
    CH = triton.cdiv(triton.cdiv(max_kv, S), BN) * BN
    if S < 2 or groups < W3_COMBINE_MAX_GROUPS or pl["nseg"] > 2 or not pt.is_contiguous() \
            or CH + (3 if pl.get("va") else 0) > pl["seg"] + (pl["nseg"] - 1) * pl.get("seg1", pl["seg"]):
        return None
    EXTRA = (pl["nseg"] * 2 * pl["nb"] * pl.get("nl", 1) * 4 + CH * 4 + 127) // 128 * 128  # (IP: 2nd half unused)
    shift = max(0, 21 - (hkv * 64).bit_length() + 1)  # 2-MB stripes of the K / V pools
    shift = pl.get("shift", shift)  # (ablation: shift 0 = same sort machinery, buckets carry no locality)
    return pl, S, CH, EXTRA, shift


def _dr_kernel_fn(data, plan):
    pl, S, CH, EXTRA, SHIFT = plan
    cfg = data["config"]
    B = cfg["batch"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    groups = B * (hkv // 2)
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    assert qkv.is_contiguous() and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
    fd = W3_FULL_DEC["large"]
    BN = fd["block_n"]
    max_kv = pt.shape[1]
    GSZ = min(W3_GROUP, S)
    NG = triton.cdiv(S, GSZ)
    SB = max(1, min(W3_SB, triton.next_power_of_2(GSZ)))
    RPV = G
    key = ("dr", str(dev), B, hq, hkv, S, NG)
    ws = _DR_WS.get(key)
    if ws is None:  # once per shape; counters self-resetting
        ws = (torch.empty((groups * S * 2 * RPV * 64,), dtype=torch.float32, device=dev),
              torch.empty((groups * S * 2 * RPV * 2,), dtype=torch.float32, device=dev),
              torch.empty((groups * NG * 2 * RPV * 64,), dtype=torch.float32, device=dev),
              torch.empty((groups * NG * 2 * RPV * 2,), dtype=torch.float32, device=dev),
              torch.zeros((groups * (NG + 1),), dtype=torch.int32, device=dev))
        _DR_WS[key] = ws
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    HW = not _INTERP and dev.type == "cuda"
    AM = bool(pl.get("am", 0)) and HW and NG == 1
    amw = _dr_am_ws(dev, groups * 2 * RPV) if AM else (None, None)
    args = (qkv, data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws[0], ws[1], ws[2], ws[3], ws[4], data["v_cache"].view(torch.int16),
            pt.stride(0), qk_mul, max_kv)
    kw = dict(HQ=hq, HKV=hkv, G=G, S=S, BLOCK_N=BN, GSZ=GSZ, NG=NG, SB=SB, LREF=fd.get("lref", 16.0), HW=HW, CH=CH,
              LF=bool(S4_LF["large"]), NB=pl["nb"], SEG=pl["seg"], NSEG=pl["nseg"], SEG1=pl.get("seg1", pl["seg"]), SHIFT=SHIFT, EXTRA=EXTRA, NPF=pl.get("npf", 0), WM=int(pl.get("wm", 0)), TH=bool(pl.get("th", 0)), BH=bool(pl.get("bh", 0)), LF1=bool(pl.get("lf1", 0)), QF=bool(pl.get("qf", 0)), NL=int(pl.get("nl", 1)), HB=int(pl.get("hb", 0)), RL=bool(pl.get("rl", 0)), IP=bool(pl.get("ip", 0)), DG=int(pl.get("dg", 0)), VA=bool(pl.get("va", 0)), ptn=pt.numel(), SBND=bool(pl.get("sb", 0)), HD=bool(AI_FDX_HD.get(B, 0)) and not TH_GUARD_(pl),
              ts_ptr=_DR_TS[0], TSON=_DR_TS[0] is not None, dbg_ptr=_DR_DBG[0], DBG=_DR_DBG[0] is not None,
              num_warps=fd["warps"], num_stages=pl.get("st", fd["stages"]))
    kw.update(AM=AM, amo_ptr=amw[0], aml_ptr=amw[1])
    grid = (S, groups, 1)
    if not HW:
        _dr_fdx[grid[:2]](*args, **kw)
        return out
    ck = _dr_fdx.warmup(*args, grid=grid, **kw)
    ck._init_handles()
    shared = (int(ck.metadata.shared) + 127) // 128 * 128 + EXTRA
    okey = (id(ck), shared)
    if okey not in _DR_CK:  # sets MAX_DYNAMIC_SHARED_SIZE (as the seed's cluster launcher)
        triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(ck.function, shared, 1)
        _DR_CK[okey] = shared <= _DR_SMEM_CAP
    if not _DR_CK[okey]:
        raise NotImplementedError  # trim: path outside the launch census
    vals = []
    for i, nm in enumerate(_dr_fdx.arg_names):
        if i < len(args):
            vals.append(args[i])
        elif nm in kw:
            vals.append(kw[nm])
        else:
            raise NotImplementedError  # trim: path outside the launch census
    stream = torch.cuda.current_stream(dev).cuda_stream
    ck.run(grid[0], grid[1], grid[2], stream, ck.function, (kw["num_warps"], 1, shared), None, None, None, *vals)
    return out


_DR_OLD = kernel_fn


def kernel_fn(data):
    plan = _dr_plan(data["config"], data["page_table"])
    if plan is not None:
        return _dr_kernel_fn(data, plan)
    return _DR_OLD(data)
# ===================== end sp2-dramorder `_dr_` =====================

# (integ10 C7) dramorder dr2_c at fd32 ONLY (R2b uue vs C5a: fd32 -3.11 [-3.41,-2.94]; fd16 +3.26 -> fd16 stays on _s4_fdx)

# ================= sdpf (item5 sprint 2): sliding decode B16/B32 =================
# (sdpf pack) sd16 on the s8c PACK path: the 16 new-token-only splits run as 8 packed programs x 2 groups (NNU 2, as sd32)
# + 16 x 16 cached splits = 264 CTAs = exactly 2 per SM on a 132-SM H200 (seed grid [17, 16] = 272: 8 SMs carry a 3rd CTA).
# H200 R1 (integ10 hjl, paired vs 3 C3 anchors): packvred sd16 -0.47 us (vred alone sd16 +0.11, sd32 +0.01 -> not used here).
# (sdpf npf) H200 R1 timeline (diag, cold): the packed programs' 2nd unit starts at 5.5 us (sd16) / 7.6 us (sd32) and ends last (8.3 /
# 10.7 us vs cached splits p90 6.6 / 9.8): its loads queue behind the K/V gather -> _SDPF_NPF<B>: prefetch units 1..'s qkv rows to L2
# at program start.
_S8C_CFG["batches"] = (16, 32)
_S8C_CFG["pack"] = (16, 32)
_S8C_CFG["nnew_b"] = {16: 8}
_SDPF_NPF16 = 1
_SDPF_NPF32 = 0  # (integ10 C7) R2b: sd32 NPF +0.11..+0.13 -> off
_SDPF_NNEW16 = 16  # (integ10 C7: R2b pk_nnew16 sd16 -0.78 vs C5a) was 8; 8 packed programs x NNU 2 (16: NNU 1, 272 CTAs, new-token programs first)

@triton.jit
def _svpf_new_epi(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, inv_ptr,
                   qk_mul, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, RR: tl.constexpr,
                   FSIG: tl.constexpr):
    # Cached-only producer and new-token partial share the exact FP32 exponent reference 24.
    # P carries +8 (as C3); BF16/FP16 rounding is only at the P.V operand.
    bh = tl.program_id(0)
    rs = tl.program_id(1)
    R: tl.constexpr = G * L
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    LL: tl.constexpr = RR // G
    NB: tl.constexpr = 16
    b = bh // HKV
    h = bh % HKV
    r = rs * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    d2 = tl.arange(0, 32)
    tok = (b * L + r // G).to(tl.int64)
    qh = h * G + r % G
    qp = qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]
    qx = tl.load(qp).to(tl.float32)
    qs = tl.load(pos_ptr + b * L + rs * LL + tl.arange(0, LL))
    iv = tl.load(inv_ptr + d2)
    cq0, sq0 = _cos_sin(qs.to(tl.float32)[:, None] * iv[None, :])
    cq = tl.reshape(tl.broadcast_to(cq0[:, None, :], (LL, G, 32)), (RR, 32))
    sq = tl.reshape(tl.broadcast_to(sq0[:, None, :], (LL, G, 32)), (RR, 32))
    q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, RR))
    ci = tl.arange(0, NB)
    cv = ci < L
    ntok = (b * L + ci).to(tl.int64)
    kp = qkv_ptr + ntok[:, None] * ROW + (HQ + h) * 64 + d[None, :]
    kx = tl.load(kp, mask=cv[:, None], other=0.).to(tl.float32)
    vx = tl.load(kp + HKV * 64, mask=cv[:, None], other=0.).to(tl.float32)
    ns = tl.load(pos_ptr + ntok, mask=cv, other=0)
    nl = tl.load(loc_ptr + ntok, mask=cv, other=0).to(tl.int64)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    cn, sn = _cos_sin(ns.to(tl.float32)[:, None] * iv[None, :])
    kn = _to_e4m3(_w2_norm_rope(kx, cn, sn, NB) / ks)
    vn = _to_e4m3(vx / vs)
    dst = nl[:, None] * (HKV * 64) + h * 64 + d[None, :]
    tl.store(kc_ptr + dst, kn, mask=cv[:, None] & (rs == 0))
    tl.store(vc_ptr + dst, vn, mask=cv[:, None] & (rs == 0))
    raw = tl.dot(q8, tl.trans(kn))
    score = tl.where(cv[None, :] & (ci[None, :] <= (r // G)[:, None]), raw * (qk_mul * ks), float('-inf'))
    mn = tl.max(score, 1)
    pn = tl.exp2(score - (mn[:, None] - 8.))
    fn = tl.exp2(mn - 24.)
    ln = tl.sum(pn, 1) * fn
    an = tl.dot(pn.to(tl.float16), vn.to(tl.float16)) * fn[:, None]
    gt = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ + 2 * HKV) * 64 + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    _spc_wait()
    rc = bh.to(tl.int64) * R + r
    A = tl.load(wa_ptr + rc[:, None] * 64 + d[None, :], cache_modifier='.cg') + an
    LS = tl.load(wl_ptr + rc, cache_modifier='.cg') + ln
    tl.debug_barrier()
    tl.store(wa_ptr + rc[:, None] * 64 + d[None, :], tl.zeros([RR, 64], tl.float32))
    tl.store(wl_ptr + rc, tl.zeros([RR], tl.float32))
    ob = out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :]
    _w2_epi(A, LS, vs, gt, ob, FSIG)


_SVPF_CFG = {32: {'tn': 64, 'nt': 4, 'newsep': 0, 'warps': 4, 'maxnreg': 128, 'fixed': True, 'new_epi': True, 'l73': 1, 'l73v': 0, 'pf': 0}}

_L8_CFG["epi_rr_by_batch"] = {b: 8 for b in range(12, 21)}

_SDPF_NNEW16 = 16
_SDPF_NPF32 = 0
_SDPF_NPF16 = 0


# ================= sdpf (item5 sprint 2): sliding decode — NEW TOKEN IN THE PDL EPILOGUE (`_sdpf_epint`) =================
# H200 R1/R2 (integ10 hjl / ksm-uue): the new-token-only work is a straggler on the sliding-decode critical path (diag: the packed
# programs' 2nd unit ends last; sd16 NNU 1 = -0.78 us vs NNU 2 -0.39). Here the primary grid has ONLY the S cached splits per
# (b, pair) (sd16 16 x 16 = 256, sd32 16 x 32 = 512 CTAs: one uniform wave), and the new token is computed by the PDL-chained
# epilogue kernel BEFORE its griddepcontrol.wait (overlapped with the primary grid): q rmsnorm/RoPE/E4M3 of its rows, new k/v
# rmsnorm/RoPE/E4M3 (single-writer cache store per (b, head): row r % G == 0), score s = q8 . k8 * qk_scale (fp32), and its fp32
# partial f = 2^min(s - MREF, 100) (fixed reference MREF as the splits; x 2^8 when the splits carry the L73 2^8 factor) added to
# the (acc, l) slots after the wait. The new slot loc = pt[b, seq] is never read by the splits (window [lo, seq)). Same fp32 math.
@triton.jit
def _sdpf_epint(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, inv_ptr, qk_mul,
                HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, R: tl.constexpr, RR: tl.constexpr,
                MREF: tl.constexpr, NTW: tl.constexpr):
    grp = tl.program_id(0)
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    KVROW: tl.constexpr = HKV * 64
    NPAIR: tl.constexpr = HKV // 2
    r = tl.program_id(1) * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    b = grp // NPAIR
    hd = 2 * (grp % NPAIR) + r // G          # kv head of each row
    qh = 2 * (grp % NPAIR) * G + r           # q head of each row
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    gt = tl.load(rowb + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :])
    qx = tl.load(rowb + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    kp = rowb + HQ * 64 + hd[:, None] * 64 + d[None, :]
    kx = tl.load(kp).to(tl.float32)
    vx = tl.load(kp + HKV * 64).to(tl.float32)
    pos = tl.load(pos_ptr + b)
    loc = tl.load(loc_ptr + b).to(tl.int64)
    kscale = tl.load(ks_ptr)
    vscale = tl.load(vs_ptr)
    cs, sn = _cos_sin(pos.to(tl.float32) * tl.load(inv_ptr + tl.arange(0, 32)))
    csr = tl.broadcast_to(cs[None, :], (RR, 32))
    snr = tl.broadcast_to(sn[None, :], (RR, 32))
    q8 = _to_e4m3(_w2_norm_rope(qx, csr, snr, RR))
    kn = _to_e4m3(_w2_norm_rope(kx, csr, snr, RR) / kscale)
    vn = _to_e4m3(vx / vscale)
    one = (r % G) == 0                      # single writer per (b, head)
    dst = loc * KVROW + hd[:, None] * 64 + d[None, :]
    tl.store(kc_ptr + dst, kn, mask=one[:, None])
    tl.store(vc_ptr + dst, vn, mask=one[:, None])
    sc = tl.sum(q8.to(tl.float32) * kn.to(tl.float32), axis=1) * (qk_mul * kscale)
    f = tl.exp2(tl.minimum(sc - MREF, 100.0)) * NTW
    ap = wa_ptr + (grp.to(tl.int64) * R + r)[:, None] * 64 + d[None, :]
    lp = wl_ptr + grp.to(tl.int64) * R + r
    ob = out_ptr + b.to(tl.int64) * (HQ * 64) + qh[:, None] * 64 + d[None, :]
    _spc_wait()
    A = tl.load(ap, cache_modifier=".cg") + vn.to(tl.float32) * f[:, None]
    LS = tl.load(lp, cache_modifier=".cg") + f
    tl.debug_barrier()  # every thread's reads done before any reset
    tl.store(ap, tl.zeros([RR, 64], tl.float32))
    tl.store(lp, tl.zeros([RR], tl.float32))
    _w2_epi(A, LS, vscale, gt, ob, False)


_SDPF_ENT_B = (16, 32)  # TP8 sliding-decode batches with the new token in the PDL epilogue
_SDPF_ENT_OLD = kernel_fn


def kernel_fn(data):
    cfg = data["config"]
    B = cfg["batch"]
    if not (B in _SDPF_ENT_B and cfg["q_len"] == 1 and cfg["window"] > 0 and _s2_owns(cfg) and _SPC_PDL):
        return _SDPF_ENT_OLD(data)
    plan = dict(_s2_auto("sd", data), newsep=1)
    grid, args, kw, out = _s2_sd_args(data, plan)
    S = kw["S"]
    ngrp = grid[1]
    L73D = kw["L73D"]
    if kw["NCP"] != 1 or kw["BRED"] != 0 or kw["GLATE"] or S < 2 or L73D not in (0, 1) or (not _INTERP_MODE and S * ngrp > 4 * _w2_sms(data["qkv"].device)):
        return _SDPF_ENT_OLD(data)
    kw = dict(kw, QF2=int(_S8C_CFG["qf2"].get(B, 0)), LSTR=args[11].numel() // ngrp, LOFF=0)
    if not kw["LSTR"] == 2 * kw["G"]:
        return _SDPF_ENT_OLD(data)
    if not _INTERP_MODE:
        kw["maxnreg"] = 128
    _s8c_sd_attn[(S, ngrp)](*args, **kw, PDLC=True)  # cached splits only (NEWSEP 1 semantics, no s == S program)
    R = 2 * kw["G"]
    RR = _spc_rr(R)
    _sdpf_epint[(ngrp, R // RR)](data["qkv"], data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
                                 data["v_scale"], out, args[10], args[11], args[15], args[14],
                                 HQ=kw["HQ"], HKV=kw["HKV"], G=kw["G"], R=R, RR=RR, MREF=24.0, NTW=256.0 if L73D == 1 else 1.0,
                                 num_warps=_SPC_WARPS, num_stages=1, **({} if _INTERP_MODE else dict(launch_pdl=True)))
    return out

_L8_CFG['qh'] = True  # (sp4-fvmemgap) fv16/fv32 `_l8__ver`: q norm/E4M3 after the first K/V tiles are issued (same values)
_L8_CFG['ds'] = True  # (sp4-fvmemgap DS) fv16/fv32 partial slots stored straight from the wgmma accumulator layout (same FP32 values)


# ================= sdgx (item5 sprint 4): sliding decode with CHAINED tiles (sd16 / sd32) =================
# H200/B200 ablation (sdgx R1): C13's sd16/sd32 cost = gather + MATH (B200 +2.2 / +4.2 us, linear in CTAs/SM = SM-throughput bound)
# + tail. Every CTA issues its whole 32-KB chunk at t = 0, so under the fair-share drain every tile lands at the END of the drain and
# all math runs after it. Here each 128-key chunk is two 64-key tiles (TN 64, NT 2, same grid, same split count) and tile 2's
# requests leave only after tile 1's bytes landed in the issuing thread (opaque data dependence): tile 1 lands mid-drain and its
# math overlaps tile 2's DRAM time. Same strict math as C13 (fp32 scores / exp / row sums of unrounded P, fp16 P only as the P.V
# operand, fp32 red.add partials, PDL new-token epilogue `_sdpf_epint` unchanged).
@triton.jit
def _sdgx_dep(x):
    return tl.inline_asm_elementwise("and.b32 $0, $1, 0;", "=r,r", [x.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _sdgx_body(s, bp, qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
                wa_ptr, wl_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr,
                HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
                S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr, MREF: tl.constexpr,
                GLATE: tl.constexpr = False, FREF: tl.constexpr = False, QF: tl.constexpr = False,
                CPAD: tl.constexpr = 1, BRED: tl.constexpr = 0, NCP: tl.constexpr = 1, VRED: tl.constexpr = False,
                LF: tl.constexpr = False, L73D: tl.constexpr = 0,
                LSTR: tl.constexpr = 16, LOFF: tl.constexpr = 0, QF2: tl.constexpr = False, NEWONLY: tl.constexpr = False,
                PDLC: tl.constexpr = False, CHN: tl.constexpr = 0, QPRE: tl.constexpr = 0, KRT: tl.constexpr = 0, koff=0, clen=0):
    NS: tl.constexpr = S + NEWSEP
    NPAIR: tl.constexpr = HKV // 2
    R: tl.constexpr = 2 * G
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    KVROW: tl.constexpr = HKV * 64
    CH: tl.constexpr = TN * NT
    b = bp // NPAIR
    h0 = 2 * (bp % NPAIR)
    d = tl.arange(0, 64)
    c = tl.arange(0, 128)
    r = tl.arange(0, R)
    hh = r // G
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    if QF:  # (r6c) seq-independent loads (q rows, position, scales, gate, RoPE table) before the seq load + barrier
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
        gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
        if not GLATE:
            gt = tl.load(gp)
        ivd = tl.load(inv_ptr + tl.arange(0, 32))
        tl.debug_barrier()
    # ---- dependent chain first: seq -> page table -> first K/V tile ----
    if NEWONLY:
        seq = pt_stride * 0
    else:
        seq = tl.load(seq_ptr + b)
    if QF2:  # (s8c) every seq-independent load leaves right AFTER the seq load, in its shadow (no barrier; the bf16 q/gate
        # registers are only consumed after the K/V loads are issued, so nothing waits on them before the page-table load)
        qraw = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :])
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
        gt = tl.load(rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :])
        ivd = tl.load(inv_ptr + tl.arange(0, 32))
        if QF2 == 2:  # scheduling fence: keeps the loads above in the seq shadow (ptxas otherwise sinks them below the pt load)
            tl.debug_barrier()
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    if NEWSEP:
        is_new = s == S
    else:
        is_new = s == S - 1
    if KRT:  # (sdfair) runtime key range of this program: keys [lo + koff, lo + koff + clen) (clen <= CH), C15's tile code
        c0 = tl.minimum(lo + koff, seq)
        c1 = tl.minimum(c0 + clen, seq)
    else:
        c0 = tl.minimum(lo + s * CH, seq)
        c1 = tl.minimum(c0 + CH, seq)
    nn = tl.arange(0, TN)
    t = c0 + nn
    tm = t < c1
    if PAGE == 1:
        phys = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
    else:
        phys = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tm, other=0).to(tl.int64) * PAGE + t % PAGE
    if QPRE:  # (sdgx) q prologue in the page-table trip's shadow (q rows left with the seq load, QF2), so it is off the path
        # after the K/V bytes land (Triton stages K / V for the dots right after their loads, which waits for the bytes)
        tl.static_assert(QF2 > 0, "QPRE needs the QF2 early q loads")
        cs, sn = _cos_sin(pos.to(tl.float32) * ivd)  # [32]
        qn = _w2_norm_rope(qraw.to(tl.float32), tl.broadcast_to(cs[None, :], (R, 32)), tl.broadcast_to(sn[None, :], (R, 32)), R)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]  # [R, 2, 1]
        q8 = _to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
        qT = tl.trans(q8)
        if QPRE == 2:
            tl.debug_barrier()  # keep the prologue ahead of the K/V requests' address math
    kvo = phys[:, None] * KVROW + h0 * 64 + c[None, :]
    k_c = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
    v_c = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
    if NT > 1:
        t2 = t + TN
        tm2 = t2 < c1
        if PAGE == 1:
            phys_n = tl.load(pt_ptr + b * pt_stride + t2, mask=tm2, other=0).to(tl.int64)
        else:
            phys_n = tl.load(pt_ptr + b * pt_stride + t2 // PAGE, mask=tm2, other=0).to(tl.int64) * PAGE + t2 % PAGE
    # ---- independent loads ----
    if QF2:
        qx = qraw.to(tl.float32)
    elif not QF:
        qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
        pos = tl.load(pos_ptr + b)
        kscale = tl.load(ks_ptr)
        vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    gp = rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
    if GLATE:
        if is_new:
            _w2_l2_prefetch(rowb + (HQ * 64 + 2 * HKV * 64) + (h0 * G + r) * 64)
    elif not QF and not QF2:
        gt = tl.load(gp)
    # ---- q prologue: rmsnorm + RoPE (one position) -> block-diagonal [R, 128] E4M3 ----
    d2 = tl.arange(0, 32)
    if not QPRE:
        if QF or QF2:
            cs, sn = _cos_sin(pos.to(tl.float32) * ivd)  # [32]
        else:
            cs, sn = _cos_sin(pos.to(tl.float32) * tl.load(inv_ptr + d2))  # [32]
        csr = tl.broadcast_to(cs[None, :], (R, 32))
        snr = tl.broadcast_to(sn[None, :], (R, 32))
        qn = _w2_norm_rope(qx, csr, snr, R)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]  # [R, 2, 1]
        q8 = _to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
        qT = tl.trans(q8)
    m = tl.full([R], -1e30, tl.float32)
    l = tl.zeros([R], tl.float32)
    accT = tl.zeros([128, R], tl.float32)
    # ---- new token: both heads' k/v, norm/RoPE/E4M3, single-writer store, attend from registers ----
    if is_new:
        h2 = tl.arange(0, 2)
        kp = rowb + HQ * 64 + h0 * 64 + h2[:, None] * 64 + d[None, :]
        kx = tl.load(kp).to(tl.float32)
        vx = tl.load(kp + HKV * 64).to(tl.float32)
        loc = tl.load(loc_ptr + b).to(tl.int64)
        kn = _to_e4m3(_w2_norm_rope(kx, tl.broadcast_to(cs[None, :], (2, 32)), tl.broadcast_to(sn[None, :], (2, 32)), 2) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = loc * KVROW + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 128))
        sc = tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale
        if FREF:  # (r1c) fixed reference 0 (QK-norm bounds |score| <= ~73 in log2 units)
            pn = tl.exp2(sc)
            l = pn
            accT = tl.reshape(vn.to(tl.float32), (128, 1)) * pn[None, :]
        elif L73D > 0:  # (l73) every P carries the common factor 2^8 (P = 2^(s - m + 8)): the new key's P is 256 (L73D 2: V * 2^-8)
            m = sc
            l = tl.full([R], 256.0, tl.float32)
            accT = tl.reshape(vn.to(tl.float32) * (1.0 if L73D == 2 else 256.0), (128, 1)) + tl.zeros([128, R], tl.float32)
        else:
            m = sc
            l = tl.full([R], 1.0, tl.float32)
            accT = tl.reshape(vn.to(tl.float32), (128, 1)) + tl.zeros([128, R], tl.float32)
    # ---- cached keys ----
    if c0 < c1:
        for it in tl.static_range(NT):
            k = k_c
            v = v_c
            tcur = c0 + it * TN + nn
            if it + 1 < NT:
                tmn = (tcur + TN) < c1
                if CHN:  # (sdgx) the next tile's K/V requests leave only when the current tile's K row bytes have landed
                    # (opaque zero from a per-row max of the loaded bytes, added to the row id: 16-B vector loads kept):
                    # arrivals spread over the drain, the current tile's math overlaps the next tile's DRAM time instead of
                    # every tile landing at the end of one all-at-once drain
                    kvo = (phys_n + _sdgx_dep(tl.max(k.to(tl.uint8, bitcast=True), axis=1)).to(tl.int64))[:, None] * KVROW + h0 * 64 + c[None, :]
                else:
                    kvo = phys_n[:, None] * KVROW + h0 * 64 + c[None, :]
                k_c = tl.load(kc_ptr + kvo, mask=tmn[:, None], other=0.0)
                v_c = tl.load(vc_ptr + kvo, mask=tmn[:, None], other=0.0)
                if it + 2 < NT:
                    t3 = tcur + 2 * TN
                    tm3 = t3 < c1
                    if PAGE == 1:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3, mask=tm3, other=0).to(tl.int64)
                    else:
                        phys_n = tl.load(pt_ptr + b * pt_stride + t3 // PAGE, mask=tm3, other=0).to(tl.int64) * PAGE + t3 % PAGE
            if L73D > 0:  # (l73) fp32 scores; scale folded into the exp FFMA; mask only on a partial chunk
                raw = tl.dot(k, qT)  # [TN, R] fp32
                if c0 + (it + 1) * TN > c1:
                    raw = tl.where((tcur < c1)[:, None], raw, float("-inf"))
                m_new = tl.maximum(m, tl.max(raw, 0) * qk_scale)
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(raw * qk_scale - (m_new - 8.0)[None, :])  # fp32 P in [0, 256]
                l = l * alpha + tl.sum(p, 0)  # fp32 row sums of the unrounded P
                if L73D == 2:  # fp16 P . (V * 2^-8 by ALU bit moves; 2^8 folded into vscale)
                    accT = accT * alpha[None, :] + tl.dot(tl.trans(_l73_v16(v, 2)), p.to(tl.float16))
                elif L73D == 3:  # E4M3 P (as FA3's FP8 P.V; P <= 256 < 448) . E4M3 V: no V conversion
                    accT = accT * alpha[None, :] + tl.dot(tl.trans(v), _to_e4m3(p))
                else:
                    accT = accT * alpha[None, :] + tl.dot(tl.trans(v.to(tl.float16)), p.to(tl.float16))
                m = m_new
            elif FREF:
                sT = tl.dot(k, qT) * qk_scale  # [TN, R]
                p = tl.where((tcur < c1)[:, None], tl.exp2(sT), 0.0)
                l = l + tl.sum(p, 0)
                accT = accT + _r1_pv(tl.trans(v), p)
            else:
                sT = tl.dot(k, qT) * qk_scale  # [TN, R]
                sT = tl.where((tcur < c1)[:, None], sT, float("-inf"))
                m_new = tl.maximum(m, tl.max(sT, 0))
                alpha = tl.exp2(m - m_new)
                p = tl.exp2(sT - m_new[None, :])
                l = l * alpha + tl.sum(p, 0)
                accT = accT * alpha[None, :] + tl.dot(tl.trans(v.to(tl.float16)), p.to(tl.float16))
                m = m_new
    if L73D == 2:
        vscale = vscale * 256.0  # V entered P.V as V * 2^-8 (exact)
    acc = tl.trans(accT)  # [R, 128]: each row keeps its own head's half
    o = tl.sum(tl.where(sel, tl.reshape(acc, (R, 2, 64)), 0.0), axis=1)  # [R, 64]
    ob = out_ptr + b.to(tl.int64) * (HQ * 64) + (h0 * G + r)[:, None] * 64 + d[None, :]
    if NS == 1:
        if GLATE:
            gt = tl.load(gp)
        _w2_epi(o, l, vscale, gt, ob)
    else:
        rr = bp.to(tl.int64) * R + r
        if FREF:
            f = tl.full([R], 1.0, tl.float32)
        else:
            f = tl.exp2(tl.minimum(m - MREF, 100.0))
        # (s2) NCP accumulator copies (split s -> copy s % NCP), BRED bf16 accumulator, CPAD counter stride
        rw = (bp.to(tl.int64) * NCP + s % NCP) * R + r
        r0 = bp.to(tl.int64) * NCP * R + r
        wab = wa_ptr.to(tl.pointer_type(tl.bfloat16))
        tl.static_assert(BRED == 0, "strict: fp32 partials only")  # (s8c) the seed's bf16 accumulator branches removed
        if VRED:
            _w2_red4(wa_ptr, rw, o * f[:, None], R)
        else:
            tl.atomic_add(wa_ptr + rw[:, None] * 64 + d[None, :], o * f[:, None], sem="relaxed", scope="gpu")
        rwl = (bp.to(tl.int64) * NCP + s % NCP) * LSTR + LOFF + r  # (s8c) l slots: LSTR-float stride per (b, pair)
        tl.atomic_add(wl_ptr + rwl, l * f, sem="relaxed", scope="gpu")  # Triton masks the replicated l lanes
        if not PDLC:
            _rel_sync()
            if LF:  # (s2) lean fences: release = every thread's fence + CTA barrier (threadFenceReduction pattern), so the
                # counter atomic itself is acquire-only (no 2nd MEMBAR before it) and the last arriver's loads follow it through
                # the CTA barrier (no 3rd MEMBAR); the .cg loads read L2
                arrived = tl.atomic_add(cnt_ptr + bp * CPAD, 1, sem="acquire", scope="gpu")
            else:
                arrived = tl.atomic_add(cnt_ptr + bp * CPAD, 1, sem="acq_rel", scope="gpu")
            if arrived == NS - 1:
                if LF:
                    tl.debug_barrier()
                else:
                    _acq_sync()
                if BRED:
                    A = tl.load(wab + r0[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                else:
                    A = tl.load(wa_ptr + r0[:, None] * 64 + d[None, :], cache_modifier=".cg")
                r0l = bp.to(tl.int64) * NCP * LSTR + LOFF + r
                LS = tl.load(wl_ptr + r0l, cache_modifier=".cg")
                for cc in tl.static_range(1, NCP):
                    if BRED:
                        A += tl.load(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg").to(tl.float32)
                    else:
                        A += tl.load(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], cache_modifier=".cg")
                    LS += tl.load(wl_ptr + r0l + cc * LSTR, cache_modifier=".cg")
                if GLATE:
                    gt = tl.load(gp)
                tl.debug_barrier()  # all reads done before any reset (LS replicated across threads)
                for cc in tl.static_range(NCP):
                    if BRED:
                        tl.store(wab + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.bfloat16))
                    else:
                        tl.store(wa_ptr + (r0 + cc * R)[:, None] * 64 + d[None, :], tl.zeros([R, 64], tl.float32))
                    tl.store(wl_ptr + r0l + cc * LSTR, tl.zeros([R], tl.float32))
                tl.store(cnt_ptr + bp * CPAD, 0)
                _w2_epi(A, LS, vscale, gt, ob)




@triton.jit
def _sdgx_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
               wa_ptr, wl_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr,
               HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
               S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr, MREF: tl.constexpr,
               GLATE: tl.constexpr = False, FREF: tl.constexpr = False, QF: tl.constexpr = False,
               CPAD: tl.constexpr = 1, BRED: tl.constexpr = 0, NCP: tl.constexpr = 1, VRED: tl.constexpr = False,
               LF: tl.constexpr = False, L73D: tl.constexpr = 0,
               LSTR: tl.constexpr = 16, LOFF: tl.constexpr = 0, QF2: tl.constexpr = False, PDLC: tl.constexpr = False,
               CHN: tl.constexpr = 0, QPRE: tl.constexpr = 0):
    if PDLC:
        _spc_trigger()
    _sdgx_body(tl.program_id(0), tl.program_id(1), qkv_ptr=qkv_ptr, pos_ptr=pos_ptr, loc_ptr=loc_ptr, seq_ptr=seq_ptr, pt_ptr=pt_ptr, kc_ptr=kc_ptr, vc_ptr=vc_ptr, ks_ptr=ks_ptr, vs_ptr=vs_ptr, out_ptr=out_ptr, wa_ptr=wa_ptr, wl_ptr=wl_ptr, cnt_ptr=cnt_ptr, pt_stride=pt_stride, qk_mul=qk_mul, inv_ptr=inv_ptr, HQ=HQ, HKV=HKV, G=G, PAGE=PAGE, WINDOW=WINDOW, S=S, NEWSEP=NEWSEP, TN=TN, NT=NT, MREF=MREF, GLATE=GLATE, FREF=FREF, QF=QF, CPAD=CPAD, BRED=BRED, NCP=NCP, VRED=VRED, LF=LF, L73D=L73D, LSTR=LSTR, LOFF=LOFF, QF2=QF2, PDLC=PDLC, CHN=CHN, QPRE=QPRE)


_SDGX_CFG = {16: dict(tn=128, nt=1, chn=0, qpre=1, qf2=2), 32: dict(tn=128, nt=1, chn=0, qpre=1, qf2=2)}  # per-batch plan override (tn x nt = C13's 128-key chunk)
_SDGX_OLD = kernel_fn


def kernel_fn(data):
    cfg = data["config"]
    B = cfg["batch"]
    if not (B in _SDGX_CFG and cfg["q_len"] == 1 and cfg["window"] > 0 and _s2_owns(cfg) and _SPC_PDL):
        return _SDGX_OLD(data)
    gc = _SDGX_CFG[B]
    plan = dict(_s2_auto("sd", data), newsep=1)
    if plan["tn"] * plan["nt"] != gc["tn"] * gc["nt"]:
        return _SDGX_OLD(data)
    plan = dict(plan, tn=gc["tn"], nt=gc["nt"])
    grid, args, kw, out = _s2_sd_args(data, plan)
    S = kw["S"]
    ngrp = grid[1]
    L73D = kw["L73D"]
    if kw["NCP"] != 1 or kw["BRED"] != 0 or kw["GLATE"] or S < 2 or L73D not in (0, 1) or (not _INTERP_MODE and S * ngrp > 4 * _w2_sms(data["qkv"].device)):
        return _SDGX_OLD(data)
    kw = dict(kw, QF2=int(gc.get("qf2", _S8C_CFG["qf2"].get(B, 0))), LSTR=args[11].numel() // ngrp, LOFF=0)
    if not kw["LSTR"] == 2 * kw["G"]:
        return _SDGX_OLD(data)
    if not _INTERP_MODE:
        kw["maxnreg"] = 128
    _sdgx_attn[(S, ngrp)](*args, **kw, PDLC=True, CHN=int(gc["chn"]), QPRE=int(gc.get("qpre", 0)))
    R = 2 * kw["G"]
    RR = _spc_rr(R)
    _sdpf_epint[(ngrp, R // RR)](data["qkv"], data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
                                 data["v_scale"], out, args[10], args[11], args[15], args[14],
                                 HQ=kw["HQ"], HKV=kw["HKV"], G=kw["G"], R=R, RR=RR, MREF=24.0, NTW=256.0 if L73D == 1 else 1.0,
                                 num_warps=_SPC_WARPS, num_stages=1, **({} if _INTERP_MODE else dict(launch_pdl=True)))
    return out


# ================= sdfair (item5 sprint 5): BALANCED sliding decode sd16 / sd32 =================
# H200 sltrace (C13 sd32, 512 x 128-key CTAs, one wave of 4/SM): per-CTA QK done 4.1..13.5 us. Inside an SM the CTAs finish in
# residency order (rank 0..3 mean 7.8 / 8.5 / 9.3 / 10.1 us: the SM drains its 4 CTAs' loads ~FIFO); across SMs the per-SM last
# CTA ranges 7.7..13.5 (p50 10-11) and is NOT structural (SM-mean corr rep0/rep1 0.2-0.28, random rows -> random channel luck).
# The kernel ends with the unluckiest SM while the luckiest idle 3-5 us. Fix = let the hardware block scheduler steal work:
# more, smaller programs than resident slots, LARGEST FIRST (LPT): programs [0, NB*groups) are 128-key chunks (C15's tile),
# programs [NB*groups, ..) are TNS-key chunks of the window's tail range (keys NB*128..) that land on whichever SM frees a slot
# first (same 128-key tile code with the key range cut to TNS: masked loads move only the chunk's rows). Same strict math per chunk as C15 (_sdgx_body unchanged except a runtime key range under KRT; fp32 scores / exp / row sums of unrounded
# P, fp16 P only as the P.V operand), fp32 partials into C15's zeroed red.add workspace with the fixed reference MREF (additive in
# any order), C15's PDL new-token epilogue `_sdpf_epint` (griddepcontrol.wait before reading). No atomics added, no spin-waits.
# NB = 0: every chunk CL keys in a TNS-key tile (sdfair R2). H200 R1 (integ12 fcq): CL = TNS = 64 at sd16 (512 CTAs, ~4/SM instead of
# 2/SM x 128 keys) -0.41 [-0.45,-0.36] us; at sd32 (1024 CTAs, 6/SM -> 232 programs run as a 2nd wave) +0.28: the stolen programs pay the full
# seq -> ids -> K/V chain (trace: per-SM last-CTA spread compressed 8.2..11.4 -> 9.0..11.0 us but the mean rose). LPT 128+64 mixes: negative.
@triton.jit
def _sdfr_attn(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr,
               wa_ptr, wl_ptr, cnt_ptr, pt_stride, qk_mul, inv_ptr,
               HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
               S: tl.constexpr, NEWSEP: tl.constexpr, TN: tl.constexpr, NT: tl.constexpr, MREF: tl.constexpr,
               GLATE: tl.constexpr = False, FREF: tl.constexpr = False, QF: tl.constexpr = False,
               CPAD: tl.constexpr = 1, BRED: tl.constexpr = 0, NCP: tl.constexpr = 1, VRED: tl.constexpr = False,
               LF: tl.constexpr = False, L73D: tl.constexpr = 0,
               LSTR: tl.constexpr = 16, LOFF: tl.constexpr = 0, QF2: tl.constexpr = False, PDLC: tl.constexpr = False,
               CHN: tl.constexpr = 0, QPRE: tl.constexpr = 0, NB: tl.constexpr = 0, NSM: tl.constexpr = 1, TNS: tl.constexpr = 64,
               NGRP: tl.constexpr = 1, CL: tl.constexpr = 64):
    if PDLC:
        _spc_trigger()
    pid = tl.program_id(0)
    if NB > 0:  # LPT: one code path (C15's 128-key tile); a small chunk is the tile with its key range cut to TNS (masked loads)
        CHB: tl.constexpr = TN * NT
        big = pid < NB * NGRP
        q_ = pid - NB * NGRP
        bp = tl.where(big, pid // NB, q_ // NSM)
        koff = tl.where(big, (pid % NB) * CHB, NB * CHB + (q_ % NSM) * TNS)
        clen = tl.where(big, CHB, TNS)
        _sdgx_body(0, bp, qkv_ptr=qkv_ptr, pos_ptr=pos_ptr, loc_ptr=loc_ptr, seq_ptr=seq_ptr, pt_ptr=pt_ptr, kc_ptr=kc_ptr, vc_ptr=vc_ptr, ks_ptr=ks_ptr, vs_ptr=vs_ptr, out_ptr=out_ptr, wa_ptr=wa_ptr, wl_ptr=wl_ptr, cnt_ptr=cnt_ptr, pt_stride=pt_stride, qk_mul=qk_mul, inv_ptr=inv_ptr, HQ=HQ, HKV=HKV, G=G, PAGE=PAGE, WINDOW=WINDOW, S=NB, NEWSEP=NEWSEP, TN=TN, NT=NT, MREF=MREF, GLATE=GLATE, FREF=FREF, QF=QF, CPAD=CPAD, BRED=BRED, NCP=NCP, VRED=VRED, LF=LF, L73D=L73D, LSTR=LSTR, LOFF=LOFF, QF2=QF2, PDLC=PDLC, CHN=CHN, QPRE=QPRE, KRT=1, koff=koff, clen=clen)
    elif CL < TNS:  # every chunk CL keys inside the TNS-key tile (key range cut to CL: masked loads move only CL rows)
        _sdgx_body(0, pid // NSM, qkv_ptr=qkv_ptr, pos_ptr=pos_ptr, loc_ptr=loc_ptr, seq_ptr=seq_ptr, pt_ptr=pt_ptr, kc_ptr=kc_ptr, vc_ptr=vc_ptr, ks_ptr=ks_ptr, vs_ptr=vs_ptr, out_ptr=out_ptr, wa_ptr=wa_ptr, wl_ptr=wl_ptr, cnt_ptr=cnt_ptr, pt_stride=pt_stride, qk_mul=qk_mul, inv_ptr=inv_ptr, HQ=HQ, HKV=HKV, G=G, PAGE=PAGE, WINDOW=WINDOW, S=NSM, NEWSEP=NEWSEP, TN=TNS, NT=1, MREF=MREF, GLATE=GLATE, FREF=FREF, QF=QF, CPAD=CPAD, BRED=BRED, NCP=NCP, VRED=VRED, LF=LF, L73D=L73D, LSTR=LSTR, LOFF=LOFF, QF2=QF2, PDLC=PDLC, CHN=CHN, QPRE=QPRE, KRT=1, koff=(pid % NSM) * CL, clen=CL)
    else:  # every chunk TNS keys (TNS-key tile)
        _sdgx_body(pid % NSM, pid // NSM, qkv_ptr=qkv_ptr, pos_ptr=pos_ptr, loc_ptr=loc_ptr, seq_ptr=seq_ptr, pt_ptr=pt_ptr, kc_ptr=kc_ptr, vc_ptr=vc_ptr, ks_ptr=ks_ptr, vs_ptr=vs_ptr, out_ptr=out_ptr, wa_ptr=wa_ptr, wl_ptr=wl_ptr, cnt_ptr=cnt_ptr, pt_stride=pt_stride, qk_mul=qk_mul, inv_ptr=inv_ptr, HQ=HQ, HKV=HKV, G=G, PAGE=PAGE, WINDOW=WINDOW, S=NSM, NEWSEP=NEWSEP, TN=TNS, NT=1, MREF=MREF, GLATE=GLATE, FREF=FREF, QF=QF, CPAD=CPAD, BRED=BRED, NCP=NCP, VRED=VRED, LF=LF, L73D=L73D, LSTR=LSTR, LOFF=LOFF, QF2=QF2, PDLC=PDLC, CHN=CHN, QPRE=QPRE)

_SDFR_CFG = {16: (0, 64, 128, 64), 32: (0, 64, 64, 64)}  # (integ12) sd16 = s16 (C17 unit), sd32 = w1 (H200 s6a wnm sd32 -0.54)  # batch -> (NB 128-key chunks per group, TNS tile keys of the other chunks, maxnreg, CL keys per chunk (NB = 0)); shape/config only
_SDFR_OLD = kernel_fn


def kernel_fn(data):
    cfg = data["config"]
    B = cfg["batch"]
    if not (B in _SDFR_CFG and B in _SDGX_CFG and cfg["q_len"] == 1 and cfg["window"] > 0 and _s2_owns(cfg) and _SPC_PDL):
        return _SDFR_OLD(data)
    nb, tns, mreg, cl = _SDFR_CFG[B]
    gc = _SDGX_CFG[B]
    plan = dict(_s2_auto("sd", data), newsep=1)
    if plan["tn"] * plan["nt"] != gc["tn"] * gc["nt"]:
        return _SDFR_OLD(data)
    plan = dict(plan, tn=gc["tn"], nt=gc["nt"])
    grid, args, kw, out = _s2_sd_args(data, plan)
    ngrp = grid[1]
    L73D = kw["L73D"]
    CH = kw["TN"] * kw["NT"]
    max_kv = min(cfg["window"] - 1, data["page_table"].shape[1] * cfg["page_size"])
    nb = min(nb, max_kv // CH)  # big chunks only over keys that exist (shape/config only)
    if nb > 0:
        cl = tns
    nsm = max(1, triton.cdiv(max_kv - nb * CH, cl))
    if kw["NCP"] != 1 or kw["BRED"] != 0 or kw["GLATE"] or kw["S"] < 2 or L73D not in (0, 1) or nb * CH + nsm * tns < max_kv:
        return _SDFR_OLD(data)
    kw = dict(kw, QF2=int(gc.get("qf2", _S8C_CFG["qf2"].get(B, 0))), LSTR=args[11].numel() // ngrp, LOFF=0)
    if not kw["LSTR"] == 2 * kw["G"]:
        return _SDFR_OLD(data)
    if not _INTERP_MODE:
        kw["maxnreg"] = mreg  # (sdfair) 64: 8 CTAs/SM (1024 threads, 8 x 19 KB smem) -> 1024 programs in ONE H200 wave
    kw["S"] = max(nb, 1)
    _sdfr_attn[((nb + nsm) * ngrp,)](*args, **kw, PDLC=True, CHN=int(gc["chn"]), QPRE=int(gc.get("qpre", 0)), NB=nb, NSM=nsm, TNS=tns, NGRP=ngrp, CL=cl)
    R = 2 * kw["G"]
    RR = _spc_rr(R)
    _sdpf_epint[(ngrp, R // RR)](data["qkv"], data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
                                 data["v_scale"], out, args[10], args[11], args[15], args[14],
                                 HQ=kw["HQ"], HKV=kw["HKV"], G=kw["G"], R=R, RR=RR, MREF=24.0, NTW=256.0 if L73D == 1 else 1.0,
                                 num_warps=_SPC_WARPS, num_stages=1, **({} if _INTERP_MODE else dict(launch_pdl=True)))
    return out

_SVPF_CFG[32]['kd'] = 47  # (vcore, integ12: pinned to B == 32 via _SVPF_CFG; was _S2_PLAN_MRG[32], nearest-key -> B>=9) K staging deferred + V fp16 at its tile top
_SVPF_CFG[32]['pf'] = 1  # (vcore s32) sv32: all page ids in one trip after seq, K/V of 1 tile in flight (K/V staging at their own tile: KD)


# ================= sp5-fv1full R2: `_fv1k__ver` = `_l8__ver` with a one-trip prologue (fv1 only) =================
# Byte-for-byte copies of `_l8__run` / `_l8__body` / `_l8__ver` (C15) renamed `_fv1k__*`; ONE change in `_fv1k__run` (HOIST): the
# page-id LDGs of all STAGES-1 prologue tiles are issued together, first. sm_90a SASS of `_l8__ver` at B1 showed tile j+1's id LDG
# issued only after tile j's K/V LDGSTS (scoreboard wait on tile j's ids) + BAR.SYNC -> 4 serial id round trips before the 4th
# prologue tile's K/V request (fv1: 5 tiles/CTA -> the K/V gather started ~3 trips late). Same values, same math, same order.
if _L8_OK:
    @_l8_gluon.jit
    def _fv1k__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, k_ring, v_ring, v16a, v16b, pt_ring, sc, kscale, vscale, r0, r1,
                 L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S,
                 STAGES: gl.constexpr, VBUF: gl.constexpr, MMAV: gl.constexpr, KF: gl.constexpr,
                 PTD: gl.constexpr, ABL: gl.constexpr, RR: gl.constexpr, PTR: gl.constexpr, I32: gl.constexpr = False, NM: gl.constexpr = False,
                 QH: gl.constexpr = False, DS: gl.constexpr = False):
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        KVW: gl.constexpr = HKV * 64
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        BLKV: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
        BLV: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
        if MMAV == 3:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
        else:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
            MO: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
        POP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MO, k_width=2)
        rk = gl.arange(0, BN, layout=gl.SliceLayout(1, BLKV))
        ck = gl.arange(0, 128, layout=gl.SliceLayout(0, BLKV))
        # (sp5-fv1full HOIST) the page ids of ALL STAGES-1 prologue tiles are loaded FIRST (independent LDGs, one round trip),
        # before the id-ring cp.async group and before any K/V issue. In `_l8__run` every prologue tile's id LDG was emitted after
        # the previous tile's K/V cp.async (which waits for its ids) and a CTA barrier -> STAGES-1 SERIAL id round trips per CTA.
        tj0 = c0 + rk
        pj0 = gl.load(ptb + tj0 // PAGE, mask=tj0 < c1, other=0)
        pj1 = pj0
        pj2 = pj0
        pj3 = pj0
        pj4 = pj0
        if STAGES - 1 > 1:
            pj1 = gl.load(ptb + (tj0 + BN) // PAGE, mask=tj0 + BN < c1, other=0)
        if STAGES - 1 > 2:
            pj2 = gl.load(ptb + (tj0 + 2 * BN) // PAGE, mask=tj0 + 2 * BN < c1, other=0)
        if STAGES - 1 > 3:
            pj3 = gl.load(ptb + (tj0 + 3 * BN) // PAGE, mask=tj0 + 3 * BN < c1, other=0)
        if STAGES - 1 > 4:
            pj4 = gl.load(ptb + (tj0 + 4 * BN) // PAGE, mask=tj0 + 4 * BN < c1, other=0)
        if PTD == 0:
            # id-ring prologue: group A = ids of tiles STAGES-1 .. STAGES-2+PTR-1 (consumed by steps 0 .. PTR-2); needs PTR >= STAGES + 2
            LPp: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
            for j in gl.static_range(PTR - 1):
                tq = c0 + (STAGES - 1 + j) * BN + _l8__pperm(gl.arange(0, 64, layout=LPp))
                if (_L8D // 8) % 2 == 1 and PAGE == 1:
                    _l8_hop.async_copy.async_load(pt_ring.index((STAGES - 1 + j) % PTR), ptb + gl.minimum(tq, gl.maximum(c1 - 1, 0)))
                else:
                    _l8_hop.async_copy.async_load(pt_ring.index((STAGES - 1 + j) % PTR), ptb + tq // PAGE, mask=tq < c1)
            _l8_hop.async_copy.commit_group()
        _l8__issue(k_ring, v_ring, 0, kc_ptr, vc_ptr, pj0, tj0, c1, h0, rk, ck, KVW, PAGE)
        if STAGES - 1 > 1:
            _l8__issue(k_ring, v_ring, 1, kc_ptr, vc_ptr, pj1, tj0 + BN, c1, h0, rk, ck, KVW, PAGE)
        if STAGES - 1 > 2:
            _l8__issue(k_ring, v_ring, 2, kc_ptr, vc_ptr, pj2, tj0 + 2 * BN, c1, h0, rk, ck, KVW, PAGE)
        if STAGES - 1 > 3:
            _l8__issue(k_ring, v_ring, 3, kc_ptr, vc_ptr, pj3, tj0 + 3 * BN, c1, h0, rk, ck, KVW, PAGE)
        if STAGES - 1 > 4:
            _l8__issue(k_ring, v_ring, 4, kc_ptr, vc_ptr, pj4, tj0 + 4 * BN, c1, h0, rk, ck, KVW, PAGE)
        if QH:
            # (fvmemgap QH) q prologue AFTER the first K/V tiles are issued: q0/q1 arrive as the raw bf16 query rows (loaded at
            # CTA entry); rmsnorm -> E4M3 -> wgmma A registers now, in the shadow of the K/V round trip (same values as the seed)
            QOPH: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
            q0 = gl.convert_layout(_l8__e4m3(_l8__rms(q0.to(gl.float32))), QOPH)
            q1 = gl.convert_layout(_l8__e4m3(_l8__rms(q1.to(gl.float32))), QOPH)
        if PTD == 0:
            # group A (issued first) has landed once at most STAGES-1 groups are pending; the barrier publishes it CTA-wide
            _l8_hop.async_copy.wait_group(STAGES - 1)
            gl.barrier()
        tn = c0 + (STAGES - 1) * BN + rk
        if PTD == 0:
            p1 = gl.zeros_like(rk)
        else:
            p1 = gl.load(ptb + tn // PAGE, mask=tn < c1, other=0)
        p2 = p1
        p3 = p1
        p4 = p1
        if PTD >= 2:
            p2 = gl.load(ptb + (tn + BN) // PAGE, mask=tn + BN < c1, other=0)
        if PTD >= 3:
            p3 = gl.load(ptb + (tn + 2 * BN) // PAGE, mask=tn + 2 * BN < c1, other=0)
        if PTD >= 4:
            p4 = gl.load(ptb + (tn + 3 * BN) // PAGE, mask=tn + 3 * BN < c1, other=0)
        if MMAV == 3:
            a0 = _l8_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
            a1 = _l8_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
        else:
            a0 = gl.zeros([64, 64], gl.float32, MO)
            a1 = gl.zeros([64, 64], gl.float32, MO)
        p0b = gl.zeros([64, 64], gl.bfloat16, POP)
        p1b = gl.zeros([64, 64], gl.bfloat16, POP)
        l0 = gl.sum(gl.reshape(gl.zeros([64, 64], gl.float32, MS), [64, 8, 8]), axis=1)
        l1 = gl.sum(gl.reshape(gl.zeros([64, 64], gl.float32, MS), [64, 8, 8]), axis=1)
        nfull = (c1 - c0) // BN
        if (_L8D // 4) % 2 == 1 and I32:
            # (l8diet U2) same steps in the same order, two per trip: ring indices i % VBUF are constants, i % STAGES / i % PTR half-known
            for i2 in range(nfull // 2):
                a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(2 * i2, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                             kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 0, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
                a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(2 * i2 + 1, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                             kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 0, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
            if nfull % 2 == 1:
                a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(nfull - 1, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                             kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 0, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
        else:
            for i in range(nfull):
                a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(i, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                             kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 0, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
        if nfull < nt:
            a0, a1, p0b, p1b, l0, l1, p1, p2, p3, p4, tn = _l8__step(nfull, q0, q1, k_ring, v_ring, v16a, v16b, a0, a1, p0b, p1b, l0, l1, sc, r0, r1, c0, c1, p1, p2, p3, p4, tn,
                                                         kc_ptr, vc_ptr, ptb, h0, rk, ck, pt_ring, PTR, KVW, PAGE, STAGES, VBUF, MS, MO, POP, BLV, 1, G, L, MMAV, KF, PTD, ABL, RR, I32, NM)
        if PTD == 0:
            _l8_hop.async_copy.commit_group()  # the last step's id copies (never consumed) retire before the ring is reused
        _l8_hop.async_copy.wait_group(0)
        if s == S - 1:
            # the block's own L new tokens: rmsnorm/E4M3, single-writer cache store, one extra causal tile from smem
            gl.barrier()
            # exact [L, 128] new-token tile (no dead rows -> no MERGE_C garbage packing); rows >= L of stage 0 keep the finite
            # cache bytes of an earlier tile: their K columns are masked (P = 0) and their V rows meet P = 0 (finite x 0 = 0)
            rk8 = gl.arange(0, L, layout=gl.SliceLayout(1, BLKV))
            vx = gl.load(qkv_ptr + (b * L + rk8).to(gl.int64)[:, None] * ROW + (HQ * 64 + HKV * 64 + h0 * 64) + ck[None, :]).to(gl.float32)
            kn = _l8__newk(qkv_ptr, b, h0, rk8, ck, kscale, L, ROW, HQ)
            vn = _l8__e4m3(vx / vscale)
            cloc = gl.load(loc_ptr + b * L + rk8).to(gl.int64)
            dst = cloc[:, None] * KVW + h0 * 64 + ck[None, :]
            gl.store(kc_ptr + dst, kn)
            gl.store(vc_ptr + dst, vn)
            k_ring.index(0).slice(0, L, 0).store(kn)
            v_ring.index(0).slice(0, L, 0).store(vn)
            _l8_hop.fence_async_shared()
            gl.barrier()
            a0, a1, p0b, p1b, l0, l1 = _l8__tile(q0, q1, k_ring.index(0), v_ring.index(0), v16a, v16b, nt % VBUF,
                                                 a0, a1, p0b, p1b, l0, l1, sc, r0, r1, 0, 0, MS, MO, POP, BLV, 2, G, L, MMAV, KF, VBUF, RR)
        if MMAV == 3:
            a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(0, deps=[a0, a1, p0b, p1b])
        if DS:  # (fvmemgap DS) accumulators stay in the wgmma layout: the partial store writes them directly (no smem round trip)
            A0 = a0 * 1.329227995784916e+36
            A1 = a1 * 1.329227995784916e+36
        else:
            A0 = gl.convert_layout(a0, BLQ) * 1.329227995784916e+36  # (ctl-29 d1) x 2^120: undo the V bit-placement scale
            A1 = gl.convert_layout(a1, BLQ) * 1.329227995784916e+36
        if KF < 0:
            L0 = gl.convert_layout(gl.max(gl.abs(A0), axis=1) * 1.52587890625e-05, gl.SliceLayout(1, BLQ))
            L1 = gl.convert_layout(gl.max(gl.abs(A1), axis=1) * 1.52587890625e-05, gl.SliceLayout(1, BLQ))
        else:
            L0 = gl.convert_layout(gl.sum(l0, axis=1), gl.SliceLayout(1, BLQ))
            L1 = gl.convert_layout(gl.sum(l1, axis=1), gl.SliceLayout(1, BLQ))
        # (fv8b) LOG-DOMAIN split weights lw = log2(l) + reference (FP32; -inf for an empty split): the merge subtracts the max,
        # so splits with different references (fixed 16 vs a guard rerun's per-row max) combine without overflow
        if KF == 1:
            W0 = gl.log2(L0)
            W1 = gl.log2(L1)
        elif RR == 1:
            W0 = gl.log2(L0) + gl.convert_layout(r0, gl.SliceLayout(1, BLQ))
            W1 = gl.log2(L1) + gl.convert_layout(r1, gl.SliceLayout(1, BLQ))
        else:
            W0 = gl.log2(L0) + r0
            W1 = gl.log2(L1) + r1
        if QH:
            return A0, L0, W0, A1, L1, W1, q0, q1
        else:
            return A0, L0, W0, A1, L1, W1

    @_l8_gluon.jit
    def _fv1k__body(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul, lref,
                  b, h0, s, Sb, k_ring, v_ring, v16a, v16b, pt_ring, tsb,
                  L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S: gl.constexpr,
                  GSZ: gl.constexpr, NG: gl.constexpr, STAGES: gl.constexpr, VBUF: gl.constexpr, MMAV: gl.constexpr, KFAST: gl.constexpr,
                  PTD: gl.constexpr, ABL: gl.constexpr, FIN2: gl.constexpr, GUARD: gl.constexpr, PTR: gl.constexpr, GFORCE: gl.constexpr,
                  TSON: gl.constexpr, PDLC: gl.constexpr = False, I32: gl.constexpr = False, NM: gl.constexpr = False, QH: gl.constexpr = False, DS: gl.constexpr = False):
        if KFAST < 0:
            FK: gl.constexpr = KFAST
        else:
            FK: gl.constexpr = 0
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        if MMAV == 3:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
        else:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
        QOP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
        seq = gl.load(seq_ptr + b)
        kscale = gl.load(ks_ptr)
        vscale = gl.load(vs_ptr)
        # the seed's split geometry: the LAST split always holds the final (possibly partial) tile
        chunk = gl.cdiv(gl.cdiv(seq, Sb), BN) * BN
        lts = (gl.maximum(seq - 1, 0) // BN) * BN
        c0 = gl.minimum(gl.minimum(s * chunk, lts), seq)
        c1 = gl.where(s == Sb - 1, seq, gl.minimum(gl.minimum((s + 1) * chunk, lts), seq))
        nt = gl.cdiv(c1 - c0, BN)
        ptb = pt_ptr + b * pt_stride

        # queries (both heads): rmsnorm * (5.47 / 8 * log2 e) -> E4M3 -> wgmma A registers (scores come out in log2 units)
        rq = gl.arange(0, 64, layout=gl.SliceLayout(1, BLQ))
        dq = gl.arange(0, 64, layout=gl.SliceLayout(0, BLQ))
        qoff = (b * L + rq // G).to(gl.int64)[:, None] * ROW + (h0 * G + rq % G)[:, None] * 64 + dq[None, :]
        # (fv8b, w2 finding) E4M3 rounds the NORMALISED query exactly like the reference ("FP8 rounds the normalized query, before
        # qk_scale_factor"); the softmax scale qk_mul (5.47/8*log2 e) is applied in FP32 in the score FFMA (sc = k_scale * qk_mul)
        if (_L8D // 16) % 2 == 1 and MMAV == 3:
            # (l8diet QS) same E4M3 values, stored once per CTA into a 64B-swizzled smem tile per head: wgmma reads A from smem
            # (SS form) -> 16 fewer live registers in the key loop
            SQ: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=64, element_bitwidth=8, rank=2)
            q_s = gl.allocate_shared_memory(gl.float8e4nv, [2, 64, 64], SQ)
            q_s.index(0).store(_l8__e4m3(_l8__rms(gl.load(qkv_ptr + qoff).to(gl.float32))))
            q_s.index(1).store(_l8__e4m3(_l8__rms(gl.load(qkv_ptr + qoff + G * 64).to(gl.float32))))
            _l8_hop.fence_async_shared()
            gl.barrier()
            q0 = q_s.index(0)
            q1 = q_s.index(1)
        elif QH:  # (fvmemgap QH) raw query rows only (issued at entry); norm/E4M3 inside _l8__run after the K/V issue
            q0 = gl.load(qkv_ptr + qoff)
            q1 = gl.load(qkv_ptr + qoff + G * 64)
        else:
            q0 = gl.convert_layout(_l8__e4m3(_l8__rms(gl.load(qkv_ptr + qoff).to(gl.float32))), QOP)
            q1 = gl.convert_layout(_l8__e4m3(_l8__rms(gl.load(qkv_ptr + qoff + G * 64).to(gl.float32))), QOP)
        sck = kscale * qk_mul

        if TSON:
            gl.store(tsb + 1, _l8__now())
            gl.store(tsb + 7, nt.to(gl.int64))
        if QH:
            A0, L0, W0, A1, L1, W1, q0, q1 = _fv1k__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, k_ring, v_ring, v16a, v16b, pt_ring,
                                                      sck, kscale, vscale, lref, lref, L, HQ, HKV, G, PAGE, Sb, STAGES, VBUF, MMAV, FK, PTD, ABL, 0, PTR, I32, NM, True, DS)
        else:
            A0, L0, W0, A1, L1, W1 = _fv1k__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptb, b, h0, s, c0, c1, nt, q0, q1, k_ring, v_ring, v16a, v16b, pt_ring,
                                              sck, kscale, vscale, lref, lref, L, HQ, HKV, G, PAGE, Sb, STAGES, VBUF, MMAV, FK, PTD, ABL, 0, PTR, I32, NM, False, DS)
        if GUARD:
            # (fv8b) same-launch RANGE + TAIL GUARD for the fixed reference (P = 2^(s*k_scale - lref), lref 0 by default): a live split
            # whose FP32 row sum l (either head, any row) is non-finite, > 2^100 (P / PV overflow risk) or < nk * 2^-30 (nk = keys of
            # the split: then max P >= l / nk >= 2^-30, so ex2.ftz only drops keys whose weight is < 2^-96 of the row max -> no
            # tail/numerator loss) is recomputed exactly: FP32 row-max pass, then the same pass with the per-row reference (P <= 1,
            # l >= 1). CTA-uniform branch (block reduction). Scored inputs (lref 0): min l ~ 2^1.5 vs threshold ~ 2^-17.7 -> no trips.
            nk = (c1 - c0 + gl.where(s == Sb - 1, L, 0)).to(gl.float32)
            lo_l = gl.maximum(nk, 1.0) * 9.313225746154785e-10 * gl.exp2(-lref)  # (ctl-29 d1) l' = l * 2^-lref
            okr = (L0 >= lo_l) & (L0 <= 1.2676506002282294e+30) & (L1 >= lo_l) & (L1 <= 1.2676506002282294e+30)
            if KFAST < 0:
                okr = (L0 >= 9.094947017729282e-13) & (L0 <= 1.9342813113834067e+25) & (L1 >= 9.094947017729282e-13) & (L1 <= 1.9342813113834067e+25)
            nbad = gl.max(gl.where(okr, 0, 1), axis=0)
            if GFORCE:
                nbad = nbad + 1  # validation build: every split takes the exact rerun path
            live = (c1 > c0) | (s == Sb - 1)
            if live & (nbad > 0):
                gl.barrier()
                # (l8spill gx) opaque zero (volatile reload of seq_lens[b]): the rerun's geometry is not CSE-able with the first run's
                zr = gl.load(seq_ptr + b, volatile=True) - seq
                c0r = c0 + zr
                c1r = c1 + zr
                ntr = nt + zr
                ptbr = ptb + zr
                m0, m1 = _l8__maxpass(qkv_ptr, kc_ptr, ptbr, b, h0, s, c0r, c1r, ntr, q0, q1, k_ring, sck, kscale,
                                      L, HQ, HKV, G, PAGE, Sb, MMAV, MS)
                A0, L0, W0, A1, L1, W1 = _fv1k__run(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, ptbr, b, h0, s, c0r, c1r, ntr, q0, q1, k_ring, v_ring, v16a, v16b, pt_ring,
                                                  sck, kscale, vscale, m0 + lref, m1 + lref, L, HQ, HKV, G, PAGE, Sb, STAGES, VBUF, MMAV, 0, PTD, ABL, 1, PTR, DS=DS)

        if TSON:
            gl.store(tsb + 2, _l8__now())
        GOFF: gl.constexpr = HQ * 64 + 2 * HKV * 64
        goff = (b * L + rq // G).to(gl.int64)[:, None] * ROW + (h0 * G + rq % G)[:, None] * 64 + dq[None, :]
        if FIN2:
            _l8__finish2(A0, L0, W0, A1, L1, W1, qkv_ptr + goff + GOFF, s, Sb, b * HKV + h0, b, h0, rq, dq, dq, vscale, out_ptr, ws_o_ptr, ws_l_ptr,
                         ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq, BLQ, L, HQ, G, S, GSZ, NG, PDLC, MMAV, DS)
            if TSON:
                gl.store(tsb + 3, _l8__now())
        else:
            gt0 = gl.load(qkv_ptr + goff + GOFF).to(gl.float32)
            _l8__finish(A0, L0, W0, gt0, s, b * HKV + h0, b, h0, rq, dq, dq, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq,
                        BLQ, L, HQ, G, S, GSZ, NG)
            if TSON:
                gl.store(tsb + 3, _l8__now())
            gt1 = gl.load(qkv_ptr + goff + (GOFF + G * 64)).to(gl.float32)
            _l8__finish(A1, L1, W1, gt1, s, b * HKV + h0 + 1, b, h0 + 1, rq, dq, dq, vscale, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, chunk, lts, seq,
                        BLQ, L, HQ, G, S, GSZ, NG)
        if TSON:
            gl.store(tsb + 4, _l8__now())


    @_l8_gluon.jit
    def _fv1k__ver(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr, pt_stride, qk_mul,
                 lref,
                 L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, PAGE: gl.constexpr, S: gl.constexpr,
                 GSZ: gl.constexpr, NG: gl.constexpr, STAGES: gl.constexpr, VBUF: gl.constexpr, MMAV: gl.constexpr, KFAST: gl.constexpr,
                 PTD: gl.constexpr, ABL: gl.constexpr, FIN2: gl.constexpr, GUARD: gl.constexpr, PTR: gl.constexpr = 8, GFORCE: gl.constexpr = False,
                 BAL: gl.constexpr = False, NC: gl.constexpr = 1, UMAX: gl.constexpr = 1, NU: gl.constexpr = 1, ts_ptr=None, TSON: gl.constexpr = False,
                 TOPE: gl.constexpr = 0, TORD: gl.constexpr = 0,
                 PDLC: gl.constexpr = False, I32: gl.constexpr = False, NM: gl.constexpr = False, QH: gl.constexpr = False, DS: gl.constexpr = False):
        if PDLC:  # (sp-combine) let the PDL-chained merge kernel launch now (it waits on griddepcontrol.wait)
            gl.inline_asm_elementwise('griddepcontrol.launch_dependents;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        NPAIR: gl.constexpr = HKV // 2
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        if MMAV == 3:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
        else:
            MS: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
        QOP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
        SKV: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
        SV16: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)


        k_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, 128], SKV)
        v_ring = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, 128], SKV)
        v16a = gl.allocate_shared_memory(gl.bfloat16, [VBUF, BN, 64], SV16)
        v16b = gl.allocate_shared_memory(gl.bfloat16, [VBUF, BN, 64], SV16)
        SPT: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])
        pt_ring = gl.allocate_shared_memory(gl.int32, [PTR, BN], SPT)

        if BAL:
            # (fv8b, ported from fv8b-w3 _g3_) balanced min-makespan split, device-side from seq_lens (graph-safe, no host sync):
            # smallest per-CTA tile budget T with sum_u min(ceil(w_u / T), S) <= NC (binary search, w_u = tiles of unit u);
            # S_u = min(ceil(w_u / T), S) CTAs for unit u; CTA c serves the unit u with st_u <= c < st_u + S_u; leftover CTAs idle.
            # S (constexpr) = the per-unit split cap = slot stride; NG = cdiv(S, GSZ) = level-2 slot stride.
            U: gl.constexpr = NU
            c = gl.program_id(0)
            BL1: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
            uid = gl.arange(0, UMAX, layout=BL1)
            uval = uid < U
            sqv = gl.load(seq_ptr + uid // NPAIR, mask=uval, other=0)
            wv = gl.where(uval, gl.maximum(gl.cdiv(sqv, BN), 1), 0)
            Wt = gl.sum(wv, axis=0)
            lo = gl.cdiv(Wt, NC)
            hi = gl.cdiv(Wt, NC - U) + 1
            for it in gl.static_range(16):
                mid = (lo + hi) // 2
                need = gl.sum(gl.minimum(gl.cdiv(wv, mid), S), axis=0)
                okn = need <= NC
                hi = gl.where(okn, mid, hi)
                lo = gl.where(okn, lo, mid + 1)
            Su = gl.where(uval, gl.minimum(gl.cdiv(wv, hi), S), 0)
            ends = gl.associative_scan(Su, 0, _l8__add)
            u0 = gl.sum(((ends <= c) & uval).to(gl.int32), axis=0)
            u = gl.minimum(u0, U - 1)
            Sb = gl.sum(gl.where(uid == u, Su, 0), axis=0)
            s = c - gl.sum(gl.where(uid == u, ends - Su, 0), axis=0)
            b = u // NPAIR
            h0 = 2 * (u % NPAIR)
            tsb = ts_ptr
            if TSON:
                tsb = ts_ptr + c.to(gl.int64) * 8
                gl.store(tsb + 0, _l8__now())
                gl.store(tsb + 6, _l8__smid().to(gl.int64))
            if u0 < U:
                _fv1k__body(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr,
                          pt_stride, qk_mul, lref, b, h0, s, Sb, k_ring, v_ring, v16a, v16b, pt_ring, tsb, L, HQ, HKV, G, PAGE, S, GSZ, NG,
                          STAGES, VBUF, MMAV, KFAST, PTD, ABL, FIN2, GUARD, PTR, GFORCE, TSON)
        else:
            s = gl.program_id(0)
            bp = gl.program_id(1)
            b = bp // NPAIR
            h0 = 2 * (bp % NPAIR)
            tsb = ts_ptr
            if TSON:  # (fv8b) per-CTA %globaltimer trace (diagnostic build only)
                tsb = ts_ptr + (bp * S + s).to(gl.int64) * 8
                gl.store(tsb + 0, _l8__now())
                gl.store(tsb + 6, _l8__smid().to(gl.int64))
            if TOPE > 0:
                # (fvsplit TOP-E split) grid (S, units) with S = S0 + 1 = slot stride; the TOPE = NC - units*S0 LONGEST units
                # (rank by seq_lens, ties by unit id; identical integer plan in every CTA) run S0 + 1 splits, all others S0;
                # program (0, bp) is re-mapped to split S0 of unit bp (the candidate extra splits launch first, so the
                # ones that are not needed exit within the first wave); the rest map to splits 0..S0-1 in the seed order.
                # TORD bit 0: request-first diagonal order of the regular splits (fvsched mode 2, grid (units, S));
                # TORD bit 1: candidate extra splits launched LAST instead of first
                if TORD == 4:
                    lin = gl.program_id(0) + NU * gl.program_id(1)
                elif TORD == 5:
                    lin = s + S * bp
                elif TORD % 2 == 1:
                    lin = gl.program_id(0) + NU * gl.program_id(1)
                else:
                    lin = s + S * bp
                if TORD >= 2:
                    xtra = lin >= NU * (S - 1)
                    lin2 = gl.minimum(lin, NU * (S - 1) - 1)
                    xi = lin - NU * (S - 1)
                else:
                    xtra = lin < NU
                    lin2 = gl.maximum(lin - NU, 0)
                    xi = lin
                if TORD == 4:
                    # diagonal over all S = S0 + 1 logical splits (fvsched mode 2); logical split S0 is the candidate extra
                    bp = gl.program_id(0)
                    s = (gl.program_id(1) + bp) % S
                elif TORD == 5:
                    bp = gl.program_id(1)
                    s = gl.program_id(0)
                elif TORD == 6:
                    # (fvsched+fvsplit) fixed-grid permutation BEFORE runtime-Sb eligibility.
                    bp = gl.program_id(1)
                    s = (gl.program_id(0) + bp) % S
                elif TORD % 2 == 1:
                    bp = gl.where(xtra, xi, lin2 % NU)
                    s = gl.where(xtra, S - 1, (lin2 // NU + lin2 % NU) % (S - 1))
                else:
                    bp = gl.where(xtra, xi, lin2 // (S - 1))
                    s = gl.where(xtra, S - 1, lin2 % (S - 1))
                b = bp // NPAIR
                h0 = 2 * (bp % NPAIR)
                BLT: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
                uid = gl.arange(0, UMAX, layout=BLT)
                uval = uid < NU
                sqv = gl.load(seq_ptr + uid // NPAIR, mask=uval, other=0)
                sqm = gl.load(seq_ptr + b)
                ahead = uval & ((sqv > sqm) | ((sqv == sqm) & (uid < bp)))
                rank = gl.sum(gl.where(ahead, 1, 0), axis=0)
                Sb = gl.where(rank < TOPE, S, S - 1)
                if s < Sb:
                    _fv1k__body(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr,
                              pt_stride, qk_mul, lref, b, h0, s, Sb, k_ring, v_ring, v16a, v16b, pt_ring, tsb, L, HQ, HKV, G, PAGE, S, GSZ, NG,
                              STAGES, VBUF, MMAV, KFAST, PTD, ABL, FIN2, GUARD, PTR, GFORCE, TSON, PDLC, I32, NM, QH, DS)
            else:
                _fv1k__body(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, ws_o_ptr, ws_l_ptr, ws2_o_ptr, ws2_l_ptr, cnt_ptr,
                          pt_stride, qk_mul, lref, b, h0, s, S, k_ring, v_ring, v16a, v16b, pt_ring, tsb, L, HQ, HKV, G, PAGE, S, GSZ, NG,
                          STAGES, VBUF, MMAV, KFAST, PTD, ABL, FIN2, GUARD, PTR, GFORCE, TSON, PDLC, I32, NM, QH, DS)



# ================= sp5-fv1full R2 side row: fv16 / fv32 on `_fv1k__ver` (HOIST prologue ids) =================
# `_l8h_kernel_fn0` = C15's `_l8_kernel_fn` (seed lines 7009-7065) with the kernel `_l8__ver` -> `_fv1k__ver` (same signature; the
# only difference is the one-trip prologue page-id load). The ctl30 per-batch override wrapper is reproduced exactly.
def _l8h_kernel_fn0(data):
    cfg = data['config']
    qkv = data['qkv']
    dev = qkv.device
    B, L = cfg['batch'], cfg['q_len']
    hq, hkv = cfg['num_q_heads'], cfg['num_kv_heads']
    pt = data['page_table']
    assert qkv.is_contiguous() and data['k_cache'].is_contiguous() and data['v_cache'].is_contiguous() and pt.is_contiguous()
    units, S, gsz, ng = _l8__params(cfg, pt.shape[1], _c3__w5_num_sms(dev))
    St, tope = _l8__tope(cfg, pt.shape[1], _c3__w5_num_sms(dev))
    if tope:
        S = St
        gsz = min(_L8_CFG['group'], S)
        ng = triton.cdiv(S, gsz)
    assert _L8_CFG['ptd'] != 0 or _L8_CFG['ptr'] >= _L8_CFG['stages'] + 2, 'page-id ring needs ptr >= stages + 2'
    groups = B * hkv
    key = (str(dev), B, L, hq, hkv, S, ng)
    ws = _L8_WS.get(key)
    if ws is None:
        ws = (torch.empty((groups * S * 64 * 64,), dtype=torch.float32, device=dev), torch.empty((groups * S * 64,), dtype=torch.float32, device=dev),
              torch.empty((groups * ng * 64 * 64,), dtype=torch.float32, device=dev), torch.empty((groups * ng * 64,), dtype=torch.float32, device=dev),
              torch.zeros((groups * (ng + 1),), dtype=torch.int32, device=dev))
        _L8_WS[key] = ws
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg['qk_scale_factor'] * cfg['sm_scale'] * _c3_LOG2E
    mmav = 3 if tuple(_l8__cap()) == (9, 0) else 2
    extra = {'maxnreg': _L8_CFG['maxnreg']} if _L8_CFG.get('maxnreg') else {}
    bal = bool(_L8_CFG.get('bal'))
    nc = _L8_CFG['cps'] * _c3__w5_num_sms(dev)
    tord = int(_L8_CFG.get('tord', 0)) if tope else 0
    if cfg['page_size'] != 1 and tord in (4, 6):
        tord = 0  # preserve TOP-E's original PAGE64 ordering, not the PAGE1 scheduling hypothesis
    if bal:
        raise NotImplementedError  # trim: path outside the launch census
    elif tope and tord in (1, 3, 4):
        raise NotImplementedError  # trim: path outside the launch census
    else:
        grid = (S, units)
    spc = (B in _SPC_L8 and not bal and bool(_L8_CFG['fin2']) and S > 1 and _L8_TS[0] is None)
    if spc:
        extra = dict(extra, PDLC=True)
    if _L8_CFG.get('qh'):
        extra = dict(extra, QH=True)  # (fvmemgap QH) q prologue after the first K/V issue
    if _L8_CFG.get('ds') and _L8_CFG['fin2']:
        extra = dict(extra, DS=True)  # (fvmemgap DS) partial slots stored straight from the wgmma layout
    _fv1k__ver[grid](qkv, data['cache_loc'], data['seq_lens'], pt, data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'], out,
                         ws[0], ws[1], ws[2], ws[3], ws[4], pt.stride(0), qk_mul, float(_L8_CFG['lref']),
                         L=L, HQ=hq, HKV=hkv, G=hq // hkv, PAGE=cfg['page_size'], S=S, GSZ=gsz, NG=ng, STAGES=_L8_CFG['stages'],
                         VBUF=_L8_CFG['vbuf'], MMAV=mmav, KFAST=int(_L8_CFG['kfast']), PTD=int(_L8_CFG['ptd']), ABL=int(_L8_CFG['abl']), FIN2=bool(_L8_CFG['fin2']), GUARD=bool(_L8_CFG['guard']), PTR=int(_L8_CFG['ptr']), GFORCE=bool(_L8_CFG.get('gforce', False)), BAL=bal, NC=nc, UMAX=max(32, triton.next_power_of_2(units)), NU=units, ts_ptr=_L8_TS[0], TSON=_L8_TS[0] is not None, TOPE=tope, TORD=tord, num_warps=4, **_l8__i32(cfg, data), **extra)
    if spc:
        RR = min(_L8_CFG.get('epi_rr_by_batch', {}).get(B, _SPC_L8_RR), 64)
        pdl = {} if (_c3__INTERP_MODE or not _SPC_PDL) else dict(launch_pdl=True)
        _spc_l8epi[(groups, 64 // RR)](qkv, data['seq_lens'], data['v_scale'], out, ws[0], ws[1], L=L, HQ=hq, HKV=hkv, G=hq // hkv,
                                       S=S, RR=RR, TOPE=tope, NU=units, UMAX=max(32, triton.next_power_of_2(units)),
                                       VEC=bool(_SPC_L8_VEC) and B not in _SPC_L8_SERIAL, SP=triton.next_power_of_2(S),
                                       PRE=B not in _SPC_L8_SERIAL, num_warps=4, num_stages=1, **pdl)
    return out


def _l8h_kernel_fn(data):
    ov = _CTL30_L8B.get(data['config']['batch'], {})
    old = {k: _L8_CFG.get(k) for k in ov}
    _L8_CFG.update(ov)
    try:
        return _l8h_kernel_fn0(data)
    finally:
        _L8_CFG.update(old)


_L8H_BATCHES = (16, 32)
_L8H_OLD = kernel_fn


def kernel_fn(data):
    cfg = data['config']
    if cfg['batch'] in _L8H_BATCHES and _L8_ON and _l8_owns(cfg, data):
        return _l8h_kernel_fn(data)
    return _L8H_OLD(data)


_NXSD_SRC = r'''
// nxsd: native sliding-window DECODE kernel (q_len 1) for item5 C15 (builder item5-nx-vjsd).
// Mechanism credit: the public vjeux/okc-2026 entry (Apache-2.0, @f35a41e) showed that ONE launch with split-KV CTAs that
// merge fixed-reference FP32 partials with red.add and let the last-arriving CTA finalize beats a primary + epilogue node
// on these shapes; this is an independent implementation (own fragment maps, prologue, merge and finalize code).
// Grid (NS, B, Hkv/2), 128 threads. CTA = (request b, KV-head pair, split s): keys [start, end) of the window
// [lo, seq] (seq = the new token). Warp w: KV head hk = w & 1, key half kh = w >> 1 of every 64-key tile.
// Numerics (= C15 sd): q -> rmsnorm -> RoPE -> E4M3 (reference point, before qk_scale_factor); new k -> rmsnorm -> RoPE
// -> /k_scale -> E4M3, new v -> /v_scale -> E4M3 (written to the cache); QK^T on mma.sync m16n8k16 f16 with E4M3 values
// (exact), FP32 scores scaled in FP32 (log2 units), FP32 exp2 online softmax, FP32 row sums of unrounded P, P -> f16 only
// as the PV operand, V E4M3 -> f16 exact, FP32 accumulation; partials o * 2^(m - MREF), l * 2^(m - MREF) (QK-norm bounds
// |score| <= ~73 log2 units) -> red.global.add(.v4).f32 into a zeroed FP32 workspace; bar.sync, one atom.acq_rel.gpu
// ticket (keys) by thread 0; the CTA that completes n_keys reads the sums from L2, re-zeroes them, applies
// rmsnorm(o / l * v_scale) * sigmoid(gate) -> bf16. No spin-waits; counters self-reset (CUDA-graph replay safe).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace nxsd {

#define NXD __device__ __forceinline__

struct Params {
  const uint16_t* qkv;        // [B, ld] bf16 bits
  const int* seq_lens;        // [B]
  const long long* cache_loc; // [B]
  const int* pt;              // [B, pt_stride]
  uint8_t* kc;                // [rows, Hkv, 64] e4m3
  uint8_t* vc;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;      // [32]
  uint16_t* out;              // [B, Hq*64] bf16 bits
  float* ws_acc;              // [B*pairs, 16, 64] zero between calls
  float* ws_l;                // [B*pairs, 32] (16 used) zero between calls
  int* cnt;                   // [B*pairs, 32] (word 0 used) zero between calls
  int B, Hq, Hkv, ld, pt_stride, lp, window, ns, row_bytes;
  float qk_mul;               // qk_scale_factor * sm_scale * log2(e)
};

constexpr int NT = 128;
constexpr int TK = 64;               // keys per tile
constexpr int TB = TK * 128;         // bytes per K (or V) stage: 64 rows x 128 B (both heads)
constexpr float MREF = 24.0f;
constexpr float PSH = 8.0f;          // every P (and so l and o) carries the common factor 2^8; cancels in o / l

template <int STG, int MAXT>
struct Smem {
  uint8_t k[STG][TB];
  uint8_t v[STG][TB];
  int ids[MAXT][TK];                 // page ids of the split's tiles (cp.async, one burst)
  uint16_t qs[16][72];               // e4m3-rounded q as f16, padded rows
  uint8_t kn[128], vn[128];          // the new token's e4m3 k / v (both heads)
  int flag;
};

NXD uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
NXD void cpa16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
NXD void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> NXD void cpa_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
NXD int ldg_i32(const int* p) { int v; asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
NXD long long ldg_i64(const long long* p) { long long v; asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(v) : "l"(p)); return v; }
NXD float ldg_f32(const float* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
NXD uint4 ldg_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
NXD float4 ldcg_f4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
NXD float ldcg_f32(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
NXD void red_f4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
NXD void red_f1(float* p, float a) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(p), "f"(a) : "memory"); }
NXD void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
NXD float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
NXD float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
NXD float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
NXD uint32_t f2bf2(float lo, float hi) {   // RN-even fp32 -> bf16 pair
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
NXD uint32_t e4m3x2(float lo, float hi) {   // two fp32 -> two e4m3 (lo in the low byte), RN, satfinite
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
NXD uint32_t e4_h2(uint32_t w16) {   // two e4m3 (low 16 bits) -> f16x2 (low byte -> low half), exact
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)w16));
  return r;
}
NXD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
NXD uint32_t h2pack(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
NXD void mma16(float* d, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {   // rows g+8 of A are zero
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
// RoPE angle -> cos/sin exactly as C15's _cos_sin (GPU form): Cody-Waite reduction by 2 pi (3-part constant), then
// cos.approx / sin.approx on |r| <= pi
NXD void rope_cs(float a, float& c, float& s) {
  const float k = floorf(fmaf(a, 0.15915493667125702f, 0.5f));
  float r = fmaf(-k, 6.28125f, a);
  r = fmaf(-k, 0.0019353071693331003f, r);
  r = fmaf(-k, 1.0253131677018246e-11f, r);
  asm("cos.approx.ftz.f32 %0, %1;" : "=f"(c) : "f"(r));
  asm("sin.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(r));
}
// 16-B chunk c of tile row r -> swizzled byte offset (8 chunks per 128-B row)
NXD uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }

// MODE 0: one node, red.add accumulator + ticket + last-arriver finalize. MODE 1 (DET): one node, deterministic merge (each
// split stores its partial into a private slot with plain stores; the finisher sums the slots in split order).
// MODE 2 (PDLC): primary of C15's sd16/sd32 two-node form: cached keys [lo, seq) only, griddepcontrol.launch_dependents
// at entry, fixed-reference FP32 red.add partials into C15's workspace layout (l stride 16); C15's PDL epilogue
// _sdpf_epint (new token: norm/RoPE/E4M3/cache write/attend, finalize, re-zero) is launched after it, unchanged.
template <int STG, int MAXT, int MODE>
__global__ void __launch_bounds__(NT) nxsd_kernel(const __grid_constant__ Params p) {
  constexpr bool DET = MODE == 1, PDLC = MODE == 2;
  if constexpr (PDLC) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem<STG, MAXT>& S = *reinterpret_cast<Smem<STG, MAXT>*>(smraw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  const int pairs = p.Hkv >> 1, bp = b * pairs + pair;
  // ---- t = 0: the seq load leads the dependent chain; every seq-independent load rides in its shadow ----
  const int seq = ldg_i32(p.seq_lens + b);
  const int qr = tid >> 3, part = tid & 7;   // q / gate / finalize map: row qr (head 16*pair + qr), dims 8*part ..
  const uint16_t* row = p.qkv + (size_t)b * p.ld;
  const uint4 qraw = ldg_v4(row + (16 * pair + qr) * 64 + part * 8);
  uint4 graw = make_uint4(0, 0, 0, 0), nraw = make_uint4(0, 0, 0, 0);   // (PDLC: gate / new k, v are the epilogue's)
  if (!PDLC) graw = ldg_v4(row + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + qr) * 64 + part * 8);
  // warp 0: lanes 0..15 new k (head lane>>3), 16..31 new v
  if (!PDLC && warp == 0) nraw = ldg_v4(row + (p.Hq + (lane >> 4) * p.Hkv) * 64 + (2 * pair + ((lane >> 3) & 1)) * 64 + part * 8);
  const float4 ivf = *reinterpret_cast<const float4*>(p.inv_freq + part * 4);
  const float ksc = ldg_f32(p.k_scale), vsc = ldg_f32(p.v_scale);
  const long long loc = PDLC ? 0 : ldg_i64(p.cache_loc + b);
  float* wsA = p.ws_acc + (size_t)bp * 1024;
  float* wsL = p.ws_l + (size_t)bp * 32;
  int* cnt = p.cnt + (size_t)bp * 32;
  if (!DET) {   // the accumulator lines (cold after the previous call / the judge's flush): into L2 now
    if (tid < 32) pf_l2(wsA + tid * 32);
    else if (tid == 32) pf_l2(wsL);
  }
  if (!PDLC && tid == 33) pf_l2(cnt);
  // ---- this CTA's key range ----
  const int lo = seq + 1 > p.window ? seq + 1 - p.window : 0;
  const int n_keys = seq + (PDLC ? 0 : 1) - lo;   // (PDLC: the new token is the epilogue's)
  const int ntl = (n_keys + TK - 1) / TK;
  const int ct = (ntl + p.ns - 1) / p.ns;     // tiles per split (<= MAXT: host-checked)
  const int start = lo + s * ct * TK;
  const int end = min(seq + (PDLC ? 0 : 1), start + ct * TK);
  if (start >= end) return;                    // no keys: contributes nothing (the ticket counts keys)
  const int T = (end - start + TK - 1) / TK;
  const int cend = min(end, seq);              // cached keys end here; position seq (if < end) is the new token
  // ---- copy map: thread -> 16-B chunk c8 = tid & 7 of tile rows r0 + 16 k (k = 0..3): one warp instruction moves 4
  // whole 128-B rows (both KV heads), so each DRAM line is requested by one instruction ----
  const int c8 = tid & 7, r0 = tid >> 3;
  const int* ptr = p.pt + (size_t)b * p.pt_stride;
  // every page id of the split leaves in one burst of 4-B cp.async (no register dependency: ptxas cannot sink them)
#pragma unroll
  for (int k = 0; k < MAXT / 2; ++k) {
    const int e = tid + NT * k, pos = start + e;
    if (e < T * TK && pos < cend)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su32(&S.ids[0][0] + e)), "l"(ptr + (pos >> p.lp)) : "memory");
  }
  cpa_commit();
  const uint32_t col = (uint32_t)(pair * 128 + c8 * 16);
  auto issue = [&](int x, int st) {           // tile x -> stage st: chunk c8 of rows r0 + 16 k, K and V
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = r0 + 16 * k, pos = start + x * TK + r;
      if (pos == seq && pos < end) continue;   // the new token's row (one-node modes): patched from S.kn / S.vn
      const bool cached = pos < cend;
      const size_t rw = cached ? ((size_t)S.ids[x][r] << p.lp) + (size_t)(pos & ((1 << p.lp) - 1)) : 0;
      const int nb = cached ? 16 : 0;          // rows past the range: zero-filled (masked keys need finite V)
      cpa16(su32(&S.k[st][0]) + swz(r, c8), p.kc + rw * p.row_bytes + col, nb);
      cpa16(su32(&S.v[st][0]) + swz(r, c8), p.vc + rw * p.row_bytes + col, nb);
    }
  };
  auto patch = [&](int x, int st) {            // the new token's row, if it lies in tile x (st.shared, before the barrier)
    const int rn = seq - (start + x * TK);
    if (rn >= 0 && rn < TK && tid < 16) {
      const int c = tid & 7;
      if (tid < 8) *reinterpret_cast<uint4*>(&S.k[st][swz(rn, c)]) = *reinterpret_cast<const uint4*>(&S.kn[c * 16]);
      else *reinterpret_cast<uint4*>(&S.v[st][swz(rn, c)]) = *reinterpret_cast<const uint4*>(&S.vn[c * 16]);
    }
  };
  cpa_wait<0>();
  __syncthreads();   // the page ids landed
#pragma unroll
  for (int x = 0; x < STG - 1; ++x) {
    if (x < T) issue(x, x);
    cpa_commit();
  }
  // ---- prologue math under the gathers: RoPE table, q -> E4M3 -> f16 staging, new k / v ----
  float cs[4], sn[4];
  {
    const float fs = (float)seq;
    rope_cs(fs * ivf.x, cs[0], sn[0]);
    rope_cs(fs * ivf.y, cs[1], sn[1]);
    rope_cs(fs * ivf.z, cs[2], sn[2]);
    rope_cs(fs * ivf.w, cs[3], sn[3]);
  }
  {
    const uint32_t w[4] = {qraw.x, qraw.y, qraw.z, qraw.w};
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { x[2 * e] = bf_lo(w[e]); x[2 * e + 1] = bf_hi(w[e]); }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    uint32_t h[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float a = x[2 * e] * rr, c = x[2 * e + 1] * rr;
      h[e] = e4_h2(e4m3x2(a * cs[e] - c * sn[e], a * sn[e] + c * cs[e]));
    }
    *reinterpret_cast<uint4*>(&S.qs[qr][part * 8]) = make_uint4(h[0], h[1], h[2], h[3]);
  }
  const int x_new = (seq >= start && seq < end) ? (seq - start) / TK : -1;   // tile holding the new token (or none)
  if (!PDLC && warp == 0) {   // lanes 0..15: new k of head (lane >> 3); 16..31: new v
    const uint32_t w[4] = {nraw.x, nraw.y, nraw.z, nraw.w};
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { x[2 * e] = bf_lo(w[e]); x[2 * e + 1] = bf_hi(w[e]); }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const bool isk = lane < 16;
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float ik = __fdividef(1.f, ksc), iv = __fdividef(1.f, vsc);
    uint32_t o8[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      if (isk) {
        const float a = x[2 * e] * rr, c = x[2 * e + 1] * rr;
        o8[e] = e4m3x2((a * cs[e] - c * sn[e]) * ik, (a * sn[e] + c * cs[e]) * ik);
      } else {
        o8[e] = e4m3x2(x[2 * e] * iv, x[2 * e + 1] * iv);
      }
    }
    const uint2 pk = make_uint2(o8[0] | (o8[1] << 16), o8[2] | (o8[3] << 16));
    const int hh = (lane >> 3) & 1;
    *reinterpret_cast<uint2*>((isk ? S.kn : S.vn) + hh * 64 + part * 8) = pk;
    if (x_new >= 0) {   // this CTA owns the new token: the cache write (single writer)
      uint8_t* dst = (isk ? p.kc : p.vc) + (size_t)loc * p.row_bytes + (2 * pair + hh) * 64 + part * 8;
      *reinterpret_cast<uint2*>(dst) = pk;
    }
  }
  __syncthreads();   // S.qs, S.kn / S.vn visible
#pragma unroll
  for (int x = 0; x < STG - 1; ++x)
    if (x == x_new) patch(x, x);
  // ---- consumer state ----
  const int hk = warp & 1, kh = warp >> 1;
  uint32_t qa[4][2];   // A fragments: head 8 hk + g, dims 16t + 4ks + {0,1} (a0) and {2,3} (a2)
  {
    const uint4 q0 = *reinterpret_cast<const uint4*>(&S.qs[8 * hk + g][16 * t]);
    const uint4 q1 = *reinterpret_cast<const uint4*>(&S.qs[8 * hk + g][16 * t + 8]);
    qa[0][0] = q0.x; qa[0][1] = q0.y; qa[1][0] = q0.z; qa[1][1] = q0.w;
    qa[2][0] = q1.x; qa[2][1] = q1.y; qa[3][0] = q1.z; qa[3][1] = q1.w;
  }
  const float sl2 = p.qk_mul * ksc;
  float o[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float m = -INFINITY, l = 0.f;
  const int kc_ch = hk * 4 + t;               // K: this thread's 16-B chunk (dims 16t .. of head hk)
  const int vc_ch = hk * 4 + (g >> 1), vc_off = (g & 1) * 8;   // V: 8 bytes = dims 8g .. 8g+7 of head hk

  for (int i = 0; i < T; ++i) {
    const int st = i % STG;
    cpa_wait<STG - 2>();
    __syncthreads();   // tile i landed (every thread's copies); stage (i-1) % STG is free
    {
      const int xn = i + STG - 1, sn2 = xn % STG;
      if (xn < T) {
        issue(xn, sn2);
        if (xn == x_new) patch(xn, sn2);
      }
      cpa_commit();
    }
    const uint8_t* K = S.k[st];
    const uint8_t* V = S.v[st];
    const int t0 = start + i * TK;
    float sc[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int kk = 32 * kh + 8 * nt + g;
      const uint4 kw = *reinterpret_cast<const uint4*>(K + swz(kk, kc_ch));
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t kv[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) mma16(d, qa[ks][0], qa[ks][1], e4_h2(kv[ks] & 0xffffu), e4_h2(kv[ks] >> 16));
      sc[nt][0] = d[0]; sc[nt][1] = d[1];
    }
    // FP32 scores in log2 units; keys past `end` masked (only the last tile of a split)
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float v = sc[nt][e] * sl2;
        if (t0 + TK > end && t0 + 32 * kh + 8 * nt + 2 * t + e >= end) v = -INFINITY;
        sc[nt][e] = v;
        mx = fmaxf(mx, v);
      }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float mn = fmaxf(m, mx);
    if (mn != -INFINITY) {   // (warp-uniform per quad; a warp half with no valid key in this tile skips)
      const float alpha = ex2(m - mn);   // m = -inf -> 0
      m = mn;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(sc[nt][e] - (mn - PSH));   // P = 2^(s - m + 8) (as C15's L73 tiles): f16 P in [0, 256]
          sc[nt][e] = pv;
          ls += pv;
        }
      l = fmaf(l, alpha, ls);
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) { o[nd][0] *= alpha; o[nd][1] *= alpha; }
#pragma unroll
      for (int j = 0; j < 2; ++j) {   // 16-key k-steps: keys 16j + {2t, 2t+1} (a0) and 16j + 8 + {2t, 2t+1} (a2)
        const uint32_t a0 = h2pack(sc[2 * j][0], sc[2 * j][1]);
        const uint32_t a2 = h2pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
        const int k0 = 32 * kh + 16 * j + 2 * t;
        const uint2 v0 = *reinterpret_cast<const uint2*>(V + swz(k0, vc_ch) + vc_off);
        const uint2 v1 = *reinterpret_cast<const uint2*>(V + swz(k0 + 1, vc_ch) + vc_off);
        const uint2 v2 = *reinterpret_cast<const uint2*>(V + swz(k0 + 8, vc_ch) + vc_off);
        const uint2 v3 = *reinterpret_cast<const uint2*>(V + swz(k0 + 9, vc_ch) + vc_off);
        // B fragments: n-tile nd column g <-> dim 8g + nd; b0 = keys (k0, k0+1), b1 = keys (k0+8, k0+9)
        uint32_t b0[8], b1[8], x;
        x = prmt(v0.x, v1.x, 0x5140); b0[0] = e4_h2(x & 0xffffu); b0[1] = e4_h2(x >> 16);
        x = prmt(v0.x, v1.x, 0x7362); b0[2] = e4_h2(x & 0xffffu); b0[3] = e4_h2(x >> 16);
        x = prmt(v0.y, v1.y, 0x5140); b0[4] = e4_h2(x & 0xffffu); b0[5] = e4_h2(x >> 16);
        x = prmt(v0.y, v1.y, 0x7362); b0[6] = e4_h2(x & 0xffffu); b0[7] = e4_h2(x >> 16);
        x = prmt(v2.x, v3.x, 0x5140); b1[0] = e4_h2(x & 0xffffu); b1[1] = e4_h2(x >> 16);
        x = prmt(v2.x, v3.x, 0x7362); b1[2] = e4_h2(x & 0xffffu); b1[3] = e4_h2(x >> 16);
        x = prmt(v2.y, v3.y, 0x5140); b1[4] = e4_h2(x & 0xffffu); b1[5] = e4_h2(x >> 16);
        x = prmt(v2.y, v3.y, 0x7362); b1[6] = e4_h2(x & 0xffffu); b1[7] = e4_h2(x >> 16);
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) mma16(o[nd], a0, a2, b0[nd], b1[nd]);
      }
    }
  }
  // ---- CTA merge: key half 1 -> key half 0 through shared memory (the K stages are free now) ----
  l += __shfl_xor_sync(0xffffffffu, l, 1);
  l += __shfl_xor_sync(0xffffffffu, l, 2);
  cpa_wait<0>();
  __syncthreads();
  float* xs = reinterpret_cast<float*>(&S.k[0][0]) + (hk * 32 + lane) * 20;
  if (kh == 1) {
    xs[0] = m; xs[1] = l;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) { xs[2 + 2 * nd] = o[nd][0]; xs[3 + 2 * nd] = o[nd][1]; }
  }
  __syncthreads();
  if (kh == 0) {
    const float m1 = xs[0], l1 = xs[1];
    const float mm = fmaxf(m, m1);
    const float f0 = (m == -INFINITY) ? 0.f : ex2(m - mm), f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
    // fixed reference 2^MREF (|score| <= ~73 in log2 units): every split's partial on one scale -> plain FP32 sums
    const float F = (mm == -INFINITY) ? 0.f : ex2(fminf(mm - MREF, 100.f));
    const float a0 = f0 * F, a1 = f1 * F;
    float y[16];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      y[nd] = o[nd][0] * a0 + xs[2 + 2 * nd] * a1;       // dim 16t + nd
      y[8 + nd] = o[nd][1] * a0 + xs[3 + 2 * nd] * a1;   // dim 16t + 8 + nd
    }
    if constexpr (PDLC) {   // C15 workspace: acc [bp][16][64], l [bp][16]; the PDL epilogue adds the new token and finalizes
      float* dst = wsA + (8 * hk + g) * 64 + 16 * t;
#pragma unroll
      for (int q = 0; q < 4; ++q) red_f4(dst + 4 * q, y[4 * q], y[4 * q + 1], y[4 * q + 2], y[4 * q + 3]);
      if (t == 0) red_f1(p.ws_l + (size_t)bp * 16 + 8 * hk + g, l * a0 + l1 * a1);
    } else if constexpr (DET) {   // private slot s: [16][64] partial + [32] l (the finisher reads slots 0 .. nact-1 in order)
      float* dst = p.ws_acc + ((size_t)bp * p.ns + s) * 1024 + (8 * hk + g) * 64 + 16 * t;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        *reinterpret_cast<float4*>(dst + 4 * q) = make_float4(y[4 * q], y[4 * q + 1], y[4 * q + 2], y[4 * q + 3]);
      if (t == 0) p.ws_l[((size_t)bp * p.ns + s) * 32 + 8 * hk + g] = l * a0 + l1 * a1;
    } else {
      float* dst = wsA + (8 * hk + g) * 64 + 16 * t;
#pragma unroll
      for (int q = 0; q < 4; ++q) red_f4(dst + 4 * q, y[4 * q], y[4 * q + 1], y[4 * q + 2], y[4 * q + 3]);
      if (t == 0) red_f1(wsL + 8 * hk + g, l * a0 + l1 * a1);
    }
  }
  if constexpr (PDLC) return;   // (the epilogue's griddepcontrol.wait sees every red of the completed grid)
  // ---- ticket: bar.sync orders every thread's reds before thread 0's acq_rel atomic (cumulativity) ----
  __syncthreads();
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(cnt), "r"(mine) : "memory");
    S.flag = (old + mine == n_keys);
  }
  __syncthreads();
  if (!S.flag) return;
  // ---- last CTA: sums -> rmsnorm(o / l * v_scale) * sigmoid(gate) -> bf16; re-zero the workspace and the ticket ----
  {
    float4 u0, u1;
    float ls;
    if constexpr (DET) {   // fixed-order sum of the nact non-empty splits' slots
      const int nact = (ntl + ct - 1) / ct;
      const float* a = p.ws_acc + (size_t)bp * p.ns * 1024 + qr * 64 + part * 8;
      const float* lsl = p.ws_l + (size_t)bp * p.ns * 32 + qr;
      u0 = make_float4(0.f, 0.f, 0.f, 0.f); u1 = u0; ls = 0.f;
      for (int s0 = 0; s0 < nact; s0 += 8) {   // 8 slots' loads in flight per step (one L2 trip for ns <= 8)
        float4 x0[8], x1[8];
        float xl[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int sl = min(s0 + k, nact - 1);
          x0[k] = ldcg_f4(a + (size_t)sl * 1024); x1[k] = ldcg_f4(a + (size_t)sl * 1024 + 4); xl[k] = ldcg_f32(lsl + (size_t)sl * 32);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (s0 + k < nact) {
            u0.x += x0[k].x; u0.y += x0[k].y; u0.z += x0[k].z; u0.w += x0[k].w;
            u1.x += x1[k].x; u1.y += x1[k].y; u1.z += x1[k].z; u1.w += x1[k].w;
            ls += xl[k];
          }
        }
      }
    } else {
      float* a = wsA + qr * 64 + part * 8;
      u0 = ldcg_f4(a); u1 = ldcg_f4(a + 4);
      ls = ldcg_f32(wsL + qr);
      *reinterpret_cast<float4*>(a) = make_float4(0.f, 0.f, 0.f, 0.f);
      *reinterpret_cast<float4*>(a + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) wsL[qr] = 0.f;
    }
    if (tid == 0) *cnt = 0;
    const float inv = ls > 0.f ? vsc / ls : 0.f;
    float y[8] = {u0.x * inv, u0.y * inv, u0.z * inv, u0.w * inv, u1.x * inv, u1.y * inv, u1.z * inv, u1.w * inv};
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(y[e], y[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint32_t gw[4] = {graw.x, graw.y, graw.z, graw.w};
    uint32_t ow[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float g0 = bf_lo(gw[e]), g1 = bf_hi(gw[e]);
      const float s0 = 1.f / (1.f + __expf(-g0)), s1 = 1.f / (1.f + __expf(-g1));
      ow[e] = f2bf2(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)b * p.Hq * 64 + (16 * pair + qr) * 64 + part * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
}

}  // namespace nxsd

template <int STG, int MAXT, int MODE>
static int nxsd_go(const nxsd::Params& p, cudaStream_t st) {
  using SM = nxsd::Smem<STG, MAXT>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(nxsd::nxsd_kernel<STG, MAXT, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SM));
    init = true;
  }
  dim3 grid((unsigned)p.ns, (unsigned)p.B, (unsigned)(p.Hkv / 2));
  nxsd::nxsd_kernel<STG, MAXT, MODE><<<grid, nxsd::NT, sizeof(SM), st>>>(p);
  return (int)cudaGetLastError();
}

int nxsd_launch(int64_t qkv, int64_t seq_lens, int64_t cache_loc, int64_t pt, int64_t kc, int64_t vc, int64_t k_scale,
                int64_t v_scale, int64_t inv_freq, int64_t out, int64_t ws_acc, int64_t ws_l, int64_t cnt, int B, int Hq,
                int Hkv, int ld, int pt_stride, int lp, int window, int ns, double qk_mul, int cfg, int64_t stream) {
  nxsd::Params p;
  p.qkv = reinterpret_cast<const uint16_t*>(qkv);
  p.seq_lens = reinterpret_cast<const int*>(seq_lens);
  p.cache_loc = reinterpret_cast<const long long*>(cache_loc);
  p.pt = reinterpret_cast<const int*>(pt);
  p.kc = reinterpret_cast<uint8_t*>(kc);
  p.vc = reinterpret_cast<uint8_t*>(vc);
  p.k_scale = reinterpret_cast<const float*>(k_scale);
  p.v_scale = reinterpret_cast<const float*>(v_scale);
  p.inv_freq = reinterpret_cast<const float*>(inv_freq);
  p.out = reinterpret_cast<uint16_t*>(out);
  p.ws_acc = reinterpret_cast<float*>(ws_acc);
  p.ws_l = reinterpret_cast<float*>(ws_l);
  p.cnt = reinterpret_cast<int*>(cnt);
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.ld = ld; p.pt_stride = pt_stride; p.lp = lp; p.window = window; p.ns = ns;
  p.row_bytes = Hkv * 64;
  p.qk_mul = (float)qk_mul;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (cfg) {   // (STAGES, MAX tiles per split, deterministic merge)
    case 0: return nxsd_go<3, 8, 0>(p, st);
    case 1: return nxsd_go<2, 8, 0>(p, st);
    case 2: return nxsd_go<4, 8, 0>(p, st);
    case 3: return nxsd_go<3, 8, 1>(p, st);    // deterministic slot merge
    case 4: return nxsd_go<2, 8, 1>(p, st);
    case 5: return nxsd_go<3, 8, 2>(p, st);    // PDLC primary (+ C15's _sdpf_epint epilogue)
    case 6: return nxsd_go<2, 8, 2>(p, st);
    case 7: return nxsd_go<4, 8, 2>(p, st);
    default: return -1;
  }
}

'''

# ================= nxsd: item5-nx-vjsd NATIVE sliding decode B16/B32 (prefix _nxsd_ / _NXSD_) =================
# One CUDA launch per call (no PDL epilogue node): grid (NS, B, Hkv/2) x 128 threads, both KV heads per CTA (128-B rows),
# 64-key tiles through a STG-stage cp.async ring, mma.sync m16n8k16 f16 core with E4M3 values, fixed-reference FP32
# partials merged with red.global.add + one acq_rel ticket, last-arriving CTA finalizes (mechanism credit: the public
# vjeux/okc-2026 entry @f35a41e; independent implementation). Same numerics as C15's sd path (see _NXSD_SRC header).
# CPU / interpreter runs keep C15's Triton path (the twin); the GPU path is chosen by shape/config only.
# plan per batch (shape only; string keys so a bench can switch them): splits per (request, KV pair) and the build
# (cfg 0/1/2: one node, red.add + ticket, 3/2/4-stage ring; 3/4: one node, DETERMINISTIC slots, 3/2 stages;
#  5/6/7: native primary + C15 _sdpf_epint PDL epilogue, 3/2/4 stages; all MAXT 8 = at most 8 x 64-key tiles per split)
_NXSD_PLAN = {"b32_ns": 8, "b32_cfg": 5}  # (integ12) sd32 ONLY: H200 mcu nxp_a sd32 -0.98 vs C15 (C19 -0.36/-0.43), sd16 +0.2 vs C19 -> sd16 stays sdfair
_NXSD_MAXT = {0: 8, 1: 8, 2: 8, 3: 8, 4: 8, 5: 8, 6: 8, 7: 8}
_NXSD_PDLC = (5, 6, 7)  # native PRIMARY of C15's two-node form (cached keys, red.add partials) + C15's _sdpf_epint epilogue
_NXSD_DET = (3, 4)  # builds with the deterministic slot merge (workspace: ns slots per (request, KV pair))
_NXSD_MOD = {}
_NXSD_WS = {}


def _nxsd_build():
    m = _NXSD_MOD.get("m")
    if m is None:
        import hashlib, tempfile
        from torch.utils.cpp_extension import load_inline
        cc = torch.cuda.get_device_capability()
        arch = "sm_%d%da" % cc if cc[0] >= 9 else "sm_%d%d" % cc
        num = arch[3:]
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_%s,code=%s" % (num, arch), "-diag-suppress=177,550"]
        sig = "LLLLLLLLLLLLLiiiiiiiidiL"
        name = "nxsd_" + hashlib.md5((_NXSD_SRC + sig + repr(flags)).encode()).hexdigest()[:10]
        ct = {"L": "int64_t", "i": "int", "d": "double"}
        decl = " ".join("%s a%d;" % (ct[c], i) for i, c in enumerate(sig))
        refs = ", ".join("&a%d" % i for i in range(len(sig)))
        call = ", ".join("a%d" % i for i in range(len(sig)))
        cpp = "\n".join([
            "#include <Python.h>", "#include <cstdint>",
            "int nxsd_launch(%s);" % ", ".join(ct[c] for c in sig),
            "static PyObject* py_go(PyObject*, PyObject* args) { %s" % decl,
            '  if (!PyArg_ParseTuple(args, "%s", %s)) return NULL;' % (sig, refs),
            "  int r = nxsd_launch(%s); return PyLong_FromLong(r); }" % call,
            'static PyMethodDef nx_methods[] = {{"go", py_go, METH_VARARGS, ""}, {NULL, NULL, 0, NULL}};',
            'static struct PyModuleDef nx_mod = {PyModuleDef_HEAD_INIT, "%s", NULL, -1, nx_methods};' % name,
            "PyMODINIT_FUNC PyInit_%s(void) { return PyModule_Create(&nx_mod); }" % name])
        kw = dict(name=name, cpp_sources=cpp, cuda_sources=_NXSD_SRC, functions=None, extra_cuda_cflags=flags,
                  extra_cflags=["-O1"], no_implicit_headers=True, verbose=False)
        try:
            m = load_inline(**kw)
        except (PermissionError, OSError):
            kw["build_directory"] = tempfile.mkdtemp(prefix="nxsd_")
            m = load_inline(**kw)
        _NXSD_MOD["m"] = m
    return m


def _nxsd_owns(data):
    cfg = data["config"]
    if _INTERP_MODE or not torch.cuda.is_available() or data["qkv"].device.type != "cuda":
        return False
    B, hq, hkv, P = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    if "b%d_ns" % B not in _NXSD_PLAN or cfg["q_len"] != 1 or cfg["window"] <= 0 or cfg["head_dim"] != 64 or hq != 8 * hkv or hkv % 2:
        return False
    if P <= 0 or (P & (P - 1)) or torch.cuda.get_device_capability(data["qkv"].device)[0] < 9:
        return False
    ntl = -(-cfg["window"] // 64)
    if not (-(-ntl // _NXSD_PLAN["b%d_ns" % B]) <= _NXSD_MAXT[_NXSD_PLAN["b%d_cfg" % B]] and data["qkv"].is_contiguous()
            and data["page_table"].stride(1) == 1):
        return False
    if _NXSD_MOD.get("fail"):
        return False
    try:  # build-failure fallback: any toolchain / load error keeps C15's Triton path for this process
        _nxsd_build()
    except Exception:
        _NXSD_MOD["fail"] = True
        return False
    return True


def _nxsd_kernel_fn(data):
    cfg = data["config"]
    B, hq, hkv, P = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    npair = B * (hkv // 2)
    ns = _NXSD_PLAN["b%d_ns" % B]
    mode = _NXSD_PLAN["b%d_cfg" % B]
    pdlc = mode in _NXSD_PDLC
    nsl = ns if mode in _NXSD_DET else 1
    key = (str(dev), npair, nsl)
    ws = _NXSD_WS.get(key)
    if ws is None:  # zeroed once; the last arriver of every call re-zeroes the accumulator / ticket it used
        ws = (torch.zeros(npair * nsl * 1024, dtype=torch.float32, device=dev),
              torch.zeros(npair * nsl * 32, dtype=torch.float32, device=dev), torch.zeros(npair * 32, dtype=torch.int32, device=dev))
        # (PDLC: ws[1] is used with C15's l layout [npair][16], the first half of the buffer)
        _NXSD_WS[key] = ws
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq_table(cfg["rope_theta"], dev) if cfg["rope_theta"] else torch.zeros(32, dtype=torch.float32, device=dev)
    pt = data["page_table"]
    lp = P.bit_length() - 1
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    rc = _nxsd_build().go(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(), pt.data_ptr(),
                          data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
                          data["v_scale"].data_ptr(), inv.data_ptr(), out.data_ptr(), ws[0].data_ptr(), ws[1].data_ptr(),
                          ws[2].data_ptr(), B, hq, hkv, qkv.shape[-1], pt.stride(0), lp, cfg["window"], ns, qk_mul,
                          _NXSD_PLAN["b%d_cfg" % B], torch.cuda.current_stream(dev).cuda_stream)
    if rc != 0:
        raise RuntimeError("nxsd launch failed: %d" % rc)
    if pdlc:  # C15's PDL epilogue, unchanged: new token (norm / RoPE / E4M3 / cache write / attend), finalize, re-zero
        G = hq // hkv
        R = 2 * G
        RR = _spc_rr(R)
        _sdpf_epint[(npair, R // RR)](qkv, data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"],
                                      data["k_scale"], data["v_scale"], out, ws[0], ws[1], inv, qk_mul,
                                      HQ=hq, HKV=hkv, G=G, R=R, RR=RR, MREF=24.0, NTW=256.0,  # (partials carry P's 2^8)
                                      num_warps=_SPC_WARPS, num_stages=1, launch_pdl=True)
    return out


_NXSD_OLD = kernel_fn


def kernel_fn(data):
    if _nxsd_owns(data):
        return _nxsd_kernel_fn(data)
    return _NXSD_OLD(data)




# ==============================================================================================================
# (item37-fd1 graft _fd1x_) fd1 = full decode B1: the seed's _x6fd__w3_fd_x FIXCH/PDLC path re-expressed as one
# B1-only kernel (same math, same numerics: fixed-reference FP32 partials, FP32 red.add into NC copies, PDL epilogue)
# with switchable plan options and an optional per-CTA %globaltimer trace (diagnostic only; off in production).
# Options (_FD1X_CFG): stages (pipeliner depth), bch (split granularity in keys: chunk = ceil(max_kv/S) rounded up to
# bch instead of BLOCK_N -> every CTA gets ~equal bytes), ptpf (t=0 L2 prefetch of the CTA's whole page-table chunk).
# ==============================================================================================================
_FD1X_CFG = dict(on=True, stages=5, npf=1, nc=4, bch=64, trim=0, ptpf=0, cps=2, warps=4, rr=8, ewarps=4, qf=1, sw=1)
_FD1X_TS = [None]  # diag: int64 [S*16] per-CTA trace buffer (None = off)
_FD1X_TE = [None]  # diag: int64 [epi_ctas*8] epilogue trace buffer
_FD1X_TF = [False]  # diag: per-tile stamps
_FD1X_WS = {}


@triton.jit
def _fd1x_now(HW: tl.constexpr):
    if HW:
        return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1)
    else:
        return tl.full([], 1, tl.int64)


@triton.jit
def _fd1x_clk(HW: tl.constexpr):
    if HW:
        return tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l", [], dtype=tl.int64, is_pure=False, pack=1)
    else:
        return tl.full([], 1, tl.int64)


@triton.jit
def _fd1x_smid(HW: tl.constexpr):
    if HW:
        return tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
    else:
        return tl.full([], 0, tl.int32)


@triton.jit
def _fd1x_after(x, HW: tl.constexpr):
    """%globaltimer read that cannot issue before x is available (predicated on x)."""
    if HW:
        return tl.inline_asm_elementwise(
            "{\n\t.reg .pred p;\n\tsetp.ne.f32 p, $1, $1;\n\t@p mov.u64 $0, 1;\n\t@!p mov.u64 $0, %globaltimer;\n\t}",
            "=l,f", [x], dtype=tl.int64, is_pure=False, pack=1)
    else:
        return (x * 0.0 + 1.0).to(tl.int64)





@triton.jit
def _fd1x_tile_sw(qT, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t, hi, h0, c, c64, qk_scale, lT2, acc_e, acc_o,
                  HKV: tl.constexpr, PAGE: tl.constexpr, LREF: tl.constexpr, HW: tl.constexpr, maxkv, SWPV: tl.constexpr):
    """(fd1 sw) keys-on-M score tile: S^T[keys, rows] = K[keys, 128] . q8^T[128, rows] (sm_90a: native E4M3 wgmma, K read from
    the cp.async smem stage, no K conversion). P.V: SWPV 0 = mma_v2 on P = (P^T)^T; SWPV 1 = O^T += V^T . P^T (keys-on-K)."""
    tc = tl.minimum(t, maxkv - 1)
    if PAGE == 1:
        phys = tl.load(pt_ptr + b * pt_stride + tc).to(tl.int64)
    else:
        phys = tl.load(pt_ptr + b * pt_stride + tc // PAGE).to(tl.int64) * PAGE + tc % PAGE
    row = phys * (HKV * 64) + h0 * 64
    kvm = (t < hi)[:, None]
    k = tl.load(kc_ptr + row[:, None] + c[None, :], mask=kvm, other=0.0)
    st = tl.dot(k, qT)  # [BN, R] fp32
    p = tl.exp2(st * qk_scale - LREF)
    p = tl.where((t < hi)[:, None], p, 0.0)
    lT2 += p
    if HW:
        v16 = tl.load(vc16_ptr + (phys * (HKV * 32) + h0 * 32)[:, None] + c64[None, :], mask=kvm, other=0)
        ve, vo = _x_v_split(v16)
        pb = p.to(tl.bfloat16)
        if SWPV:
            acc_e = tl.dot(tl.trans(ve), pb, acc_e)
            acc_o = tl.dot(tl.trans(vo), pb, acc_o)
        else:
            pbt = tl.trans(pb)
            acc_e = tl.dot(pbt, ve, acc_e)
            acc_o = tl.dot(pbt, vo, acc_o)
    else:
        ve = tl.load(vc_ptr + row[:, None] + 2 * c64[None, :], mask=kvm, other=0.0).to(tl.float32)
        vo = tl.load(vc_ptr + row[:, None] + 2 * c64[None, :] + 1, mask=kvm, other=0.0).to(tl.float32)
        if SWPV:
            acc_e = tl.dot(tl.trans(ve), p, acc_e)
            acc_o = tl.dot(tl.trans(vo), p, acc_o)
        else:
            acc_e = tl.dot(tl.trans(p), ve, acc_e)
            acc_o = tl.dot(tl.trans(p), vo, acc_o)
    return lT2, acc_e, acc_o

@triton.jit
def _fd1x_attn(qkv_ptr, loc_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, ws_o_ptr, ws_ml_ptr, vc16_ptr, ts_ptr, seq_ptr,
               pt_stride, qk_mul, maxkv,
               HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr, S: tl.constexpr,
               BLOCK_N: tl.constexpr, CH: tl.constexpr, NPF: tl.constexpr, NC: tl.constexpr, LREF: tl.constexpr,
               HW: tl.constexpr, VX: tl.constexpr, KX: tl.constexpr, PTPF: tl.constexpr,
               TS: tl.constexpr, TSF: tl.constexpr, QF: tl.constexpr = 0, SW: tl.constexpr = 0):
    _spc_trigger()
    s = tl.program_id(0)
    bp = tl.program_id(1)
    if TS:
        tsb = ts_ptr + (bp * S + s).to(tl.int64) * 16
        tl.store(tsb + 0, _fd1x_now(HW))
        tl.store(tsb + 13, _fd1x_clk(HW))
        tl.store(tsb + 12, _fd1x_smid(HW).to(tl.int64))
    NPAIR: tl.constexpr = HKV // 2
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    R: tl.constexpr = 2 * G
    RPV: tl.constexpr = G
    kvrow: tl.constexpr = HKV * 64
    b = bp // NPAIR
    pair = bp % NPAIR
    h0 = 2 * pair
    c0 = s * CH
    if PTPF:  # t=0 L2 prefetch of this split's page-table chunk (one 128-B line per lane), pinned first by a barrier
        li = tl.arange(0, PTPF)
        pe = tl.minimum(tl.minimum(c0 // PAGE + li * 32, (c0 + CH - 1) // PAGE), (maxkv - 1) // PAGE)
        _x_prefetch(pt_ptr + b * pt_stride + pe, HW)
        tl.debug_barrier()
    r = tl.arange(0, R)
    hh = r // G
    c = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    d = tl.arange(0, 64)
    rowb = qkv_ptr + b.to(tl.int64) * ROW
    qx = tl.load(rowb + (h0 * G + r)[:, None] * 64 + d[None, :]).to(tl.float32)
    last = s == S - 1
    h2 = tl.arange(0, 2)
    kp = rowb + HQ * 64 + h0 * 64 + h2[:, None] * 64 + d[None, :]
    lm = (h2[:, None] >= 0) & last
    kx = tl.load(kp, mask=lm, other=0.0).to(tl.float32)
    vx = tl.load(kp + HKV * 64, mask=lm, other=0.0).to(tl.float32)
    loc = tl.load(loc_ptr + b).to(tl.int64)
    seq = tl.load(seq_ptr + b)
    c1 = tl.minimum(c0 + CH, seq)
    kscale = tl.load(ks_ptr)
    vscale = tl.load(vs_ptr)
    qk_scale = qk_mul * kscale
    cs0 = tl.zeros([1, 64], tl.float32)
    sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]
    nn = tl.arange(0, BLOCK_N)
    if QF:  # (fd1 qf) every load that does not depend on another load leaves at t=0: the CTA barrier keeps the
        # q-norm (which waits for q) from being scheduled ahead of the seq / scale / page-table issue
        tl.debug_barrier()
    if NPF > 0:  # L2 prefetch of the first NPF tiles' K/V rows (clamped to this split's chunk)
        tp = c0 + tl.arange(0, NPF * BLOCK_N)
        tpc = tl.minimum(tp, tl.minimum(c0 + CH, maxkv) - 1)
        if PAGE == 1:
            ph = tl.load(pt_ptr + b * pt_stride + tpc)
        else:
            ph = tl.load(pt_ptr + b * pt_stride + tpc // PAGE) * PAGE + tpc % PAGE
        ph = tl.maximum(ph, 0).to(tl.int64) * kvrow + h0 * 64
        _x_prefetch(kc_ptr + ph, HW)
        _x_prefetch(vc_ptr + ph, HW)
    lT = tl.zeros([R, BLOCK_N], tl.float32)
    acc_e = tl.zeros([R, 64], tl.float32)
    acc_o = tl.zeros([R, 64], tl.float32)
    qn = _norm_rope_x(qx, qx, d, False, cs0, cs0)
    q8 = _x6fd__to_e4m3(tl.reshape(tl.where(sel, tl.broadcast_to(qn[:, None, :], (R, 2, 64)), 0.0), (R, 128)))
    if HW and KX:
        qop = q8.to(tl.float16)
        qks = qk_scale * 256.0
    else:
        qop = q8
        qks = qk_scale
    if TS:
        m0 = (r[:, None] == 0) & (d[None, :] == 0)
        tl.store(tsb + 1 + 0 * (r[:, None] + d[None, :]), _fd1x_after(qn, HW), mask=m0)
    if TSF:
        mt = (r[:, None] == 0) & (nn[None, :] == 0)
    if SW:  # (fd1 sw) keys-on-M tiles
        qT = tl.trans(q8)
        lT2 = tl.zeros([BLOCK_N, R], tl.float32)
        if SW == 2:
            acc_e2 = tl.zeros([64, R], tl.float32)
            acc_o2 = tl.zeros([64, R], tl.float32)
        for t0 in range(c0, c0 + CH, BLOCK_N):
            if SW == 2:
                lT2, acc_e2, acc_o2 = _fd1x_tile_sw(qT, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c, c64,
                                                    qks, lT2, acc_e2, acc_o2, HKV, PAGE, LREF, HW, maxkv, 1)
            else:
                lT2, acc_e, acc_o = _fd1x_tile_sw(qT, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c, c64,
                                                  qks, lT2, acc_e, acc_o, HKV, PAGE, LREF, HW, maxkv, 0)
        l = tl.sum(lT2, 0)
        if SW == 2:
            acc_e = tl.trans(acc_e2)
            acc_o = tl.trans(acc_o2)
    else:
        for t0 in range(c0, c0 + CH, BLOCK_N):  # trip count = CH / BLOCK_N (shape): masked, pipelined
            lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c, c64,
                                       qks, lT, acc_e, acc_o, HKV, PAGE, 2, LREF, HW, VX, KX, maxkv)
            if TSF:
                ti = (t0 - c0) // BLOCK_N
                tl.store(tsb + 2 + ti + 0 * (r[:, None] + nn[None, :]), _fd1x_after(lT, HW), mask=mt & (ti < 8))
        l = tl.sum(lT, 1)
    acc = tl.reshape(tl.join(acc_e, acc_o), (R, 128))
    if TS:
        tl.store(tsb + 10 + 0 * r, _fd1x_after(l, HW), mask=r == 0)
        tl.store(tsb + 14, _fd1x_clk(HW))
        tl.store(tsb + 15, ((c1 - c0 + BLOCK_N - 1) // BLOCK_N).to(tl.int64))
    if last:
        kn = _x6fd__to_e4m3(_norm_rope_x(kx, kx, d, False, cs0, cs0) / kscale)
        vn = _x6fd__to_e4m3(vx / vscale)
        dst = loc * kvrow + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 128))
        vf = tl.reshape(vn.to(tl.float32), (1, 128))
        pn = tl.exp2(tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale - LREF)
        l = l + pn
        acc = acc + pn[:, None] * vf
    o = tl.sum(tl.where(sel, tl.reshape(acc, (R, 2, 64)), 0.0), axis=1)
    cp = (s % NC).to(tl.int64)
    ri = (bp.to(tl.int64) * NC + cp) * R + r
    tl.atomic_add(ws_o_ptr + ri[:, None] * 64 + d[None, :], o, sem="relaxed", scope="gpu")
    tl.atomic_add(ws_ml_ptr + ri, l, sem="relaxed", scope="gpu")
    if TS:
        tl.store(tsb + 11 + 0 * r, _fd1x_after(l, HW), mask=r == 0)


@triton.jit
def _fd1x_wait_after(x, HW: tl.constexpr):
    """griddepcontrol.wait that cannot issue before the scalar x is computed (both predicated copies wait)."""
    if HW:
        tl.inline_asm_elementwise(
            "{\n\t.reg .pred p;\n\tsetp.ne.f32 p, $1, $1;\n\t@p griddepcontrol.wait;\n\t@!p griddepcontrol.wait;\n\tmov.u32 $0, 0;\n\t}",
            "=r,f", [x], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _fd1x_epi(qkv_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, te_ptr,
              HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, NC: tl.constexpr, RR: tl.constexpr,
              TS: tl.constexpr, HW: tl.constexpr, EL: tl.constexpr = 0):
    bp = tl.program_id(0)
    if TS:
        teb = te_ptr + (bp * tl.num_programs(1) + tl.program_id(1)).to(tl.int64) * 8
        tl.store(teb + 0, _fd1x_now(HW))
        tl.store(teb + 4, _fd1x_smid(HW).to(tl.int64))
    R: tl.constexpr = 2 * G
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    r = tl.program_id(1) * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    b = bp // (HKV // 2)
    qh = (bp % (HKV // 2)) * R + r
    gt = tl.load(qkv_ptr + b.to(tl.int64) * ROW + HQ * 64 + 2 * HKV * 64 + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    vscale = tl.load(vs_ptr)
    if EL:  # gate sigmoid evaluated before the dependency wait (the wait is predicated on a sum of it)
        sg = tl.sigmoid(gt)
        _fd1x_wait_after(tl.sum(tl.sum(sg, 1), 0), HW)
    else:
        _spc_wait()
    if TS:
        tl.store(teb + 1, _fd1x_now(HW))
    ci = tl.arange(0, NC)
    ri = (bp.to(tl.int64) * NC + ci)[:, None] * R + r[None, :]
    ap = wa_ptr + ri[:, :, None] * 64 + d[None, None, :]
    lp = wl_ptr + ri
    A3 = tl.load(ap, cache_modifier=".cg")
    L3 = tl.load(lp, cache_modifier=".cg")
    LS = tl.sum(L3, 0)
    A = tl.sum(A3, 0)
    if TS:
        tl.store(teb + 2 + 0 * r, _fd1x_after(LS, HW), mask=r == tl.program_id(1) * RR)
    tl.debug_barrier()
    tl.store(ap, tl.zeros([NC, RR, 64], tl.float32))
    tl.store(lp, tl.zeros([NC, RR], tl.float32))
    o = A * (vscale / tl.where(LS > 0, LS, 1.0))[:, None]
    o *= tl.rsqrt(tl.sum(o * o, 1) / 64.0 + 1e-5)[:, None]
    if EL:
        o *= sg
    else:
        o *= tl.sigmoid(gt)
    tl.store(out_ptr + b.to(tl.int64) * HQ * 64 + qh[:, None] * 64 + d[None, :], o.to(tl.bfloat16))
    if TS:
        tl.store(teb + 3 + 0 * r, _fd1x_after(tl.sum(o, 1), HW), mask=r == tl.program_id(1) * RR)


def _fd1x_owns(cfg):
    return bool(_FD1X_CFG.get("on") and _x6fd_owns(cfg) and cfg["batch"] == 1 and _w3_cls(cfg) == "small")


def _fd1x_plan(cfg, max_kv, dev, fd=None):
    fd = _FD1X_CFG if fd is None else fd
    hkv = cfg["num_kv_heads"]
    groups = cfg["batch"] * (hkv // 2)
    BN = int(fd.get("bn", 64))
    ctas = max(1, int(fd["cps"] * (fd.get("sms") or _x6fd__w3_num_sms(dev))))
    S = max(1, min(ctas // groups, triton.cdiv(max_kv, BN)))
    q = max(1, int(fd.get("bch", BN)))
    CH = triton.cdiv(triton.cdiv(max_kv, S), q) * q
    if fd.get("trim"):
        S = triton.cdiv(max_kv, CH)  # (no all-empty splits)
    return S, BN, CH


def _fd1x_kernel_fn(data):
    fd = _FD1X_CFG
    cfg = data["config"]
    B = cfg["batch"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    groups = B * (hkv // 2)
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    assert qkv.is_contiguous() and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
    max_kv = pt.shape[1] * cfg["page_size"]
    S, BN, CH = _fd1x_plan(cfg, max_kv, dev)
    NC = max(1, min(int(fd["nc"]), S))
    R = 2 * G
    key = ("fd1x", str(dev), B, hq, hkv, NC)
    ws = _FD1X_WS.get(key)
    if ws is None:  # once per shape; red.add accumulators self-resetting (zeroed by the epilogue)
        ws = (torch.zeros((groups * NC * R * 64,), dtype=torch.float32, device=dev),
              torch.zeros((groups * NC * R,), dtype=torch.float32, device=dev))
        _FD1X_WS[key] = ws
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * _x6fd_LOG2E
    HW = not _x6fd__INTERP and dev.type == "cuda"
    ts = _FD1X_TS[0]
    te = _FD1X_TE[0]
    _fd1x_attn[(S, groups)](qkv, data["cache_loc"], pt, data["k_cache"], data["v_cache"], data["k_scale"],
                            data["v_scale"], ws[0], ws[1], data["v_cache"].view(torch.int16),
                            ts if ts is not None else ws[1], data["seq_lens"], pt.stride(0), qk_mul, max_kv,
                            HQ=hq, HKV=hkv, G=G, PAGE=cfg["page_size"], S=S, BLOCK_N=BN, CH=CH,
                            NPF=int(fd["npf"]), NC=NC, LREF=16.0, HW=HW, VX=True, KX=False,
                            PTPF=triton.next_power_of_2(triton.cdiv(CH // cfg["page_size"], 32) + 1) if fd["ptpf"] else 0,
                            TS=ts is not None, TSF=bool(ts is not None and _FD1X_TF[0]), QF=int(fd.get("qf", 0)), SW=int(fd.get("sw", 0)),
                            num_warps=fd["warps"], num_stages=fd["stages"])
    RR = min(int(fd["rr"]), R)
    pdl = {} if _INTERP_MODE else dict(launch_pdl=True)
    _fd1x_epi[(groups, R // RR)](qkv, data["v_scale"], out, ws[0], ws[1], te if te is not None else ws[1],
                                 HQ=hq, HKV=hkv, G=G, NC=NC, RR=RR, TS=te is not None, HW=HW, EL=int(fd.get("el", 0)),
                                 num_warps=fd["ewarps"], num_stages=1, **pdl)
    return out


_FD1X_OLD = kernel_fn


def _fd1x_full_nc(data):
    # (item37-f71 repair r1, item21 cycle-14 verdict): admit only the inherited multi-split arm S >= 4 (NC = 4, power-of-two copy
    # extent, same NC-copy FP32 lineage as C15); S < 4 (short contexts: NC 3 / NC 1 single-producer) stays on C15's route.
    cfg = data["config"]
    S = _fd1x_plan(cfg, data["page_table"].shape[1] * cfg["page_size"], data["qkv"].device)[0]
    return S >= 4 and max(1, min(int(_FD1X_CFG["nc"]), S)) == 4


def kernel_fn(data):
    if _fd1x_owns(data["config"]) and _fd1x_full_nc(data):
        return _fd1x_kernel_fn(data)  # (item37-fd1) full decode B1
    return _FD1X_OLD(data)
# ===================== end item37-fd1 `_fd1x_` =====================


# ================= (attnharvest graft, item12-scout7) item37 C17 RA7 ring-alias on fv16/fv32 (item37-fresh-ringalias N16, credit item37):
# C17 8c572e0c's `_l8__*` source hunks applied to C19's C15-identical `_l8__*` region (12 hunks, positions verified by context);
# fv16/fv32 routed back from sp5 r2hoist `_fv1k__ver` to the RA7 `_l8__ver` (the two edit the same prologue/ring; not combined).
_L8_CFG['alias'] = True
_L8_CFG['stages'] = 6
_L8H_BATCHES = ()

@_sdg.jit
def _sv1g_pv(qkv_ptr,pos_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,out_ptr,wa_ptr,wl_ptr,cnt_ptr,
              pt_stride,qk_mul,inv_ptr,npt,HQ:_sdg_gl.constexpr,HKV:_sdg_gl.constexpr,S:_sdg_gl.constexpr,PAGE:_sdg_gl.constexpr,
              WINDOW:_sdg_gl.constexpr,HOP:_sdg_gl.constexpr,PDLC:_sdg_gl.constexpr=0,MU:_sdg_gl.constexpr=1,SQF:_sdg_gl.constexpr=0,NC:_sdg_gl.constexpr=1):
    s=_sdg_gl.program_id(0);bp=_sdg_gl.program_id(1)
    if PDLC:  # (b1chain) let the PDL-chained _spc_epi launch now
        _sdg_gl.inline_asm_elementwise('griddepcontrol.launch_dependents;\n\tmov.u32 $0,0;','=r',[],dtype=_sdg_gl.int32,is_pure=False,pack=1)
    b=bp//(HKV*2);h=(bp//2)%HKV;rh=bp%2
    ROW:_sdg_gl.constexpr=(2*HQ+2*HKV)*64
    KVROW:_sdg_gl.constexpr=HKV*64
    BQ:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,4],[4,8],[4,1],[1,0])
    qr=_sdg_gl.arange(0,32,layout=_sdg_gl.SliceLayout(1,BQ))
    d=_sdg_gl.arange(0,64,layout=_sdg_gl.SliceLayout(0,BQ))
    n=_sdg_gl.arange(0,64,layout=_sdg_gl.SliceLayout(1,BQ))
    lj=rh*4+qr//8;qh=h*8+qr%8;tok=(b*8+lj).to(_sdg_gl.int64)
    qp=qkv_ptr+tok[:,None]*ROW+qh[:,None]*64+d[None,:]
    qx=_sdg_gl.load(qp).to(_sdg_gl.float32);qxp=_sdg_gl.load(qp+((d^1)-d)[None,:]).to(_sdg_gl.float32)
    gt=_sdg_gl.load(qkv_ptr+tok[:,None]*ROW+(HQ*64+2*HKV*64)+qh[:,None]*64+d[None,:]).to(_sdg_gl.float32)
    ks=_sdg_gl.load(ks_ptr);vs=_sdg_gl.load(vs_ptr);scale=qk_mul*ks
    pred=npt*PAGE-8;plo=_sdg_gl.maximum(pred-(WINDOW-1),0)
    pc0=_sdg_gl.minimum(plo+s*64,pred);pc1=_sdg_gl.minimum(pc0+64,pred);tp=pc0+n
    pp=_sdg_gl.load(pt_ptr+b*pt_stride+tp//PAGE,mask=tp<pc1,other=0).to(_sdg_gl.int64)*PAGE+tp%PAGE
    seq=_sdg_gl.load(seq_ptr+b);lo=_sdg_gl.maximum(seq-(WINDOW-1),0)
    if SQF:  # (b1chain) RoPE positions + inv_freq at t=0 (pinned): the q rmsnorm/RoPE then runs in the K/V gather shadow
        BT0:_sdg_gl.constexpr=_sdg_gl.BlockedLayout([1,1],[1,32],[4,1],[1,0])
        r40=_sdg_gl.arange(0,4,layout=_sdg_gl.SliceLayout(1,BT0));r160=_sdg_gl.arange(0,16,layout=_sdg_gl.SliceLayout(1,BT0))
        iv0=_sdg_gl.load(inv_ptr+_sdg_gl.arange(0,32,layout=_sdg_gl.SliceLayout(0,BT0)))
        pq0=_sdg_gl.load(pos_ptr+b*8+rh*4+r40)
        pn0=_sdg_gl.load(pos_ptr+b*8+r160,mask=(r160<8)&(s==S),other=0)
        if SQF==2:  # new-token CTA's 8 new K/V rows + cache locations at t=0 too (masked to s==S)
            ci0=_sdg_gl.arange(0,16,layout=_sdg_gl.SliceLayout(1,BQ));cv0=(ci0<8)&(s==S)
            kp0=qkv_ptr+(b*8+ci0).to(_sdg_gl.int64)[:,None]*ROW+HQ*64+h*64+d[None,:]
            kx0=_sdg_gl.load(kp0,mask=cv0[:,None],other=0.);kxp0=_sdg_gl.load(kp0+((d^1)-d)[None,:],mask=cv0[:,None],other=0.)
            vx0=_sdg_gl.load(kp0+HKV*64,mask=cv0[:,None],other=0.)
            loc0=_sdg_gl.load(loc_ptr+b*8+ci0,mask=cv0,other=0)
        _sdg_gl.barrier()
    rstart=_sdg_gl.maximum(seq+lj-(WINDOW-1),0)
    c0=_sdg_gl.minimum(lo+s*64,seq);c1=_sdg_gl.minimum(c0+64,seq);t=c0+n
    if (c0==pc0)&(c1==pc1):phys=pp
    else:phys=_sdg_gl.load(pt_ptr+b*pt_stride+t//PAGE,mask=t<c1,other=0).to(_sdg_gl.int64)*PAGE+t%PAGE
    ko=phys[:,None]*KVROW+h*64+d[None,:]
    k=_sdg_gl.load(kc_ptr+ko,mask=(t<c1)[:,None],other=0.)
    v=_sdg_gl.load(vc_ptr+ko,mask=(t<c1)[:,None],other=0.)
    if SQF:
        cs,sn=_svg_csv(pq0,iv0,32,8,BQ,MU)
    else:
        cs,sn=_svg_cs(pos_ptr,b*8+rh*4,4,32,8,4,inv_ptr,BQ,MU)
    q8=_sdg_round(_svg_norm(qx,qxp,d,cs,sn))
    m=_sdg_gl.full((32,),-1e30,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ))
    l=_sdg_gl.full((32,),0.,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ))
    acc=_sdg_gl.full((32,64),0.,_sdg_gl.float32,BQ)
    if s==S:
        ci=_sdg_gl.arange(0,16,layout=_sdg_gl.SliceLayout(1,BQ));cv=ci<8
        ctok=(b*8+ci).to(_sdg_gl.int64)
        kp=qkv_ptr+ctok[:,None]*ROW+HQ*64+h*64+d[None,:]
        if SQF==2:
            kx=kx0.to(_sdg_gl.float32);kxp=kxp0.to(_sdg_gl.float32);vx=vx0.to(_sdg_gl.float32)
        else:
            kx=_sdg_gl.load(kp,mask=cv[:,None],other=0.).to(_sdg_gl.float32)
            kxp=_sdg_gl.load(kp+((d^1)-d)[None,:],mask=cv[:,None],other=0.).to(_sdg_gl.float32)
            vx=_sdg_gl.load(kp+HKV*64,mask=cv[:,None],other=0.).to(_sdg_gl.float32)
        if SQF:
            cn,sn0=_svg_csv(pn0,iv0,16,1,BQ,MU)
        else:
            cn,sn0=_svg_cs(pos_ptr,b*8,16,16,1,8,inv_ptr,BQ,MU)
        kn=_sdg_round(_svg_norm(kx,kxp,d,cn,sn0)/ks);vn=_sdg_round(vx/vs)
        if SQF==2:
            loc=loc0.to(_sdg_gl.int64)
        else:
            loc=_sdg_gl.load(loc_ptr+b*8+ci,mask=cv,other=0).to(_sdg_gl.int64)
        dst=loc[:,None]*KVROW+h*64+d[None,:]
        _sdg_gl.store(kc_ptr+dst,kn,mask=cv[:,None]&(rh==0));_sdg_gl.store(vc_ptr+dst,vn,mask=cv[:,None]&(rh==0))
        # Small new-token causal block: legacy FP8 M32/N16 + FP16 M32/N64 (not padded M64 wgmma).
        sc=_svg_mma(q8,_sdg_gl.permute(kn,(1,0)),32,16,64,8,False)*scale
        sc=_sdg_gl.convert_layout(sc,BQ)
        cc=_sdg_gl.arange(0,16,layout=_sdg_gl.SliceLayout(0,BQ))
        ok=(cc[None,:]<8)&(cc[None,:]<=lj[:,None])&((seq+cc[None,:])>=rstart[:,None])
        sc=_sdg_gl.where(ok,sc,float('-inf'))
        m=_sdg_gl.maximum(_sdg_gl.max(sc,1),-1e30);p=_sdg_gl.exp2(sc-m[:,None]);l=_sdg_gl.sum(p,1)
        acc=_svg_mma(p.to(_sdg_gl.float16),vn.to(_sdg_gl.float16),32,64,16,16,False)
        acc=_sdg_gl.convert_layout(acc,BQ)
    elif c0<c1:
        st=_svg_mma(k,_sdg_gl.permute(q8,(1,0)),64,32,64,8,HOP)*scale
        st=_sdg_gl.convert_layout(_sdg_gl.permute(st,(1,0)),BQ)
        tt=_sdg_gl.convert_layout(t,_sdg_gl.SliceLayout(0,BQ))
        st=_sdg_gl.where((tt[None,:]<c1)&(tt[None,:]>=rstart[:,None]),st,float('-inf'))
        m=_sdg_gl.maximum(_sdg_gl.max(st,1),-1e30);p=_sdg_gl.exp2(st-m[:,None]);l=_sdg_gl.sum(p,1)
        pv=_sdg_pvt(v.to(_sdg_gl.float16),_sdg_gl.permute(p.to(_sdg_gl.float16),(1,0)),32,HOP)
        acc=_sdg_gl.convert_layout(_sdg_gl.permute(pv,(1,0)),BQ)
    f=_sdg_gl.exp2(_sdg_gl.minimum(m-24.,100.))
    ap=wa_ptr+(bp.to(_sdg_gl.int64)*32+qr)[:,None]*64+d[None,:]
    if NC>1:  # (b1chain nc) split s accumulates into partial copy s % NC
        ap=ap+(s%NC).to(_sdg_gl.int64)*(4*32*64)
    lp=wl_ptr+bp*32+qr;cp=cnt_ptr+bp*32
    if NC>1:
        lp=lp+(s%NC)*(4*32)
    _sdg_gl.atomic_add(ap,acc*f[:,None],sem='relaxed',scope='gpu');_sdg_gl.atomic_add(lp,l*f,sem='relaxed',scope='gpu')
    if not PDLC:
        _sdg_gl.inline_asm_elementwise('fence.acq_rel.gpu;\n\tmov.u32 $0,0;','=r',[],dtype=_sdg_gl.int32,is_pure=False,pack=1)
        _sdg_gl.barrier();arr=_sdg_gl.atomic_add(cp,1,sem='acquire',scope='gpu')
        if arr==S:
            _sdg_gl.barrier();A=_sdg_gl.load(ap,cache_modifier='.cg');LS=_sdg_gl.load(lp,cache_modifier='.cg')
            _sdg_gl.barrier();_sdg_gl.store(ap,_sdg_gl.full((32,64),0.,_sdg_gl.float32,BQ))
            _sdg_gl.store(lp,_sdg_gl.full((32,),0.,_sdg_gl.float32,_sdg_gl.SliceLayout(1,BQ)));_sdg_gl.store(cp,0)
            o=A*(vs/_sdg_gl.where(LS>0,LS,1.))[:,None]
            o=o*_sdg_gl.rsqrt(_sdg_gl.sum(o*o,1)/64.+1e-5)[:,None];o=o/(1.+_sdg_gl.exp(-gt))
            _sdg_gl.store(out_ptr+tok[:,None]*HQ*64+qh[:,None]*64+d[None,:],o.to(_sdg_gl.bfloat16))


# item5-hs-sv1g: paired H200 lfa win on sv1; loaded-V shared orientation + unpinned query prologue.
_SV1G_OLD=kernel_fn
_SV1G_WS={}
def kernel_fn(data):
    cfg=data['config']
    own=(cfg['batch']==1 and cfg['q_len']==8 and cfg['num_q_heads']==16 and cfg['num_kv_heads']==2 and cfg['window']>0)
    if not own or _INTERP_MODE:return _SV1G_OLD(data)
    dev=data['qkv'].device;pt=data['page_table'];page=cfg['page_size']
    S=max(1,triton.cdiv(min(cfg['window']-1,pt.shape[1]*page),64))
    key=(str(dev),S)
    ws=_SV1G_WS.get(key)
    if ws is None:
        ws=(torch.zeros(2*128*64,dtype=torch.float32,device=dev),torch.zeros(2*128,dtype=torch.float32,device=dev),torch.zeros(128,dtype=torch.int32,device=dev))
        _SV1G_WS[key]=ws
    out=torch.empty((1,8,1024),dtype=torch.bfloat16,device=dev)
    args=(data['qkv'],data['positions'],data['cache_loc'],data['seq_lens'],pt,data['k_cache'],data['v_cache'],data['k_scale'],data['v_scale'],out,*ws,pt.stride(0),cfg['qk_scale_factor']*cfg['sm_scale']*LOG2E,_inv_freq_table(cfg['rope_theta'],dev),pt.shape[1])
    _sv1g_pv[(S+1,4)](*args,HQ=16,HKV=2,S=S,PAGE=page,WINDOW=cfg['window'],HOP=torch.cuda.get_device_capability(dev)[0]==9,PDLC=1,NC=2,SQF=0,num_warps=4,num_stages=1)
    _spc_epi[(4,4)](data['qkv'],data['v_scale'],out,ws[0],ws[1],KIND=1,L=8,HQ=16,HKV=2,G=8,NRH=2,R=32,LST=32,CNTL=False,FSIG=False,RR=8,NC=2,NCA=8192,NCL=128,num_warps=4,num_stages=1,launch_pdl=True)
    return out


# ===== (item10-hs-xsv-r2) sv32 plan pin: primary maxnreg 112 (117 -> 112 regs, 0 spill, same SASS schedule; 4 x 112 x 128 regs
# leave room for a co-resident epilogue CTA) + _svpf_new_epi with 8 rows per CTA (512 CTAs, 40 regs). H200 job
# item10-hs-xsv-r2-1029033219-rrw: sv32 -0.53 us paired vs C21 (ci90 [-0.59, -0.43]; r112 alone -0.27). Config-only, B == 32.
_SVPF_CFG[32]['maxnreg'] = 112
_XSV_RR = {32: 8}


# ==============================================================================================================
# (item40-ln-at-sd graft _lnx_) sd32 = sliding decode B32: C21's native nxsd PDLC primary re-expressed as `lnx` with the
# ADDRESS-DIET copy map (thread copies rows 4*(tid>>3)+k of each 64-key tile: its 4 page ids by one LDS.128, one 32-bit
# byte offset per row shared by K and V; page size 1 / 128-B rows / pool < 2 GiB only, else C21). Same math, numerics,
# partial layout and C21's unchanged `_sdpf_epint` PDL epilogue. sm_90a hot loop 525 -> 388 SASS instr per tile per thread.
# + lane LLM variants r315 / r404 (r404 = r315 + tile-0 copies as one explicit issue block, split geometry hoisted into
# the seq/ids shadows; gpt-6.1-sol). s4 paired sweep item40-ln-at-sd-1029103304-zlf (okc-h200-w2, 4 pairs): r404 -0.47 us
# [-0.56, -0.43] (-5.0 %), r315 -0.41 (-4.3 %). Earlier: r315 (q prologue after the first K/V issue, precomputed copy offsets). H200 paired ABAB sweep
# item40-ln-at-sd-1029090648-hbq (okc-h200-w2, 8 pairs): sd32 r315 -0.41 us [-0.46, -0.30] (-4.4 %); AD alone -0.23 (-2.5 %). Lane item40-ln-at-sd (/shared/item40/lanes/ln-at-sd/); nxsd credit item5-nx-vjsd.
# ==============================================================================================================
_LNX_SRC = r'''// lnx: ln-at-sd lane native sliding-window DECODE primary (q_len 1), PDLC mode only (C21's two-node form: this primary +
// C21's unchanged Triton `_sdpf_epint` PDL epilogue: new token, finalize, re-zero).
// Derived from C21's nxsd (builder item5-nx-vjsd; mechanism credit public vjeux/okc-2026 @f35a41e). Lane item40-ln-at-sd.
// Grid (NS, B, Hkv/2), 128 threads (= one warpgroup). CTA = (request b, KV-head pair, split s): cached keys [start, end) of
// the window [lo, seq). Numerics (= C21 sd): q -> rmsnorm -> RoPE -> E4M3 (reference point); QK^T of E4M3 values with FP32
// accumulation; FP32 scores x qk_mul*k_scale (log2 units); FP32 exp2 online softmax; FP32 row sums of unrounded P; P -> f16
// only as the PV operand (P = 2^(s - m + 8) in [0, 256]); V E4M3 -> f16 exact; FP32 accumulation; partials o*2^(m-MREF),
// l*2^(m-MREF) -> red.global.add (inherited fixed-reference form, same quantities as C21) into C21's zeroed workspace.
// Template knobs (structural):
//   WG = 0: C21 math (warp = (KV head, key half), mma.sync m16n8k16 f16 for QK with M = 8 used q heads of 16).
//   WG = 1: KEYS-AS-M FP8 QK on wgmma m64n8k32 e4m3 (A = K rows from registers via one LDS.128 per key row, no E4M3->f16
//           conversion of K, B = q E4M3 in smem), warp w = keys 16w..16w+15 of every tile for BOTH KV heads; P^T -> P by
//           movmatrix.trans; PV on mma.sync f16 as C21; 4-warp merge in smem in fixed order (deterministic) -> red.add.
//   KVS = 1: K and V of a tile in separate cp.async groups (QK + softmax of tile i overlap the arrival of V(i)).
//   EXF = 1: ex2.approx.ftz (C21's form); 0: ex2.approx (no flush to zero).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace lnx {

#define NXD __device__ __forceinline__

struct Params {
  const uint16_t* qkv;
  const int* seq_lens;
  const int* pt;
  const uint8_t* kc;
  const uint8_t* vc;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  float* ws_acc;              // [B*pairs, 16, 64]
  float* ws_l;                // [B*pairs, 16]
  int B, Hq, Hkv, ld, pt_stride, lp, window, ns, row_bytes;
  float qk_mul;
};

constexpr int NT = 128;
constexpr int TK = 64;
constexpr int TB = TK * 128;
constexpr float MREF = 24.0f;
constexpr float PSH = 8.0f;

template <int STG, int MAXT>
struct Smem {
  uint8_t k[STG][TB];
  uint8_t v[STG][TB];
  int ids[MAXT][TK];
  uint16_t qs[16][72];               // (WG 0) e4m3-rounded q as f16
  uint8_t qb[2][512];                // (WG 1) wgmma B: per KV head 8 q heads x 64 B, core-matrix (8 x 16 B) interleaved
};

NXD uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
NXD void cpa16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
NXD void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> NXD void cpa_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
NXD int ldg_i32(const int* p) { int v; asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
NXD float ldg_f32(const float* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
NXD uint4 ldg_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
NXD void red_f4(float* p, float a, float b, float c, float d) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
NXD void red_f1(float* p, float a) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(p), "f"(a) : "memory"); }
NXD void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
template <int EXF> NXD float ex2(float x) {
  float y;
  if constexpr (EXF) asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  else asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
NXD float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
NXD float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
NXD uint32_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
NXD uint32_t e4_h2(uint32_t w16) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)w16));
  return r;
}
NXD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
NXD uint32_t h2pack(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
NXD uint32_t movt(uint32_t x) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x)); return r; }
NXD void mma16(float* d, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {   // rows g+8 of A are zero
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
// wgmma m64n8k32 e4m3 x e4m3 -> f32, A from registers (K-major fragment, rows 16w + g (+8)), B by descriptor
NXD void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
NXD void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
NXD void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int SCALE_D>
NXD void wg_qk(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (SCALE_D == 0)   // D = A B (no accumulator input: no zero-fill of d)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 0, 1, 1;\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  else
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
// smem matrix descriptor: no swizzle (interleaved 8 x 16-B core matrices); LBO = SBO = 128 B (N = 8: one core-matrix row group,
// so the stride-dimension offset is unused; both fields carry the K-direction stride)
NXD uint64_t wg_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3fff);
  d |= (uint64_t)((128 >> 4) & 0x3fff) << 16;
  d |= (uint64_t)((128 >> 4) & 0x3fff) << 32;
  return d;
}
NXD void rope_cs(float a, float& c, float& s) {
  const float k = floorf(fmaf(a, 0.15915493667125702f, 0.5f));
  float r = fmaf(-k, 6.28125f, a);
  r = fmaf(-k, 0.0019353071693331003f, r);
  r = fmaf(-k, 1.0253131677018246e-11f, r);
  asm("cos.approx.ftz.f32 %0, %1;" : "=f"(c) : "f"(r));
  asm("sin.approx.ftz.f32 %0, %1;" : "=f"(s) : "f"(r));
}
NXD uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }

template <int STG, int MAXT, int WG, int KVS, int EXF, int AD = 0>
__global__ void __launch_bounds__(NT) lnx_kernel(const __grid_constant__ Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ __align__(1024) uint8_t smraw[];
  Smem<STG, MAXT>& S = *reinterpret_cast<Smem<STG, MAXT>*>(smraw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  const int pairs = p.Hkv >> 1, bp = b * pairs + pair;
  const int seq = ldg_i32(p.seq_lens + b);
  const int qr = tid >> 3, part = tid & 7;
  const uint16_t* row = p.qkv + (size_t)b * p.ld;
  const uint4 qraw = ldg_v4(row + (16 * pair + qr) * 64 + part * 8);
  const float4 ivf = *reinterpret_cast<const float4*>(p.inv_freq + part * 4);
  const float ksc = ldg_f32(p.k_scale);
  float* wsA = p.ws_acc + (size_t)bp * 1024;
  if (tid < 32) pf_l2(wsA + tid * 32);
  else if (tid == 32) pf_l2(p.ws_l + (size_t)bp * 16);
  const int lo = seq + 1 > p.window ? seq + 1 - p.window : 0;
  const int n_keys = seq - lo;
  const int ntl = (n_keys + TK - 1) / TK;
  const int ct = (ntl + p.ns - 1) / p.ns;
  const int start = lo + s * ct * TK;
  const int end = min(seq, start + ct * TK);
  if (start >= end) return;
  const int T = (end - start + TK - 1) / TK;
  const int c8 = tid & 7, r0 = tid >> 3;
  const int* ptr = p.pt + (size_t)b * p.pt_stride;
#pragma unroll
  for (int k = 0; k < MAXT / 2; ++k) {
    const int e = tid + NT * k, pos = start + e;
    if (e < T * TK && pos < end)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su32(&S.ids[0][0] + e)), "l"(ptr + (pos >> p.lp)) : "memory");
  }
  cpa_commit();
  const uint32_t col = (uint32_t)(pair * 128 + c8 * 16);
  // AD 0: C21 copy map (thread chunk c8 of rows r0 + 16 k, 64-bit row math per copy).
  // AD 1 (address diet; host-dispatched only for page size 1, Hkv 2 (128-B rows), pool < 2^32 B): thread chunk c8 of rows
  // 4 (tid >> 3) + k (k = 0..3; one warp instruction still moves 4 whole 128-B rows), the 4 page ids by one LDS.128, one 32-bit
  // byte offset per row shared by K and V.
  auto issue_kv = [&](int x, int st, bool dk, bool dv) {
    if constexpr (AD) {
      const int rb = 4 * (tid >> 3);
      const int4 i4 = *reinterpret_cast<const int4*>(&S.ids[x][rb]);
      const int iv[4] = {i4.x, i4.y, i4.z, i4.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = rb + k;
        const bool cached = start + x * TK + r < end;
        const uint32_t off = (cached ? (uint32_t)iv[k] * 128u : 0u) + (uint32_t)(c8 * 16);
        const uint32_t so = swz(r, c8);
        if (dk) cpa16(su32(&S.k[st][0]) + so, p.kc + off, cached ? 16 : 0);
        if (dv) cpa16(su32(&S.v[st][0]) + so, p.vc + off, cached ? 16 : 0);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = r0 + 16 * k, pos = start + x * TK + r;
        const bool cached = pos < end;
        const size_t rw = cached ? ((size_t)S.ids[x][r] << p.lp) + (size_t)(pos & ((1 << p.lp) - 1)) : 0;
        if (dk) cpa16(su32(&S.k[st][0]) + swz(r, c8), p.kc + rw * p.row_bytes + col, cached ? 16 : 0);
        if (dv) cpa16(su32(&S.v[st][0]) + swz(r, c8), p.vc + rw * p.row_bytes + col, cached ? 16 : 0);
      }
    }
  };
  auto issue = [&](int x, int st) {   // one tile: (KVS 0) one group K+V, (KVS 1) group K then group V
    if constexpr (KVS) {
      if (x < T) issue_kv(x, st, true, false);
      cpa_commit();
      if (x < T) issue_kv(x, st, false, true);
    } else {
      if (x < T) issue_kv(x, st, true, true);
    }
    cpa_commit();
  };
  // ---- q prologue in the shadow of the ids trip (WG 1: the wgmma B tile is written + proxy-fenced before any K/V copy) ----
  float cs[4], sn[4];
  {
    const float fs = (float)seq;
    rope_cs(fs * ivf.x, cs[0], sn[0]);
    rope_cs(fs * ivf.y, cs[1], sn[1]);
    rope_cs(fs * ivf.z, cs[2], sn[2]);
    rope_cs(fs * ivf.w, cs[3], sn[3]);
  }
  {
    const uint32_t w[4] = {qraw.x, qraw.y, qraw.z, qraw.w};
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { x[2 * e] = bf_lo(w[e]); x[2 * e + 1] = bf_hi(w[e]); }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    uint32_t q8[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float a = x[2 * e] * rr, c = x[2 * e + 1] * rr;
      q8[e] = e4m3x2(a * cs[e] - c * sn[e], a * sn[e] + c * cs[e]);
    }
    if constexpr (WG == 0) {
      *reinterpret_cast<uint4*>(&S.qs[qr][part * 8]) = make_uint4(e4_h2(q8[0]), e4_h2(q8[1]), e4_h2(q8[2]), e4_h2(q8[3]));
    } else {
      // phys dims d = 8 part + i (i < 8); d = 16 tt + 8 ks + 4 h + j -> logical L = 32 ks + 16 h + 4 tt + j
      const int tt = part >> 1, ks = part & 1, hk = qr >> 3, n = qr & 7;
      const uint32_t w0 = q8[0] | (q8[1] << 16), w1 = q8[2] | (q8[3] << 16);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int L = 32 * ks + 16 * h + 4 * tt;
        *reinterpret_cast<uint32_t*>(&S.qb[hk][(L >> 4) * 128 + n * 16 + (L & 15)]) = h ? w1 : w0;
      }
    }
  }
  cpa_wait<0>();
  if constexpr (WG == 1) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();   // ids landed; q staged
#pragma unroll
  for (int x = 0; x < STG - 1; ++x) issue(x, x);
  const float sl2 = p.qk_mul * ksc;
  constexpr int GPT = KVS ? 2 : 1;   // cp.async groups per tile

  if constexpr (WG == 0) {
    const int hk = warp & 1, kh = warp >> 1;
    uint32_t qa[4][2];
    {
      const uint4 q0 = *reinterpret_cast<const uint4*>(&S.qs[8 * hk + g][16 * t]);
      const uint4 q1 = *reinterpret_cast<const uint4*>(&S.qs[8 * hk + g][16 * t + 8]);
      qa[0][0] = q0.x; qa[0][1] = q0.y; qa[1][0] = q0.z; qa[1][1] = q0.w;
      qa[2][0] = q1.x; qa[2][1] = q1.y; qa[3][0] = q1.z; qa[3][1] = q1.w;
    }
    float o[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
    float m = -INFINITY, l = 0.f;
    const int kc_ch = hk * 4 + t;
    const int vc_ch = hk * 4 + (g >> 1), vc_off = (g & 1) * 8;
    for (int i = 0; i < T; ++i) {
      const int st = i % STG;
      cpa_wait<GPT * (STG - 2) + (GPT - 1)>();   // (KVS: K(i) landed; V(i) may be in flight)
      __syncthreads();
      if constexpr (!KVS) issue(i + STG - 1, (i + STG - 1) % STG);
      const uint8_t* K = S.k[st];
      const uint8_t* V = S.v[st];
      const int t0 = start + i * TK;
      float sc[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int kk = 32 * kh + 8 * nt + g;
        const uint4 kw = *reinterpret_cast<const uint4*>(K + swz(kk, kc_ch));
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t kv[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) mma16(d, qa[ks][0], qa[ks][1], e4_h2(kv[ks] & 0xffffu), e4_h2(kv[ks] >> 16));
        sc[nt][0] = d[0]; sc[nt][1] = d[1];
      }
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float v = sc[nt][e] * sl2;
          if (t0 + TK > end && t0 + 32 * kh + 8 * nt + 2 * t + e >= end) v = -INFINITY;
          sc[nt][e] = v;
          mx = fmaxf(mx, v);
        }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mn = fmaxf(m, mx);
      float alpha = 1.f;
      if (mn != -INFINITY) {
        alpha = ex2<EXF>(m - mn);
        m = mn;
        float ls = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float pv = ex2<EXF>(sc[nt][e] - (mn - PSH));
            sc[nt][e] = pv;
            ls += pv;
          }
        l = fmaf(l, alpha, ls);
      }
      if constexpr (KVS) {
        cpa_wait<2 * (STG - 2)>();   // V(i) landed
        __syncthreads();
        issue(i + STG - 1, (i + STG - 1) % STG);
      }
      if (mn != -INFINITY) {
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) { o[nd][0] *= alpha; o[nd][1] *= alpha; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t a0 = h2pack(sc[2 * j][0], sc[2 * j][1]);
          const uint32_t a2 = h2pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
          const int k0 = 32 * kh + 16 * j + 2 * t;
          const uint2 v0 = *reinterpret_cast<const uint2*>(V + swz(k0, vc_ch) + vc_off);
          const uint2 v1 = *reinterpret_cast<const uint2*>(V + swz(k0 + 1, vc_ch) + vc_off);
          const uint2 v2 = *reinterpret_cast<const uint2*>(V + swz(k0 + 8, vc_ch) + vc_off);
          const uint2 v3 = *reinterpret_cast<const uint2*>(V + swz(k0 + 9, vc_ch) + vc_off);
          uint32_t b0[8], b1[8], x;
          x = prmt(v0.x, v1.x, 0x5140); b0[0] = e4_h2(x & 0xffffu); b0[1] = e4_h2(x >> 16);
          x = prmt(v0.x, v1.x, 0x7362); b0[2] = e4_h2(x & 0xffffu); b0[3] = e4_h2(x >> 16);
          x = prmt(v0.y, v1.y, 0x5140); b0[4] = e4_h2(x & 0xffffu); b0[5] = e4_h2(x >> 16);
          x = prmt(v0.y, v1.y, 0x7362); b0[6] = e4_h2(x & 0xffffu); b0[7] = e4_h2(x >> 16);
          x = prmt(v2.x, v3.x, 0x5140); b1[0] = e4_h2(x & 0xffffu); b1[1] = e4_h2(x >> 16);
          x = prmt(v2.x, v3.x, 0x7362); b1[2] = e4_h2(x & 0xffffu); b1[3] = e4_h2(x >> 16);
          x = prmt(v2.y, v3.y, 0x5140); b1[4] = e4_h2(x & 0xffffu); b1[5] = e4_h2(x >> 16);
          x = prmt(v2.y, v3.y, 0x7362); b1[6] = e4_h2(x & 0xffffu); b1[7] = e4_h2(x >> 16);
#pragma unroll
          for (int nd = 0; nd < 8; ++nd) mma16(o[nd], a0, a2, b0[nd], b1[nd]);
        }
      }
    }
    // ---- CTA merge: key half 1 -> key half 0 (as C21) ----
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    cpa_wait<0>();
    __syncthreads();
    float* xs = reinterpret_cast<float*>(&S.k[0][0]) + (hk * 32 + lane) * 20;
    if (kh == 1) {
      xs[0] = m; xs[1] = l;
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) { xs[2 + 2 * nd] = o[nd][0]; xs[3 + 2 * nd] = o[nd][1]; }
    }
    __syncthreads();
    if (kh == 0) {
      const float m1 = xs[0], l1 = xs[1];
      const float mm = fmaxf(m, m1);
      const float f0 = (m == -INFINITY) ? 0.f : ex2<EXF>(m - mm), f1 = (m1 == -INFINITY) ? 0.f : ex2<EXF>(m1 - mm);
      const float F = (mm == -INFINITY) ? 0.f : ex2<EXF>(fminf(mm - MREF, 100.f));
      const float a0 = f0 * F, a1 = f1 * F;
      float y[16];
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        y[nd] = o[nd][0] * a0 + xs[2 + 2 * nd] * a1;
        y[8 + nd] = o[nd][1] * a0 + xs[3 + 2 * nd] * a1;
      }
      float* dst = wsA + (8 * hk + g) * 64 + 16 * t;
#pragma unroll
      for (int q = 0; q < 4; ++q) red_f4(dst + 4 * q, y[4 * q], y[4 * q + 1], y[4 * q + 2], y[4 * q + 3]);
      if (t == 0) red_f1(p.ws_l + (size_t)bp * 16 + 8 * hk + g, l * a0 + l1 * a1);
    }
  } else {
    // ================= WG 1: keys-as-M FP8 QK on wgmma; warp w = keys 16w .. 16w+15 of each tile, both KV heads =================
    const uint32_t qb0 = su32(&S.qb[0][0]), qb1 = su32(&S.qb[1][0]);
    const uint64_t dB[2][2] = {{wg_desc(qb0), wg_desc(qb0 + 256)}, {wg_desc(qb1), wg_desc(qb1 + 256)}};
    float o[2][8][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int i = 0; i < 8; ++i) { o[h][i][0] = o[h][i][1] = o[h][i][2] = o[h][i][3] = 0.f; }
    float m[2][2], l[2][2];   // [KV head][q head 2t + e] (this lane's keys only for l; m is warp-uniform per column)
#pragma unroll
    for (int h = 0; h < 2; ++h) { m[h][0] = m[h][1] = -INFINITY; l[h][0] = l[h][1] = 0.f; }
    const int kr = 16 * warp + g;   // this lane's key rows kr, kr + 8 in every tile
    for (int i = 0; i < T; ++i) {
      const int st = i % STG;
      cpa_wait<GPT * (STG - 2) + (GPT - 1)>();
      __syncthreads();
      if constexpr (!KVS) issue(i + STG - 1, (i + STG - 1) % STG);
      const uint8_t* K = S.k[st];
      const uint8_t* V = S.v[st];
      const int t0 = start + i * TK;
      float sc[2][4];
      {
        const uint4 kA0 = *reinterpret_cast<const uint4*>(K + swz(kr, t));
        const uint4 kB0 = *reinterpret_cast<const uint4*>(K + swz(kr + 8, t));
        const uint4 kA1 = *reinterpret_cast<const uint4*>(K + swz(kr, 4 + t));
        const uint4 kB1 = *reinterpret_cast<const uint4*>(K + swz(kr + 8, 4 + t));
        wg_fence();
        wg_qk<0>(sc[0], kA0.x, kB0.x, kA0.y, kB0.y, dB[0][0]);
        wg_qk<1>(sc[0], kA0.z, kB0.z, kA0.w, kB0.w, dB[0][1]);
        wg_qk<0>(sc[1], kA1.x, kB1.x, kA1.y, kB1.y, dB[1][0]);
        wg_qk<1>(sc[1], kA1.z, kB1.z, kA1.w, kB1.w, dB[1][1]);
        wg_commit();
        wg_wait0();
      }
      // sc[h][0,1]: key kr, q heads 2t, 2t+1; sc[h][2,3]: key kr + 8
      const bool tailm = t0 + TK > end;
      const bool okA = !tailm || (t0 + kr < end), okB = !tailm || (t0 + kr + 8 < end);
      float mx[2][2];
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float va = okA ? sc[h][e] * sl2 : -INFINITY;
          const float vb = okB ? sc[h][2 + e] * sl2 : -INFINITY;
          sc[h][e] = va; sc[h][2 + e] = vb;
          float x = fmaxf(va, vb);
          x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 4));
          x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 8));
          x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16));
          mx[h][e] = x;
        }
      const bool any = fmaxf(m[0][0], mx[0][0]) != -INFINITY;   // warp-uniform (masking is per key, same for all heads)
      float al[2][2];
      if (any) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float mn = fmaxf(m[h][e], mx[h][e]);
            al[h][e] = ex2<EXF>(m[h][e] - mn);
            m[h][e] = mn;
            const float pa = ex2<EXF>(sc[h][e] - (mn - PSH)), pb = ex2<EXF>(sc[h][2 + e] - (mn - PSH));
            sc[h][e] = pa; sc[h][2 + e] = pb;
            l[h][e] = fmaf(l[h][e], al[h][e], pa + pb);
          }
      }
      if constexpr (KVS) {
        cpa_wait<2 * (STG - 2)>();
        __syncthreads();
        issue(i + STG - 1, (i + STG - 1) % STG);
      }
      if (any) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          // alpha of row (q head g): lane g >> 1 holds columns 2(g>>1), 2(g>>1)+1
          const float x0 = __shfl_sync(0xffffffffu, al[h][0], g >> 1), x1 = __shfl_sync(0xffffffffu, al[h][1], g >> 1);
          const float ar = (g & 1) ? x1 : x0;
#pragma unroll
          for (int nd = 0; nd < 8; ++nd) { o[h][nd][0] *= ar; o[h][nd][1] *= ar; }
          const uint32_t a0 = movt(h2pack(sc[h][0], sc[h][1]));   // -> (q head g, keys 16w + 2t, +1)
          const uint32_t a2 = movt(h2pack(sc[h][2], sc[h][3]));   // -> (q head g, keys 16w + 8 + 2t, +1)
          const int vc_ch = h * 4 + (g >> 1), vc_off = (g & 1) * 8;
          const int k0 = 16 * warp + 2 * t;
          const uint2 v0 = *reinterpret_cast<const uint2*>(V + swz(k0, vc_ch) + vc_off);
          const uint2 v1 = *reinterpret_cast<const uint2*>(V + swz(k0 + 1, vc_ch) + vc_off);
          const uint2 v2 = *reinterpret_cast<const uint2*>(V + swz(k0 + 8, vc_ch) + vc_off);
          const uint2 v3 = *reinterpret_cast<const uint2*>(V + swz(k0 + 9, vc_ch) + vc_off);
          uint32_t b0[8], b1[8], x;
          x = prmt(v0.x, v1.x, 0x5140); b0[0] = e4_h2(x & 0xffffu); b0[1] = e4_h2(x >> 16);
          x = prmt(v0.x, v1.x, 0x7362); b0[2] = e4_h2(x & 0xffffu); b0[3] = e4_h2(x >> 16);
          x = prmt(v0.y, v1.y, 0x5140); b0[4] = e4_h2(x & 0xffffu); b0[5] = e4_h2(x >> 16);
          x = prmt(v0.y, v1.y, 0x7362); b0[6] = e4_h2(x & 0xffffu); b0[7] = e4_h2(x >> 16);
          x = prmt(v2.x, v3.x, 0x5140); b1[0] = e4_h2(x & 0xffffu); b1[1] = e4_h2(x >> 16);
          x = prmt(v2.x, v3.x, 0x7362); b1[2] = e4_h2(x & 0xffffu); b1[3] = e4_h2(x >> 16);
          x = prmt(v2.y, v3.y, 0x5140); b1[4] = e4_h2(x & 0xffffu); b1[5] = e4_h2(x >> 16);
          x = prmt(v2.y, v3.y, 0x7362); b1[6] = e4_h2(x & 0xffffu); b1[7] = e4_h2(x >> 16);
#pragma unroll
          for (int nd = 0; nd < 8; ++nd) mma16(o[h][nd], a0, a2, b0[nd], b1[nd]);
        }
      }
    }
    // ---- per-warp fixed-reference partials -> smem -> fixed-order 4-warp sum -> red.add ----
    float mrow[2], lrow[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float x = l[h][e];
        x += __shfl_xor_sync(0xffffffffu, x, 4);
        x += __shfl_xor_sync(0xffffffffu, x, 8);
        x += __shfl_xor_sync(0xffffffffu, x, 16);
        l[h][e] = x;
      }
      const float m0 = __shfl_sync(0xffffffffu, m[h][0], g >> 1), m1 = __shfl_sync(0xffffffffu, m[h][1], g >> 1);
      const float l0 = __shfl_sync(0xffffffffu, l[h][0], g >> 1), l1 = __shfl_sync(0xffffffffu, l[h][1], g >> 1);
      mrow[h] = (g & 1) ? m1 : m0;
      lrow[h] = (g & 1) ? l1 : l0;
    }
    cpa_wait<0>();
    __syncthreads();
    float* xs = reinterpret_cast<float*>(&S.k[0][0]);    // [4 warps][2 heads][8 rows][64] + l [4][2][8] (K stages free)
    float* xl = xs + 4 * 2 * 8 * 64;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float F = (mrow[h] == -INFINITY) ? 0.f : ex2<EXF>(fminf(mrow[h] - MREF, 100.f));
      float* d = xs + ((warp * 2 + h) * 8 + g) * 64 + 16 * t;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        *reinterpret_cast<float4*>(d + 4 * q) =
            make_float4(o[h][4 * q][0] * F, o[h][4 * q + 1][0] * F, o[h][4 * q + 2][0] * F, o[h][4 * q + 3][0] * F);
        *reinterpret_cast<float4*>(d + 8 + 4 * q) =
            make_float4(o[h][4 * q][1] * F, o[h][4 * q + 1][1] * F, o[h][4 * q + 2][1] * F, o[h][4 * q + 3][1] * F);
      }
      if (t == 0) xl[(warp * 2 + h) * 8 + g] = lrow[h] * F;
    }
    __syncthreads();
    {
      const int h = tid >> 6, rq = (tid >> 3) & 7, c = tid & 7;   // row (KV head h, q head rq), dims 8c .. 8c+7
      float4 u0 = make_float4(0.f, 0.f, 0.f, 0.f), u1 = u0;
      float ul = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float* sp = xs + ((w * 2 + h) * 8 + rq) * 64 + 8 * c;
        const float4 x0 = *reinterpret_cast<const float4*>(sp), x1 = *reinterpret_cast<const float4*>(sp + 4);
        u0.x += x0.x; u0.y += x0.y; u0.z += x0.z; u0.w += x0.w;
        u1.x += x1.x; u1.y += x1.y; u1.z += x1.z; u1.w += x1.w;
        ul += xl[(w * 2 + h) * 8 + rq];
      }
      float* dst = wsA + (8 * h + rq) * 64 + 8 * c;
      red_f4(dst, u0.x, u0.y, u0.z, u0.w);
      red_f4(dst + 4, u1.x, u1.y, u1.z, u1.w);
      if (c == 0) red_f1(p.ws_l + (size_t)bp * 16 + 8 * h + rq, ul);
    }
  }
}

}  // namespace lnx

template <int STG, int WG, int KVS, int EXF, int AD>
static int lnx_go(const lnx::Params& p, cudaStream_t st) {
  using SM = lnx::Smem<STG, 8>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(lnx::lnx_kernel<STG, 8, WG, KVS, EXF, AD>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SM));
    init = true;
  }
  dim3 grid((unsigned)p.ns, (unsigned)p.B, (unsigned)(p.Hkv / 2));
  lnx::lnx_kernel<STG, 8, WG, KVS, EXF, AD><<<grid, lnx::NT, sizeof(SM), st>>>(p);
  return (int)cudaGetLastError();
}


int lnx_ext(const lnx::Params& p, cudaStream_t st, int cfg);

// cfg = STG (2..4) + 10 * WG + 100 * KVS + 1000 * EXF + 2000 * AD (AD: host-checked page 1, Hkv 2, pool < 4 GiB)
int lnx_launch(int64_t qkv, int64_t seq_lens, int64_t pt, int64_t kc, int64_t vc, int64_t k_scale, int64_t v_scale,
               int64_t inv_freq, int64_t ws_acc, int64_t ws_l, int B, int Hq, int Hkv, int ld, int pt_stride, int lp,
               int window, int ns, double qk_mul, int cfg, int64_t stream) {
  lnx::Params p;
  p.qkv = reinterpret_cast<const uint16_t*>(qkv);
  p.seq_lens = reinterpret_cast<const int*>(seq_lens);
  p.pt = reinterpret_cast<const int*>(pt);
  p.kc = reinterpret_cast<const uint8_t*>(kc);
  p.vc = reinterpret_cast<const uint8_t*>(vc);
  p.k_scale = reinterpret_cast<const float*>(k_scale);
  p.v_scale = reinterpret_cast<const float*>(v_scale);
  p.inv_freq = reinterpret_cast<const float*>(inv_freq);
  p.ws_acc = reinterpret_cast<float*>(ws_acc);
  p.ws_l = reinterpret_cast<float*>(ws_l);
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.ld = ld; p.pt_stride = pt_stride; p.lp = lp; p.window = window; p.ns = ns;
  p.row_bytes = Hkv * 64;
  p.qk_mul = (float)qk_mul;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (cfg) {
    case 1003: return lnx_go<3, 0, 0, 1, 0>(p, st);   // C21 copy map (any page size / row size)
    case 3003: return lnx_go<3, 0, 0, 1, 1>(p, st);   // address diet (page 1, 128-B rows, pool < 2 GiB: host-checked)
    default: return lnx_ext(p, st, cfg);
  }
}

// ===== lane LLM variant r315 (claude-opus-5-5, family q-prologue-off-path, on the AD copy map; /shared/item40/lanes/ln-at-sd/llm/r3/r315.txt) =====
namespace lnxv_r315 {

template <int STG, int FAST>
__device__ __forceinline__ void body(const lnx::Params& p) {
  using SM = lnx::Smem<STG, 8>;
  constexpr int TK = lnx::TK;
  extern __shared__ __align__(1024) uint8_t smraw[];
  SM& S = *reinterpret_cast<SM*>(smraw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  const int pairs = p.Hkv >> 1, bp = b * pairs + pair;
  const int seq = lnx::ldg_i32(p.seq_lens + b);
  const int qr = tid >> 3, part = tid & 7;
  // independent loads issued at entry (consumed only after the first K/V issue)
  const uint16_t* row = p.qkv + (size_t)b * p.ld;
  const uint4 qraw = lnx::ldg_v4(row + (16 * pair + qr) * 64 + part * 8);
  const float4 ivf = *reinterpret_cast<const float4*>(p.inv_freq + part * 4);
  const float ksc = lnx::ldg_f32(p.k_scale);
  float* wsA = p.ws_acc + (size_t)bp * 1024;
  const int lo = seq + 1 > p.window ? seq + 1 - p.window : 0;
  const int n_keys = seq - lo;
  const int ntl = (n_keys + TK - 1) / TK;
  const int ct = (ntl + p.ns - 1) / p.ns;
  const int start = lo + s * ct * TK;
  const int end = min(seq, start + ct * TK);
  if (start >= end) return;
  const int nk = end - start;
  const int T = (nk + TK - 1) / TK;
  const int* ptr = p.pt + (size_t)b * p.pt_stride;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int e = tid + lnx::NT * k;
    if (e < nk)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(lnx::su32(&S.ids[0][0] + e)), "l"(ptr + ((start + e) >> p.lp)) : "memory");
  }
  lnx::cpa_commit();
  if (tid < 32) lnx::pf_l2(wsA + tid * 32);
  else if (tid == 32) lnx::pf_l2(p.ws_l + (size_t)bp * 16);

  // ---- copy map precomputed in the ids shadow (AD form: rows 4(tid>>3)+k, chunk c8) ----
  const int c8 = tid & 7, rb = 4 * (tid >> 3);
  const uint32_t sk0 = lnx::su32(&S.k[0][0]), sv0 = lnx::su32(&S.v[0][0]);
  uint32_t so[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) so[k] = lnx::swz(rb + k, c8);
  const uint8_t* kb = p.kc + (size_t)(pair * 128 + c8 * 16);
  const uint8_t* vb = p.vc + (size_t)(pair * 128 + c8 * 16);
  const int lim = nk - rb;   // row rb + k of tile x cached iff x*TK + k < lim
  const uint32_t pmask = (1u << p.lp) - 1u;
  const size_t rbytes = (size_t)p.row_bytes;

  auto issue_kv = [&](int x, int st) {
    const int4 i4 = *reinterpret_cast<const int4*>(&S.ids[x][rb]);
    const int iv[4] = {i4.x, i4.y, i4.z, i4.w};
    const uint32_t sko = sk0 + (uint32_t)st * lnx::TB, svo = sv0 + (uint32_t)st * lnx::TB;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool cached = x * TK + k < lim;
      size_t off;
      if constexpr (FAST) {
        off = (size_t)(uint32_t)(cached ? iv[k] : 0) * 128u;
      } else {
        const uint32_t pos = (uint32_t)(start + x * TK + rb + k);
        const size_t rw = cached ? (((size_t)(uint32_t)iv[k] << p.lp) + (size_t)(pos & pmask)) : 0;
        off = rw * rbytes;
      }
      lnx::cpa16(sko + so[k], kb + off, cached ? 16 : 0);
      lnx::cpa16(svo + so[k], vb + off, cached ? 16 : 0);
    }
  };
  auto issue = [&](int x, int st) {
    if (x < T) issue_kv(x, st);
    lnx::cpa_commit();
  };

  lnx::cpa_wait<0>();
  __syncthreads();   // ids landed
#pragma unroll
  for (int x = 0; x < STG - 1; ++x) issue(x, x);

  // ---- q prologue: now in the shadow of the first K/V tiles ----
  {
    float cs[4], sn[4];
    const float fs = (float)seq;
    lnx::rope_cs(fs * ivf.x, cs[0], sn[0]);
    lnx::rope_cs(fs * ivf.y, cs[1], sn[1]);
    lnx::rope_cs(fs * ivf.z, cs[2], sn[2]);
    lnx::rope_cs(fs * ivf.w, cs[3], sn[3]);
    const uint32_t w[4] = {qraw.x, qraw.y, qraw.z, qraw.w};
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { x[2 * e] = lnx::bf_lo(w[e]); x[2 * e + 1] = lnx::bf_hi(w[e]); }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    uint32_t q8[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float a = x[2 * e] * rr, c = x[2 * e + 1] * rr;
      q8[e] = lnx::e4m3x2(a * cs[e] - c * sn[e], a * sn[e] + c * cs[e]);
    }
    *reinterpret_cast<uint4*>(&S.qs[qr][part * 8]) =
        make_uint4(lnx::e4_h2(q8[0]), lnx::e4_h2(q8[1]), lnx::e4_h2(q8[2]), lnx::e4_h2(q8[3]));
  }
  __syncthreads();   // qs staged (K/V of the first tiles still in flight)
  const float sl2 = p.qk_mul * ksc;

  const int hk = warp & 1, kh = warp >> 1;
  uint32_t qa[4][2];
  {
    const uint4 q0 = *reinterpret_cast<const uint4*>(&S.qs[8 * hk + g][16 * t]);
    const uint4 q1 = *reinterpret_cast<const uint4*>(&S.qs[8 * hk + g][16 * t + 8]);
    qa[0][0] = q0.x; qa[0][1] = q0.y; qa[1][0] = q0.z; qa[1][1] = q0.w;
    qa[2][0] = q1.x; qa[2][1] = q1.y; qa[3][0] = q1.z; qa[3][1] = q1.w;
  }
  float o[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float m = -INFINITY, l = 0.f;
  const int kc_ch = hk * 4 + t;
  const int vc_ch = hk * 4 + (g >> 1), vc_off = (g & 1) * 8;
  for (int i = 0; i < T; ++i) {
    const int st = i % STG;
    lnx::cpa_wait<STG - 2>();
    __syncthreads();
    issue(i + STG - 1, (i + STG - 1) % STG);
    const uint8_t* K = S.k[st];
    const uint8_t* V = S.v[st];
    const int t0 = start + i * TK;
    float sc[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int kk = 32 * kh + 8 * nt + g;
      const uint4 kw = *reinterpret_cast<const uint4*>(K + lnx::swz(kk, kc_ch));
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t kv[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        lnx::mma16(d, qa[ks][0], qa[ks][1], lnx::e4_h2(kv[ks] & 0xffffu), lnx::e4_h2(kv[ks] >> 16));
      sc[nt][0] = d[0]; sc[nt][1] = d[1];
    }
    float mx = -INFINITY;
    const bool tailm = t0 + TK > end;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float v = sc[nt][e] * sl2;
        if (tailm && t0 + 32 * kh + 8 * nt + 2 * t + e >= end) v = -INFINITY;
        sc[nt][e] = v;
        mx = fmaxf(mx, v);
      }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float mn = fmaxf(m, mx);
    if (mn != -INFINITY) {
      const float alpha = lnx::ex2<0>(m - mn);
      m = mn;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = lnx::ex2<0>(sc[nt][e] - (mn - lnx::PSH));
          sc[nt][e] = pv;
          ls += pv;
        }
      l = fmaf(l, alpha, ls);
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) { o[nd][0] *= alpha; o[nd][1] *= alpha; }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t a0 = lnx::h2pack(sc[2 * j][0], sc[2 * j][1]);
        const uint32_t a2 = lnx::h2pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
        const int k0 = 32 * kh + 16 * j + 2 * t;
        const uint2 v0 = *reinterpret_cast<const uint2*>(V + lnx::swz(k0, vc_ch) + vc_off);
        const uint2 v1 = *reinterpret_cast<const uint2*>(V + lnx::swz(k0 + 1, vc_ch) + vc_off);
        const uint2 v2 = *reinterpret_cast<const uint2*>(V + lnx::swz(k0 + 8, vc_ch) + vc_off);
        const uint2 v3 = *reinterpret_cast<const uint2*>(V + lnx::swz(k0 + 9, vc_ch) + vc_off);
        uint32_t b0[8], b1[8], x;
        x = lnx::prmt(v0.x, v1.x, 0x5140); b0[0] = lnx::e4_h2(x & 0xffffu); b0[1] = lnx::e4_h2(x >> 16);
        x = lnx::prmt(v0.x, v1.x, 0x7362); b0[2] = lnx::e4_h2(x & 0xffffu); b0[3] = lnx::e4_h2(x >> 16);
        x = lnx::prmt(v0.y, v1.y, 0x5140); b0[4] = lnx::e4_h2(x & 0xffffu); b0[5] = lnx::e4_h2(x >> 16);
        x = lnx::prmt(v0.y, v1.y, 0x7362); b0[6] = lnx::e4_h2(x & 0xffffu); b0[7] = lnx::e4_h2(x >> 16);
        x = lnx::prmt(v2.x, v3.x, 0x5140); b1[0] = lnx::e4_h2(x & 0xffffu); b1[1] = lnx::e4_h2(x >> 16);
        x = lnx::prmt(v2.x, v3.x, 0x7362); b1[2] = lnx::e4_h2(x & 0xffffu); b1[3] = lnx::e4_h2(x >> 16);
        x = lnx::prmt(v2.y, v3.y, 0x5140); b1[4] = lnx::e4_h2(x & 0xffffu); b1[5] = lnx::e4_h2(x >> 16);
        x = lnx::prmt(v2.y, v3.y, 0x7362); b1[6] = lnx::e4_h2(x & 0xffffu); b1[7] = lnx::e4_h2(x >> 16);
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) lnx::mma16(o[nd], a0, a2, b0[nd], b1[nd]);
      }
    }
  }
  // ---- CTA merge: key half 1 -> key half 0 (fixed order, as C21) ----
  l += __shfl_xor_sync(0xffffffffu, l, 1);
  l += __shfl_xor_sync(0xffffffffu, l, 2);
  lnx::cpa_wait<0>();
  __syncthreads();
  float* xs = reinterpret_cast<float*>(&S.k[0][0]) + (hk * 32 + lane) * 20;
  if (kh == 1) {
    xs[0] = m; xs[1] = l;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) { xs[2 + 2 * nd] = o[nd][0]; xs[3 + 2 * nd] = o[nd][1]; }
  }
  __syncthreads();
  if (kh == 0) {
    const float m1 = xs[0], l1 = xs[1];
    const float mm = fmaxf(m, m1);
    const float f0 = (m == -INFINITY) ? 0.f : lnx::ex2<0>(m - mm);
    const float f1 = (m1 == -INFINITY) ? 0.f : lnx::ex2<0>(m1 - mm);
    const float F = (mm == -INFINITY) ? 0.f : lnx::ex2<0>(fminf(mm - lnx::MREF, 100.f));
    const float a0 = f0 * F, a1 = f1 * F;
    float y[16];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      y[nd] = o[nd][0] * a0 + xs[2 + 2 * nd] * a1;
      y[8 + nd] = o[nd][1] * a0 + xs[3 + 2 * nd] * a1;
    }
    float* dst = wsA + (8 * hk + g) * 64 + 16 * t;
#pragma unroll
    for (int q = 0; q < 4; ++q) lnx::red_f4(dst + 4 * q, y[4 * q], y[4 * q + 1], y[4 * q + 2], y[4 * q + 3]);
    if (t == 0) lnx::red_f1(p.ws_l + (size_t)bp * 16 + 8 * hk + g, l * a0 + l1 * a1);
  }
}

template <int STG>
__global__ void __launch_bounds__(128) kern(const __grid_constant__ lnx::Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (p.lp == 0 && p.row_bytes == 128) body<STG, 1>(p);   // page 1, Hkv 2: 128-B rows (address diet)
  else body<STG, 0>(p);
}

template <int STG>
static int go(const lnx::Params& p, cudaStream_t st) {
  using SM = lnx::Smem<STG, 8>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern<STG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SM));
    init = true;
  }
  dim3 grid((unsigned)p.ns, (unsigned)p.B, (unsigned)(p.Hkv / 2));
  kern<STG><<<grid, 128, sizeof(SM), st>>>(p);
  return (int)cudaGetLastError();
}

}  // namespace lnxv_r315

int lnxv_r315_launch(const lnx::Params& p, cudaStream_t st, int stg) {
  switch (stg) {
    case 2: return lnxv_r315::go<2>(p, st);
    case 3: return lnxv_r315::go<3>(p, st);
    case 4: return lnxv_r315::go<4>(p, st);
    default: return -1;
  }
}

// ===== lane LLM variant r404 (gpt-6.1-sol, family r315-chain, on top of r315; /shared/item40/lanes/ln-at-sd/llm/r4/r404.txt) =====
namespace lnxv_r404 {

__device__ __forceinline__
void copy4_fast(uint32_t ids_addr, const uint8_t* kb, const uint8_t* vb,
                uint4 dk, uint4 dv, uint4 bytes) {
  // Keep the entire tile's four row copies in one compiler-visible issue block.
  // The wide offset also preserves correctness for pools exceeding 4 GiB.
  asm volatile(
      "{\n"
      "  .reg .b32 j0, j1, j2, j3;\n"
      "  .reg .b64 off, addr;\n"
      "  .reg .pred valid;\n"
      "  ld.shared.v4.b32 {j0,j1,j2,j3}, [%0];\n"

      "  setp.ne.u32 valid, %11, 0;\n"
      "  selp.b32 j0, j0, 0, valid;\n"
      "  mul.wide.u32 off, j0, 128;\n"
      "  add.u64 addr, %1, off;\n"
      "  cp.async.cg.shared.global [%3], [addr], 16, %11;\n"
      "  add.u64 addr, %2, off;\n"
      "  cp.async.cg.shared.global [%7], [addr], 16, %11;\n"

      "  setp.ne.u32 valid, %12, 0;\n"
      "  selp.b32 j1, j1, 0, valid;\n"
      "  mul.wide.u32 off, j1, 128;\n"
      "  add.u64 addr, %1, off;\n"
      "  cp.async.cg.shared.global [%4], [addr], 16, %12;\n"
      "  add.u64 addr, %2, off;\n"
      "  cp.async.cg.shared.global [%8], [addr], 16, %12;\n"

      "  setp.ne.u32 valid, %13, 0;\n"
      "  selp.b32 j2, j2, 0, valid;\n"
      "  mul.wide.u32 off, j2, 128;\n"
      "  add.u64 addr, %1, off;\n"
      "  cp.async.cg.shared.global [%5], [addr], 16, %13;\n"
      "  add.u64 addr, %2, off;\n"
      "  cp.async.cg.shared.global [%9], [addr], 16, %13;\n"

      "  setp.ne.u32 valid, %14, 0;\n"
      "  selp.b32 j3, j3, 0, valid;\n"
      "  mul.wide.u32 off, j3, 128;\n"
      "  add.u64 addr, %1, off;\n"
      "  cp.async.cg.shared.global [%6], [addr], 16, %14;\n"
      "  add.u64 addr, %2, off;\n"
      "  cp.async.cg.shared.global [%10], [addr], 16, %14;\n"

      "  cp.async.commit_group;\n"
      "}\n"
      :
      : "r"(ids_addr), "l"(kb), "l"(vb),
        "r"(dk.x), "r"(dk.y), "r"(dk.z), "r"(dk.w),
        "r"(dv.x), "r"(dv.y), "r"(dv.z), "r"(dv.w),
        "r"(bytes.x), "r"(bytes.y), "r"(bytes.z), "r"(bytes.w)
      : "memory");
}

template <int FAST>
__device__ __forceinline__
void copy4(uint32_t ids_addr, const uint8_t* kb, const uint8_t* vb,
           uint4 dk, uint4 dv, uint4 bytes, size_t page_bytes,
           const size_t* in_page) {
  if constexpr (FAST) {
    copy4_fast(ids_addr, kb, vb, dk, dv, bytes);
  } else {
    uint4 ids;
    asm volatile(
        "ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(ids.x), "=r"(ids.y), "=r"(ids.z), "=r"(ids.w)
        : "r"(ids_addr)
        : "memory");

    const uint32_t iv[4] = {ids.x, ids.y, ids.z, ids.w};
    const uint32_t kd[4] = {dk.x, dk.y, dk.z, dk.w};
    const uint32_t vd[4] = {dv.x, dv.y, dv.z, dv.w};
    const uint32_t nb[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const size_t off =
          (size_t)(nb[k] ? iv[k] : 0u) * page_bytes + in_page[k];
      lnx::cpa16(kd[k], kb + off, (int)nb[k]);
      lnx::cpa16(vd[k], vb + off, (int)nb[k]);
    }
    lnx::cpa_commit();
  }
}

template <int STG, int FAST>
__device__ __forceinline__
void body(const lnx::Params& p) {
  using SM = lnx::Smem<STG, 8>;
  constexpr int TK = lnx::TK;
  constexpr int IDS_KEYS = 8 * TK;

  extern __shared__ __align__(1024) uint8_t smraw[];
  SM& S = *reinterpret_cast<SM*>(smraw);

  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int s = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  const int bp = b * (p.Hkv >> 1) + pair;

  // Issue the sequence load first. All work through split_full is independent
  // of its result; Q/inv_freq/scale are consumed only after initial K/V issue.
  const int seq = lnx::ldg_i32(p.seq_lens + b);
  const int qr = tid >> 3, part = tid & 7;
  const uint16_t* row = p.qkv + (size_t)b * p.ld;
  const uint4 qraw =
      lnx::ldg_v4(row + (16 * pair + qr) * 64 + part * 8);
  const float4 ivf =
      *reinterpret_cast<const float4*>(p.inv_freq + part * 4);
  const float ksc = lnx::ldg_f32(p.k_scale);

  float* wsA = p.ws_acc + (size_t)bp * 1024;
  const int* pt_row = p.pt + (size_t)b * p.pt_stride;

  const int c8 = tid & 7, rb = 4 * (tid >> 3);
  const uint32_t sk0 = lnx::su32(&S.k[0][0]);
  const uint32_t sv0 = lnx::su32(&S.v[0][0]);
  const uint32_t si0 = lnx::su32(&S.ids[0][rb]);

  const uint4 so = make_uint4(
      lnx::swz(rb + 0, c8), lnx::swz(rb + 1, c8),
      lnx::swz(rb + 2, c8), lnx::swz(rb + 3, c8));
  const uint4 dk0 =
      make_uint4(sk0 + so.x, sk0 + so.y, sk0 + so.z, sk0 + so.w);
  const uint4 dv0 =
      make_uint4(sv0 + so.x, sv0 + so.y, sv0 + so.z, sv0 + so.w);

  const uint8_t* kb = p.kc + (size_t)(pair * 128 + c8 * 16);
  const uint8_t* vb = p.vc + (size_t)(pair * 128 + c8 * 16);
  const uint32_t pmask = (1u << p.lp) - 1u;
  const size_t rbytes = (size_t)p.row_bytes;
  const size_t page_bytes = rbytes << p.lp;

  // For a full window, neither split span nor split displacement depends on seq.
  const int nw = max(p.window - 1, 0);
  const int full_tiles = (nw + TK - 1) / TK;
  const int span_full = ((full_tiles + p.ns - 1) / p.ns) * TK;
  const int split_full = s * span_full;

  int lo = seq - nw;
  int span = span_full, split = split_full;
  if (lo < 0) {
    lo = 0;
    const int short_tiles = (seq + TK - 1) / TK;
    span = ((short_tiles + p.ns - 1) / p.ns) * TK;
    split = s * span;
  }

  const int start = lo + split;
  const int nk = min(span, seq - start);
  if (nk <= 0) return;
  const int end = start + nk;

  auto issue = [&](int tile_base, int batch_nk, int x, int st) {
    if (x * TK < batch_nk) {
      const int lim = batch_nk - rb - x * TK;
      const uint4 bytes = make_uint4(
          0 < lim ? 16u : 0u, 1 < lim ? 16u : 0u,
          2 < lim ? 16u : 0u, 3 < lim ? 16u : 0u);
      const uint32_t sk = sk0 + (uint32_t)st * lnx::TB;
      const uint32_t sv = sv0 + (uint32_t)st * lnx::TB;
      const uint4 dk =
          make_uint4(sk + so.x, sk + so.y, sk + so.z, sk + so.w);
      const uint4 dv =
          make_uint4(sv + so.x, sv + so.y, sv + so.z, sv + so.w);

      size_t ip[4];
      if constexpr (!FAST) {
        const uint32_t pos =
            (uint32_t)(start + (tile_base + x) * TK + rb);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          ip[k] = (size_t)((pos + (uint32_t)k) & pmask) * rbytes;
      }
      copy4<FAST>(si0 + (uint32_t)x * TK * sizeof(int),
                  kb, vb, dk, dv, bytes, page_bytes, ip);
    } else {
      // Preserve the ring's group count, including at the tail.
      lnx::cpa_commit();
    }
  };

  auto prime = [&](int tile_base, int batch_nk) {
    const int batch_start = start + tile_base * TK;

    // Same four-instruction, up-to-512-ID burst as r315.
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int e = tid + lnx::NT * k;
      if (e < batch_nk) {
        const int* src;
        if constexpr (FAST)
          src = pt_row + batch_start + e;
        else
          src = pt_row + ((batch_start + e) >> p.lp);
        asm volatile(
            "cp.async.ca.shared.global [%0], [%1], 4;"
            :
            : "r"(lnx::su32(&S.ids[0][0] + e)), "l"(src)
            : "memory");
      }
    }
    lnx::cpa_commit();

    if (tile_base == 0) {
      if (tid < 32) lnx::pf_l2(wsA + tid * 32);
      else if (tid == 32)
        lnx::pf_l2(p.ws_l + (size_t)bp * 16);
    }

    // Everything here is independent of ID contents. In particular, tile 0
    // performs no destination, validity, or intra-page arithmetic after wait.
    const int lim0 = batch_nk - rb;
    const uint4 bytes0 = make_uint4(
        0 < lim0 ? 16u : 0u, 1 < lim0 ? 16u : 0u,
        2 < lim0 ? 16u : 0u, 3 < lim0 ? 16u : 0u);
    size_t ip0[4];
    if constexpr (!FAST) {
      const uint32_t pos = (uint32_t)(batch_start + rb);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        ip0[k] = (size_t)((pos + (uint32_t)k) & pmask) * rbytes;
    }

    lnx::cpa_wait<0>();
    __syncthreads();

    // Tile 0 is issued in full and committed before accessing tile 1's IDs.
    copy4<FAST>(si0, kb, vb, dk0, dv0, bytes0, page_bytes, ip0);
    asm volatile("" ::: "memory");
#pragma unroll
    for (int x = 1; x < STG - 1; ++x)
      issue(tile_base, batch_nk, x, x);
  };

  const int hk = warp & 1, kh = warp >> 1;
  const int kc_ch = hk * 4 + t;
  const int vc_ch = hk * 4 + (g >> 1), vc_off = (g & 1) * 8;

  // Initialize independent state before the ID wait in prime().
  float o[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m = -INFINITY, l = 0.f;

  int tile_base = 0;
  int batch_nk = min(nk, IDS_KEYS);
  prime(0, batch_nk);

  // Q preparation remains in the shadow of the first K/V requests
  {
    float cs[4], sn[4];
    const float fs = (float)seq;
    lnx::rope_cs(fs * ivf.x, cs[0], sn[0]);
    lnx::rope_cs(fs * ivf.y, cs[1], sn[1]);
    lnx::rope_cs(fs * ivf.z, cs[2], sn[2]);
    lnx::rope_cs(fs * ivf.w, cs[3], sn[3]);

    const uint32_t w[4] = {qraw.x, qraw.y, qraw.z, qraw.w};
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      x[2 * e] = lnx::bf_lo(w[e]);
      x[2 * e + 1] = lnx::bf_hi(w[e]);
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);

    uint32_t q8[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float a = x[2 * e] * rr, c = x[2 * e + 1] * rr;
      q8[e] = lnx::e4m3x2(
          a * cs[e] - c * sn[e], a * sn[e] + c * cs[e]);
    }
    *reinterpret_cast<uint4*>(&S.qs[qr][part * 8]) =
        make_uint4(lnx::e4_h2(q8[0]), lnx::e4_h2(q8[1]),
                   lnx::e4_h2(q8[2]), lnx::e4_h2(q8[3]));
  }
  __syncthreads();

  uint32_t qa[4][2];
  {
    const uint4 q0 =
        *reinterpret_cast<const uint4*>(&S.qs[8 * hk + g][16 * t]);
    const uint4 q1 =
        *reinterpret_cast<const uint4*>(&S.qs[8 * hk + g][16 * t + 8]);
    qa[0][0] = q0.x; qa[0][1] = q0.y;
    qa[1][0] = q0.z; qa[1][1] = q0.w;
    qa[2][0] = q1.x; qa[2][1] = q1.y;
    qa[3][0] = q1.z; qa[3][1] = q1.w;
  }
  const float sl2 = p.qk_mul * ksc;

  // Larger splits use successive eight-tile ID bursts, retaining the same
  // online-softmax state and key order without enlarging scored-case smem.
  for (;;) {
    const int batch_tiles = (batch_nk + TK - 1) / TK;
    for (int i = 0; i < batch_tiles; ++i) {
      const int st = i % STG;
      lnx::cpa_wait<STG - 2>();
      __syncthreads();
      issue(tile_base, batch_nk, i + STG - 1,
            (i + STG - 1) % STG);

      const uint8_t* K = S.k[st];
      const uint8_t* V = S.v[st];
      const int t0 = start + (tile_base + i) * TK;

      float sc[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int kk = 32 * kh + 8 * nt + g;
        const uint4 kw =
            *reinterpret_cast<const uint4*>(K + lnx::swz(kk, kc_ch));
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t kv[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
          lnx::mma16(d, qa[ks][0], qa[ks][1],
                     lnx::e4_h2(kv[ks] & 0xffffu),
                     lnx::e4_h2(kv[ks] >> 16));
        sc[nt][0] = d[0];
        sc[nt][1] = d[1];
      }

      float mx = -INFINITY;
      const bool tailm = t0 + TK > end;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float v = sc[nt][e] * sl2;
          if (tailm &&
              t0 + 32 * kh + 8 * nt + 2 * t + e >= end)
            v = -INFINITY;
          sc[nt][e] = v;
          mx = fmaxf(mx, v);
        }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mn = fmaxf(m, mx);

      if (mn != -INFINITY) {
        const float alpha = lnx::ex2<0>(m - mn);
        m = mn;
        float ls = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float pv =
                lnx::ex2<0>(sc[nt][e] - (mn - lnx::PSH));
            sc[nt][e] = pv;
            ls += pv;
          }
        l = fmaf(l, alpha, ls);

#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
          o[nd][0] *= alpha;
          o[nd][1] *= alpha;
        }

#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t a0 =
              lnx::h2pack(sc[2 * j][0], sc[2 * j][1]);
          const uint32_t a2 =
              lnx::h2pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
          const int k0 = 32 * kh + 16 * j + 2 * t;
          const uint2 v0 = *reinterpret_cast<const uint2*>(
              V + lnx::swz(k0, vc_ch) + vc_off);
          const uint2 v1 = *reinterpret_cast<const uint2*>(
              V + lnx::swz(k0 + 1, vc_ch) + vc_off);
          const uint2 v2 = *reinterpret_cast<const uint2*>(
              V + lnx::swz(k0 + 8, vc_ch) + vc_off);
          const uint2 v3 = *reinterpret_cast<const uint2*>(
              V + lnx::swz(k0 + 9, vc_ch) + vc_off);

          uint32_t b0[8], b1[8], x;
          x = lnx::prmt(v0.x, v1.x, 0x5140);
          b0[0] = lnx::e4_h2(x & 0xffffu);
          b0[1] = lnx::e4_h2(x >> 16);
          x = lnx::prmt(v0.x, v1.x, 0x7362);
          b0[2] = lnx::e4_h2(x & 0xffffu);
          b0[3] = lnx::e4_h2(x >> 16);
          x = lnx::prmt(v0.y, v1.y, 0x5140);
          b0[4] = lnx::e4_h2(x & 0xffffu);
          b0[5] = lnx::e4_h2(x >> 16);
          x = lnx::prmt(v0.y, v1.y, 0x7362);
          b0[6] = lnx::e4_h2(x & 0xffffu);
          b0[7] = lnx::e4_h2(x >> 16);
          x = lnx::prmt(v2.x, v3.x, 0x5140);
          b1[0] = lnx::e4_h2(x & 0xffffu);
          b1[1] = lnx::e4_h2(x >> 16);
          x = lnx::prmt(v2.x, v3.x, 0x7362);
          b1[2] = lnx::e4_h2(x & 0xffffu);
          b1[3] = lnx::e4_h2(x >> 16);
          x = lnx::prmt(v2.y, v3.y, 0x5140);
          b1[4] = lnx::e4_h2(x & 0xffffu);
          b1[5] = lnx::e4_h2(x >> 16);
          x = lnx::prmt(v2.y, v3.y, 0x7362);
          b1[6] = lnx::e4_h2(x & 0xffffu);
          b1[7] = lnx::e4_h2(x >> 16);

#pragma unroll
          for (int nd = 0; nd < 8; ++nd)
            lnx::mma16(o[nd], a0, a2, b0[nd], b1[nd]);
        }
      }
    }

    lnx::cpa_wait<0>();
    __syncthreads();
    tile_base += batch_tiles;
    const int remaining = nk - tile_base * TK;
    if (remaining <= 0) break;
    batch_nk = min(remaining, IDS_KEYS);
    prime(tile_base, batch_nk);
  }

  // The final batch already drained and synchronized the shared-memory ring.
  l += __shfl_xor_sync(0xffffffffu, l, 1);
  l += __shfl_xor_sync(0xffffffffu, l, 2);

  float* xs =
      reinterpret_cast<float*>(&S.k[0][0]) + (hk * 32 + lane) * 20;
  if (kh == 1) {
    xs[0] = m;
    xs[1] = l;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      xs[2 + 2 * nd] = o[nd][0];
      xs[3 + 2 * nd] = o[nd][1];
    }
  }
  __syncthreads();

  if (kh == 0) {
    const float m1 = xs[0], l1 = xs[1];
    const float mm = fmaxf(m, m1);
    const float f0 =
        m == -INFINITY ? 0.f : lnx::ex2<0>(m - mm);
    const float f1 =
        m1 == -INFINITY ? 0.f : lnx::ex2<0>(m1 - mm);
    const float F = mm == -INFINITY
        ? 0.f : lnx::ex2<0>(fminf(mm - lnx::MREF, 100.f));
    const float a0 = f0 * F, a1 = f1 * F;

    float y[16];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      y[nd] = o[nd][0] * a0 + xs[2 + 2 * nd] * a1;
      y[8 + nd] = o[nd][1] * a0 + xs[3 + 2 * nd] * a1;
    }
    float* dst = wsA + (8 * hk + g) * 64 + 16 * t;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      lnx::red_f4(dst + 4 * q,
                  y[4 * q], y[4 * q + 1],
                  y[4 * q + 2], y[4 * q + 3]);
    if (t == 0)
      lnx::red_f1(p.ws_l + (size_t)bp * 16 + 8 * hk + g,
                  l * a0 + l1 * a1);
  }
}

template <int STG>
__global__ void __launch_bounds__(128)
kern(const __grid_constant__ lnx::Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (p.lp == 0 && p.row_bytes == 128)
    body<STG, 1>(p);
  else
    body<STG, 0>(p);
}

template <int STG>
static int go(const lnx::Params& p, cudaStream_t st) {
  using SM = lnx::Smem<STG, 8>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(
        kern<STG>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)sizeof(SM));
    init = true;
  }
  const dim3 grid((unsigned)p.ns, (unsigned)p.B,
                  (unsigned)(p.Hkv / 2));
  kern<STG><<<grid, 128, sizeof(SM), st>>>(p);
  return (int)cudaGetLastError();
}

}  // namespace lnxv_r404

int lnxv_r404_launch(const lnx::Params& p, cudaStream_t st, int stg) {
  switch (stg) {
    case 2: return lnxv_r404::go<2>(p, st);
    case 3: return lnxv_r404::go<3>(p, st);
    case 4: return lnxv_r404::go<4>(p, st);
    default: return -1;
  }
}

int lnx_ext(const lnx::Params& p, cudaStream_t st, int cfg) {
  if (cfg / 10 == 1000) return lnxv_r315_launch(p, st, cfg % 10);
  if (cfg / 10 == 1001) return lnxv_r404_launch(p, st, cfg % 10);
  return -1;
}
'''
_LNX_PLAN = {32: (8, 10013)}  # r404 STG 3 (s4 paired zlf: r404 -0.47 us, r315 (cfg 10003) -0.41, AD (3003) -0.34 vs C21)  # batch -> (splits per (request, KV pair), cfg); shape/config only
_LNX_MOD = {}
_LNX_WS = {}


def _lnx_build():
    m = _LNX_MOD.get("m")
    if m is None:
        import hashlib, tempfile
        from torch.utils.cpp_extension import load_inline
        cc = torch.cuda.get_device_capability()
        arch = "sm_%d%da" % cc if cc[0] >= 9 else "sm_%d%d" % cc
        flags = ["-O3", "-std=c++17", "-gencode=arch=compute_%s,code=%s" % (arch[3:], arch), "-diag-suppress=177,550", "-DLNX_NO_WG"]
        sig = "LLLLLLLLLLiiiiiiiidiL"
        name = "lnx_" + hashlib.md5((_LNX_SRC + sig + repr(flags)).encode()).hexdigest()[:10]
        ct = {"L": "int64_t", "i": "int", "d": "double"}
        decl = " ".join("%s a%d;" % (ct[ch], i) for i, ch in enumerate(sig))
        refs = ", ".join("&a%d" % i for i in range(len(sig)))
        call = ", ".join("a%d" % i for i in range(len(sig)))
        cpp = "\n".join([
            "#include <Python.h>", "#include <cstdint>",
            "int lnx_launch(%s);" % ", ".join(ct[ch] for ch in sig),
            "static PyObject* py_go(PyObject*, PyObject* args) { %s" % decl,
            '  if (!PyArg_ParseTuple(args, "%s", %s)) return NULL;' % (sig, refs),
            "  int r = lnx_launch(%s); return PyLong_FromLong(r); }" % call,
            'static PyMethodDef lx_methods[] = {{"go", py_go, METH_VARARGS, ""}, {NULL, NULL, 0, NULL}};',
            'static struct PyModuleDef lx_mod = {PyModuleDef_HEAD_INIT, "%s", NULL, -1, lx_methods};' % name,
            "PyMODINIT_FUNC PyInit_%s(void) { return PyModule_Create(&lx_mod); }" % name])
        kw = dict(name=name, cpp_sources=cpp, cuda_sources=_LNX_SRC, functions=None, extra_cuda_cflags=flags,
                  extra_cflags=["-O1"], no_implicit_headers=True, verbose=False)
        try:
            m = load_inline(**kw)
        except (PermissionError, OSError):
            kw["build_directory"] = tempfile.mkdtemp(prefix="lnx_")
            m = load_inline(**kw)
        _LNX_MOD["m"] = m
    return m


def _lnx_owns(data):
    cfg = data["config"]
    if _INTERP_MODE or not torch.cuda.is_available() or data["qkv"].device.type != "cuda":
        return False
    B, hq, hkv, P = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    if B not in _LNX_PLAN or cfg["q_len"] != 1 or cfg["window"] <= 0 or cfg["head_dim"] != 64 or hq != 8 * hkv or hkv != 2 or P != 1:
        return False
    if torch.cuda.get_device_capability(data["qkv"].device)[0] < 9:
        return False
    ns, mode = _LNX_PLAN[B]
    if -(-(-(-cfg["window"] // 64)) // ns) > 8 or not data["qkv"].is_contiguous() or data["page_table"].stride(1) != 1:
        return False
    kc, vc = data["k_cache"], data["v_cache"]
    if kc.numel() >= 2 ** 31 or vc.numel() >= 2 ** 31 or not (kc.is_contiguous() and vc.is_contiguous()):
        return False
    if _LNX_MOD.get("fail"):
        return False
    try:  # build-failure fallback: keep C21's path for this process
        _lnx_build()
    except Exception:
        _LNX_MOD["fail"] = True
        return False
    return True


def _lnx_kernel_fn(data):
    cfg = data["config"]
    B, hq, hkv, P = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    npair = B * (hkv // 2)
    ns, mode = _LNX_PLAN[B]
    key = (str(dev), npair)
    ws = _LNX_WS.get(key)
    if ws is None:  # zeroed once; _sdpf_epint re-zeroes what it consumed on every call
        ws = (torch.zeros(npair * 1024, dtype=torch.float32, device=dev), torch.zeros(npair * 32, dtype=torch.float32, device=dev))
        _LNX_WS[key] = ws
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq_table(cfg["rope_theta"], dev)
    pt = data["page_table"]
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    rc = _lnx_build().go(qkv.data_ptr(), data["seq_lens"].data_ptr(), pt.data_ptr(), data["k_cache"].data_ptr(),
                         data["v_cache"].data_ptr(), data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), inv.data_ptr(),
                         ws[0].data_ptr(), ws[1].data_ptr(), B, hq, hkv, qkv.shape[-1], pt.stride(0), P.bit_length() - 1,
                         cfg["window"], ns, qk_mul, mode, torch.cuda.current_stream(dev).cuda_stream)
    if rc != 0:
        raise RuntimeError("lnx launch failed: %d" % rc)
    G = hq // hkv
    R = 2 * G
    RR = _spc_rr(R)
    _sdpf_epint[(npair, R // RR)](qkv, data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"],
                                  data["k_scale"], data["v_scale"], out, ws[0], ws[1], inv, qk_mul,
                                  HQ=hq, HKV=hkv, G=G, R=R, RR=RR, MREF=24.0, NTW=256.0,
                                  num_warps=_SPC_WARPS, num_stages=1, launch_pdl=True)
    return out


_LNX_OLD = kernel_fn


def kernel_fn(data):
    if _lnx_owns(data):
        return _lnx_kernel_fn(data)
    return _LNX_OLD(data)


# ===================== item5-hs-svso: `_so_` sliding-verify (sv16/sv32) design families D1/D2/D3 =====================
_L73_A81 = tl.constexpr(_l73_ex2_asm(1, 8))
_L73_A82 = tl.constexpr(_l73_ex2_asm(2, 8))
_L73_A83 = tl.constexpr(_l73_ex2_asm(3, 8))


@triton.jit
def _so_ex2(x, NPOLY: tl.constexpr, PACK: tl.constexpr, HW: tl.constexpr = HW_CVT):
    """fp32 2^x: NPOLY of every PACK consecutive register values by the FMA-pipe polynomial (lat7-w3, 2.6 ulp), rest MUFU."""
    if NPOLY == 0:
        return tl.exp2(x)
    elif HW and PACK == 8 and NPOLY == 2:
        return tl.inline_asm_elementwise(_L73_A82, "=f,=f,=f,=f,=f,=f,=f,=f,f,f,f,f,f,f,f,f", [x], dtype=tl.float32,
                                         is_pure=True, pack=8)
    elif HW and PACK == 8 and NPOLY == 3:
        return tl.inline_asm_elementwise(_L73_A83, "=f,=f,=f,=f,=f,=f,=f,=f,f,f,f,f,f,f,f,f", [x], dtype=tl.float32,
                                         is_pure=True, pack=8)
    elif HW and PACK == 8:
        return tl.inline_asm_elementwise(_L73_A81, "=f,=f,=f,=f,=f,=f,=f,=f,f,f,f,f,f,f,f,f", [x], dtype=tl.float32,
                                         is_pure=True, pack=8)
    else:
        return _l73_ex2(x, NPOLY, PACK)


@triton.jit
def _so_vpre(v, KD: tl.constexpr, VCV: tl.constexpr, VPRE: tl.constexpr):
    """V tile -> fp16 P.V operand at the top of its own tile (KD & 32 placement). VPRE with VCV 1/2: ALU bit move
    (exact V * 2^-8, E4M3 subnormals -> fp16 subnormals), no F2FP; VCV 0: cvt (exact). Without VPRE: C21's _vc_v16."""
    if VPRE:
        if VCV > 0:
            return _l73_v16(v, VCV)
        else:
            return v.to(tl.float16)
    else:
        return _vc_v16(v, KD)


@triton.jit
def _so_tile(q8, k, v, tcur, c1, rstart, m, l, acc, qk_scale, MASKED: tl.constexpr, NPOLY: tl.constexpr,
             PACK: tl.constexpr, VCV: tl.constexpr, VPRE: tl.constexpr, FRZ: tl.constexpr, fbad, FRSH: tl.constexpr = 14.0, FRSC: tl.constexpr = 6.103515625e-05):
    """_l73_tile (fp32 scores, one FFMA per score, P = 2^(s - m + 8) fp32, fp32 row sums of the unrounded P, fp16 P only
    as the P.V operand). FRZ: m is the frozen row reference of the chunk (exact row max of its first tile): no max /
    alpha / rescale. An fp16 P can only overflow (-> inf) if a later score exceeds the reference by > 8 (log2): the partial
    row then is non-finite, which the epilogue detects exactly and repairs by an exact recompute of the window."""
    raw = tl.dot(q8, tl.trans(k))
    if MASKED:
        raw = tl.where((tcur[None, :] < c1) & (tcur[None, :] >= rstart[:, None]), raw, float("-inf"))
    if FRZ == 3:  # (FROZ 2) chunk's first tile: exact update with the reference already lifted by FRSH (no later rescale)
        m_new = tl.maximum(m, tl.max(raw, 1) * qk_scale + FRSH)
    elif FRZ == 2:  # first frozen tile: reference = tile-0 row max + FRSH - 8 (P <= 2^(8 - FRSH) at the tile-0 max)
        m_new = m + FRSH
        l = l * FRSC
        acc = acc * FRSC
    elif FRZ:
        m_new = m
    else:
        m_new = tl.maximum(m, tl.max(raw, 1) * qk_scale)
    arg = raw * qk_scale - (m_new - 8.0)[:, None]
    if MASKED:
        p = tl.exp2(arg)
    else:
        p = _so_ex2(arg, NPOLY, PACK)
    ps = tl.sum(p, 1)
    if VPRE:
        vv = v
    elif VCV > 0:
        vv = _l73_v16(v, VCV)
    else:
        vv = v.to(tl.float16)
    if FRZ == 1 or FRZ == 2:
        l = l + ps
        acc = tl.dot(p.to(tl.float16), vv, acc)
    else:
        alpha = tl.exp2(m - m_new)
        l = l * alpha + ps
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vv)
    return m_new, l, acc, fbad


@triton.jit
def _so_new_epi(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, inv_ptr,
                qk_mul, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, RR: tl.constexpr,
                FSIG: tl.constexpr, VSC: tl.constexpr = 1.0, FROZ: tl.constexpr = 0, seq_ptr=None, pt_ptr=None,
                pt_stride=0, WINDOW: tl.constexpr = 2048, TKR: tl.constexpr = 64):
    """= C21 _svpf_new_epi (new tokens: K norm+RoPE, cache write, their tile; then the PDL wait and the combine) with VSC:
    the cached partial entered P.V as V * 2^-8 when VSC == 256 (ALU V conversion); the new-token partial uses exact V."""
    bh = tl.program_id(0)
    rs = tl.program_id(1)
    R: tl.constexpr = G * L
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    LL: tl.constexpr = RR // G
    NB: tl.constexpr = 16
    b = bh // HKV
    h = bh % HKV
    r = rs * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    d2 = tl.arange(0, 32)
    tok = (b * L + r // G).to(tl.int64)
    qh = h * G + r % G
    qp = qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]
    qx = tl.load(qp).to(tl.float32)
    qs = tl.load(pos_ptr + b * L + rs * LL + tl.arange(0, LL))
    iv = tl.load(inv_ptr + d2)
    cq0, sq0 = _cos_sin(qs.to(tl.float32)[:, None] * iv[None, :])
    cq = tl.reshape(tl.broadcast_to(cq0[:, None, :], (LL, G, 32)), (RR, 32))
    sq = tl.reshape(tl.broadcast_to(sq0[:, None, :], (LL, G, 32)), (RR, 32))
    q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, RR))
    ci = tl.arange(0, NB)
    cv = ci < L
    ntok = (b * L + ci).to(tl.int64)
    kp = qkv_ptr + ntok[:, None] * ROW + (HQ + h) * 64 + d[None, :]
    kx = tl.load(kp, mask=cv[:, None], other=0.).to(tl.float32)
    vx = tl.load(kp + HKV * 64, mask=cv[:, None], other=0.).to(tl.float32)
    ns = tl.load(pos_ptr + ntok, mask=cv, other=0)
    nl = tl.load(loc_ptr + ntok, mask=cv, other=0).to(tl.int64)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    cn, sn = _cos_sin(ns.to(tl.float32)[:, None] * iv[None, :])
    kn = _to_e4m3(_w2_norm_rope(kx, cn, sn, NB) / ks)
    vn = _to_e4m3(vx / vs)
    dst = nl[:, None] * (HKV * 64) + h * 64 + d[None, :]
    tl.store(kc_ptr + dst, kn, mask=cv[:, None] & (rs == 0))
    tl.store(vc_ptr + dst, vn, mask=cv[:, None] & (rs == 0))
    raw = tl.dot(q8, tl.trans(kn))
    score = tl.where(cv[None, :] & (ci[None, :] <= (r // G)[:, None]), raw * (qk_mul * ks), float('-inf'))
    mn = tl.max(score, 1)
    pn = tl.exp2(score - (mn[:, None] - 8.))
    fn = tl.exp2(mn - 24.)
    ln = tl.sum(pn, 1) * fn
    an = tl.dot(pn.to(tl.float16), vn.to(tl.float16)) * fn[:, None]
    gt = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ + 2 * HKV) * 64 + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    _spc_wait()
    rc = bh.to(tl.int64) * R + r
    A = tl.load(wa_ptr + rc[:, None] * 64 + d[None, :], cache_modifier='.cg')
    if VSC != 1.0:
        A = A * VSC
    A = A + an
    LS = tl.load(wl_ptr + rc, cache_modifier='.cg') + ln
    if FROZ:  # exact repair of a frozen-reference overflow (any fp16 P = inf makes its row's partial non-finite)
        nbad = tl.sum(tl.sum(((A != A) | (tl.abs(A) == float('inf'))).to(tl.int32), 1), 0)
        if nbad > 0:
            seq = tl.load(seq_ptr + b)
            lo = tl.maximum(seq - (WINDOW - 1), 0)
            rst = tl.maximum(seq + r // G - (WINDOW - 1), 0)
            qks = qk_mul * ks
            mf = tl.full([RR], -1e30, tl.float32)
            lf = tl.zeros([RR], tl.float32)
            af = tl.zeros([RR, 64], tl.float32)
            nn = tl.arange(0, TKR)
            for t0 in range(lo, seq, TKR):
                t = t0 + nn
                tm = t < seq
                ph = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
                kvo = ph[:, None] * (HKV * 64) + h * 64 + d[None, :]
                kk = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
                vv = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
                sc = tl.dot(q8, tl.trans(kk))
                sc = tl.where(tm[None, :] & (t[None, :] >= rst[:, None]), sc * qks, float('-inf'))
                mx = tl.maximum(mf, tl.max(sc, 1))
                al = tl.exp2(mf - mx)
                pf = tl.exp2(sc - (mx[:, None] - 8.))
                lf = lf * al + tl.sum(pf, 1)
                af = af * al[:, None] + tl.dot(pf.to(tl.float16), vv.to(tl.float16))
                mf = mx
            ff = tl.exp2(mf - 24.)
            A = af * ff[:, None] + an
            LS = lf * ff + ln
    tl.debug_barrier()
    tl.store(wa_ptr + rc[:, None] * 64 + d[None, :], tl.zeros([RR, 64], tl.float32))
    tl.store(wl_ptr + rc, tl.zeros([RR], tl.float32))
    ob = out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :]
    _w2_epi(A, LS, vs, gt, ob, FSIG)



@triton.jit
def _so_epi3(qkv_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
             G: tl.constexpr, RR: tl.constexpr, FSIG: tl.constexpr = False, VSC: tl.constexpr = 1.0,
             FROZ: tl.constexpr = 0, pos_ptr=None, seq_ptr=None, pt_ptr=None, pt_stride=0, kc_ptr=None, vc_ptr=None,
             ks_ptr=None, inv_ptr=None, qk_mul=1.0, WINDOW: tl.constexpr = 2048, TKR: tl.constexpr = 64):
    """= C21 _spc_epi3 (NCOPY 1) + the FROZ exact repair: if this CTA's rows' partial is non-finite (an fp16 P overflow in a
    frozen-reference split), recompute their attention exactly over the window incl. the new tokens (already in the cache:
    the primary wrote them before the PDL release)."""
    bh = tl.program_id(0)
    rs = tl.program_id(1)
    R: tl.constexpr = G * L
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    rows = rs * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    b = bh // HKV
    h = bh % HKV
    tok = (b * L + rows // G).to(tl.int64)
    qh = h * G + rows % G
    gt = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ * 64 + 2 * HKV * 64) + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    vs = tl.load(vs_ptr)
    vscale = vs * VSC
    _spc_wait()
    rc = bh.to(tl.int64) * R + rows
    A = tl.load(wa_ptr + rc[:, None] * 64 + d[None, :], cache_modifier='.cg')
    LS = tl.load(wl_ptr + rc, cache_modifier='.cg')
    if FROZ:
        nbad = tl.sum(tl.sum(((A != A) | (tl.abs(A) == float('inf'))).to(tl.int32), 1), 0)
        if nbad > 0:
            LL: tl.constexpr = RR // G
            d2 = tl.arange(0, 32)
            qx = tl.load(qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]).to(tl.float32)
            qs = tl.load(pos_ptr + b * L + rs * LL + tl.arange(0, LL))
            iv = tl.load(inv_ptr + d2)
            cq0, sq0 = _cos_sin(qs.to(tl.float32)[:, None] * iv[None, :])
            cq = tl.reshape(tl.broadcast_to(cq0[:, None, :], (LL, G, 32)), (RR, 32))
            sq = tl.reshape(tl.broadcast_to(sq0[:, None, :], (LL, G, 32)), (RR, 32))
            q8 = _to_e4m3(_w2_norm_rope(qx, cq, sq, RR))
            ks = tl.load(ks_ptr)
            seq = tl.load(seq_ptr + b)
            lj = rows // G
            lo = tl.maximum(seq - (WINDOW - 1), 0)
            rst = tl.maximum(seq + lj - (WINDOW - 1), 0)
            qks = qk_mul * ks
            mf = tl.full([RR], -1e30, tl.float32)
            lf = tl.zeros([RR], tl.float32)
            af = tl.zeros([RR, 64], tl.float32)
            nn = tl.arange(0, TKR)
            for t0 in range(lo, seq + L, TKR):
                t = t0 + nn
                tm = t < seq + L
                ph = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
                kvo = ph[:, None] * (HKV * 64) + h * 64 + d[None, :]
                kk = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
                vv = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
                sc = tl.dot(q8, tl.trans(kk))
                sc = tl.where((t[None, :] <= seq + lj[:, None]) & (t[None, :] >= rst[:, None]), sc * qks, float('-inf'))
                mx = tl.maximum(mf, tl.max(sc, 1))
                al = tl.exp2(mf - mx)
                pf = tl.exp2(sc - (mx[:, None] - 8.))
                lf = lf * al + tl.sum(pf, 1)
                af = af * al[:, None] + tl.dot(pf.to(tl.float16), vv.to(tl.float16))
                mf = mx
            ff = tl.exp2(mf - 24.)
            A = af * ff[:, None]
            LS = lf * ff
            vscale = vs
    tl.debug_barrier()
    tl.store(wa_ptr + rc[:, None] * 64 + d[None, :], tl.zeros([RR, 64], tl.float32))
    tl.store(wl_ptr + rc, tl.zeros([RR], tl.float32))
    _w2_epi(A, LS, vscale, gt, out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], FSIG)



@triton.jit
def _so_ne_q8(qkv_ptr, pos_ptr, inv_ptr, b, h, rs, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
              RR: tl.constexpr):
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    LL: tl.constexpr = RR // G
    r = rs * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    tok = (b * L + r // G).to(tl.int64)
    qh = h * G + r % G
    qx = tl.load(qkv_ptr + tok[:, None] * ROW + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    qs = tl.load(pos_ptr + b * L + rs * LL + tl.arange(0, LL))
    iv = tl.load(inv_ptr + tl.arange(0, 32))
    cq0, sq0 = _cos_sin(qs.to(tl.float32)[:, None] * iv[None, :])
    cq = tl.reshape(tl.broadcast_to(cq0[:, None, :], (LL, G, 32)), (RR, 32))
    sq = tl.reshape(tl.broadcast_to(sq0[:, None, :], (LL, G, 32)), (RR, 32))
    return _to_e4m3(_w2_norm_rope(qx, cq, sq, RR))


@triton.jit
def _so_ne_pre(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, inv_ptr, qk_mul, bh, rs, sc_ptr, unit,
               L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, RR: tl.constexpr):
    """pre-wait part of _svpf_new_epi for one (b, kv head, row slice) unit: new K/V (norm, RoPE, cache write by rs 0) and
    the new-token partial at the fixed reference 2^(s-16); gate rows."""
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    NB: tl.constexpr = 16
    b = bh // HKV
    h = bh % HKV
    r = rs * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    tok = (b * L + r // G).to(tl.int64)
    qh = h * G + r % G
    q8 = _so_ne_q8(qkv_ptr, pos_ptr, inv_ptr, b, h, rs, L, HQ, HKV, G, RR)
    iv = tl.load(inv_ptr + tl.arange(0, 32))
    ci = tl.arange(0, NB)
    cv = ci < L
    ntok = (b * L + ci).to(tl.int64)
    kp = qkv_ptr + ntok[:, None] * ROW + (HQ + h) * 64 + d[None, :]
    kx = tl.load(kp, mask=cv[:, None], other=0.).to(tl.float32)
    vx = tl.load(kp + HKV * 64, mask=cv[:, None], other=0.).to(tl.float32)
    ns = tl.load(pos_ptr + ntok, mask=cv, other=0)
    nl = tl.load(loc_ptr + ntok, mask=cv, other=0).to(tl.int64)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    cn, sn = _cos_sin(ns.to(tl.float32)[:, None] * iv[None, :])
    kn = _to_e4m3(_w2_norm_rope(kx, cn, sn, NB) / ks)
    vn = _to_e4m3(vx / vs)
    dst = nl[:, None] * (HKV * 64) + h * 64 + d[None, :]
    tl.store(kc_ptr + dst, kn, mask=cv[:, None] & (rs == 0))
    tl.store(vc_ptr + dst, vn, mask=cv[:, None] & (rs == 0))
    raw = tl.dot(q8, tl.trans(kn))
    score = tl.where(cv[None, :] & (ci[None, :] <= (r // G)[:, None]), raw * (qk_mul * ks), float('-inf'))
    mn = tl.max(score, 1)
    pn = tl.exp2(score - (mn[:, None] - 8.))
    fn = tl.exp2(mn - 24.)
    ln = tl.sum(pn, 1) * fn
    an = tl.dot(pn.to(tl.float16), vn.to(tl.float16)) * fn[:, None]
    so = unit.to(tl.int64) * RR + tl.arange(0, RR)
    tl.store(sc_ptr + so[:, None] * 65 + d[None, :], an)  # plain stores to this unit's private scratch slot (no atomics)
    tl.store(sc_ptr + so * 65 + 64, ln)


@triton.jit
def _so_ne_post(qkv_ptr, pos_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, inv_ptr, qk_mul, bh, rs, sc_ptr, unit,
                seq_ptr, pt_ptr, pt_stride, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
                RR: tl.constexpr, FSIG: tl.constexpr, VSC: tl.constexpr, FROZ: tl.constexpr, WINDOW: tl.constexpr,
                TKR: tl.constexpr):
    R: tl.constexpr = G * L
    b = bh // HKV
    h = bh % HKV
    r = rs * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    tok = (b * L + r // G).to(tl.int64)
    qh = h * G + r % G
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    so = unit.to(tl.int64) * RR + tl.arange(0, RR)
    an = tl.load(sc_ptr + so[:, None] * 65 + d[None, :])
    ln = tl.load(sc_ptr + so * 65 + 64)
    gt = tl.load(qkv_ptr + tok[:, None] * ROW + (HQ + 2 * HKV) * 64 + qh[:, None] * 64 + d[None, :]).to(tl.float32)
    vs = tl.load(vs_ptr)
    rc = bh.to(tl.int64) * R + r
    A = tl.load(wa_ptr + rc[:, None] * 64 + d[None, :], cache_modifier='.cg')
    if VSC != 1.0:
        A = A * VSC
    A = A + an
    LS = tl.load(wl_ptr + rc, cache_modifier='.cg') + ln
    if FROZ:  # exact repair (see _so_new_epi), out of line: its registers / spills stay off the main path
        nbad = tl.sum(tl.sum(((A != A) | (tl.abs(A) == float('inf'))).to(tl.int32), 1), 0)
        if nbad > 0:
            A, LS = _so_ne_repair(qkv_ptr, pos_ptr, kc_ptr, vc_ptr, ks_ptr, inv_ptr, qk_mul, seq_ptr, pt_ptr, pt_stride, b, h, rs,
                                  an, ln, L, HQ, HKV, G, RR, WINDOW, TKR)
    tl.debug_barrier()
    tl.store(wa_ptr + rc[:, None] * 64 + d[None, :], tl.zeros([RR, 64], tl.float32))
    tl.store(wl_ptr + rc, tl.zeros([RR], tl.float32))
    _w2_epi(A, LS, vs, gt, out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], FSIG)


@triton.jit
def _so_ne_repair(qkv_ptr, pos_ptr, kc_ptr, vc_ptr, ks_ptr, inv_ptr, qk_mul, seq_ptr, pt_ptr, pt_stride, b, h, rs, an, ln,
                  L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, RR: tl.constexpr, WINDOW: tl.constexpr,
                  TKR: tl.constexpr):
    r = rs * RR + tl.arange(0, RR)
    d = tl.arange(0, 64)
    q8 = _so_ne_q8(qkv_ptr, pos_ptr, inv_ptr, b, h, rs, L, HQ, HKV, G, RR)
    ks = tl.load(ks_ptr)
    seq = tl.load(seq_ptr + b)
    lo = tl.maximum(seq - (WINDOW - 1), 0)
    rst = tl.maximum(seq + r // G - (WINDOW - 1), 0)
    qks = qk_mul * ks
    mf = tl.full([RR], -1e30, tl.float32)
    lf = tl.zeros([RR], tl.float32)
    af = tl.zeros([RR, 64], tl.float32)
    nn = tl.arange(0, TKR)
    for t0 in range(lo, seq, TKR):
        t = t0 + nn
        tm = t < seq
        ph = tl.load(pt_ptr + b * pt_stride + t, mask=tm, other=0).to(tl.int64)
        kvo = ph[:, None] * (HKV * 64) + h * 64 + d[None, :]
        kk = tl.load(kc_ptr + kvo, mask=tm[:, None], other=0.0)
        vv = tl.load(vc_ptr + kvo, mask=tm[:, None], other=0.0)
        sc = tl.dot(q8, tl.trans(kk))
        sc = tl.where(tm[None, :] & (t[None, :] >= rst[:, None]), sc * qks, float('-inf'))
        mx = tl.maximum(mf, tl.max(sc, 1))
        al = tl.exp2(mf - mx)
        pf = tl.exp2(sc - (mx[:, None] - 8.))
        lf = lf * al + tl.sum(pf, 1)
        af = af * al[:, None] + tl.dot(pf.to(tl.float16), vv.to(tl.float16))
        mf = mx
    ff = tl.exp2(mf - 24.)
    return af * ff[:, None] + an, lf * ff + ln


@triton.jit
def _so_new_epi_p(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, inv_ptr,
                  qk_mul, seq_ptr, pt_ptr, pt_stride, sc_ptr, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
                  RR: tl.constexpr, FSIG: tl.constexpr, VSC: tl.constexpr = 1.0, FROZ: tl.constexpr = 0,
                  WINDOW: tl.constexpr = 2048, TKR: tl.constexpr = 32, UPC: tl.constexpr = 2):
    """(D4) co-resident 'persistent' new-token epilogue: UPC (b, head, row slice) units per CTA so the grid (units / UPC <= #SMs)
    fits next to the 4 primaries per SM (register-capped): every unit's pre-wait work runs during the primary, then one PDL wait."""
    R: tl.constexpr = G * L
    NRS: tl.constexpr = R // RR
    pid = tl.program_id(0)
    for uu in tl.static_range(UPC):
        unit = pid * UPC + uu
        _so_ne_pre(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, inv_ptr, qk_mul, unit // NRS,
                   unit % NRS, sc_ptr, unit, L, HQ, HKV, G, RR)
    tl.debug_barrier()  # this CTA's scratch stores before its own post-wait reads (same CTA, CTA-scope ordering)
    _spc_wait()
    for uu in tl.static_range(UPC):
        unit = pid * UPC + uu
        _so_ne_post(qkv_ptr, pos_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, out_ptr, wa_ptr, wl_ptr, inv_ptr, qk_mul, unit // NRS,
                    unit % NRS, sc_ptr, unit, seq_ptr, pt_ptr, pt_stride, L, HQ, HKV, G, RR, FSIG, VSC, FROZ, WINDOW, TKR)


# per-batch plan overrides of the _so_ path (None = C21 unchanged). Keys: C21 plan keys + vpre/froz/new_epi/nofix.
SO_PLAN = {16: None, 32: None}
SO_C21 = {16: dict(tn=64, nt=2, newsep=0, warps=4, maxnreg=128, fixed=True),   # = what C21's planner picks on 132 SMs
          32: None}
SO_STAT = {}


def _so_plan(B):
    tb = _s2_ptab("sv", B)
    base = dict(tb[_s2_pkey(tb, B)])
    base.pop("bh2", None)
    if B in _SVPF_CFG:
        base.update(_SVPF_CFG[B])
    if SO_C21.get(B):
        base.update(SO_C21[B])
    base.update(SO_PLAN[B])
    return base


_SO_SCR = {}


def _so_scratch(dev, n):
    k = (str(dev), n)
    if k not in _SO_SCR:
        _SO_SCR[k] = torch.empty((n,), dtype=torch.float32, device=dev)  # fully overwritten every call before it is read
    return _SO_SCR[k]


def _so_sv_launch(data):
    cfg = data["config"]
    B = cfg["batch"]
    plan = _so_plan(B)
    grid, args, kw, out = _s2_sv_args(data, plan)
    if kw["S"] + kw["NEWSEP"] <= 1:
        return _SO_KF(data)
    kw["POSSEQ"] = int(plan.get("posseq", 0))
    kw["NPRE"] = int(plan.get("npre", 0))
    if kw["NPRE"]:
        kw["ENEW"] = False
        kw["QF"] = kw["QF"] & 3
        kw["SVPF_NEW_EPI"] = False
    kw["VPRE"] = int(plan.get("vpre", 0))
    kw["FROZ"] = int(plan.get("froz", 0))
    kw["FRSH"] = float(plan.get("frsh", 14.0))
    kw["FRSC"] = 2.0 ** -kw["FRSH"]
    kw["NORED"] = int(plan.get("nored", 0))
    if kw["VPRE"] and kw.get("KD", 0) & 32:
        kw["KD"] = kw["KD"] & 31
    if not kw["VPRE"] and kw["VALU"] and kw.get("KD", 0) & 32:
        kw["KD"] = kw["KD"] & 31  # the ALU conversion happens in the tile (KD & 32 would hand it fp16 values)
    G, L = kw["G"], kw["L"]
    R = G * L
    RR = min(globals().get("_XSV_RR", {}).get(B, _SPC_SV2_RR), R)
    if plan.get("rr"):
        RR = int(plan["rr"])
    pdl = {} if (_INTERP_MODE or not _SPC_PDL) else dict(launch_pdl=True)
    _so_sv_attn[grid](*args, **kw, PDLC=True)
    vsc = 256.0 if kw["VALU"] else 1.0
    if plan.get("noepi"):  # (svso ablation) primary only
        return out
    if kw.get("SVPF_NEW_EPI", False) and plan.get("upc"):
        UPC = int(plan["upc"])
        nunits = B * kw["HKV"] * (R // RR)
        assert nunits % UPC == 0
        _so_new_epi_p[(nunits // UPC,)](data["qkv"], data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"],
                    data["k_scale"], data["v_scale"], out, args[10], args[11], args[16], args[15], data["seq_lens"], data["page_table"],
                    data["page_table"].stride(0), _so_scratch(data["qkv"].device, nunits * RR * 65), L=L, HQ=kw["HQ"], HKV=kw["HKV"], G=G, RR=RR, FSIG=kw["FSIG"], VSC=vsc,
                    FROZ=kw["FROZ"], WINDOW=cfg["window"], TKR=int(plan.get("tkr", 32)), UPC=UPC, num_warps=4, num_stages=1, **pdl,
                    **({"maxnreg": int(plan["emr"])} if plan.get("emr") and not _INTERP_MODE else {}))
    elif kw.get("SVPF_NEW_EPI", False):
        _so_new_epi[(B * kw["HKV"], R // RR)](data["qkv"], data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"],
                    data["k_scale"], data["v_scale"], out, args[10], args[11], args[16], args[15],
                    L=L, HQ=kw["HQ"], HKV=kw["HKV"], G=G, RR=RR, FSIG=kw["FSIG"], VSC=vsc, FROZ=kw["FROZ"],
                    seq_ptr=data["seq_lens"], pt_ptr=data["page_table"], pt_stride=data["page_table"].stride(0),
                    WINDOW=cfg["window"], TKR=int(plan.get("tkr", 64)), num_warps=4, num_stages=1, **pdl,
                    **({"maxnreg": int(plan["emr"])} if plan.get("emr") and not _INTERP_MODE else {}))
    elif kw["FROZ"]:
        _so_epi3[(B * kw["HKV"], R // RR)](data["qkv"], data["v_scale"], out, args[10], args[11], L=L, HQ=kw["HQ"],
                    HKV=kw["HKV"], G=G, RR=RR, FSIG=kw["FSIG"], VSC=vsc, FROZ=1, pos_ptr=data["positions"],
                    seq_ptr=data["seq_lens"], pt_ptr=data["page_table"], pt_stride=data["page_table"].stride(0),
                    kc_ptr=data["k_cache"], vc_ptr=data["v_cache"], ks_ptr=data["k_scale"], inv_ptr=args[16], qk_mul=args[15],
                    WINDOW=cfg["window"], TKR=int(plan.get("tkr", 64)), num_warps=_SPC_FV_WARPS, num_stages=1, **pdl,
                    **({"maxnreg": int(plan["emr"])} if plan.get("emr") and not _INTERP_MODE else {}))
    else:
        _spc_epi3[(B * kw["HKV"], R // RR)](data["qkv"], data["v_scale"], out, args[10], args[11], L=L, HQ=kw["HQ"],
                    HKV=kw["HKV"], G=G, NCOPY=1, RR=RR, FSIG=kw["FSIG"], VSC=vsc, num_warps=_SPC_FV_WARPS, num_stages=1, **pdl)
    return out


_SO_KF = kernel_fn


def kernel_fn(data):
    cfg = data["config"]
    if (cfg.get("q_len") == 8 and cfg.get("window", 0) > 0 and cfg["batch"] in SO_PLAN and SO_PLAN[cfg["batch"]] is not None
            and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["page_size"] == 1):
        return _so_sv_launch(data)
    return _SO_KF(data)

SO_PLAN = {16: {'froz': 1, 'nt': 4, 'pf': 1, 'kd': 47}, 32: {'npre': 1, 'posseq': 1, 'froz': 1, 'new_epi': True, 'maxnreg': 0, 'pf': 0, 'nstg': 2, 'emr': 128, 'tkr': 64, 'rr': 8}}
# (bo-attn) v32s: npre 1 (new tokens' K/V prologue in the primary's last split, epilogue = _so_epi3) + posseq 1 (the window end
# = positions[b, 0], the spec's 'up to p', loaded with the q prologue instead of a separate seq_lens round trip), _so_epi3
# maxnreg 128: v32s -2.5..-3.3 % (BO run sve1, 208 configs of this family; either knob alone is +0.6 / +1.1 %); with the new-token
# work in the primary, its register cap 112 and the deep page-id prefetch no longer pay: maxnreg 0 (uncapped) + pf 0 + nstg 2
# another -3.0..-3.4 % (BO run v32p on top of npre/posseq; tkr / emr flat)

# (hs-fvfroz, H200 otq) l8 ring STAGES 4 instead of RA7's 6 for fv16/fv32: fv32 -3.5, fv16 -1.7 us on C21 (smem 104448 -> 71680 B/CTA, loop unchanged)
_L8_CFG['stages'] = 4
_L8_CFG['rsp'] = 3  # (attn-full rsp) remainder splits for fv16 / fv32 (slots per unit = S0 + rsp; 0 = TOP-E)
_L8_CFG['rsp_b'] = (32,)  # (attn-int r1) RSP only at B=32 (B=16: tord-5 TOP-E = RSP, 4 seeds)
_L8_CFG['rspn'] = {16: 1, 32: 4}  # (attn-full rsp) per-CTA tile budget T = cdiv(sum w, 264 - rspn[B]) (slack for the 2nd-wave remainders)

# ===== item12-attnfin SCOPED finisher overlay (H200 bench in-job; 4 launch-config picks, one scored shape each) =====
#   sv16: _SPC_SV2_RR=8 (bench +0.222% judge-formula)
#   sd32: _SPC_EPI_RR=4 (bench +0.059% judge-formula)
#   fd32: _DR_CFG.32=nb64+npf1 (bench +0.044% judge-formula)
#   fv16: _L8_CFG.group=13 (bench +0.027% judge-formula)
# Host-side only: while kernel_fn dispatches one (batch, q_len, sliding) class with tp8 heads, the listed config entries take the
# benched value and are restored afterwards (CUDA-graph safe: launches are fixed at capture; no tensor values are read).
_AF_PREV_KERNEL_FN = kernel_fn


def kernel_fn(data):
    global _SPC_EPI_RR, _SPC_SV2_RR
    cfg = data["config"]
    if cfg["num_q_heads"] != 16 or cfg["num_kv_heads"] != 2:
        return _AF_PREV_KERNEL_FN(data)
    key = (cfg["batch"], cfg["q_len"], bool(cfg["window"]))
    if key == (16, 8, False):
        _o0 = _L8_CFG['group']
        _L8_CFG['group'] = 13
        try:
            return _AF_PREV_KERNEL_FN(data)
        finally:
            _L8_CFG['group'] = _o0
    if key == (16, 8, True):
        _o0 = _SPC_SV2_RR
        _SPC_SV2_RR = 8
        try:
            return _AF_PREV_KERNEL_FN(data)
        finally:
            _SPC_SV2_RR = _o0
    if key == (32, 1, False):
        _o0 = _DR_CFG[32]
        _DR_CFG[32] = {'nb': 64, 'seg': 8192, 'nseg': 2, 'seg1': 4096, 'st': 4, 'npf': 1, 'lf1': 1, 'wm': 7, 'sb': 1}
        try:
            return _AF_PREV_KERNEL_FN(data)
        finally:
            _DR_CFG[32] = _o0
    if key == (32, 1, True):
        _o0 = _SPC_EPI_RR
        _SPC_EPI_RR = 4
        try:
            return _AF_PREV_KERNEL_FN(data)
        finally:
            _SPC_EPI_RR = _o0
    return _AF_PREV_KERNEL_FN(data)

# ===== (item40 ln-at-sd1 s005 g07, credit item40-ln-at-sd1/lanekit) sd1 primary: speculative unmasked page ids + pin + 16-B K/V gathers =====


# ================= (item40-ln-at-sd1) sd1 graft: lane variant g07 (LLM claude-opus-5-5 via lanekit, seeded by r001_v0079) =================
from triton.experimental.gluon import language as _g07gl



@_sdg.jit
def _g07_sdg_cs(ang):
    k = _g07gl.floor(ang * 0.15915493667125702 + 0.5)
    r = _g07gl.fma(-k, 6.28125, ang)
    r = _g07gl.fma(-k, 0.0019353071693331003, r)
    r = _g07gl.fma(-k, 1.0253131677018246e-11, r)
    z = r*r
    sp = -7.647163731819816e-13
    sp = _g07gl.fma(sp,z,1.6059043836821613e-10)
    sp = _g07gl.fma(sp,z,-2.505210838544172e-08)
    sp = _g07gl.fma(sp,z,2.755731922398589e-06)
    sp = _g07gl.fma(sp,z,-0.0001984126984126984)
    sp = _g07gl.fma(sp,z,0.008333333333333333)
    sp = _g07gl.fma(sp,z,-0.16666666666666666)
    sn = _g07gl.fma(sp*z,r,r)
    cp = 4.779477332387385e-14
    cp = _g07gl.fma(cp,z,-1.1470745597729725e-11)
    cp = _g07gl.fma(cp,z,2.08767569878681e-09)
    cp = _g07gl.fma(cp,z,-2.755731922398589e-07)
    cp = _g07gl.fma(cp,z,2.48015873015873e-05)
    cp = _g07gl.fma(cp,z,-0.001388888888888889)
    cp = _g07gl.fma(cp,z,0.041666666666666664)
    cp = _g07gl.fma(cp,z,-0.5)
    return _g07gl.fma(cp,z,1.),sn


@_sdg.jit
def _g07_sdg_cs32v(pos,iv,BQ:_g07gl.constexpr):
    C2:_g07gl.constexpr=_g07gl.BlockedLayout([1,2],[32,1],[4,1],[0,1])
    cs,sn=_g07_sdg_cs(pos.to(_g07gl.float32)*iv)
    cs=_g07gl.convert_layout(cs,_g07gl.SliceLayout(1,C2))
    sn=_g07gl.convert_layout(sn,_g07gl.SliceLayout(1,C2))
    z=_g07gl.full((32,2),0.,_g07gl.float32,C2)
    cs=_g07gl.reshape(cs[:,None]+z,(64,))
    sn=_g07gl.reshape(sn[:,None]+z,(64,))
    cs=_g07gl.convert_layout(cs,_g07gl.SliceLayout(0,BQ))
    sn=_g07gl.convert_layout(sn,_g07gl.SliceLayout(0,BQ))
    return cs,sn


@_sdg.jit
def _g07_sdg_norm(x,xp,d,cs,sn):
    rr=_g07gl.rsqrt(_g07gl.sum(x*x,1)/64.+1e-5)
    sign=_g07gl.where(d%2==0,-1.,1.)
    return (x*rr[:,None])*cs[None,:]+sign[None,:]*(xp*rr[:,None])*sn[None,:]


@_sdg.jit
def _g07_sdg_round(x):
    return _g07gl.minimum(_g07gl.maximum(x,-448.),448.).to(_g07gl.float8e4nv)


@_sdg.jit
def _g07_sdg_mma(a,b,TYPE:_g07gl.constexpr,HOP:_g07gl.constexpr):
    if HOP:
        ML:_g07gl.constexpr=_g07gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,8,32 if TYPE==8 else 16])
        SA:_g07gl.constexpr=_g07gl.NVMMASharedLayout(swizzle_byte_width=64 if TYPE==8 else 128,element_bitwidth=TYPE,rank=2)
        SB:_g07gl.constexpr=_g07gl.NVMMASharedLayout(swizzle_byte_width=64 if TYPE==8 else 128,element_bitwidth=TYPE,rank=2,transposed=True)
        ad=_g07gl.allocate_shared_memory(a.dtype,(64,64),SA,a)
        bd=_g07gl.allocate_shared_memory(b.dtype,(64,8),SB,b)
        _g07gl.barrier()
        _sdg_hop.fence_async_shared()
        return _sdg_hop.warpgroup_mma(ad,bd,_g07gl.full((64,8),0,_g07gl.float32,ML),use_acc=False)
    else:
        ML:_g07gl.constexpr=_g07gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8])
        aa=_g07gl.convert_layout(a,_g07gl.DotOperandLayout(0,ML,4 if TYPE==8 else 2))
        bb=_g07gl.convert_layout(b,_g07gl.DotOperandLayout(1,ML,4 if TYPE==8 else 2))
        return _sdg_hop.mma_v2(aa,bb,_g07gl.full((64,8),0,_g07gl.float32,ML))


@_sdg.jit
def _g07_sdg_pvt(v16,pt,N:_g07gl.constexpr,HOP:_g07gl.constexpr):
    if HOP:
        ML:_g07gl.constexpr=_g07gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,N,16])
        SV:_g07gl.constexpr=_g07gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2)
        SB:_g07gl.constexpr=_g07gl.NVMMASharedLayout(swizzle_byte_width=128,element_bitwidth=16,rank=2,transposed=True)
        vd=_g07gl.allocate_shared_memory(v16.dtype,(64,64),SV,v16)
        bd=_g07gl.allocate_shared_memory(pt.dtype,(64,N),SB,pt)
        _g07gl.barrier()
        _sdg_hop.fence_async_shared()
        return _sdg_hop.warpgroup_mma(vd.permute((1,0)),bd,_g07gl.full((64,N),0,_g07gl.float32,ML),use_acc=False)
    else:
        ML2:_g07gl.constexpr=_g07gl.NVMMADistributedLayout(version=[2,0],warps_per_cta=[4,1],instr_shape=[16,8])
        aa=_g07gl.convert_layout(_g07gl.permute(v16,(1,0)),_g07gl.DotOperandLayout(0,ML2,2))
        bb=_g07gl.convert_layout(pt,_g07gl.DotOperandLayout(1,ML2,2))
        return _sdg_hop.mma_v2(aa,bb,_g07gl.full((64,N),0,_g07gl.float32,ML2))


@_sdg.jit
def _g07_attn(qkv_ptr,pos_ptr,loc_ptr,seq_ptr,pt_ptr,kc_ptr,vc_ptr,ks_ptr,vs_ptr,wa_ptr,wl_ptr,
          pt_stride,qk_mul,inv_ptr,npt,HQ:_g07gl.constexpr,HKV:_g07gl.constexpr,S:_g07gl.constexpr,
          PAGE:_g07gl.constexpr,WINDOW:_g07gl.constexpr,HOP:_g07gl.constexpr,TPR:_g07gl.constexpr,EV:_g07gl.constexpr):
    s=_g07gl.program_id(0);bh=_g07gl.program_id(1)
    _g07gl.inline_asm_elementwise('griddepcontrol.launch_dependents;\n\tmov.u32 $0,0;','=r',[],dtype=_g07gl.int32,is_pure=False,pack=1)
    b=bh//HKV;h=bh%HKV
    ROW:_g07gl.constexpr=(2*HQ+2*HKV)*64
    KVROW:_g07gl.constexpr=HKV*64
    BQ:_g07gl.constexpr=_g07gl.BlockedLayout([1,4],[4,8],[4,1],[1,0])
    KL:_g07gl.constexpr=_g07gl.BlockedLayout([1,64//TPR],[32//TPR,TPR],[4,1],[1,0])
    qr=_g07gl.arange(0,8,layout=_g07gl.SliceLayout(1,BQ))
    d=_g07gl.arange(0,64,layout=_g07gl.SliceLayout(0,BQ))
    nk=_g07gl.arange(0,64,layout=_g07gl.SliceLayout(1,KL))
    dk=_g07gl.arange(0,64,layout=_g07gl.SliceLayout(0,KL))
    # shape-predicted window: last token position the page table can hold
    pred=npt*PAGE-1;plo=_g07gl.maximum(pred-(WINDOW-1),0)
    pc0=_g07gl.minimum(plo+s*64,pred);pc1=_g07gl.minimum(pc0+64,pred)
    tpc=_g07gl.minimum(pc0+nk,pred)   # always in-bounds: unmasked page-id LDGs
    pp=_g07gl.load(pt_ptr+b*pt_stride+tpc//PAGE).to(_g07gl.int64)*PAGE+tpc%PAGE
    seq=_g07gl.load(seq_ptr+b)
    _g07gl.barrier()
    row=qkv_ptr+b.to(_g07gl.int64)*ROW
    qp=row+(h*8+qr)[:,None]*64+d[None,:]
    qx=_g07gl.load(qp)
    qxp=_g07gl.load(qp+((d^1)-d)[None,:])
    pos=_g07gl.load(pos_ptr+b);ks=_g07gl.load(ks_ptr);vs=_g07gl.load(vs_ptr)
    iv=_g07gl.load(inv_ptr+_g07gl.arange(0,32,layout=_g07gl.BlockedLayout([1],[32],[4],[0])))
    kop=pp[:,None]*KVROW+h*64+dk[None,:]
    lo=_g07gl.maximum(seq-(WINDOW-1),0);c0=_g07gl.minimum(lo+s*64,seq);c1=_g07gl.minimum(c0+64,seq)
    t=c0+nk
    if (c0==pc0)&(c1==pc1):
        ko=kop
    else:
        phys=_g07gl.load(pt_ptr+b*pt_stride+t//PAGE,mask=t<c1,other=0).to(_g07gl.int64)*PAGE+t%PAGE
        ko=phys[:,None]*KVROW+h*64+dk[None,:]
    km=(t<c1)[:,None]
    if EV:
        k=_g07gl.load(kc_ptr+ko,mask=km,other=0.,eviction_policy='evict_first')
        v=_g07gl.load(vc_ptr+ko,mask=km,other=0.,eviction_policy='evict_first')
    else:
        k=_g07gl.load(kc_ptr+ko,mask=km,other=0.)
        v=_g07gl.load(vc_ptr+ko,mask=km,other=0.)
    qx=qx.to(_g07gl.float32);qxp=qxp.to(_g07gl.float32)
    cs,sn=_g07_sdg_cs32v(pos,iv,BQ)
    q8=_g07_sdg_round(_g07_sdg_norm(qx,qxp,d,cs,sn))
    scale=qk_mul*ks
    m=_g07gl.full((8,),-1e30,_g07gl.float32,_g07gl.SliceLayout(1,BQ))
    l=_g07gl.full((8,),0.,_g07gl.float32,_g07gl.SliceLayout(1,BQ))
    acc=_g07gl.full((8,64),0.,_g07gl.float32,BQ)
    if s==S:
        nr=_g07gl.arange(0,1,layout=_g07gl.SliceLayout(1,BQ))
        kp=row+HQ*64+h*64+nr[:,None]*64+d[None,:]
        kx=_g07gl.load(kp).to(_g07gl.float32);kxp=_g07gl.load(kp+((d^1)-d)[None,:]).to(_g07gl.float32)
        vx=_g07gl.load(kp+HKV*64).to(_g07gl.float32)
        loc=_g07gl.load(loc_ptr+b).to(_g07gl.int64)
        kn=_g07_sdg_round(_g07_sdg_norm(kx,kxp,d,cs,sn)/ks);vn=_g07_sdg_round(vx/vs)
        dst=loc*KVROW+h*64+nr[:,None]*64+d[None,:]
        _g07gl.store(kc_ptr+dst,kn);_g07gl.store(vc_ptr+dst,vn)
        m=_g07gl.sum(q8.to(_g07gl.float32)*kn.to(_g07gl.float32),1)*scale
        l=_g07gl.full((8,),1.,_g07gl.float32,_g07gl.SliceLayout(1,BQ))
        acc=vn.to(_g07gl.float32)+_g07gl.full((8,64),0.,_g07gl.float32,BQ)
    elif c0<c1:
        st=_g07_sdg_mma(k,_g07gl.permute(q8,(1,0)),8,HOP)*scale
        st=_g07gl.convert_layout(_g07gl.permute(st,(1,0)),BQ)
        tm=_g07gl.convert_layout(t<c1,_g07gl.SliceLayout(0,BQ))
        st=_g07gl.where(tm[None,:],st,float('-inf'))
        m=_g07gl.max(st,1)
        p=_g07gl.exp2(st-m[:,None])
        l=_g07gl.sum(p,1)
        pv=_g07_sdg_pvt(v.to(_g07gl.float16),_g07gl.permute(p.to(_g07gl.float16),(1,0)),8,HOP)
        acc=_g07gl.convert_layout(_g07gl.permute(pv,(1,0)),BQ)
    f=_g07gl.exp2(_g07gl.minimum(m-24.,100.))
    ap=wa_ptr+(bh.to(_g07gl.int64)*8+qr)[:,None]*64+d[None,:]
    lp=wl_ptr+bh*8+qr
    _g07gl.atomic_add(ap,acc*f[:,None],sem='relaxed',scope='gpu')
    _g07gl.atomic_add(lp,l*f,sem='relaxed',scope='gpu')


@triton.jit
def _g07_epi(wa_ptr, wl_ptr, qkv_ptr, out_ptr, vs_ptr, HQ: tl.constexpr, HKV: tl.constexpr):
    bh = tl.program_id(0)
    b = bh // HKV
    h = bh % HKV
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    r = tl.arange(0, 8)
    d = tl.arange(0, 64)
    gt = tl.load(qkv_ptr + b.to(tl.int64) * ROW + HQ * 64 + 2 * HKV * 64 + (h * 8 + r)[:, None] * 64 + d[None, :]).to(tl.float32)
    vs = tl.load(vs_ptr)
    tl.inline_asm_elementwise("griddepcontrol.wait;\n\tmov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
    ap = wa_ptr + (bh * 8 + r)[:, None] * 64 + d[None, :]
    lp = wl_ptr + bh * 8 + r
    A = tl.load(ap, volatile=True)
    LS = tl.load(lp, volatile=True)
    tl.debug_barrier()
    tl.store(ap, tl.zeros((8, 64), tl.float32))
    tl.store(lp, tl.zeros((8,), tl.float32))
    o = A * (vs / tl.where(LS > 0, LS, 1.0))[:, None]
    o = o * tl.rsqrt(tl.sum(o * o, axis=1) / 64.0 + 1e-5)[:, None]
    o = o / (1.0 + tl.exp(-gt))
    tl.store(out_ptr + b.to(tl.int64) * HQ * 64 + (h * 8 + r)[:, None] * 64 + d[None, :], o.to(tl.bfloat16))



_G07_OLD = kernel_fn
_G07_WS = {}
def kernel_fn(data):
    cfg = data['config']
    own = (cfg['batch'] == 1 and cfg['q_len'] == 1 and cfg['num_q_heads'] == 16 and cfg['num_kv_heads'] == 2 and cfg['window'] > 0)
    if own and not _INTERP_MODE:
        dev = data['qkv'].device
        pt = data['page_table']
        page = cfg['page_size']
        S = max(1, triton.cdiv(min(cfg['window'] - 1, pt.shape[1] * page), 64))
        key = (str(dev), S)
        ws = _G07_WS.get(key)
        if ws is None:
            ws = (torch.zeros(2 * 8 * 64, dtype=torch.float32, device=dev), torch.zeros(2 * 8, dtype=torch.float32, device=dev))
            _G07_WS[key] = ws
        out = torch.empty((1, 1, 16 * 64), dtype=torch.bfloat16, device=dev)
        _g07_attn[(S + 1, 2)](data['qkv'], data['positions'], data['cache_loc'], data['seq_lens'], pt, data['k_cache'], data['v_cache'],
                              data['k_scale'], data['v_scale'], ws[0], ws[1], pt.stride(0), cfg['qk_scale_factor'] * cfg['sm_scale'] * LOG2E,
                              _inv_freq_table(cfg['rope_theta'], dev), pt.shape[1], HQ=16, HKV=2, S=S, PAGE=page, WINDOW=cfg['window'],
                              HOP=torch.cuda.get_device_capability(dev)[0] == 9, TPR=4, EV=0, num_warps=4)
        _g07_epi[(2,)](ws[0], ws[1], data['qkv'], out, data['v_scale'], HQ=16, HKV=2, num_warps=4, launch_pdl=True)
        return out
    return _G07_OLD(data)

# ===== (item5-hs-fdx, H200 yse fd32 -1.79 us vs C24; item21 GO-with-conditions) B32-only bounded-tail fd32 =====

# FDX B32-only: measured bound_n1_p1_nb64_s4_q1 kernel body; other C24 paths unchanged.
@triton.jit
def _fdx_b32_fdx(qkv_ptr, pos_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr,
            out_ptr, ws_o_ptr, ws_ml_ptr, ws2_o_ptr, ws2_ml_ptr, cnt_ptr, vc16_ptr,
            pt_stride, qk_mul, maxkv,
            HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
            S: tl.constexpr, BLOCK_N: tl.constexpr, GSZ: tl.constexpr, NG: tl.constexpr, SB: tl.constexpr,
            LREF: tl.constexpr, HW: tl.constexpr, CH: tl.constexpr = 0, LF: tl.constexpr = True,
            NB: tl.constexpr = 16, SEG: tl.constexpr = 8192, NSEG: tl.constexpr = 1, SEG1: tl.constexpr = 0,
            SHIFT: tl.constexpr = 14,
            EXTRA: tl.constexpr = 0, NPF: tl.constexpr = 0, WM: tl.constexpr = 0, TH: tl.constexpr = False, BH: tl.constexpr = False,
            LF1: tl.constexpr = False, QF: tl.constexpr = False, NL: tl.constexpr = 1, HB: tl.constexpr = 0, RL: tl.constexpr = False, IP: tl.constexpr = False, DG: tl.constexpr = 0, VA: tl.constexpr = False, ptn=0, SBND: tl.constexpr = False, HD: tl.constexpr = False, ts_ptr=None, TSON: tl.constexpr = False, dbg_ptr=None, DBG: tl.constexpr = False,
            AM: tl.constexpr = False, amo_ptr=None, aml_ptr=None):
    """_s4_fdx (FIXCH, PAGE 1, COMBINE 0 tree merge, VX, no KX, NPF 0) with the in-kernel bucketed visit order."""
    s = tl.program_id(0)
    bp = tl.program_id(1)
    if TSON:
        cid = (bp * S + s).to(tl.int64) * 8
        tl.store(ts_ptr + cid, _s4_now(s))
        tl.store(ts_ptr + cid + 4, _s4_smid(s).to(tl.int64))
    NPAIR: tl.constexpr = HKV // 2
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * 64
    R: tl.constexpr = 2 * G
    RPV: tl.constexpr = G
    kvrow: tl.constexpr = HKV * 64
    b = bp // NPAIR
    pair = bp % NPAIR
    h0 = 2 * pair
    seq = tl.load(seq_ptr + b)
    c0 = s * CH
    c1 = tl.minimum(c0 + CH, seq)
    n = tl.minimum(CH, seq - c0)  # same valid chunk entries; expose shape bound to compiler
    if HB > 0:
        # STAGGER: odd splits first stream HB logical tiles straight from the page table (the seed's tile loop) and sort
        # the rest afterwards; even splits sort first. Half the GPU always streams while the other half sorts, so DRAM
        # is not left idle by the in-kernel sort; both halves then sweep the pools in the same bucket order.
        q8, kx, vx, loc, kscale, vscale, qk_scale, gt2 = _dr_q(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, b, h0, s, qk_mul,
                                                               HQ, HKV, G, S)
        odd = (s % 2) == 1
        hd = tl.where(odd, HB * BLOCK_N, 0)
        r = tl.arange(0, R)
        hh = r // G
        c = tl.arange(0, 128)
        c64 = tl.arange(0, 64)
        d = tl.arange(0, 64)
        last = s == S - 1
        h2 = tl.arange(0, 2)
        cs0 = tl.zeros([1, 64], tl.float32)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]
        nn = tl.arange(0, BLOCK_N)
        lT = tl.zeros([R, BLOCK_N], tl.float32)
        acc_e = tl.zeros([R, 64], tl.float32)
        acc_o = tl.zeros([R, 64], tl.float32)
        qop = q8
        qks = qk_scale
        if HW:
            if odd:
                tp = c0 + tl.arange(0, 2 * BLOCK_N)
                phh = tl.load(pt_ptr + b * pt_stride + tl.minimum(tp, maxkv - 1))
                phh = tl.maximum(phh, 0).to(tl.int64) * kvrow + h0 * 64
                _x_prefetch(kc_ptr + phh, HW)
                _x_prefetch(vc_ptr + phh, HW)
            for t0 in range(c0, c0 + hd, BLOCK_N):  # head tiles (odd splits), seed tile code, masked at c1
                lT, acc_e, acc_o = _x_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, c1, h0, c,
                                           c64, qks, lT, acc_e, acc_o, HKV, 1, 2, LREF, HW, True, False, maxkv)
            if TSON:
                tl.store(ts_ptr + cid + 1, _s4_now(s))
            cbase = _dr_base(EXTRA)
            lbase = cbase + NSEG * 2 * NB * NL * 4
            jz = tl.arange(0, NB * NL)
            for k in tl.static_range(NSEG):
                _dr_st(cbase + (k * 2 * NB * NL) * 4 + jz * 4, tl.zeros([NB * NL], tl.int32))
            tl.debug_barrier()
            if RL:  # registers: one segment live at a time; pass 2 re-reads the (L2-hot) page-table slice
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
                _dr_seg_count2(ph0, n, hd, cbase, 0, 0, SEG, NB, SHIFT, NL)
                if NSEG > 1:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
                    _dr_seg_count2(ph1, n, hd, cbase, 1, SEG, SEG1, NB, SHIFT, NL)
            else:
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
                if NSEG > 1:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
                _dr_seg_count2(ph0, n, hd, cbase, 0, 0, SEG, NB, SHIFT, NL)
                if NSEG > 1:
                    _dr_seg_count2(ph1, n, hd, cbase, 1, SEG, SEG1, NB, SHIFT, NL)
            tl.debug_barrier()
            if TSON:
                tl.store(ts_ptr + cid + 6, _s4_now(s))
            _dr_seg_prefix2(cbase, 0, 0, NB, NL)
            if NSEG > 1:
                _dr_seg_prefix2(cbase, 1, SEG - hd, NB, NL)
            tl.debug_barrier()
            if RL:
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
            _dr_seg_scatter2(ph0, n, hd, cbase, lbase, 0, 0, SEG, NB, SHIFT, WM, NL)
            if NSEG > 1:
                if RL:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
                _dr_seg_scatter2(ph1, n, hd, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, WM, NL)
            tl.debug_barrier()
            if TSON:
                tl.store(ts_ptr + cid + 7, _s4_now(s))
            if DBG:
                for u in range(0, CH, 1024):
                    tu = u + tl.arange(0, 1024)
                    tl.store(dbg_ptr + (bp * S + s).to(tl.int64) * CH + tu, _dr_ld(lbase + tl.minimum(tu, CH - 1) * 4),
                             mask=tu < CH)
            lbase = _dr_after(lbase)
            for t0 in range(0, CH - hd, BLOCK_N):  # sorted list, runtime trip count
                lT, acc_e, acc_o = _dr_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, n - hd, h0, c,
                                            c64, qks, lT, acc_e, acc_o, lbase, HKV, LREF, HW, maxkv, c0, CH)
        else:
            for t0 in range(0, CH, BLOCK_N):
                lT, acc_e, acc_o = _dr_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, n, h0, c, c64,
                                            qks, lT, acc_e, acc_o, 0, HKV, LREF, HW, maxkv, c0, CH)
    else:
        HEAD: tl.constexpr = NPF * BLOCK_N
        if QF:  # q / gate / new-token loads + q-norm before the sort (their latency overlaps the page-table loads)
            q8, kx, vx, loc, kscale, vscale, qk_scale, gt2 = _dr_q(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, b, h0, s, qk_mul,
                                                                   HQ, HKV, G, S)
        vo = 0
        nv = n
        if HW and (TH or LF1):  # wide page-table loads first (their DRAM latency overlaps the head prefetch below)
            if VA:  # 16-B aligned window [ab, ab + lim4) covering the chunk; chunk entry t = window index - vo
                gb = b * pt_stride + c0
                vo = gb % 4
                ab = (gb // 4) * 4
                lim4 = tl.minimum(((vo + n + 3) // 4) * 4, (ptn // 4) * 4 - ab)
                nv = tl.minimum(n, lim4 - vo)  # entries [nv, n) (<= 3, only at the very end of the table): tail below
                ph0 = _dr_seg_hist_va(pt_ptr, ab, lim4, 0, SEG)
                if NSEG > 1:
                    ph1 = _dr_seg_hist_va(pt_ptr, ab, lim4, SEG, SEG1)
            elif SBND:  # shape-based load bound: the page-table slice loads do not wait for seq_lens (validity later)
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, tl.minimum(CH, maxkv - c0), 0, SEG)
                if NSEG > 1:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, tl.minimum(CH, maxkv - c0), SEG, SEG1)
            else:
                ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
                if NSEG > 1:
                    ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
        if TSON and DG == 4:  # diagnostic stamp: all wide page-table loads returned (the stamp depends on their sum)
            xs = tl.sum(ph0, 0)
            if NSEG > 1:
                xs += tl.sum(ph1, 0)
            tl.store(ts_ptr + cid + 5, _s4_now(xs))
        if NPF > 0:  # (seed d2f-r2b) L2 prefetch of the first NPF logical tiles: they stay first in the list (logical order)
            tp = c0 + tl.arange(0, NPF * BLOCK_N)
            tpc = tl.minimum(tp, maxkv - 1)
            phr = tl.load(pt_ptr + b * pt_stride + tpc)
            phh = tl.maximum(phr, 0).to(tl.int64) * kvrow + h0 * 64
            _x_prefetch(kc_ptr + phh, HW)
            _x_prefetch(vc_ptr + phh, HW)
        if HW:
            cbase = _dr_base(EXTRA)
            lbase = cbase + NSEG * 2 * NB * NL * 4
            if TH:
                _dr_seg_thist(ph0, n, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD)
                if NSEG > 1:
                    _dr_seg_thist(ph1, n, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD)
                tl.debug_barrier()
                if TSON:
                    tl.store(ts_ptr + cid + 6, _s4_now(s))
            else:
                jz = tl.arange(0, NB * NL)
                for k in tl.static_range(NSEG):
                    _dr_st(cbase + (k * 2 * NB * NL) * 4 + jz * 4, tl.zeros([NB * NL], tl.int32))
                tl.debug_barrier()
                if not LF1:
                    ph0 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, 0, SEG)
                    if NSEG > 1:
                        ph1 = _dr_seg_hist(pt_ptr, b, pt_stride, c0, n, SEG, SEG1)
                if VA:  # tail entries [nv, n) at their logical slots (scalar loads, <= 3 entries)
                    tt = nv + tl.arange(0, 4)
                    tmk = (tt < n) & (tt >= 0)
                    tph = tl.load(pt_ptr + b * pt_stride + c0 + tl.maximum(tt, 0), mask=tmk, other=0)
                    _dr_stp(lbase + tl.minimum(tl.maximum(tt, 0), CH - 1) * 4, tph, tmk.to(tl.int32))
                if HD and NPF > 0 and not VA and (WM == 6 or WM == 7):  # (attn-int r1, dl-attn HD) head entries in one HEAD-wide store
                    th = tl.arange(0, NPF * BLOCK_N)
                    _dr_stp(lbase + th * 4, phr, (th < n).to(tl.int32))
                if WM == 7:  # segment-sequential one-atomic-pass: rank / prefix / place per segment (fewer live registers)
                    sl0 = _dr_seg_rank1(ph0, nv, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, vo, HD and NPF > 0 and not VA)
                    tl.debug_barrier()
                    _dr_seg_prefix(n, cbase, 0, 0, NB, HEAD, NL)
                    tl.debug_barrier()
                    _dr_seg_place(ph0, sl0, nv, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, vo)
                    if NSEG > 1:
                        sl1 = _dr_seg_rank1(ph1, nv, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, vo)
                elif WM == 6:
                    sl0 = _dr_seg_rank1(ph0, nv, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, vo, HD and NPF > 0 and not VA)
                    if NSEG > 1:
                        sl1 = _dr_seg_rank1(ph1, nv, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, vo)
                else:
                    if DG != 3:
                        _dr_seg_count(ph0, n, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, BH, NL, DG)
                        if NSEG > 1:
                            _dr_seg_count(ph1, n, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, BH, NL, DG)
                tl.debug_barrier()
                if TSON:
                    tl.store(ts_ptr + cid + 6, _s4_now(s))
                if WM != 7:
                    _dr_seg_prefix(n, cbase, 0, 0, NB, HEAD, NL)
                if NSEG > 1:
                    if VA:  # segment 1 starts after segment 0's valid entries (window offset vo)
                        _dr_seg_prefix2(cbase, 1, tl.minimum(SEG - vo, nv), NB, NL)
                    else:
                        _dr_seg_prefix(n, cbase, 1, SEG, NB, HEAD, NL)
                tl.debug_barrier()
            if WM == 6 or WM == 7:
                if WM == 6:
                    _dr_seg_place(ph0, sl0, nv, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, vo)
                if NSEG > 1:
                    _dr_seg_place(ph1, sl1, nv, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, vo)
            else:
                if DG == 3:  # diagnostic: loads + plain stores only
                    ti0 = tl.arange(0, SEG)
                    _dr_stp(lbase + ti0 * 4, ph0, (ti0 < n).to(tl.int32))
                    if NSEG > 1:
                        ti1 = SEG + tl.arange(0, SEG1)
                        _dr_stp(lbase + tl.minimum(ti1, CH - 1) * 4, ph1, (ti1 < n).to(tl.int32))
                else:
                    _dr_seg_scatter(ph0, n, cbase, lbase, 0, 0, SEG, NB, SHIFT, HEAD, WM, NL)
                    if NSEG > 1:
                        _dr_seg_scatter(ph1, n, cbase, lbase, 1, SEG, SEG1, NB, SHIFT, HEAD, WM, NL)
            tl.debug_barrier()
            if TSON:
                tl.store(ts_ptr + cid + 7, _s4_now(s))
            if DBG:
                for u in range(0, CH, 1024):
                    tu = u + tl.arange(0, 1024)
                    tl.store(dbg_ptr + (bp * S + s).to(tl.int64) * CH + tu, _dr_ld(lbase + tl.minimum(tu, CH - 1) * 4), mask=tu < CH)
            lbase = _dr_after(lbase)
        else:
            lbase = 0
        if not QF:
            q8, kx, vx, loc, kscale, vscale, qk_scale, gt2 = _dr_q(qkv_ptr, loc_ptr, ks_ptr, vs_ptr, b, h0, s, qk_mul,
                                                                   HQ, HKV, G, S)
        r = tl.arange(0, R)
        hh = r // G
        c = tl.arange(0, 128)
        c64 = tl.arange(0, 64)
        d = tl.arange(0, 64)
        last = s == S - 1
        h2 = tl.arange(0, 2)
        cs0 = tl.zeros([1, 64], tl.float32)
        sel = tl.arange(0, 2)[None, :, None] == hh[:, None, None]
        nn = tl.arange(0, BLOCK_N)
        lT = tl.zeros([R, BLOCK_N], tl.float32)
        acc_e = tl.zeros([R, 64], tl.float32)
        acc_o = tl.zeros([R, 64], tl.float32)
        qop = q8
        qks = qk_scale
        if TSON:
            tl.store(ts_ptr + cid + 1, _s4_now(s))
            if DG != 4:
                tl.store(ts_ptr + cid + 5, ((c1 - c0 + BLOCK_N - 1) // BLOCK_N).to(tl.int64))
        CHL: tl.constexpr = CH if (DG == 0 or DG == 4) else 0  # (diagnostics DG != 0 skip the loop: prologue stamps only)
        for t0 in range(0, CHL, BLOCK_N):  # trip count = CH / BLOCK_N (shape): masked, pipelined
            lT, acc_e, acc_o = _dr_tile(qop, kc_ptr, vc_ptr, vc16_ptr, pt_ptr, b, pt_stride, t0 + nn, n, h0, c, c64,
                                        qks, lT, acc_e, acc_o, lbase, HKV, LREF, HW, maxkv, c0, CH)
    l = tl.sum(lT, 1)
    if TSON:
        tl.store(ts_ptr + cid + 2, _s4_now(s))
    acc = tl.reshape(tl.join(acc_e, acc_o), (R, 128))
    if last:
        kn = _to_e4m3(_norm_rope_x(kx, kx, d, False, cs0, cs0) / kscale)
        vn = _to_e4m3(vx / vscale)
        dst = loc * kvrow + h0 * 64 + h2[:, None] * 64 + d[None, :]
        tl.store(kc_ptr + dst, kn)
        tl.store(vc_ptr + dst, vn)
        kf = tl.reshape(kn.to(tl.float32), (1, 128))
        vf = tl.reshape(vn.to(tl.float32), (1, 128))
        pn = tl.exp2(tl.sum(q8.to(tl.float32) * kf, axis=1) * qk_scale - LREF)
        l = l + pn
        acc = acc + pn[:, None] * vf
    o = tl.sum(tl.where(sel, tl.reshape(acc, (R, 2, 64)), 0.0), axis=1)
    m = tl.full([R], LREF, tl.float32)
    if AM:  # (NG == 1) fixed-reference partials add up: red.add (o, l) into the request's fp32 sums;
        # the last arriver reads + re-zeroes them and runs the epilogue (no partial slots, no S-slot merge)
        _atomic_combine2(o, l, m, amo_ptr, aml_ptr, cnt_ptr + bp * (NG + 1), bp, tl.arange(0, R), d, vscale,
                         gt2, out_ptr, b, h0, S, RPV, LREF, 1, HQ, HKV, G)
    else:
        _store_partial2(ws_o_ptr, ws_ml_ptr, bp * S + s, o, l, m, d, RPV)
        _rel_sync()
        gi = s // GSZ
        gfirst = gi * GSZ
        gcount = tl.minimum(S - gfirst, GSZ)
        if LF:
            arrived = tl.atomic_add(cnt_ptr + bp * (NG + 1) + gi, 1, sem="acquire", scope="gpu")
        else:
            arrived = tl.atomic_add(cnt_ptr + bp * (NG + 1) + gi, 1, sem="acq_rel", scope="gpu")
        if arrived == gcount - 1:
            if LF:
                tl.debug_barrier()
            else:
                _acq_sync()
            tl.store(cnt_ptr + bp * (NG + 1) + gi, 0)
            M, LS, A = _merge(ws_o_ptr, ws_ml_ptr, bp * S + gfirst, gcount, d, RPV, SB)
            if NG == 1:
                _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)
            else:
                _store_partial2(ws2_o_ptr, ws2_ml_ptr, bp * NG + gi, A, LS, M, d, RPV)
                _rel_sync()
                if LF:
                    arr2 = tl.atomic_add(cnt_ptr + bp * (NG + 1) + NG, 1, sem="acquire", scope="gpu")
                else:
                    arr2 = tl.atomic_add(cnt_ptr + bp * (NG + 1) + NG, 1, sem="acq_rel", scope="gpu")
                if arr2 == NG - 1:
                    if LF:
                        tl.debug_barrier()
                    else:
                        _acq_sync()
                    tl.store(cnt_ptr + bp * (NG + 1) + NG, 0)
                    M, LS, A = _merge(ws2_o_ptr, ws2_ml_ptr, bp * NG, NG, d, RPV, SB)
                    _epilogue2(A, LS, vscale, gt2, out_ptr, b, h0, d, 1, HQ, HKV, G, RPV)
    if TSON:
        tl.store(ts_ptr + cid + 3, _s4_now(s))

def _fdx_b32_kernel_fn(data, plan):
    pl, S, CH, EXTRA, SHIFT = plan
    cfg = data["config"]
    B = cfg["batch"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    G = hq // hkv
    groups = B * (hkv // 2)
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    assert qkv.is_contiguous() and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
    fd = W3_FULL_DEC["large"]
    BN = fd["block_n"]
    max_kv = pt.shape[1]
    GSZ = min(W3_GROUP, S)
    NG = triton.cdiv(S, GSZ)
    SB = max(1, min(W3_SB, triton.next_power_of_2(GSZ)))
    RPV = G
    key = ("dr", str(dev), B, hq, hkv, S, NG)
    ws = _DR_WS.get(key)
    if ws is None:  # once per shape; counters self-resetting
        ws = (torch.empty((groups * S * 2 * RPV * 64,), dtype=torch.float32, device=dev),
              torch.empty((groups * S * 2 * RPV * 2,), dtype=torch.float32, device=dev),
              torch.empty((groups * NG * 2 * RPV * 64,), dtype=torch.float32, device=dev),
              torch.empty((groups * NG * 2 * RPV * 2,), dtype=torch.float32, device=dev),
              torch.zeros((groups * (NG + 1),), dtype=torch.int32, device=dev))
        _DR_WS[key] = ws
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E
    HW = not _INTERP and dev.type == "cuda"
    AM = bool(pl.get("am", 0)) and HW and NG == 1
    amw = _dr_am_ws(dev, groups * 2 * RPV) if AM else (None, None)
    args = (qkv, data["positions"], data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, ws[0], ws[1], ws[2], ws[3], ws[4], data["v_cache"].view(torch.int16),
            pt.stride(0), qk_mul, max_kv)
    kw = dict(HQ=hq, HKV=hkv, G=G, S=S, BLOCK_N=BN, GSZ=GSZ, NG=NG, SB=SB, LREF=fd.get("lref", 16.0), HW=HW, CH=CH,
              LF=bool(S4_LF["large"]), NB=pl["nb"], SEG=pl["seg"], NSEG=pl["nseg"], SEG1=pl.get("seg1", pl["seg"]), SHIFT=SHIFT, EXTRA=EXTRA, NPF=pl.get("npf", 0), WM=int(pl.get("wm", 0)), TH=bool(pl.get("th", 0)), BH=bool(pl.get("bh", 0)), LF1=bool(pl.get("lf1", 0)), QF=bool(pl.get("qf", 0)), NL=int(pl.get("nl", 1)), HB=int(pl.get("hb", 0)), RL=bool(pl.get("rl", 0)), IP=bool(pl.get("ip", 0)), DG=int(pl.get("dg", 0)), VA=bool(pl.get("va", 0)), ptn=pt.numel(), SBND=bool(pl.get("sb", 0)), HD=bool(AI_FDX_HD.get(B, 0)) and not TH_GUARD_(pl),
              ts_ptr=_DR_TS[0], TSON=_DR_TS[0] is not None, dbg_ptr=_DR_DBG[0], DBG=_DR_DBG[0] is not None,
              num_warps=fd["warps"], num_stages=pl.get("st", fd["stages"]))
    kw.update(AM=AM, amo_ptr=amw[0], aml_ptr=amw[1])
    grid = (S, groups, 1)
    if not HW:
        _fdx_b32_fdx[grid[:2]](*args, **kw)
        return out
    ck = _fdx_b32_fdx.warmup(*args, grid=grid, **kw)
    ck._init_handles()
    shared = (int(ck.metadata.shared) + 127) // 128 * 128 + EXTRA
    okey = (id(ck), shared)
    if okey not in _DR_CK:  # sets MAX_DYNAMIC_SHARED_SIZE (as the seed's cluster launcher)
        triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(ck.function, shared, 1)
        _DR_CK[okey] = shared <= _DR_SMEM_CAP
    if not _DR_CK[okey]:
        raise NotImplementedError  # trim: path outside the launch census
    vals = []
    for i, nm in enumerate(_fdx_b32_fdx.arg_names):
        if i < len(args):
            vals.append(args[i])
        elif nm in kw:
            vals.append(kw[nm])
        else:
            raise NotImplementedError  # trim: path outside the launch census
    stream = torch.cuda.current_stream(dev).cuda_stream
    ck.run(grid[0], grid[1], grid[2], stream, ck.function, (kw["num_warps"], 1, shared), None, None, None, *vals)
    return out

_FDX_B32_OLD=kernel_fn

def kernel_fn(data):
    cfg=data['config']
    if cfg['batch']==32:
        plan=_dr_plan(cfg,data['page_table'])
        if plan is not None:
            pl,S,CH,_,SHIFT=plan
            pl=dict(pl,nb=64,st=4,qf=1)
            extra=((pl['nseg']*2*pl['nb']*pl.get('nl',1)+CH)*4+127)//128*128
            return _fdx_b32_kernel_fn(data,(pl,S,CH,extra,SHIFT))
    return _FDX_B32_OLD(data)

# ==== attn-int integration knobs (call-time; pieces measured in the decode layer / attention testbeds, see JOURNAL) ====
# c3 full-verify COMBINE==1 workspace copies (decode layer attn-leapA r3: 1 -> 4 = v1f +1.1..1.5 us in-layer): split s
# red.adds into copy s % NCOPY and the epilogue sums + zeroes the copies (same fp32 terms, another add order).
# Standalone A/B (attn-int r0, 2 seeds): NCOPY 4 = 0, 2 = +1.5 % (noise level) -> 0 = keep the plan's value (1).
AI_C3_NCOPY = 0
_ai_c3_lp0 = _c3__w5_launch_params
def _c3__w5_launch_params(cfg, max_pages, sms=132, interp=False, cuda=True):
    kern, grid, cx, opts = _ai_c3_lp0(cfg, max_pages, sms, interp, cuda)
    if AI_C3_NCOPY and cx.get('COMBINE') == 1:
        cx = dict(cx, NCOPY=int(AI_C3_NCOPY))
    return kern, grid, cx, opts
# l8 (full verify) TOP-E diagonal order at B=16: tord 2 -> 5 (attn-leapA r0 fv16 -1.2 %; attn-int r0 -1.9 %, 2 seeds,
# bit-identical output). _CTL30_L8B is read at call time.
_CTL30_L8B[16] = dict(_CTL30_L8B.get(16, {}), tord=5)
# (bo-attn epi_l8/epi_l8b) B=16 full-verify merge epilogue (_spc_l8epi): 8 warps, register cap 104, and the seed's two-loop
# serial merge (the variant B=32 already uses; same partials, FP32 merge). In-job BO: -0.64 % at v16f
# (family ew 8 + serial + emr >= 96 all -0.55..-0.68 %).
_CTL30_L8B[16] = dict(_CTL30_L8B[16], ew=8, emr=104)
_SPC_L8_SERIAL = _SPC_L8_SERIAL | {16}
# ===== (attn-b1) B=1 sliding decode / verify in ONE node: cluster kernels c16 (q_len 1) and cv16 (q_len 8), 16 CTAs x 8 warps
# per (KV head[, 4-token half]), 128 window keys per CTA, DSMEM st.async merge into the finalizing rank (no workspace, no
# second node: a graph node costs ~1.1 us charged). Knobs (call time): ATB1_C16 / ATB1_CV16 (False = champion paths).
# Build failure or launch error -> champion path.
_ATB1_SRC = {'c16': r'''#ifndef C16PK
#define C16PK 1
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define DV __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
// c16i (attn-b1): partials scaled to the champion g07 fixed reference 2^min(m-24,100) (plain sums in both merges).
// c16g (attn-b1): c16 + a 9th HELPER warp per CTA: q norm/RoPE/E4M3 once per CTA (named barrier to the 8 key warps),
// the new token, the cache-row write and the finalize run on it, so the key warps only gather, multiply and merge.
// c16 (attn-b1): decode-1 sliding attention in ONE node. Cluster of 16 CTAs per (request, KV head), 8 warps per CTA,
// 16 window keys per warp (128 per CTA): enough CTAs that the cold-L2 page-id -> K/V gather costs ~2 DRAM latencies
// (measured: 16 KB/CTA at 256 threads), the cl2 math per warp (e4m3 m16n8k32 QK, f16 m16n8k16 O^T = V^T P^T), a local
// 8-warp merge, then a DSMEM st.async merge into rank r (r < 8 finalizes q row r: rmsnorm(a) * sigmoid(gate)). The rank
// that owns slot `seq` folds the new token (norm / RoPE / E4M3, cache row write) as a 17th partial. No global workspace.
namespace c16 {
constexpr int HKV = 2, G = 8, D = 64, NR = 16, KT = 128, NW = 8, NT = NW * 32 + 32, NSL = NR + 1, SLW = 68;
DV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DV uint32_t mapa(uint32_t a, uint32_t r) { uint32_t o; asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
DV uint32_t crank() { uint32_t r; asm volatile("mov.u32 %0,%%cluster_ctarank;" : "=r"(r)); return r; }
DV void sa4(uint32_t a, float x, float y, float z, float w, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mb) : "memory");
}
DV void sa2(uint32_t a, float x, float y, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
DV uint16_t f2e4x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DV uint32_t e4x2h2(uint32_t v16) { uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)v16)); return r; }
DV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DV uint32_t movt(uint32_t a) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DV uint32_t h2pack(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
DV void mma_e4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV void mma_h(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV uint4 ldg4(const void* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DV uint2 ldg2(const void* p) { uint2 v; asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DV uint32_t ldg1(const void* p) { uint32_t v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DV float bflo(uint32_t w) { return __uint_as_float(w << 16); }
DV float bfhi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
struct __align__(16) Smem {
  float part[NW][G][SLW];  // per-warp partials: O[64], m, l per q row
  float slot[NR][SLW];     // ranks < 8: partials of MY q row from the 16 ranks
  uint4 q8[32];             // helper -> key warps: E4M3 q fragment of lane (g, c)
  long long tv[8];
  unsigned long long mbar;
};
// x = 16 bf16 (dims 16c..16c+15 of one row, 4 lanes per row), rms over the row, RoPE pairs (2p, 2p+1) with freq 8c+p
DV void norm_rope16(const uint4& u0, const uint4& u1, const float* cs, const float* sn, float* y) {
  float x[16];
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) { x[2 * i] = bflo(w[i]); x[2 * i + 1] = bfhi(w[i]); }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const float e = x[2 * p] * rr, o = x[2 * p + 1] * rr;
    y[2 * p] = e * cs[p] - o * sn[p];
    y[2 * p + 1] = o * cs[p] + e * sn[p];
  }
}
template <int TS>
#ifndef C16_CCD
#define C16_CCD 0
#endif
#if C16_CCD
__global__ void __cluster_dims__(16, 1, 1) __launch_bounds__(NT, 1) c16_kernel(
#else
__global__ void __launch_bounds__(NT, 1) c16_kernel(
#endif
const __nv_bfloat16* __restrict__ qkvp, const long long* __restrict__ posp,
    const long long* __restrict__ locp, const int* __restrict__ seqp, const int* __restrict__ ptp, int pt_stride, int npt,
    uint8_t* kc, uint8_t* vc, const float* __restrict__ ksp, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out,
    const float* __restrict__ invf, float qk_mul, int window, long long* tsp) {
  __shared__ Smem S;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
  const uint32_t rank = crank();
  const int h = blockIdx.y, b = blockIdx.z;
  qkvp += (size_t)b * 2304;
  out += (size_t)b * 1024;
  ptp += (size_t)b * pt_stride;
  constexpr uint32_t BYTES = NR * (D + 2) * 4;
  if (warp == NW) {
    // =============== helper warp ===============
    if (TS && lane == 0) { for (int k = 1; k < 8; ++k) S.tv[k] = 0; S.tv[0] = gtime(); }
    const bool fin = rank < G;  // finalizes q row `rank`
    const long long pos = __ldg(posp + b);
    const float iv = __ldg(invf + lane);
    const __nv_bfloat16* qrow = qkvp + (h * G + g) * D + 16 * c;
    const uint4 qa = ldg4(qrow), qb = ldg4(qrow + 8);
    const float ks = __ldg(ksp), vs = __ldg(vsp);
    uint32_t gw = 0, nq = 0, nk = 0, nv = 0;
    long long loc = 0;
    if (fin) {
      gw = ldg1(qkvp + 1024 + 256 + (h * G + rank) * D + 2 * lane);
      nq = ldg1(qkvp + (h * G + rank) * D + 2 * lane);
      nk = ldg1(qkvp + 1024 + h * D + 2 * lane);
      nv = ldg1(qkvp + 1024 + 128 + h * D + 2 * lane);
      if (rank == 0) loc = __ldg(locp + b);
    }
    if (lane == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&S.mbar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (fin) asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}" ::"r"(sa(&S.mbar)), "r"(BYTES) : "memory");
    }
    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    // q: rmsnorm + RoPE + E4M3 once per CTA -> smem, release the key warps (named barrier 1, 288 threads)
    float sn_l, cs_l;
    sincosf((float)pos * iv, &sn_l, &cs_l);
    float cs[8], sn[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) { cs[p] = __shfl_sync(0xffffffffu, cs_l, 8 * c + p); sn[p] = __shfl_sync(0xffffffffu, sn_l, 8 * c + p); }
    float y[16];
    norm_rope16(qa, qb, cs, sn, y);
    uint32_t q8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q8[i] = (uint32_t)f2e4x2(y[4 * i], y[4 * i + 1]) | ((uint32_t)f2e4x2(y[4 * i + 2], y[4 * i + 3]) << 16);
    S.q8[lane] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
    asm volatile("bar.arrive 1, %0;" ::"n"(NT) : "memory");
    if (TS && lane == 0) S.tv[1] = gtime();
    if (!fin) return;
    // new token for q row `rank` (lane = dims 2l, 2l+1, RoPE freq l); rank 0 writes the FP8 cache rows (one writer)
    const float scale = qk_mul * ks;
    float q0 = bflo(nq), q1 = bfhi(nq), k0f = bflo(nk), k1f = bfhi(nk);
    float sq = q0 * q0 + q1 * q1, sk = k0f * k0f + k1f * k1f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, o); sk += __shfl_xor_sync(0xffffffffu, sk, o); }
    const float rq = rsqrtf(sq / 64.0f + 1e-5f), rk = rsqrtf(sk / 64.0f + 1e-5f);
    q0 *= rq; q1 *= rq; k0f *= rk; k1f *= rk;
    const float iks = __frcp_rn(ks), ivs = __frcp_rn(vs);
    const uint16_t qc = f2e4x2(q0 * cs_l - q1 * sn_l, q1 * cs_l + q0 * sn_l);
    const uint16_t kc8 = f2e4x2((k0f * cs_l - k1f * sn_l) * iks, (k1f * cs_l + k0f * sn_l) * iks);
    const uint16_t vc8 = f2e4x2(bflo(nv) * ivs, bfhi(nv) * ivs);
    const uint32_t qh = e4x2h2(qc), kh = e4x2h2(kc8), vh = e4x2h2(vc8);
    const float2 qf = __half22float2(*reinterpret_cast<const __half2*>(&qh)), kf = __half22float2(*reinterpret_cast<const __half2*>(&kh));
    const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
    float dt = fmaf(qf.x, kf.x, qf.y * kf.y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dt += __shfl_xor_sync(0xffffffffu, dt, o);
    const float nsv = dt * scale, nv0 = vf.x, nv1 = vf.y;
    const float sg0 = __fdividef(1.f, 1.f + __expf(-bflo(gw))), sg1 = __fdividef(1.f, 1.f + __expf(-bfhi(gw)));
    if (rank == 0) {
      const size_t off = ((size_t)loc * HKV + h) * D + 2 * lane;
      *reinterpret_cast<uint16_t*>(kc + off) = kc8;
      *reinterpret_cast<uint16_t*>(vc + off) = vc8;
    }
    for (uint32_t d = 0, it = 0; !d; ++it) {
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(d) : "r"(sa(&S.mbar)) : "memory");
      if (it > (1u << 22)) asm volatile("trap;");
    }
    if (TS && lane == 0) S.tv[4] = gtime();
    {
      float A0[4] = {0.f, 0.f, 0.f, 0.f}, A1[4] = {0.f, 0.f, 0.f, 0.f}, LL[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < NR; ++s) {
        const float2 v = *reinterpret_cast<const float2*>(&S.slot[s][2 * lane]);
        A0[s & 3] += v.x; A1[s & 3] += v.y; LL[s & 3] += S.slot[s][D];
      }
      const float wn = ex2(fminf(nsv - 24.f, 100.f));
      const float a0 = fmaf(wn, nv0, (A0[0] + A0[1]) + (A0[2] + A0[3])), a1 = fmaf(wn, nv1, (A1[0] + A1[1]) + (A1[2] + A1[3]));
      const float L = wn + ((LL[0] + LL[1]) + (LL[2] + LL[3]));
      float ss = fmaf(a0, a0, a1 * a1);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float inv = __fdividef(vs, L > 0.f ? L : 1.f);
      const float rr = rsqrtf(ss * (inv * inv) / 64.0f + 1e-5f) * inv;
      *reinterpret_cast<__nv_bfloat162*>(out + (h * G + rank) * D + 2 * lane) = __floats2bfloat162_rn(a0 * rr * sg0, a1 * rr * sg1);
      if (TS && lane == 0) {
        S.tv[5] = gtime();
        long long* ts = tsp + ((size_t)(b * HKV + h) * NR + rank) * 8;
        for (int k = 0; k < 6; ++k) ts[k] = S.tv[k];
      }
      return;
    }
  }
  // =============== key warps 0..7: 16 window keys each ===============
  const int pfirst = max(0, npt - 1 - (window - 1));
  const int pkb = pfirst + KT * (int)rank + 16 * warp, pkn = max(0, min(16, npt - 1 - pkb));
  int pv = lane < pkn ? __ldg(ptp + pkb + lane) : 0;
  const int seq = __ldg(seqp + b);
  const float ks = __ldg(ksp);
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int first = max(0, seq - (window - 1));
  const int kb = first + KT * (int)rank + 16 * warp;  // my warp's first key
  const int kn = max(0, min(16, seq - kb));          // cached keys in my 16
  if (kb != pkb || kn != pkn) pv = lane < kn ? __ldg(ptp + kb + lane) : 0;  // prediction miss: reload (never wrong)
  const int p0 = __shfl_sync(0xffffffffu, pv, g), p1 = __shfl_sync(0xffffffffu, pv, g + 8);
  uint4 k0 = make_uint4(0u, 0u, 0u, 0u), k1 = k0;
  if (g < kn) k0 = ldg4(kc + ((size_t)p0 * HKV + h) * D + 16 * c);
  if (g + 8 < kn) k1 = ldg4(kc + ((size_t)p1 * HKV + h) * D + 16 * c);
  uint2 vr[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int t = 2 * c + (i & 1) + 8 * (i >> 1);
    const int pt = __shfl_sync(0xffffffffu, pv, t);
    vr[i] = t < kn ? ldg2(vc + ((size_t)pt * HKV + h) * D + 8 * g) : make_uint2(0u, 0u);
  }
  const float scale = qk_mul * ks;
  asm volatile("bar.sync 1, %0;" ::"n"(NT) : "memory");  // q8 ready
  const uint4 qv = S.q8[lane];
  float sc[4] = {0.f, 0.f, 0.f, 0.f};
  mma_e4(sc, k0.x, k1.x, k0.y, k1.y, qv.x, qv.y);
  mma_e4(sc, k0.z, k1.z, k0.w, k1.w, qv.z, qv.w);
  {
    const bool v0 = g < kn, v1 = g + 8 < kn;
    sc[0] = v0 ? sc[0] * scale : -INFINITY; sc[1] = v0 ? sc[1] * scale : -INFINITY;
    sc[2] = v1 ? sc[2] * scale : -INFINITY; sc[3] = v1 ? sc[3] * scale : -INFINITY;
  }
  float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
  const float B0 = mx0 == -INFINITY ? 0.f : mx0, B1 = mx1 == -INFINITY ? 0.f : mx1;
  const float e0 = ex2(sc[0] - B0), e1 = ex2(sc[1] - B1), e2 = ex2(sc[2] - B0), e3 = ex2(sc[3] - B1);
  float l0 = e0 + e2, l1 = e1 + e3;
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) { l0 += __shfl_xor_sync(0xffffffffu, l0, o); l1 += __shfl_xor_sync(0xffffffffu, l1, o); }
  const uint32_t pb0 = movt(h2pack(e0, e1)), pb1 = movt(h2pack(e2, e3));
  float oa[4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) oa[mt][0] = oa[mt][1] = oa[mt][2] = oa[mt][3] = 0.f;
#pragma unroll
  for (int hw = 0; hw < 2; ++hw) {
    const uint32_t A0 = hw ? vr[0].y : vr[0].x, A1 = hw ? vr[1].y : vr[1].x;
    const uint32_t A2 = hw ? vr[2].y : vr[2].x, A3 = hw ? vr[3].y : vr[3].x;
    const uint32_t lo01 = prmt(A0, A1, 0x5140), hi01 = prmt(A0, A1, 0x7362);
    const uint32_t lo89 = prmt(A2, A3, 0x5140), hi89 = prmt(A2, A3, 0x7362);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t x01 = q ? hi01 : lo01, x89 = q ? hi89 : lo89;
      mma_h(oa[2 * hw + q], e4x2h2(x01 & 0xFFFF), e4x2h2(x01 >> 16), e4x2h2(x89 & 0xFFFF), e4x2h2(x89 >> 16), pb0, pb1);
    }
  }
  if (TS && tid == 0) S.tv[2] = gtime();
  {
    const float f0 = ex2(fminf(B0 - 24.f, 100.f)), f1 = ex2(fminf(B1 - 24.f, 100.f));
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) { oa[mt][0] *= f0; oa[mt][2] *= f0; oa[mt][1] *= f1; oa[mt][3] *= f1; }
    l0 *= f0; l1 *= f1;
  }
  {
    float* r0 = &S.part[warp][2 * c][0];
    float* r1 = &S.part[warp][2 * c + 1][0];
#if C16PK  // (attn-b1 r5) odd-g lanes store their two halves in swapped order: conflict-free STS.128 (was 2-way)
    {
      const float4 A = make_float4(oa[0][0], oa[0][2], oa[1][0], oa[1][2]), B = make_float4(oa[2][0], oa[2][2], oa[3][0], oa[3][2]);
      const float4 C = make_float4(oa[0][1], oa[0][3], oa[1][1], oa[1][3]), E = make_float4(oa[2][1], oa[2][3], oa[3][1], oa[3][3]);
      const bool od = g & 1;
      const int o1 = od ? 4 : 0, o2 = od ? 0 : 4;
      *reinterpret_cast<float4*>(r0 + 8 * g + o1) = od ? B : A;
      *reinterpret_cast<float4*>(r0 + 8 * g + o2) = od ? A : B;
      *reinterpret_cast<float4*>(r1 + 8 * g + o1) = od ? E : C;
      *reinterpret_cast<float4*>(r1 + 8 * g + o2) = od ? C : E;
    }
#else
    *reinterpret_cast<float4*>(r0 + 8 * g) = make_float4(oa[0][0], oa[0][2], oa[1][0], oa[1][2]);
    *reinterpret_cast<float4*>(r0 + 8 * g + 4) = make_float4(oa[2][0], oa[2][2], oa[3][0], oa[3][2]);
    *reinterpret_cast<float4*>(r1 + 8 * g) = make_float4(oa[0][1], oa[0][3], oa[1][1], oa[1][3]);
    *reinterpret_cast<float4*>(r1 + 8 * g + 4) = make_float4(oa[2][1], oa[2][3], oa[3][1], oa[3][3]);
#endif
    if (g == 0) { r0[D] = mx0; r0[D + 1] = l0; r1[D] = mx1; r1[D + 1] = l1; }
  }
  asm volatile("bar.sync 2, %0;" ::"n"(NW * 32) : "memory");  // key warps only
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every rank's mbarrier is initialised
  {
    const int row = warp;
    float A0[2] = {0.f, 0.f}, A1[2] = {0.f, 0.f}, LL[2] = {0.f, 0.f};
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float2 v = *reinterpret_cast<const float2*>(&S.part[w][row][2 * lane]);
      A0[w & 1] += v.x; A1[w & 1] += v.y; LL[w & 1] += S.part[w][row][D + 1];
    }
    const uint32_t mr = mapa(sa(&S.mbar), (uint32_t)row);
    const float L = LL[0] + LL[1];
    sa2(mapa(sa(&S.slot[rank][2 * lane]), (uint32_t)row), A0[0] + A0[1], A1[0] + A1[1], mr);
    if (lane == 0) sa2(mapa(sa(&S.slot[rank][D]), (uint32_t)row), L, L, mr);
  }
  if (TS && tid == 0) S.tv[3] = gtime();
  if (TS && rank >= G && tid == 0) {
    long long* ts = tsp + ((size_t)(b * HKV + h) * NR + rank) * 8;
    for (int k = 0; k < 6; ++k) ts[k] = S.tv[k];
  }
}
}  // namespace c16
#include <cuda_runtime.h>
int c16_launch(int64_t qkv, int64_t pos, int64_t loc, int64_t seq, int64_t pt, int pt_stride, int npt, int64_t kc, int64_t vc,
               int64_t ksp, int64_t vsp, int64_t out, int64_t invf, double qk_mul, int window, int64_t st, int64_t ts, int B) {
  using namespace c16;
  void (*k)(const __nv_bfloat16*, const long long*, const long long*, const int*, const int*, int, int, uint8_t*, uint8_t*, const float*,
            const float*, __nv_bfloat16*, const float*, float, int, long long*) = ts ? c16_kernel<1> : c16_kernel<0>;
  static bool done[2] = {false, false};
  const int ti = ts ? 1 : 0;
  if (!done[ti]) {
    cudaError_t e0 = cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e0 != cudaSuccess) return -3000 - (int)e0;
    done[ti] = true;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(NR, HKV, B); lc.blockDim = dim3(NT, 1, 1); lc.dynamicSmemBytes = 0; lc.stream = (cudaStream_t)st;
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NR; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = C16_CCD ? 0 : 1;
  cudaError_t e = cudaLaunchKernelEx(&lc, k, (const __nv_bfloat16*)qkv, (const long long*)pos, (const long long*)loc, (const int*)seq,
                                     (const int*)pt, pt_stride, npt, (uint8_t*)kc, (uint8_t*)vc, (const float*)ksp, (const float*)vsp,
                                     (__nv_bfloat16*)out, (const float*)invf, (float)qk_mul, window, (long long*)ts);
  if (e == cudaSuccess) e = cudaGetLastError();
  return e == cudaSuccess ? 0 : -1000 - (int)e;
}
''', 'cv16': r'''#ifndef CVPK
#define CVPK 1
#endif
#ifndef CVLATE
#define CVLATE 1
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define DV __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
// the new token, the cache-row write and the finalize run on it, so the key warps only gather, multiply and merge.
// 16 window keys per warp (128 per CTA): enough CTAs that the cold-L2 page-id -> K/V gather costs ~2 DRAM latencies
// (measured: 16 KB/CTA at 256 threads), the cl2 math per warp (e4m3 m16n8k32 QK, f16 m16n8k16 O^T = V^T P^T), a local
// 8-warp merge, then a DSMEM st.async merge into rank r (r < 8 finalizes q row r: rmsnorm(a) * sigmoid(gate)). The rank
// that owns slot `seq` folds the new token (norm / RoPE / E4M3, cache row write) as a 17th partial. No global workspace.
// cv16g (attn-b1): verify-1 sliding (q_len 8) in ONE node, built on c16i: one 16-CTA cluster per (request, KV head, 4-token
// half) = 4 clusters; 8 KEY warps x 16 window keys own their keys for ALL 4 tokens (K/V straight from global into registers, no smem
// tiles: e4m3 m16n8k32 QK with 4 token n-tiles, V^T by prmt + cvt once, 16 f16 HMMA PV), partials scaled to g07's fixed reference
// 2^min(m-24,100); 2 HELPER warps (q of the 4 tokens -> smem, the 8 new keys -> smem + FP8 cache rows, finalize rows 2 rank + hw).
// Merge: all 8 key partials of 32 rows parked in smem, warp w sums rows 4w..4w+3 and st.async's them to rank R >> 1 (slot R & 1).
namespace cv16 {
constexpr int HKV = 2, G = 8, D = 64, NR = 16, KT = 128, NW = 8, NHW = 2, NT = (NW + NHW) * 32, SLW = 68, LQ = 8, TQ = 4, NROW = 32;
DV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DV uint32_t mapa(uint32_t a, uint32_t r) { uint32_t o; asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
DV uint32_t crank() { uint32_t r; asm volatile("mov.u32 %0,%%cluster_ctarank;" : "=r"(r)); return r; }
DV void sa4(uint32_t a, float x, float y, float z, float w, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mb) : "memory");
}
DV void sa2(uint32_t a, float x, float y, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
DV uint16_t f2e4x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DV uint32_t e4x2h2(uint32_t v16) { uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)v16)); return r; }
DV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DV uint32_t movt(uint32_t a) { uint32_t r; asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DV uint32_t h2pack(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
DV void mma_e4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV void mma_h(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV uint4 ldg4(const void* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DV uint2 ldg2(const void* p) { uint2 v; asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DV uint32_t ldg1(const void* p) { uint32_t v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DV float bflo(uint32_t w) { return __uint_as_float(w << 16); }
DV float bfhi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
struct __align__(16) Smem {
  float part[4][NROW][SLW];    // key-quarter partials (O[64], L) of the 32 rows (token 8t + head)
  float slot[NHW][NR][SLW];    // helper hw: the 16 rank partials of row 2 rank + hw
  uint4 q8[TQ][32];            // helper -> key warps: E4M3 q fragment (token t, lane (g, c))
  uint16_t nk[LQ][32], nv[LQ][32];  // the 8 new keys / values (E4M3 pairs, dims 2l, 2l+1)
  long long tv[8];
  unsigned long long mbar[NHW];
};
DV float wsum(float x) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
DV float2 e4x2f2(uint32_t v16) { const uint32_t hh = e4x2h2(v16); return __half22float2(*reinterpret_cast<const __half2*>(&hh)); }
// x = 16 bf16 (dims 16c..16c+15 of one row, 4 lanes per row), rms over the row, RoPE pairs (2p, 2p+1) with freq 8c+p
DV void norm_rope16(const uint4& u0, const uint4& u1, const float* cs, const float* sn, float* y) {
  float x[16];
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) { x[2 * i] = bflo(w[i]); x[2 * i + 1] = bfhi(w[i]); }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const float e = x[2 * p] * rr, o = x[2 * p + 1] * rr;
    y[2 * p] = e * cs[p] - o * sn[p];
    y[2 * p + 1] = o * cs[p] + e * sn[p];
  }
}
template <int TS>
__global__ void __launch_bounds__(NT, 1) cv16_kernel(const __nv_bfloat16* __restrict__ qkvp, const long long* __restrict__ posp,
    const long long* __restrict__ locp, const int* __restrict__ seqp, const int* __restrict__ ptp, int pt_stride, int npt,
    uint8_t* kc, uint8_t* vc, const float* __restrict__ ksp, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out,
    const float* __restrict__ invf, float qk_mul, int window, long long* tsp) {
  extern __shared__ __align__(16) unsigned char smraw[];
  Smem& S = *reinterpret_cast<Smem*>(smraw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
  const uint32_t rank = crank();
  const int h = blockIdx.y, b = blockIdx.z >> 1, rh = blockIdx.z & 1;
  qkvp += (size_t)b * LQ * 2304;
  out += (size_t)b * LQ * 1024;
  posp += (size_t)b * LQ;
  locp += (size_t)b * LQ;
  ptp += (size_t)b * pt_stride;
  constexpr uint32_t BYTES = NR * (D + 2) * 4;
  if (warp >= NW) {
    // =============== helper warps hw = 0, 1 ===============
    const int hw = warp - NW;
    if (TS && tid == NW * 32) { for (int k = 1; k < 8; ++k) S.tv[k] = 0; S.tv[0] = gtime(); }
    const float iv = __ldg(invf + lane);
    const float ks = __ldg(ksp), vs = __ldg(vsp);
    const int seq = __ldg(seqp + b);
    uint32_t nkw[4], nvw[4];
    long long pw[4], lw[4];
    const bool wcache = rh == 0 && rank == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ki = 4 * hw + i;
      nkw[i] = ldg1(qkvp + (size_t)ki * 2304 + 1024 + h * D + 2 * lane);
      nvw[i] = ldg1(qkvp + (size_t)ki * 2304 + 1024 + 128 + h * D + 2 * lane);
      pw[i] = __ldg(posp + ki);
      lw[i] = wcache ? __ldg(locp + ki) : 0;
    }
    const int fR = 2 * (int)rank + hw, ftj = fR >> 3, fe = fR & 7, fj = 4 * rh + ftj;
    const uint32_t gw = ldg1(qkvp + (size_t)fj * 2304 + 1024 + 256 + (h * G + fe) * D + 2 * lane);
    const uint32_t fq = ldg1(qkvp + (size_t)fj * 2304 + (h * G + fe) * D + 2 * lane);
    const long long fpos = __ldg(posp + fj);
    if (hw == 0 && lane == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&S.mbar[0])) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&S.mbar[1])) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}" ::"r"(sa(&S.mbar[0])), "r"(BYTES) : "memory");
      asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}" ::"r"(sa(&S.mbar[1])), "r"(BYTES) : "memory");
    }
    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    if (TS && tid == NW * 32) S.tv[1] = gtime();
    // new keys 4 hw .. 4 hw + 3 (lane = dims 2l, 2l+1, RoPE freq l) -> smem (+ FP8 cache rows: rank 0 of half 0)
    const float iks = __frcp_rn(ks), ivs = __frcp_rn(vs);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float s_l, c_l;
      sincosf((float)pw[i] * iv, &s_l, &c_l);
      float k0 = bflo(nkw[i]), k1 = bfhi(nkw[i]);
      const float rk = rsqrtf(wsum(k0 * k0 + k1 * k1) / 64.0f + 1e-5f);
      k0 *= rk; k1 *= rk;
      const uint16_t kc8 = f2e4x2((k0 * c_l - k1 * s_l) * iks, (k1 * c_l + k0 * s_l) * iks);
      const uint16_t vc8 = f2e4x2(bflo(nvw[i]) * ivs, bfhi(nvw[i]) * ivs);
      S.nk[4 * hw + i][lane] = kc8;
      S.nv[4 * hw + i][lane] = vc8;
      if (wcache) {
        const size_t off = ((size_t)lw[i] * HKV + h) * D + 2 * lane;
        *reinterpret_cast<uint16_t*>(kc + off) = kc8;
        *reinterpret_cast<uint16_t*>(vc + off) = vc8;
      }
    }
    // finalizer row q (lane layout) and gate
    float fq0, fq1;
    {
      float s_l, c_l;
      sincosf((float)fpos * iv, &s_l, &c_l);
      float q0 = bflo(fq), q1 = bfhi(fq);
      const float rq = rsqrtf(wsum(q0 * q0 + q1 * q1) / 64.0f + 1e-5f);
      q0 *= rq; q1 *= rq;
      const float2 qf = e4x2f2(f2e4x2(q0 * c_l - q1 * s_l, q1 * c_l + q0 * s_l));
      fq0 = qf.x; fq1 = qf.y;
    }
    const float sg0 = __fdividef(1.f, 1.f + __expf(-bflo(gw))), sg1 = __fdividef(1.f, 1.f + __expf(-bfhi(gw)));
    asm volatile("bar.sync 3, %0;" ::"n"(NHW * 32) : "memory");  // both helpers' new keys are in smem
    const float scale = qk_mul * ks;
    const int nlo = max(0, seq + fj - (window - 1)) - seq;  // new key i valid iff nlo <= i <= fj
    float ns[LQ], n0[LQ], n1[LQ];
#pragma unroll
    for (int i = 0; i < LQ; ++i) {
      const float2 kf = e4x2f2(S.nk[i][lane]);
      const float2 vf = e4x2f2(S.nv[i][lane]);
      ns[i] = fmaf(fq0, kf.x, fq1 * kf.y);
      n0[i] = vf.x; n1[i] = vf.y;
    }
#pragma unroll
    for (int i = 0; i < LQ; ++i) ns[i] = wsum(ns[i]);
    float A0 = 0.f, A1 = 0.f, LN = 0.f;
#pragma unroll
    for (int i = 0; i < LQ; ++i) {
      const float w = (i <= fj && i >= nlo) ? ex2(fminf(ns[i] * scale - 24.f, 100.f)) : 0.f;
      A0 = fmaf(w, n0[i], A0); A1 = fmaf(w, n1[i], A1); LN += w;
    }
    for (uint32_t d = 0, it = 0; !d; ++it) {
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(d) : "r"(sa(&S.mbar[hw])) : "memory");
      if (it > (1u << 22)) asm volatile("trap;");
    }
    if (TS && tid == NW * 32) S.tv[4] = gtime();
    float B0[4] = {A0, 0.f, 0.f, 0.f}, B1[4] = {A1, 0.f, 0.f, 0.f}, LL[4] = {LN, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < NR; ++s) {
      const float2 v = *reinterpret_cast<const float2*>(&S.slot[hw][s][2 * lane]);
      B0[s & 3] += v.x; B1[s & 3] += v.y; LL[s & 3] += S.slot[hw][s][D];
    }
    const float a0 = (B0[0] + B0[1]) + (B0[2] + B0[3]), a1 = (B1[0] + B1[1]) + (B1[2] + B1[3]);
    const float L = (LL[0] + LL[1]) + (LL[2] + LL[3]);
    const float ss = wsum(fmaf(a0, a0, a1 * a1));
    const float inv = __fdividef(vs, L > 0.f ? L : 1.f);
    const float rr = rsqrtf(ss * (inv * inv) / 64.0f + 1e-5f) * inv;
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)fj * 1024 + (h * G + fe) * D + 2 * lane) = __floats2bfloat162_rn(a0 * rr * sg0, a1 * rr * sg1);
    if (TS && tid == NW * 32) {
      S.tv[5] = gtime();
      long long* ts = tsp + ((size_t)(blockIdx.z * HKV + h) * NR + rank) * 8;
      for (int k = 0; k < 6; ++k) ts[k] = S.tv[k];
    }
    return;
  }
  // =============== key warps 0..7 = (token pair tp = w & 1, 32-key quarter kq = w >> 1) ===============
  const int tp = warp & 1, kq = warp >> 1;
  const int pfirst = max(0, npt - LQ - (window - 1));
  const int pkb = pfirst + KT * (int)rank + 32 * kq, pkn = max(0, min(32, npt - LQ - pkb));
  int pv = lane < pkn ? __ldg(ptp + pkb + lane) : 0;
  const int seq = __ldg(seqp + b);
  const float ks = __ldg(ksp);
  const bool qw = warp < TQ;  // key warps 0..3 also prepare q of token 4 rh + warp
  float iv = 0.f;
  long long pq = 0;
  uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = qa;
  if (qw) {
    iv = __ldg(invf + lane);
    pq = __ldg(posp + 4 * rh + warp);
    const __nv_bfloat16* qrow = qkvp + (size_t)(4 * rh + warp) * 2304 + (h * G + g) * D + 16 * c;
    qa = ldg4(qrow); qb = ldg4(qrow + 8);
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int first = max(0, seq - (window - 1));
  const int kb = first + KT * (int)rank + 32 * kq;
  const int kn = max(0, min(32, seq - kb));
  if (kb != pkb || kn != pkn) pv = lane < kn ? __ldg(ptp + kb + lane) : 0;
  uint4 kA[2][2];
  uint2 vr[2][4];
#pragma unroll
  for (int gr = 0; gr < 2; ++gr) {
    const int p0 = __shfl_sync(0xffffffffu, pv, 16 * gr + g), p1 = __shfl_sync(0xffffffffu, pv, 16 * gr + g + 8);
    kA[gr][0] = 16 * gr + g < kn ? ldg4(kc + ((size_t)p0 * HKV + h) * D + 16 * c) : make_uint4(0u, 0u, 0u, 0u);
    kA[gr][1] = 16 * gr + g + 8 < kn ? ldg4(kc + ((size_t)p1 * HKV + h) * D + 16 * c) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = 16 * gr + 2 * c + (i & 1) + 8 * (i >> 1);
      const int pt = __shfl_sync(0xffffffffu, pv, t);
      vr[gr][i] = t < kn ? ldg2(vc + ((size_t)pt * HKV + h) * D + 8 * g) : make_uint2(0u, 0u);
    }
  }
  // (cv16p) q prep of token 4 rh + w right after the K/V issue, BEFORE the V conversion waits for the V rows: q is ready when K/V land
  if (qw) {
    float s_l, c_l;
    sincosf((float)pq * iv, &s_l, &c_l);
    float cs[8], sn[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) { cs[p] = __shfl_sync(0xffffffffu, c_l, 8 * c + p); sn[p] = __shfl_sync(0xffffffffu, s_l, 8 * c + p); }
    float y[16];
    norm_rope16(qa, qb, cs, sn, y);
    uint32_t q8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q8[i] = (uint32_t)f2e4x2(y[4 * i], y[4 * i + 1]) | ((uint32_t)f2e4x2(y[4 * i + 2], y[4 * i + 3]) << 16);
    S.q8[warp][lane] = make_uint4(q8[0], q8[1], q8[2], q8[3]);
  }
  const float scale = qk_mul * ks;
#if !CVLATE
  uint32_t va[2][4][4];
#pragma unroll
  for (int gr = 0; gr < 2; ++gr) {
#pragma unroll
    for (int hw2 = 0; hw2 < 2; ++hw2) {
      const uint32_t A0 = hw2 ? vr[gr][0].y : vr[gr][0].x, A1 = hw2 ? vr[gr][1].y : vr[gr][1].x;
      const uint32_t A2 = hw2 ? vr[gr][2].y : vr[gr][2].x, A3 = hw2 ? vr[gr][3].y : vr[gr][3].x;
      const uint32_t lo01 = prmt(A0, A1, 0x5140), hi01 = prmt(A0, A1, 0x7362);
      const uint32_t lo89 = prmt(A2, A3, 0x5140), hi89 = prmt(A2, A3, 0x7362);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t x01 = q ? hi01 : lo01, x89 = q ? hi89 : lo89;
        va[gr][2 * hw2 + q][0] = e4x2h2(x01 & 0xFFFF); va[gr][2 * hw2 + q][1] = e4x2h2(x01 >> 16);
        va[gr][2 * hw2 + q][2] = e4x2h2(x89 & 0xFFFF); va[gr][2 * hw2 + q][3] = e4x2h2(x89 >> 16);
      }
    }
  }
#endif
  asm volatile("bar.sync 1, %0;" ::"n"(NW * 32) : "memory");  // q8 of the 4 tokens ready (key warps only)
  // tokens 2 tp + u (u = 0, 1) x key groups gr = 0, 1, phase-major
  float sc[2][2][4], mx0[2], mx1[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int t = 2 * tp + u;
    const uint4 qv = S.q8[t][lane];
    const int lo = max(0, seq + 4 * rh + t - (window - 1));
    mx0[u] = -INFINITY; mx1[u] = -INFINITY;
#pragma unroll
    for (int gr = 0; gr < 2; ++gr) {
      float s2[4] = {0.f, 0.f, 0.f, 0.f};
      float* z = sc[u][gr];
      z[0] = z[1] = z[2] = z[3] = 0.f;
      mma_e4(z, kA[gr][0].x, kA[gr][1].x, kA[gr][0].y, kA[gr][1].y, qv.x, qv.y);
      mma_e4(s2, kA[gr][0].z, kA[gr][1].z, kA[gr][0].w, kA[gr][1].w, qv.z, qv.w);
      const int ka = kb + 16 * gr + g;
      const bool v0 = 16 * gr + g < kn && ka >= lo, v1 = 16 * gr + g + 8 < kn && ka + 8 >= lo;
      z[0] = v0 ? (z[0] + s2[0]) * scale : -INFINITY; z[1] = v0 ? (z[1] + s2[1]) * scale : -INFINITY;
      z[2] = v1 ? (z[2] + s2[2]) * scale : -INFINITY; z[3] = v1 ? (z[3] + s2[3]) * scale : -INFINITY;
      mx0[u] = fmaxf(mx0[u], fmaxf(z[0], z[2])); mx1[u] = fmaxf(mx1[u], fmaxf(z[1], z[3]));
    }
  }
#if CVLATE  // (cv16r) V -> f16 after the QK: the QK starts when K lands, the conversion fills the max-shuffle latency
  uint32_t va[2][4][4];
#pragma unroll
  for (int gr = 0; gr < 2; ++gr) {
#pragma unroll
    for (int hw2 = 0; hw2 < 2; ++hw2) {
      const uint32_t A0 = hw2 ? vr[gr][0].y : vr[gr][0].x, A1 = hw2 ? vr[gr][1].y : vr[gr][1].x;
      const uint32_t A2 = hw2 ? vr[gr][2].y : vr[gr][2].x, A3 = hw2 ? vr[gr][3].y : vr[gr][3].x;
      const uint32_t lo01 = prmt(A0, A1, 0x5140), hi01 = prmt(A0, A1, 0x7362);
      const uint32_t lo89 = prmt(A2, A3, 0x5140), hi89 = prmt(A2, A3, 0x7362);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t x01 = q ? hi01 : lo01, x89 = q ? hi89 : lo89;
        va[gr][2 * hw2 + q][0] = e4x2h2(x01 & 0xFFFF); va[gr][2 * hw2 + q][1] = e4x2h2(x01 >> 16);
        va[gr][2 * hw2 + q][2] = e4x2h2(x89 & 0xFFFF); va[gr][2 * hw2 + q][3] = e4x2h2(x89 >> 16);
      }
    }
  }
#endif
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
#pragma unroll
    for (int u = 0; u < 2; ++u) { mx0[u] = fmaxf(mx0[u], __shfl_xor_sync(0xffffffffu, mx0[u], o)); mx1[u] = fmaxf(mx1[u], __shfl_xor_sync(0xffffffffu, mx1[u], o)); }
  }
  float oa[2][4][4], l0[2], l1[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const float Z0 = mx0[u] == -INFINITY ? 0.f : mx0[u], Z1 = mx1[u] == -INFINITY ? 0.f : mx1[u];
    mx0[u] = Z0; mx1[u] = Z1;
    l0[u] = 0.f; l1[u] = 0.f;
#pragma unroll
    for (int m = 0; m < 4; ++m) oa[u][m][0] = oa[u][m][1] = oa[u][m][2] = oa[u][m][3] = 0.f;
#pragma unroll
    for (int gr = 0; gr < 2; ++gr) {
      const float* z = sc[u][gr];
      const float e0 = ex2(z[0] - Z0), e1 = ex2(z[1] - Z1), e2 = ex2(z[2] - Z0), e3 = ex2(z[3] - Z1);
      l0[u] += e0 + e2; l1[u] += e1 + e3;
      const uint32_t pb0 = movt(h2pack(e0, e1)), pb1 = movt(h2pack(e2, e3));
#pragma unroll
      for (int m = 0; m < 4; ++m) mma_h(oa[u][m], va[gr][m][0], va[gr][m][1], va[gr][m][2], va[gr][m][3], pb0, pb1);
    }
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
#pragma unroll
    for (int u = 0; u < 2; ++u) { l0[u] += __shfl_xor_sync(0xffffffffu, l0[u], o); l1[u] += __shfl_xor_sync(0xffffffffu, l1[u], o); }
  }
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int t = 2 * tp + u;
    const float f0 = ex2(fminf(mx0[u] - 24.f, 100.f)), f1 = ex2(fminf(mx1[u] - 24.f, 100.f));
    float* r0 = &S.part[kq][8 * t + 2 * c][0];
    float* r1 = &S.part[kq][8 * t + 2 * c + 1][0];
#if CVPK  // (cv16u) odd-g lanes store their two halves in swapped order: each STS.128 hits 8 distinct 4-bank groups per quarter warp (was 2-way)
    {
      const float4 A = make_float4(oa[u][0][0] * f0, oa[u][0][2] * f0, oa[u][1][0] * f0, oa[u][1][2] * f0);
      const float4 B = make_float4(oa[u][2][0] * f0, oa[u][2][2] * f0, oa[u][3][0] * f0, oa[u][3][2] * f0);
      const float4 C = make_float4(oa[u][0][1] * f1, oa[u][0][3] * f1, oa[u][1][1] * f1, oa[u][1][3] * f1);
      const float4 E = make_float4(oa[u][2][1] * f1, oa[u][2][3] * f1, oa[u][3][1] * f1, oa[u][3][3] * f1);
      const bool od = g & 1;
      const int o1 = od ? 4 : 0, o2 = od ? 0 : 4;
      *reinterpret_cast<float4*>(r0 + 8 * g + o1) = od ? B : A;
      *reinterpret_cast<float4*>(r0 + 8 * g + o2) = od ? A : B;
      *reinterpret_cast<float4*>(r1 + 8 * g + o1) = od ? E : C;
      *reinterpret_cast<float4*>(r1 + 8 * g + o2) = od ? C : E;
    }
#else
    *reinterpret_cast<float4*>(r0 + 8 * g) = make_float4(oa[u][0][0] * f0, oa[u][0][2] * f0, oa[u][1][0] * f0, oa[u][1][2] * f0);
    *reinterpret_cast<float4*>(r0 + 8 * g + 4) = make_float4(oa[u][2][0] * f0, oa[u][2][2] * f0, oa[u][3][0] * f0, oa[u][3][2] * f0);
    *reinterpret_cast<float4*>(r1 + 8 * g) = make_float4(oa[u][0][1] * f1, oa[u][0][3] * f1, oa[u][1][1] * f1, oa[u][1][3] * f1);
    *reinterpret_cast<float4*>(r1 + 8 * g + 4) = make_float4(oa[u][2][1] * f1, oa[u][2][3] * f1, oa[u][3][1] * f1, oa[u][3][3] * f1);
#endif
    if (g == 0) { r0[D] = l0[u] * f0; r1[D] = l1[u] * f1; }
  }
  if (TS && tid == 0) S.tv[2] = gtime();
  asm volatile("bar.sync 2, %0;" ::"n"(NW * 32) : "memory");  // key warps only
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int R = 4 * warp + i;
    float a0 = 0.f, a1 = 0.f, L = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 v = *reinterpret_cast<const float2*>(&S.part[p][R][2 * lane]);
      a0 += v.x; a1 += v.y; L += S.part[p][R][D];
    }
    const uint32_t dst = (uint32_t)(R >> 1), si = rank;
    const uint32_t mr = mapa(sa(&S.mbar[R & 1]), dst);
    sa2(mapa(sa(&S.slot[R & 1][si][2 * lane]), dst), a0, a1, mr);
    if (lane == 0) sa2(mapa(sa(&S.slot[R & 1][si][D]), dst), L, L, mr);
  }
  if (TS && tid == 0) S.tv[3] = gtime();
}
}  // namespace cv16
#include <cuda_runtime.h>
int cv16_launch(int64_t qkv, int64_t pos, int64_t loc, int64_t seq, int64_t pt, int pt_stride, int npt, int64_t kc, int64_t vc,
                int64_t ksp, int64_t vsp, int64_t out, int64_t invf, double qk_mul, int window, int64_t st, int64_t ts, int B) {
  using namespace cv16;
  void (*k)(const __nv_bfloat16*, const long long*, const long long*, const int*, const int*, int, int, uint8_t*, uint8_t*, const float*,
            const float*, __nv_bfloat16*, const float*, float, int, long long*) = ts ? cv16_kernel<1> : cv16_kernel<0>;
  static bool done[2] = {false, false};
  const int ti = ts ? 1 : 0;
  if (!done[ti]) {
    cudaError_t e0 = cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e0 == cudaSuccess) e0 = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Smem));
    if (e0 != cudaSuccess) return -3000 - (int)e0;
    done[ti] = true;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(NR, HKV, 2 * B); lc.blockDim = dim3(NT, 1, 1); lc.dynamicSmemBytes = sizeof(Smem); lc.stream = (cudaStream_t)st;
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NR; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&lc, k, (const __nv_bfloat16*)qkv, (const long long*)pos, (const long long*)loc, (const int*)seq,
                                     (const int*)pt, pt_stride, npt, (uint8_t*)kc, (uint8_t*)vc, (const float*)ksp, (const float*)vsp,
                                     (__nv_bfloat16*)out, (const float*)invf, (float)qk_mul, window, (long long*)ts);
  if (e == cudaSuccess) e = cudaGetLastError();
  return e == cudaSuccess ? 0 : -1000 - (int)e;
}
'''}
# (attn-b1 r2) cb: batched sliding decode (q_len 1, B in ATB1_CB_B) in ONE node: cluster of 8 CTAs per request, both KV
# heads per CTA (warp pairs read the two 64-B halves of each 128-B cache row), cl2 math per warp, fixed-reference sums,
# smem + DSMEM merge, finalize on rank row >> 1. Knob ATB1_CB_B (() = champion paths).
_ATB1_SRC['cb'] = r'''#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define DV __device__ __forceinline__
#ifndef CB_DIET
#define CB_DIET 1  // (dp-att-slide diet) explicit f16 QK MMAs + .H1 high-half cvt; 0 = previous code
#endif
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
// cb (attn-b1 r2): batched sliding decode (q_len 1, B = 16 / 32) in ONE node. Cluster of NR CTAs per request; each CTA covers
// 2048 / NR window keys for BOTH KV heads: warp w = (head w & 1, key block w >> 1), so the two warps of a pair read the two
// 64-B halves of the same 128-B cache rows back to back (measured mb6: one-head CTAs cost +0.7 us at B=16, +2.2 us at B=32 in
// the gather alone). Per warp the cl2 math (e4m3 m16n8k32 QK with keys as M, movmatrix P^T, f16 O^T = V^T P^T); the warp whose
// key block holds position `seq` substitutes the new token (norm / RoPE / E4M3 of qkv's k, v) into its K/V fragments and
// writes the FP8 cache rows. Partials are scaled to the champion's fixed reference 2^min(m-24, 100) (plain sums), merged over
// the NW/2 warps of a head in smem, then over the NR ranks by DSMEM st.async into rank (row >> 1) (16 rows / 8 ranks), which
// finalizes rmsnorm(a) * sigmoid(gate). No workspace, no second node. Bounded mbarrier wait (2^22 polls, then trap).
namespace cb {
constexpr int HKV = 2, G = 8, D = 64, SLW = 68;
DV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DV uint32_t mapa(uint32_t a, uint32_t r) { uint32_t o; asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
DV uint32_t crank() { uint32_t r; asm volatile("mov.u32 %0,%%cluster_ctarank;" : "=r"(r)); return r; }
DV void sa4(uint32_t a, float x, float y, float z, float w, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mb) : "memory");
}
DV void sa2(uint32_t a, float x, float y, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
DV uint16_t f2e4x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DV uint32_t e4x2h2(uint32_t v16) { uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)v16)); return r; }
// high-half e4m3x2 -> f16x2 via the .H1 operand selector (no SHF)
DV uint32_t e4x2h2hi(uint32_t v) { uint32_t r; asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %1;\ncvt.rn.f16x2.e4m3x2 %0, hi;\n}" : "=r"(r) : "r"(v)); return r; }
#if CB_DIET
#define CB_E4HI(x) e4x2h2hi(x)
#else
#define CB_E4HI(x) e4x2h2((x) >> 16)
#endif
DV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DV uint32_t movt(uint32_t a) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DV uint32_t h2pack(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
#if CB_DIET
DV void mma_h(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1);
DV void mma_e4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  // e4m3 m16n8k32 as two f16 m16n8k16 accumulating in place (exact e4m3 -> f16; the same k permutation for A and B:
  // e4m3 k 4c..4c+3 -> f16 slots 2c, 2c+1 | 2c+8, 2c+9). sm_90 has no e4m3 mma.sync: ptxas's own emulation adds a zero-C HMMA
  // + FADD per call.
  mma_h(c, e4x2h2(a0), e4x2h2(a1), e4x2h2hi(a0), e4x2h2hi(a1), e4x2h2(b0), e4x2h2hi(b0));
  mma_h(c, e4x2h2(a2), e4x2h2(a3), e4x2h2hi(a2), e4x2h2hi(a3), e4x2h2(b1), e4x2h2hi(b1));
}
#else
DV void mma_e4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
DV void mma_h(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV uint4 ldg4(const void* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DV uint2 ldg2(const void* p) { uint2 v; asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DV uint32_t ldg1(const void* p) { uint32_t v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DV float bflo(uint32_t w) { return __uint_as_float(w << 16); }
DV float bfhi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
// x = 16 bf16 (dims 16c..16c+15 of one row, 4 lanes per row), rms over the row, RoPE pairs (2p, 2p+1) with freq 8c+p
DV void norm_rope16(const uint4& u0, const uint4& u1, const float* cs, const float* sn, float* y) {
  float x[16];
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) { x[2 * i] = bflo(w[i]); x[2 * i + 1] = bfhi(w[i]); }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const float e = x[2 * p] * rr, o = x[2 * p + 1] * rr;
    y[2 * p] = e * cs[p] - o * sn[p];
    y[2 * p + 1] = o * cs[p] + e * sn[p];
  }
}
#ifndef CB_DIRECT
#define CB_DIRECT 0
#endif
template <int NR, int NW>
struct __align__(16) Smem {
#if !CB_DIRECT
  float part[NW][G][SLW];        // per-warp partials (O[64], -, l) of the warp's head, 8 q rows
#endif
  float slot[NR][16 / NR][SLW];  // my 16 / NR finalize rows: one partial per rank
#if CB_DIRECT
  float slotd[NR][NW / 2][16 / NR][SLW];  // CB_DIRECT: one partial per (rank, key block) for my rows
#endif
  long long tv[8];
  unsigned long long mbar;
};
template <int NR, int NW, int MINB, int TS>
__global__ void __launch_bounds__(NW * 32, MINB) cb_kernel(
    const __nv_bfloat16* __restrict__ qkvp, const long long* __restrict__ posp, const long long* __restrict__ locp,
    const int* __restrict__ seqp, const int* __restrict__ ptp, int pt_stride, int npt, uint8_t* kc, uint8_t* vc,
    const float* __restrict__ ksp, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, const float* __restrict__ invf,
    float qk_mul, int window, long long* tsp) {
  constexpr int NT = NW * 32, KT = 2048 / NR, NB = NW / 2, KPW = KT / NB, NJ = KPW / 16, RPR = 16 / NR;
  static_assert(NB * KPW == KT && KPW % 16 == 0 && KPW <= 64 && NT >= 256 && RPR * NR == 16, "geometry");
  static_assert(!CB_DIRECT || RPR >= 2, "direct sends need 2 rows per finalizer");
  __shared__ Smem<NR, NW> S;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3;
  const uint32_t rank = crank();
  const int b = blockIdx.y, h = warp & 1, kblk = warp >> 1;
  qkvp += (size_t)b * 2304;
  out += (size_t)b * 1024;
  ptp += (size_t)b * pt_stride;
  constexpr uint32_t BYTES = (CB_DIRECT ? NB : 1) * NR * RPR * (D + 2) * 4;
  if (TS && tid == 0) { for (int k = 1; k < 8; ++k) S.tv[k] = 0; S.tv[0] = gtime(); }
  // ---- independent loads first: seq, pos, q, new k / v, gate of my finalize rows, rope freq
  const int seq = __ldg(seqp + b);
  const long long pos = __ldg(posp + b);
  const __nv_bfloat16* qrow = qkvp + (h * G + g) * D + 16 * c;
  const uint4 qa = ldg4(qrow), qb = ldg4(qrow + 8);
  const uint4 na = ldg4(qkvp + 1024 + h * D + 16 * c), nb = ldg4(qkvp + 1024 + h * D + 16 * c + 8);
  const uint4 nvv = ldg4(qkvp + 1024 + 128 + h * D + 8 * g);
  const float iv = __ldg(invf + lane);
  const float ks = __ldg(ksp), vs = __ldg(vsp);
  uint32_t gw = 0;
  if (warp < RPR) gw = ldg1(qkvp + 1024 + 256 + (RPR * rank + warp) * D + 2 * lane);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sa(&S.mbar)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}" ::"r"(sa(&S.mbar)), "r"(BYTES) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // init is fenced by fence.mbarrier_init
  // ---- page ids of my block, then the K/V rows (cl2 fragment layout)
  const int first = max(0, seq - (window - 1));
  const int kb = first + KT * (int)rank + KPW * kblk;   // my first key
  const int kn = max(0, min(KPW, seq - kb));            // cached keys in my block
  const int ka = max(0, min(KPW, seq + 1 - kb));        // + the new token
  int pv0 = lane < kn ? __ldg(ptp + kb + lane) : 0;
  int pv1 = (KPW > 32 && lane + 32 < kn) ? __ldg(ptp + kb + lane + 32) : 0;
  uint4 kr[NJ][2];
  uint2 vr[NJ][4];
#ifndef CB_KFIRST
#define CB_KFIRST 1
#endif
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int t = 16 * j + g + 8 * i;
      const int p = __shfl_sync(0xffffffffu, j < 2 ? pv0 : pv1, t & 31);
      kr[j][i] = t < kn ? ldg4(kc + ((size_t)p * HKV + h) * D + 16 * c) : make_uint4(0u, 0u, 0u, 0u);
    }
#if CB_KFIRST
  }
  asm volatile("" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
#endif
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t = 16 * j + 2 * c + (i & 1) + 8 * (i >> 1);
      const int p = __shfl_sync(0xffffffffu, j < 2 ? pv0 : pv1, t & 31);
      vr[j][i] = t < kn ? ldg2(vc + ((size_t)p * HKV + h) * D + 8 * g) : make_uint2(0u, 0u);
    }
  }
  if (TS && tid == 0) S.tv[1] = gtime();
  long long* wts = TS ? tsp + ((size_t)b * NR + rank) * (8 + 4 * NW) + 8 + 4 * warp : nullptr;
  if (TS && lane == 0) wts[0] = gtime();
#ifndef CB_PROBE
#define CB_PROBE 0
#endif
  if (CB_PROBE == 1) {  // timing probe: gather only (wrong output)
    uint32_t x = 0;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      x ^= kr[j][0].x ^ kr[j][0].y ^ kr[j][0].z ^ kr[j][0].w ^ kr[j][1].x ^ kr[j][1].y ^ kr[j][1].z ^ kr[j][1].w;
#pragma unroll
      for (int i = 0; i < 4; ++i) x ^= vr[j][i].x ^ vr[j][i].y;
    }
    reinterpret_cast<uint32_t*>(out)[(tid + 64 * rank) & 511] = x ^ qa.x ^ na.x ^ nvv.x ^ gw;
    return;
  }
  // ---- q (and the new key) while the rows fly: rmsnorm + RoPE + E4M3
  float sn_l, cs_l;
  sincosf((float)pos * iv, &sn_l, &cs_l);
  float cs[8], sn[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) { cs[p] = __shfl_sync(0xffffffffu, cs_l, 8 * c + p); sn[p] = __shfl_sync(0xffffffffu, sn_l, 8 * c + p); }
  uint32_t q8[4];
  {
    float y[16];
    norm_rope16(qa, qb, cs, sn, y);
#pragma unroll
    for (int i = 0; i < 4; ++i) q8[i] = (uint32_t)f2e4x2(y[4 * i], y[4 * i + 1]) | ((uint32_t)f2e4x2(y[4 * i + 2], y[4 * i + 3]) << 16);
  }
  const int tn = seq - kb;  // new token's index in my block (owner iff 0 <= tn < KPW)
  const bool own = tn >= 0 && tn < KPW;
  if (own) {  // warp-uniform
    float y[16];
    norm_rope16(na, nb, cs, sn, y);
    const float iks = __frcp_rn(ks), ivs = __frcp_rn(vs);
    uint4 k8;
    k8.x = (uint32_t)f2e4x2(y[0] * iks, y[1] * iks) | ((uint32_t)f2e4x2(y[2] * iks, y[3] * iks) << 16);
    k8.y = (uint32_t)f2e4x2(y[4] * iks, y[5] * iks) | ((uint32_t)f2e4x2(y[6] * iks, y[7] * iks) << 16);
    k8.z = (uint32_t)f2e4x2(y[8] * iks, y[9] * iks) | ((uint32_t)f2e4x2(y[10] * iks, y[11] * iks) << 16);
    k8.w = (uint32_t)f2e4x2(y[12] * iks, y[13] * iks) | ((uint32_t)f2e4x2(y[14] * iks, y[15] * iks) << 16);
    uint2 v8;
    v8.x = (uint32_t)f2e4x2(bflo(nvv.x) * ivs, bfhi(nvv.x) * ivs) | ((uint32_t)f2e4x2(bflo(nvv.y) * ivs, bfhi(nvv.y) * ivs) << 16);
    v8.y = (uint32_t)f2e4x2(bflo(nvv.z) * ivs, bfhi(nvv.z) * ivs) | ((uint32_t)f2e4x2(bflo(nvv.w) * ivs, bfhi(nvv.w) * ivs) << 16);
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#pragma unroll
      for (int i = 0; i < 2; ++i) if (16 * j + g + 8 * i == tn) kr[j][i] = k8;
#pragma unroll
      for (int i = 0; i < 4; ++i) if (16 * j + 2 * c + (i & 1) + 8 * (i >> 1) == tn) vr[j][i] = v8;
    }
    const long long loc = __ldg(locp + b);
    const size_t off = ((size_t)loc * HKV + h) * D;
    if (g == 0) *reinterpret_cast<uint4*>(kc + off + 16 * c) = k8;
    if (c == 0) *reinterpret_cast<uint2*>(vc + off + 8 * g) = v8;
  }
  const float scale = qk_mul * ks;
  float sc[NJ][4];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
    mma_e4(sc[j], kr[j][0].x, kr[j][1].x, kr[j][0].y, kr[j][1].y, q8[0], q8[1]);
    mma_e4(sc[j], kr[j][0].z, kr[j][1].z, kr[j][0].w, kr[j][1].w, q8[2], q8[3]);
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int t = 16 * j + g;
    const bool v0 = t < ka, v1 = t + 8 < ka;
    sc[j][0] = v0 ? sc[j][0] * scale : -INFINITY; sc[j][1] = v0 ? sc[j][1] * scale : -INFINITY;
    sc[j][2] = v1 ? sc[j][2] * scale : -INFINITY; sc[j][3] = v1 ? sc[j][3] * scale : -INFINITY;
    mx0 = fmaxf(mx0, fmaxf(sc[j][0], sc[j][2]));
    mx1 = fmaxf(mx1, fmaxf(sc[j][1], sc[j][3]));
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
  const float B0 = mx0 == -INFINITY ? 0.f : mx0, B1 = mx1 == -INFINITY ? 0.f : mx1;
  if (TS && tid == 0) S.tv[6] = gtime() + (long long)(B0 * 0.f);
  if (TS && lane == 0) wts[1] = gtime() + (long long)(B0 * 0.f + B1 * 0.f);
  float l0 = 0.f, l1 = 0.f;
  uint32_t pb[NJ][2];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const float p0 = ex2(sc[j][0] - B0), p1 = ex2(sc[j][1] - B1), p2 = ex2(sc[j][2] - B0), p3 = ex2(sc[j][3] - B1);
    l0 += p0 + p2; l1 += p1 + p3;
    pb[j][0] = movt(h2pack(p0, p1));
    pb[j][1] = movt(h2pack(p2, p3));
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) { l0 += __shfl_xor_sync(0xffffffffu, l0, o); l1 += __shfl_xor_sync(0xffffffffu, l1, o); }
  float oa[4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) oa[mt][0] = oa[mt][1] = oa[mt][2] = oa[mt][3] = 0.f;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
#pragma unroll
    for (int hw = 0; hw < 2; ++hw) {
      const uint32_t A0 = hw ? vr[j][0].y : vr[j][0].x, A1 = hw ? vr[j][1].y : vr[j][1].x;
      const uint32_t A2 = hw ? vr[j][2].y : vr[j][2].x, A3 = hw ? vr[j][3].y : vr[j][3].x;
      const uint32_t lo01 = prmt(A0, A1, 0x5140), hi01 = prmt(A0, A1, 0x7362);
      const uint32_t lo89 = prmt(A2, A3, 0x5140), hi89 = prmt(A2, A3, 0x7362);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t x01 = q ? hi01 : lo01, x89 = q ? hi89 : lo89;
        mma_h(oa[2 * hw + q], e4x2h2(x01 & 0xFFFF), CB_E4HI(x01), e4x2h2(x89 & 0xFFFF), CB_E4HI(x89), pb[j][0], pb[j][1]);
      }
    }
  }
  if (TS && tid == 0) S.tv[2] = gtime();
  if (TS && lane == 0) wts[2] = gtime() + (long long)(oa[0][0] * 0.f + oa[3][3] * 0.f);
  {
    const float f0 = ex2(fminf(B0 - 24.f, 100.f)), f1 = ex2(fminf(B1 - 24.f, 100.f));
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) { oa[mt][0] *= f0; oa[mt][2] *= f0; oa[mt][1] *= f1; oa[mt][3] *= f1; }
    l0 *= f0; l1 *= f1;
#if CB_DIRECT
    // each lane holds q rows 2c, 2c+1 of head h, dims 8g..8g+7: both rows belong to rank (8h + 2c) / RPR
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every rank's mbarrier is initialised
    {
      const int row = 8 * h + 2 * c, ix = row % RPR;
      const uint32_t dst = (uint32_t)(row / RPR), mr = mapa(sa(&S.mbar), dst);
      const uint32_t a0 = mapa(sa(&S.slotd[rank][kblk][ix][8 * g]), dst), a1 = mapa(sa(&S.slotd[rank][kblk][ix + 1][8 * g]), dst);
      sa4(a0, oa[0][0], oa[0][2], oa[1][0], oa[1][2], mr);
      sa4(a0 + 16, oa[2][0], oa[2][2], oa[3][0], oa[3][2], mr);
      sa4(a1, oa[0][1], oa[0][3], oa[1][1], oa[1][3], mr);
      sa4(a1 + 16, oa[2][1], oa[2][3], oa[3][1], oa[3][3], mr);
      if (g == 0) {
        sa2(mapa(sa(&S.slotd[rank][kblk][ix][D]), dst), l0, l0, mr);
        sa2(mapa(sa(&S.slotd[rank][kblk][ix + 1][D]), dst), l1, l1, mr);
      }
    }
#else
    float* r0 = &S.part[warp][2 * c][0];
    float* r1 = &S.part[warp][2 * c + 1][0];
    *reinterpret_cast<float4*>(r0 + 8 * g) = make_float4(oa[0][0], oa[0][2], oa[1][0], oa[1][2]);
    *reinterpret_cast<float4*>(r0 + 8 * g + 4) = make_float4(oa[2][0], oa[2][2], oa[3][0], oa[3][2]);
    *reinterpret_cast<float4*>(r1 + 8 * g) = make_float4(oa[0][1], oa[0][3], oa[1][1], oa[1][3]);
    *reinterpret_cast<float4*>(r1 + 8 * g + 4) = make_float4(oa[2][1], oa[2][3], oa[3][1], oa[3][3]);
    if (g == 0) { r0[D + 1] = l0; r1[D + 1] = l1; }
#endif
  }
#if !CB_DIRECT
  __syncthreads();
  if (CB_PROBE == 2) {  // timing probe: gather + compute + local merge, no DSMEM merge / finalize (wrong output)
    if (tid < 256) {
      const int row = tid >> 4, d4 = (tid & 15) * 4, hh = row >> 3, qr = row & 7;
      float a = 0.f;
#pragma unroll
      for (int k = 0; k < NB; ++k) a += S.part[2 * k + hh][qr][d4] + S.part[2 * k + hh][qr][D + 1];
      if (rank == 0) out[row * D + d4] = __float2bfloat16(a + __uint_as_float(gw));
    }
    return;
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every rank's mbarrier is initialised
  if (tid < 256) {
    // thread -> (row = 8 h + q head, 4 dims); sum the NB warps of head h; send to rank row / RPR, slot (rank, row % RPR)
    const int row = tid >> 4, d4 = (tid & 15) * 4, hh = row >> 3, qr = row & 7;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
#pragma unroll
    for (int k = 0; k < NB; ++k) {
      const float* p = &S.part[2 * k + hh][qr][0];
      const float4 v = *reinterpret_cast<const float4*>(p + d4);
      a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; L += p[D + 1];
    }
    const uint32_t dst = (uint32_t)(row / RPR), mr = mapa(sa(&S.mbar), dst);
    sa4(mapa(sa(&S.slot[rank][row % RPR][d4]), dst), a.x, a.y, a.z, a.w, mr);
    if ((tid & 15) == 0) sa2(mapa(sa(&S.slot[rank][row % RPR][D]), dst), L, L, mr);
  }
#endif
  if (TS && tid == 0) S.tv[3] = gtime();
  if (warp < RPR) {
    for (uint32_t d = 0, it = 0; !d; ++it) {
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(d) : "r"(sa(&S.mbar)) : "memory");
      if (it > (1u << 22)) asm volatile("trap;");
    }
    if (TS && tid == 0) S.tv[4] = gtime();
    float A0[4] = {0.f, 0.f, 0.f, 0.f}, A1[4] = {0.f, 0.f, 0.f, 0.f}, LL[4] = {0.f, 0.f, 0.f, 0.f};
#if CB_DIRECT
#pragma unroll
    for (int s = 0; s < NR * NB; ++s) {
      const float* p = &S.slotd[s / NB][s % NB][warp][0];
      const float2 v = *reinterpret_cast<const float2*>(p + 2 * lane);
      A0[s & 3] += v.x; A1[s & 3] += v.y; LL[s & 3] += p[D];
    }
#else
#pragma unroll
    for (int s = 0; s < NR; ++s) {
      const float2 v = *reinterpret_cast<const float2*>(&S.slot[s][warp][2 * lane]);
      A0[s & 3] += v.x; A1[s & 3] += v.y; LL[s & 3] += S.slot[s][warp][D];
    }
#endif
    const float a0 = (A0[0] + A0[1]) + (A0[2] + A0[3]), a1 = (A1[0] + A1[1]) + (A1[2] + A1[3]), L = (LL[0] + LL[1]) + (LL[2] + LL[3]);
    float ss = fmaf(a0, a0, a1 * a1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = __fdividef(vs, L > 0.f ? L : 1.f);
    const float rr = rsqrtf(ss * (inv * inv) / 64.0f + 1e-5f) * inv;
    const float sg0 = __fdividef(1.f, 1.f + __expf(-bflo(gw))), sg1 = __fdividef(1.f, 1.f + __expf(-bfhi(gw)));
    *reinterpret_cast<__nv_bfloat162*>(out + (RPR * rank + warp) * D + 2 * lane) = __floats2bfloat162_rn(a0 * rr * sg0, a1 * rr * sg1);
  }
  if (TS && tid == 0) {
    S.tv[5] = gtime();
    long long* ts = tsp + ((size_t)b * NR + rank) * (8 + 4 * NW);
    for (int k = 0; k < 7; ++k) ts[k] = S.tv[k];
  }
}
}  // namespace cb
#include <cuda_runtime.h>
int cb_launch(int64_t qkv, int64_t pos, int64_t loc, int64_t seq, int64_t pt, int pt_stride, int npt, int64_t kc, int64_t vc,
              int64_t ksp, int64_t vsp, int64_t out, int64_t invf, double qk_mul, int window, int64_t st, int64_t ts, int B) {
  using namespace cb;
#ifndef CB_G16
#define CB_G16 0
#endif
#ifndef CB_G32
#define CB_G32 1
#endif
  // geometry: 0 = 8 ranks x 8 warps (1-2 CTAs / SM), 1 = 4 ranks x 16 warps (1 CTA / SM: 8-CTA clusters at 2 / SM do not all co-reside at B=32)
  const int geo = B <= 16 ? CB_G16 : CB_G32;
  // 2 = 8 ranks x 16 warps (32 keys per warp, 1 CTA / SM)
  const int NR = geo == 1 ? 4 : 8, NW = geo ? 16 : 8;
  void (*k)(const __nv_bfloat16*, const long long*, const long long*, const int*, const int*, int, int, uint8_t*, uint8_t*, const float*,
            const float*, __nv_bfloat16*, const float*, float, int, long long*) =
      geo == 1 ? (ts ? cb_kernel<4, 16, 1, 1> : cb_kernel<4, 16, 1, 0>) : geo == 2 ? (ts ? cb_kernel<8, 16, 1, 1> : cb_kernel<8, 16, 1, 0>)
               : (ts ? cb_kernel<8, 8, 2, 1> : cb_kernel<8, 8, 2, 0>);
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(NR, B, 1); lc.blockDim = dim3(NW * 32, 1, 1); lc.dynamicSmemBytes = 0; lc.stream = (cudaStream_t)st;
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NR; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  {  // one wave or nothing: B clusters must co-reside (GPC floorsweeping differs per GPU); checked once per (geometry, B)
    static int cap[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
    int& cp = cap[geo][ts ? 1 : 0];
    if (cp < 0) {
      int n = 0;
      if (cudaOccupancyMaxActiveClusters(&n, (void*)k, &lc) != cudaSuccess) { cudaGetLastError(); n = 0; }
      cp = n;
    }
    if (cp < B) return -7;
  }
  cudaError_t e = cudaLaunchKernelEx(&lc, k, (const __nv_bfloat16*)qkv, (const long long*)pos, (const long long*)loc, (const int*)seq,
                                     (const int*)pt, pt_stride, npt, (uint8_t*)kc, (uint8_t*)vc, (const float*)ksp, (const float*)vsp,
                                     (__nv_bfloat16*)out, (const float*)invf, (float)qk_mul, window, (long long*)ts);
  if (e == cudaSuccess) e = cudaGetLastError();
  return e == cudaSuccess ? 0 : -1000 - (int)e;
}
'''
ATB1_CB_B = tuple(range(2, 31))  # B = 1 -> c16; B > cluster capacity -> champion (guard in cb_launch)
ATB1_DEFS = {}
# (attn-b1 r3) fb: decode-1 FULL attention (B=1, q_len 1, page 1) main pass in CUDA (source fs.cu): one wave of 640-key CTAs,
# warp pairs share a 2-slot cp.async smem ring of full 128-B K/V rows, one KV head per warp (cl2 math), red.add into an
# fd1x-format workspace; the champion's _fd1x_epi PDL node finishes. Knob ATB1_FB (False = champion fd1x path).
_ATB1_SRC['fb'] = r'''#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#define DV __device__ __forceinline__
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
// fs (attn-b1 r3): decode-1 FULL attention main pass (the champion's _fd1x_epi PDL node finishes). Grid = ceil(max_kv / 640) CTAs
// x 16 warps, 1 CTA/SM; warp PAIR p owns 80 consecutive keys (5 tiles of 16) and one swizzled smem ring of FS_RS 4-KB slots: each
// warp of the pair fetches 8 of a tile's 16 rows with cp.async in the full-128-B-row pattern (8 lanes per row; ~0.6 us faster than
// half-row fragment loads, r3/mb/mb8.py), a pair barrier, then each warp reads ITS KV head's fragments back with LDS (conflict-free
// swizzles) and runs the cl2 math (e4m3 m16n8k32 QK keys-as-M, movmatrix P^T, f16 O^T = V^T P^T); tile j + FS_RS is issued right
// after tile j's fragment reads (2 slots measured best; deeper cp.async rings were slower). Online softmax with a lazy per-column
// reference: P = 2^(s - B) <= 2^FS_TH in f16, B raised (O, l rescaled) on a warp vote only. Partials end on the fixed reference
// 2^min(B-24,100) (plain sums), summed over the CTA in smem, red.add.v4 into copy (blockIdx % NC) of the fd1x workspace. The warps
// owning position seq substitute the new token (and write the FP8 cache rows). FS_PAIR 0 = one warp per 80 keys, both heads.
#ifndef FS_RS
#define FS_RS 2
#endif
#ifndef FS_NW
#define FS_NW 8
#endif
#ifndef FS_TH
#define FS_TH 8.0f
#endif
#ifndef FS_KPW
#define FS_KPW 80
#endif
#ifndef FS_QCP
#define FS_QCP 1  // (dp-att-small QCA) q rows + k scale by cp.async.ca as group 0 at entry, before seq / page ids / K/V
#endif
#ifndef FS_PAIR
#define FS_PAIR 1  // 1: 2 x FS_NW warps, warp pairs share one smem ring (each warp loads 8 of a tile's 16 rows, computes ONE head)
#endif
namespace fb {
constexpr int HKV = 2, G = 8, D = 64, SLW = 68;
DV uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DV uint32_t mapa(uint32_t a, uint32_t r) { uint32_t o; asm volatile("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
DV uint32_t crank() { uint32_t r; asm volatile("mov.u32 %0,%%cluster_ctarank;" : "=r"(r)); return r; }
DV void sa4(uint32_t a, float x, float y, float z, float w, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mb) : "memory");
}
DV void sa2(uint32_t a, float x, float y, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(a), "f"(x), "f"(y), "r"(mb) : "memory");
}
DV uint16_t f2e4x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
DV uint32_t e4x2h2(uint32_t v16) { uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((uint16_t)v16)); return r; }
DV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DV uint32_t movt(uint32_t a) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a)); return r; }
DV uint32_t h2pack(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
DV void mma_e4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV void mma_h(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DV uint4 ldg4(const void* p) { uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DV uint2 ldg2(const void* p) { uint2 v; asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DV uint32_t ldg1(const void* p) { uint32_t v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DV float bflo(uint32_t w) { return __uint_as_float(w << 16); }
DV float bfhi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
// x = 16 bf16 (dims 16c..16c+15 of one row, 4 lanes per row), rms over the row, RoPE pairs (2p, 2p+1) with freq 8c+p
DV void norm_rope16(const uint4& u0, const uint4& u1, const float* cs, const float* sn, float* y) {
  float x[16];
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) { x[2 * i] = bflo(w[i]); x[2 * i + 1] = bfhi(w[i]); }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(x[i], x[i], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const float e = x[2 * p] * rr, o = x[2 * p + 1] * rr;
    y[2 * p] = e * cs[p] - o * sn[p];
    y[2 * p + 1] = o * cs[p] + e * sn[p];
  }
}

DV void norm16(const uint4& u0, const uint4& u1, float* y) {
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) { y[2 * i] = bflo(w[i]); y[2 * i + 1] = bfhi(w[i]); }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(y[i], y[i], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rr = rsqrtf(ss / 64.0f + 1e-5f);
#pragma unroll
  for (int i = 0; i < 16; ++i) y[i] *= rr;
}
DV void red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DV void cpa16(uint32_t dst, const void* src, uint32_t sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
DV void cpcommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
DV void cpwait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DV uint4 lds4(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DV uint2 lds2(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
constexpr int NP = FS_NW, NW = FS_PAIR ? 2 * NP : NP, NH = FS_PAIR ? 1 : 2, KPW = FS_KPW, NJ = KPW / 16, KT = NP * KPW, NT = NW * 32, RS = FS_RS,
              TB = 4096, WB = RS * TB > 16 * SLW * 4 ? RS * TB : 16 * SLW * 4;
static_assert(16 * SLW * 4 <= WB, "partials fit the warp ring");
static_assert(KPW % 16 == 0 && KPW <= 96, "KPW");
template <int TS>
__global__ void __launch_bounds__(NT, 1) fb_kernel(
    const __nv_bfloat16* __restrict__ qkvp, const long long* __restrict__ locp, const int* __restrict__ seqp,
    const int* __restrict__ ptp, int npt, uint8_t* kc, uint8_t* vc, const float* __restrict__ ksp, const float* __restrict__ vsp,
    float* __restrict__ wso, float* __restrict__ wsl, int nc, float qk_mul, long long* tsp) {
  extern __shared__ __align__(128) uint8_t smraw[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3, la = lane >> 3, lb = lane & 7;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  long long* wts = TS ? tsp + ((size_t)blockIdx.x * NW + warp) * 8 : nullptr;
  if (TS && lane == 0) { wts[0] = gtime(); unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); wts[4] = sm; }
  const int myh = FS_PAIR ? (warp & 1) : 0, pr = FS_PAIR ? (warp >> 1) : warp;
  const int kb = KT * blockIdx.x + KPW * pr;  // my first key
#if FS_QCP
  static_assert(FS_PAIR, "QCA assumes one head per warp");
  const uint32_t qsm = sa(smraw) + NP * WB + warp * 1040;  // per-warp 1 KB q slot + ks
  {
    const __nv_bfloat16* qr_ = qkvp + (myh * G + g) * D + 16 * c;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(qsm + lane * 32), "l"(qr_) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(qsm + lane * 32 + 16), "l"(qr_ + 8) : "memory");
    if (lane == 0) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(qsm + 1024), "l"(ksp) : "memory");
    cpcommit();
  }
#endif
  const int seq = __ldg(seqp);
  int pv[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) pv[i] = (32 * i + lane < KPW && kb + 32 * i + lane < npt) ? __ldg(ptp + kb + 32 * i + lane) : 0;
  uint4 qa[NH], qb[NH];
#pragma unroll
  for (int x = 0; x < NH; ++x) {
    const int h = FS_PAIR ? myh : x;
#if !FS_QCP
    const __nv_bfloat16* qrow = qkvp + (h * G + g) * D + 16 * c;
    qa[x] = ldg4(qrow); qb[x] = ldg4(qrow + 8);
#else
    (void)h;
#endif
  }
#if !FS_QCP
  const float ks = __ldg(ksp);
#else
  float ks;
#endif
  const int kn = max(0, min(KPW, seq - kb));      // cached keys in my block
  const int ka = max(0, min(KPW, seq + 1 - kb));  // + the new token
  const uint32_t wbase = sa(smraw) + pr * WB;
#define FS_LOAD(J)                                                                                                  \
  {                                                                                                                 \
    const uint32_t sb_ = wbase + ((J) % RS) * TB;                                                                   \
    _Pragma("unroll") for (int i = 0; i < 4 / (1 + FS_PAIR); ++i) {                                                 \
      const int r = (FS_PAIR ? 8 * myh : 0) + 4 * i + la, t = 16 * (J) + r;                                         \
      const int p = __shfl_sync(0xffffffffu, pv[(J) / 2], t & 31);                                                  \
      const bool ok = t < kn;                                                                                       \
      const size_t off = ok ? (size_t)p * 128 + lb * 16 : 0;                                                        \
      cpa16(sb_ + r * 128 + ((lb ^ ((r & 1) << 2)) << 4), kc + off, ok ? 16u : 0u);                                 \
      cpa16(sb_ + 2048 + r * 128 + ((lb ^ (((r >> 1) & 3) << 1)) << 4), vc + off, ok ? 16u : 0u);                   \
    }                                                                                                               \
    cpcommit();                                                                                                     \
  }
#pragma unroll
  for (int j = 0; j < RS && j < NJ; ++j) FS_LOAD(j)
#if FS_QCP
  if (RS < NJ) cpwait<RS>(); else cpwait<NJ>();
  __syncwarp();
  qa[0] = lds4(qsm + lane * 32); qb[0] = lds4(qsm + lane * 32 + 16);
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(ks) : "r"(qsm + 1024));
#endif
  if (TS && lane == 0) wts[1] = gtime();
  uint32_t q8[NH][4];
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    float y[16];
    norm16(qa[h], qb[h], y);
#pragma unroll
    for (int i = 0; i < 4; ++i) q8[h][i] = (uint32_t)f2e4x2(y[4 * i], y[4 * i + 1]) | ((uint32_t)f2e4x2(y[4 * i + 2], y[4 * i + 3]) << 16);
  }
  const int tn = seq - kb;
  const bool own = tn >= 0 && tn < KPW;  // warp-uniform: the new token is my key tn
  uint4 k8[NH];
  uint2 v8[NH];
#pragma unroll
  for (int x = 0; x < NH; ++x) { k8[x] = make_uint4(0u, 0u, 0u, 0u); v8[x] = make_uint2(0u, 0u); }
  if (own) {
    const float vs = __ldg(vsp);
    const float iks = __frcp_rn(ks), ivs = __frcp_rn(vs);
    const long long loc = __ldg(locp);
#pragma unroll
    for (int x = 0; x < NH; ++x) {
      const int h = FS_PAIR ? myh : x;
      const uint4 na = ldg4(qkvp + 1024 + h * D + 16 * c), nb = ldg4(qkvp + 1024 + h * D + 16 * c + 8);
      const uint4 nvv = ldg4(qkvp + 1024 + 128 + h * D + 8 * g);
      float y[16];
      norm16(na, nb, y);
      k8[x].x = (uint32_t)f2e4x2(y[0] * iks, y[1] * iks) | ((uint32_t)f2e4x2(y[2] * iks, y[3] * iks) << 16);
      k8[x].y = (uint32_t)f2e4x2(y[4] * iks, y[5] * iks) | ((uint32_t)f2e4x2(y[6] * iks, y[7] * iks) << 16);
      k8[x].z = (uint32_t)f2e4x2(y[8] * iks, y[9] * iks) | ((uint32_t)f2e4x2(y[10] * iks, y[11] * iks) << 16);
      k8[x].w = (uint32_t)f2e4x2(y[12] * iks, y[13] * iks) | ((uint32_t)f2e4x2(y[14] * iks, y[15] * iks) << 16);
      v8[x].x = (uint32_t)f2e4x2(bflo(nvv.x) * ivs, bfhi(nvv.x) * ivs) | ((uint32_t)f2e4x2(bflo(nvv.y) * ivs, bfhi(nvv.y) * ivs) << 16);
      v8[x].y = (uint32_t)f2e4x2(bflo(nvv.z) * ivs, bfhi(nvv.z) * ivs) | ((uint32_t)f2e4x2(bflo(nvv.w) * ivs, bfhi(nvv.w) * ivs) << 16);
      const size_t off = ((size_t)loc * HKV + h) * D;
      if (g == 0) *reinterpret_cast<uint4*>(kc + off + 16 * c) = k8[x];
      if (c == 0) *reinterpret_cast<uint2*>(vc + off + 8 * g) = v8[x];
    }
  }
  const float scale = qk_mul * ks;
  float Bm[NH][2], ls[NH][2];
  float oa[NH][4][4];
#pragma unroll
  for (int x = 0; x < NH; ++x) { Bm[x][0] = Bm[x][1] = -1e30f; ls[x][0] = ls[x][1] = 0.f; }
#pragma unroll
  for (int h = 0; h < NH; ++h)
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) oa[h][mt][0] = oa[h][mt][1] = oa[h][mt][2] = oa[h][mt][3] = 0.f;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    cpwait<RS - 1>();
    if (FS_PAIR) asm volatile("bar.sync %0, 64;" ::"r"(1 + pr) : "memory"); else __syncwarp();
    const uint32_t tb = wbase + (j % RS) * TB;
    uint4 kr[NH][2];
    uint2 vr[NH][4];
#pragma unroll
    for (int x = 0; x < NH; ++x) {
      const int h = FS_PAIR ? myh : x;
#pragma unroll
      for (int i = 0; i < 2; ++i) { const int r = g + 8 * i; kr[x][i] = lds4(tb + r * 128 + (((4 * h + c) ^ ((r & 1) << 2)) << 4)); }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = 2 * c + (i & 1) + 8 * (i >> 1), ch = 4 * h + (g >> 1);
        vr[x][i] = lds2(tb + 2048 + r * 128 + ((ch ^ (((r >> 1) & 3) << 1)) << 4) + (g & 1) * 8);
      }
    }
    if (FS_PAIR) asm volatile("bar.sync %0, 64;" ::"r"(1 + pr) : "memory"); else __syncwarp();
    if (j + RS < NJ) FS_LOAD(j + RS) else cpcommit();
    if (own && (tn >> 4) == j) {
#pragma unroll
      for (int h = 0; h < NH; ++h) {
#pragma unroll
        for (int i = 0; i < 2; ++i) if (16 * j + g + 8 * i == tn) kr[h][i] = k8[h];
#pragma unroll
        for (int i = 0; i < 4; ++i) if (16 * j + 2 * c + (i & 1) + 8 * (i >> 1) == tn) vr[h][i] = v8[h];
      }
    }
    float sc[NH][4];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      sc[h][0] = sc[h][1] = sc[h][2] = sc[h][3] = 0.f;
      mma_e4(sc[h], kr[h][0].x, kr[h][1].x, kr[h][0].y, kr[h][1].y, q8[h][0], q8[h][1]);
      mma_e4(sc[h], kr[h][0].z, kr[h][1].z, kr[h][0].w, kr[h][1].w, q8[h][2], q8[h][3]);
    }
    const int t = 16 * j + g;
    const bool v0 = t < ka, v1 = t + 8 < ka;
    float m[NH][2];
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      sc[h][0] = v0 ? sc[h][0] * scale : -INFINITY; sc[h][1] = v0 ? sc[h][1] * scale : -INFINITY;
      sc[h][2] = v1 ? sc[h][2] * scale : -INFINITY; sc[h][3] = v1 ? sc[h][3] * scale : -INFINITY;
      m[h][0] = fmaxf(sc[h][0], sc[h][2]); m[h][1] = fmaxf(sc[h][1], sc[h][3]);
    }
    bool need = false;
#pragma unroll
    for (int h = 0; h < NH; ++h) need = need || m[h][0] > Bm[h][0] + FS_TH || m[h][1] > Bm[h][1] + FS_TH;
    if (__any_sync(0xffffffffu, need)) {
#pragma unroll
      for (int o = 4; o < 32; o <<= 1)
#pragma unroll
        for (int h = 0; h < NH; ++h) { m[h][0] = fmaxf(m[h][0], __shfl_xor_sync(0xffffffffu, m[h][0], o)); m[h][1] = fmaxf(m[h][1], __shfl_xor_sync(0xffffffffu, m[h][1], o)); }
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const float n0 = fmaxf(Bm[h][0], m[h][0]), n1 = fmaxf(Bm[h][1], m[h][1]);
        const float a0 = ex2(Bm[h][0] - n0), a1 = ex2(Bm[h][1] - n1);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) { oa[h][mt][0] *= a0; oa[h][mt][2] *= a0; oa[h][mt][1] *= a1; oa[h][mt][3] *= a1; }
        ls[h][0] *= a0; ls[h][1] *= a1; Bm[h][0] = n0; Bm[h][1] = n1;
      }
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      const float p0 = ex2(sc[h][0] - Bm[h][0]), p1 = ex2(sc[h][1] - Bm[h][1]), p2 = ex2(sc[h][2] - Bm[h][0]), p3 = ex2(sc[h][3] - Bm[h][1]);
      ls[h][0] += p0 + p2; ls[h][1] += p1 + p3;
      const uint32_t pb0 = movt(h2pack(p0, p1)), pb1 = movt(h2pack(p2, p3));
#pragma unroll
      for (int hw = 0; hw < 2; ++hw) {
        const uint32_t A0 = hw ? vr[h][0].y : vr[h][0].x, A1 = hw ? vr[h][1].y : vr[h][1].x;
        const uint32_t A2 = hw ? vr[h][2].y : vr[h][2].x, A3 = hw ? vr[h][3].y : vr[h][3].x;
        const uint32_t lo01 = prmt(A0, A1, 0x5140), hi01 = prmt(A0, A1, 0x7362);
        const uint32_t lo89 = prmt(A2, A3, 0x5140), hi89 = prmt(A2, A3, 0x7362);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const uint32_t x01 = q ? hi01 : lo01, x89 = q ? hi89 : lo89;
          mma_h(oa[h][2 * hw + q], e4x2h2(x01 & 0xFFFF), e4x2h2(x01 >> 16), e4x2h2(x89 & 0xFFFF), e4x2h2(x89 >> 16), pb0, pb1);
        }
      }
    }
  }
#undef FS_LOAD
  cpwait<0>();
  __syncwarp();
  if (TS && lane == 0) wts[2] = gtime() + (long long)(oa[NH - 1][3][3] * 0.f);
  if (FS_PAIR) asm volatile("bar.sync %0, 64;" ::"r"(1 + pr) : "memory");  // both warps done with the ring before partials overwrite it
  float* P = reinterpret_cast<float*>(smraw + pr * WB);  // [16 rows = 8 h + q head][SLW]
#pragma unroll
  for (int x = 0; x < NH; ++x) {
    const int h = FS_PAIR ? myh : x;
    float l0 = ls[x][0], l1 = ls[x][1];
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) { l0 += __shfl_xor_sync(0xffffffffu, l0, o); l1 += __shfl_xor_sync(0xffffffffu, l1, o); }
    const float f0 = ex2(fminf(Bm[x][0] - 24.f, 100.f)), f1 = ex2(fminf(Bm[x][1] - 24.f, 100.f));
    float (*o4)[4] = oa[x];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) { o4[mt][0] *= f0; o4[mt][2] *= f0; o4[mt][1] *= f1; o4[mt][3] *= f1; }
    l0 *= f0; l1 *= f1;
    float* r0 = P + (8 * h + 2 * c) * SLW;
    float* r1 = r0 + SLW;
    *reinterpret_cast<float4*>(r0 + 8 * g) = make_float4(o4[0][0], o4[0][2], o4[1][0], o4[1][2]);
    *reinterpret_cast<float4*>(r0 + 8 * g + 4) = make_float4(o4[2][0], o4[2][2], o4[3][0], o4[3][2]);
    *reinterpret_cast<float4*>(r1 + 8 * g) = make_float4(o4[0][1], o4[0][3], o4[1][1], o4[1][3]);
    *reinterpret_cast<float4*>(r1 + 8 * g + 4) = make_float4(o4[2][1], o4[2][3], o4[3][1], o4[3][3]);
    if (g == 0) { r0[D + 1] = l0; r1[D + 1] = l1; }
  }
  if (TS && lane == 0) wts[3] = gtime();
  __syncthreads();
  for (int e = tid; e < 256; e += NT) {
    const int row = e >> 4, d4 = (e & 15) * 4;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
#pragma unroll
    for (int k = 0; k < NP; ++k) {
      const float* p = reinterpret_cast<const float*>(smraw + k * WB) + row * SLW;
      const float4 v = *reinterpret_cast<const float4*>(p + d4);
      a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; L += p[D + 1];
    }
    const int cp = blockIdx.x % nc;
    red4(wso + ((size_t)cp * 16 + row) * D + d4, a.x, a.y, a.z, a.w);
    if ((e & 15) == 0) atomicAdd(wsl + cp * 16 + row, L);
  }
}
}  // namespace fb
#include <cuda_runtime.h>
int fb_launch(int64_t qkv, int64_t loc, int64_t seq, int64_t pt, int npt, int64_t kc, int64_t vc, int64_t ksp, int64_t vsp,
              int64_t wso, int64_t wsl, int nc, double qk_mul, int64_t st, int64_t ts) {
  using namespace fb;
  void (*k)(const __nv_bfloat16*, const long long*, const int*, const int*, int, uint8_t*, uint8_t*, const float*, const float*,
            float*, float*, int, float, long long*) = ts ? fb_kernel<1> : fb_kernel<0>;
  static bool attr[2] = {false, false};
  if (!attr[ts ? 1 : 0]) {
    if (cudaFuncSetAttribute((const void*)k, cudaFuncAttributeMaxDynamicSharedMemorySize, NP * WB + (FS_QCP ? NW * 1040 : 0)) != cudaSuccess) return -2;
    attr[ts ? 1 : 0] = true;
  }
  const int ncta = (npt + KT - 1) / KT;
  k<<<ncta, NT, NP * WB + (FS_QCP ? NW * 1040 : 0), (cudaStream_t)st>>>((const __nv_bfloat16*)qkv, (const long long*)loc, (const int*)seq, (const int*)pt, npt,
                                             (uint8_t*)kc, (uint8_t*)vc, (const float*)ksp, (const float*)vsp, (float*)wso, (float*)wsl,
                                             nc, (float)qk_mul, (long long*)ts);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? ncta : -1000 - (int)e;
}
'''
ATB1_FB = True
ATB1_FB_NC = 4
_ATB1_FBWS = {}
_ATB1_FBDECL = 'int fb_launch(int64_t,int64_t,int64_t,int64_t,int,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,double,int64_t,int64_t);'
ATB1_C16 = True
ATB1_CV16 = True  # (attn-b1) cv16k one-node v1s
ATB1_C16_B = (1,)
ATB1_CV16_B = (1,)
ATB1_CV16_R5 = True  # (attn-b1 r5) cv16u: V -> f16 after the QK + conflict-free park stores (False = cv16p code)
ATB1_C16_PK = True  # (attn-b1 r5) c16q: conflict-free park stores (False = c16i code)
_ATB1_X = {}
_ATB1_ERR = []
_ATB1_DECL = 'int %s_launch(int64_t,int64_t,int64_t,int64_t,int64_t,int,int,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double,int,int64_t,int64_t,int);'


def _atb1_ext(name, defs=''):
    if name + defs not in _ATB1_X:
        try:
            import hashlib
            from torch.utils.cpp_extension import load_inline
            src = defs + ATB1_DEFS.get(name, '') + _ATB1_SRC[name]
            _ATB1_X[name + defs] = load_inline('atb1' + name + '_' + hashlib.sha256(src.encode()).hexdigest()[:12],
                                        '#include <pybind11/pybind11.h>\n#include <stdint.h>\n' + (_ATB1_FBDECL if name == 'fb' else _ATB1_DECL % name) + '\n',
                                        cuda_sources=src, functions=[name + '_launch'], extra_cuda_cflags=['-O3'],
                                        no_implicit_headers=True, with_pytorch_error_handling=False)
        except Exception as e:
            _ATB1_ERR.append(f'{type(e).__name__}: {e}'[:400])
            _ATB1_X[name + defs] = None
    return _ATB1_X[name + defs]


def _atb1_name(data):
    cfg = data['config']
    if _INTERP_MODE or cfg['page_size'] != 1 or not (0 < cfg['window'] <= 2048):
        return None
    cbq = cfg['q_len'] == 1 and cfg['batch'] in ATB1_CB_B
    if not cbq and cfg['batch'] not in (ATB1_C16_B if cfg['q_len'] == 1 else ATB1_CV16_B):
        return None
    if cfg['num_q_heads'] != 16 or cfg['num_kv_heads'] != 2 or cfg['head_dim'] != 64:
        return None
    L = cfg['q_len']
    name = 'cb' if cbq else 'c16' if (L == 1 and ATB1_C16) else 'cv16' if (L == 8 and ATB1_CV16) else None
    if name is None:
        return None
    q = data['qkv']
    if not (q.is_cuda and q.dtype == torch.bfloat16 and q.is_contiguous() and q.numel() == cfg['batch'] * L * 2304
            and torch.cuda.get_device_capability(q.device)[0] >= 9):
        return None
    kc, vc, pt = data['k_cache'], data['v_cache'], data['page_table']
    if not (kc.is_contiguous() and vc.is_contiguous() and kc.element_size() == 1 and kc.shape[-1] == 64 and kc.shape[-2] == 2
            and vc.dtype == kc.dtype and pt.dtype == torch.int32 and pt.stride(1) == 1 and data['positions'].dtype == torch.int64
            and data['cache_loc'].dtype == torch.int64 and data['seq_lens'].dtype == torch.int32):
        return None
    return name


def _atb1_run(name, data, ts=None):
    E = _atb1_ext(name, '#define CVLATE 0\n#define CVPK 0\n' if (name == 'cv16' and not ATB1_CV16_R5) else
                    '#define C16PK 0\n' if (name == 'c16' and not ATB1_C16_PK) else '')
    if E is None:
        return None
    cfg = data['config']
    dev = data['qkv'].device
    out = torch.empty((cfg['batch'], cfg['q_len'], 1024), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq_table(cfg['rope_theta'], dev)
    pt = data['page_table']
    rc = getattr(E, name + '_launch')(data['qkv'].data_ptr(), data['positions'].data_ptr(), data['cache_loc'].data_ptr(),
                                      data['seq_lens'].data_ptr(), pt.data_ptr(), pt.stride(0), pt.shape[1] if cfg['batch'] == 1 else 0, data['k_cache'].data_ptr(),
                                      data['v_cache'].data_ptr(), data['k_scale'].data_ptr(), data['v_scale'].data_ptr(), out.data_ptr(),
                                      inv.data_ptr(), float(cfg['qk_scale_factor'] * cfg['sm_scale'] * LOG2E), int(cfg['window']),
                                      torch.cuda.current_stream(dev).cuda_stream, 0 if ts is None else ts.data_ptr(), int(cfg['batch']))
    if rc != 0:
        _ATB1_ERR.append(f'{name} launch rc {rc}')
        return None
    return out


_ATB1_OLD = kernel_fn


def kernel_fn(data):
    name = _atb1_name(data)
    if name is not None:
        o = _atb1_run(name, data)
        if o is not None:
            return o
    return _ATB1_OLD(data)

def _atb1_fb_ok(data):
    cfg = data['config']
    if _INTERP_MODE or not ATB1_FB or cfg['batch'] != 1 or cfg['q_len'] != 1 or cfg['window'] or cfg['page_size'] != 1:
        return False
    if cfg['num_q_heads'] != 16 or cfg['num_kv_heads'] != 2 or cfg['head_dim'] != 64:
        return False
    q, kc, vc, pt = data['qkv'], data['k_cache'], data['v_cache'], data['page_table']
    return (q.is_cuda and q.dtype == torch.bfloat16 and q.is_contiguous() and q.numel() == 2304 and torch.cuda.get_device_capability(q.device)[0] >= 9
            and kc.is_contiguous() and vc.is_contiguous() and kc.element_size() == 1 and kc.shape[-1] == 64 and kc.shape[-2] == 2
            and vc.dtype == kc.dtype and pt.dtype == torch.int32 and pt.stride(1) == 1 and pt.shape[1] <= 132 * 640
            and data['cache_loc'].dtype == torch.int64 and data['seq_lens'].dtype == torch.int32)


def _atb1_fb(data):
    E = _atb1_ext('fb')
    if E is None:
        return None
    cfg = data['config']
    qkv = data['qkv']
    dev = qkv.device
    pt = data['page_table']
    NC = int(ATB1_FB_NC)
    key = (str(dev), NC)
    ws = _ATB1_FBWS.get(key)
    if ws is None:  # red.add accumulators, zeroed again by _fd1x_epi after it reads them
        ws = (torch.zeros((NC * 16 * 64,), dtype=torch.float32, device=dev), torch.zeros((NC * 16,), dtype=torch.float32, device=dev))
        _ATB1_FBWS[key] = ws
    out = torch.empty((1, 1, 1024), dtype=torch.bfloat16, device=dev)
    rc = E.fb_launch(qkv.data_ptr(), data['cache_loc'].data_ptr(), data['seq_lens'].data_ptr(), pt.data_ptr(), int(pt.shape[1]),
                     data['k_cache'].data_ptr(), data['v_cache'].data_ptr(), data['k_scale'].data_ptr(), data['v_scale'].data_ptr(),
                     ws[0].data_ptr(), ws[1].data_ptr(), NC, float(cfg['qk_scale_factor'] * cfg['sm_scale'] * LOG2E),
                     torch.cuda.current_stream(dev).cuda_stream, 0)
    if rc < 0:
        _ATB1_ERR.append(f'fb launch rc {rc}')
        return None
    RR = min(int(_FD1X_CFG['rr']), 16)
    _fd1x_epi[(1, 16 // RR)](qkv, data['v_scale'], out, ws[0], ws[1], ws[1], HQ=16, HKV=2, G=8, NC=NC, RR=RR, TS=False, HW=True, EL=0,
                            num_warps=_FD1X_CFG['ewarps'], num_stages=1, launch_pdl=True,
                            **({'maxnreg': _FD1X_CFG['emr']} if _FD1X_CFG.get('emr') else {}))
    return out


_ATB1_FB_OLD = kernel_fn


def kernel_fn(data):
    if _atb1_fb_ok(data):
        o = _atb1_fb(data)
        if o is not None:
            return o
    return _ATB1_FB_OLD(data)
# ================= (att-vfull-s2 w1v) B=1 FULL VERIFY (v1f class): whole-split-in-flight Gluon kernel, prefix _w1v_ =================
# One CTA (one warpgroup, 2 CTAs/SM) = one split of the key range x BOTH KV heads (full 128-B K/V cache rows). Splits are
# balanced in 64-key units over U = ceil(max_kv / 64) context tiles + 1 new-token unit (the last split's), with max_kv = the
# page-table width (a shape), so the split's page ids are loaded at entry without waiting for seq_lens (keys >= seq_lens are
# masked). Every tile of the split is cp.async'd at once into its own 16-KiB smem stage (one commit group per tile; the whole
# split fits: NT <= _W1V_CFG['ntmax'] stages), then the tiles are consumed in order as they land (own cp.async.wait_group ->
# fence.proxy.async -> bar.sync) with the l8 tile core: async FP8 wgmma Q.K^T (Q = E4M3(rmsnorm(q)) as c3), FP32
# P = 2^(s * q_scale * k_scale - 16) (c3's fixed reference, masked keys -> 0), FP32 row sums of the unrounded P, BF16 P,
# V E4M3 -> BF16 by bit placement (V * 2^-120, undone on the FP32 accumulator), async BF16 wgmma P.V left in flight across
# the next tile. The last split also writes the L new tokens' K/V (rmsnorm / k_scale, / v_scale -> E4M3; single writer) and
# attends them as one extra causal tile. Combine = c3's red.add workspace (FP32 A and l, red.global.add.v4.f32; NCOPY
# accumulator copies by split index so each address takes S / NCOPY adds) + the PDL epilogue _spc_epi3 (sums the copies,
# zeroes them, rmsnorm * sigmoid(gate) -> BF16). Workspace self-resets every call (no cross-call state).
_W1V_CFG = dict(on=True, cps=2, ntmax=5, ncopy=8, rr=1, lref=16.0, maxnreg=224, pmask=1, ew=1, lg=1, bp=1)
# (bo-attn) rr / ew: the _spc_epi3 PDL epilogue as 2 x 64 one-row CTAs x 1 warp (was 32 x 2 rows x 4 warps): v1f -1.1..-1.4 % in 2 BO jobs
# maxnreg: register cap of _w1v__ver (<= ~232 lets the PDL epilogue CTAs co-reside and wait early); pmask 1: key mask on every
# context tile, 2: only on the split's partial last tile (uniform runtime branch)
_W1V_WS = {}

if _L8_OK:
    gl = _l8_gl

    @_l8_gluon.jit
    def _w1v__cpwait(n):
        # this thread's cp.async groups: wait until at most n (runtime, CTA-uniform) are pending; a smaller N waits for more
        # (still correct), so the chain only needs N = 0 .. 5 (ntmax)
        if n >= 5:
            gl.inline_asm_elementwise('cp.async.wait_group 5;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        elif n >= 4:
            gl.inline_asm_elementwise('cp.async.wait_group 4;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        elif n >= 3:
            gl.inline_asm_elementwise('cp.async.wait_group 3;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        elif n >= 2:
            gl.inline_asm_elementwise('cp.async.wait_group 2;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        elif n >= 1:
            gl.inline_asm_elementwise('cp.async.wait_group 1;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        else:
            gl.inline_asm_elementwise('cp.async.wait_group 0;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)

    @_l8_gluon.jit
    def _w1v__red4(addr, x):
        # fire-and-forget FP32 add of 4 consecutive values (layout size_per_thread [1, 4]) at addr (16-B aligned)
        return gl.inline_asm_elementwise(
            "red.relaxed.gpu.global.add.v4.f32 [$4], {$8, $9, $10, $11};\n\tmov.u32 $0, 0;\n\tmov.u32 $1, 0;\n\tmov.u32 $2, 0;\n\tmov.u32 $3, 0;",
            "=r,=r,=r,=r,l,l,l,l,f,f,f,f", [addr, x], dtype=gl.int32, is_pure=False, pack=4)

    @_l8_gluon.jit
    def _w1v__red1(addr, x):
        return gl.inline_asm_elementwise("red.relaxed.gpu.global.add.f32 [$1], $2;\n\tmov.u32 $0, 0;", "=r,l,f", [addr, x],
                                         dtype=gl.int32, is_pure=False, pack=1)

    @_l8_gluon.jit
    def _w1v__red8b(addr, x):
        # (x6 BP) fire-and-forget BF16 add (RN) of 8 consecutive values (layout size_per_thread [1, 8]) at addr (16-B aligned)
        return gl.inline_asm_elementwise(
            "{\n\t.reg .b32 t0, t1, t2, t3;\n\tcvt.rn.bf16x2.f32 t0, $17, $16;\n\tcvt.rn.bf16x2.f32 t1, $19, $18;\n\t"
            "cvt.rn.bf16x2.f32 t2, $21, $20;\n\tcvt.rn.bf16x2.f32 t3, $23, $22;\n\t"
            "red.relaxed.gpu.global.add.noftz.v4.bf16x2 [$8], {t0, t1, t2, t3};\n\t"
            "mov.u32 $0, 0;\n\tmov.u32 $1, 0;\n\tmov.u32 $2, 0;\n\tmov.u32 $3, 0;\n\t"
            "mov.u32 $4, 0;\n\tmov.u32 $5, 0;\n\tmov.u32 $6, 0;\n\tmov.u32 $7, 0;\n\t}",
            "=r,=r,=r,=r,=r,=r,=r,=r,l,l,l,l,l,l,l,l,f,f,f,f,f,f,f,f", [addr, x], dtype=gl.int32, is_pure=False, pack=8)

    @_l8_gluon.jit
    def _w1v__tile(kst, vst, v16, q0, q1, a0, a1, p0b, p1b, l0, l1, sc, lref, t0, c1,
                   MS: gl.constexpr, MO: gl.constexpr, POP: gl.constexpr, BLV: gl.constexpr,
                   MODE: gl.constexpr, G: gl.constexpr, L: gl.constexpr, LG: gl.constexpr = 0):
        # (x6 LG) LG 1: LGc P (KF -1 of _l8__p / _l8__lpb: one FFMA + PRMT per P, no MUFU, no l-sum)
        # caller made the K8 | V8 stage visible (wait + fence.proxy.async + bar.sync). MODE 1: keys t0 + col < c1; MODE 2: the
        # L new tokens (causal). QK(h0), QK(h1) async | V8 -> regs | wait(1): QK(h0) + PV(prev) retired | P(h0) | wait(0) |
        # B2 (every warp's PV(prev) retired) | V16 stores | P(h1) | fence + B3 | PV(h0), PV(h1) async
        zs = gl.zeros([64, 64], gl.float32, MS)
        s0 = _l8_hop.warpgroup_mma(q0, kst.slice(0, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
        s1 = _l8_hop.warpgroup_mma(q1, kst.slice(64, 64, 1).permute((1, 0)), zs, use_acc=False, is_async=True)
        v0 = vst.slice(0, 64, 1).load(BLV)
        v1 = vst.slice(64, 64, 1).load(BLV)
        s0, a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(1, deps=[s0, a0, a1, p0b, p1b])
        p0 = _l8__p(s0, sc, lref, t0, c1, MS, MODE, G, L, -LG, 0)
        s1 = _l8_hop.warpgroup_mma_wait(0, deps=[s1])
        l0, p0b = _l8__lpb(l0, p0, POP, -LG)
        gl.barrier()  # B2
        v16.index(0).store(_l8__v16(v0))
        v16.index(1).store(_l8__v16(v1))
        p1 = _l8__p(s1, sc, lref, t0, c1, MS, MODE, G, L, -LG, 0)
        l1, p1b = _l8__lpb(l1, p1, POP, -LG)
        _l8_hop.fence_async_shared()
        gl.barrier()  # B3
        a0 = _l8_hop.warpgroup_mma(p0b, v16.index(0), a0, is_async=True)
        a1 = _l8_hop.warpgroup_mma(p1b, v16.index(1), a1, is_async=True)
        return a0, a1, p0b, p1b, l0, l1

    @_l8_gluon.jit
    def _w1v__ver(qkv_ptr, loc_ptr, seq_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, ws_o_ptr, ws_l_ptr, max_kv, qk_mul,
                  L: gl.constexpr, HQ: gl.constexpr, HKV: gl.constexpr, G: gl.constexpr, S: gl.constexpr, NT: gl.constexpr,
                  NTP: gl.constexpr, NCOPY: gl.constexpr, LREF: gl.constexpr, PMASK: gl.constexpr = 1, LG: gl.constexpr = 0, BP: gl.constexpr = 0):
        gl.inline_asm_elementwise('griddepcontrol.launch_dependents;\n\tmov.u32 $0, 0;', '=r', [], dtype=gl.int32, is_pure=False, pack=1)
        BN: gl.constexpr = 64
        ROW: gl.constexpr = (2 * HQ + 2 * HKV) * 64
        KVW: gl.constexpr = HKV * 64
        R: gl.constexpr = G * L
        MS: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
        MO: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
        QOP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MS, k_width=4)
        POP: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MO, k_width=2)
        SKV: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=8, rank=2)
        SV16: gl.constexpr = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
        SPT: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])
        BLQ: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        BLKV: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
        BLV: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
        BLP: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
        BR: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [4, 1], [1, 0])
        BR8: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
        L1D: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
        kv = gl.allocate_shared_memory(gl.float8e4nv, [NT, 2 * BN, 128], SKV)  # stage j: rows 0..63 K8, 64..127 V8 of tile j
        v16 = gl.allocate_shared_memory(gl.bfloat16, [2, BN, 64], SV16)
        ids_s = gl.allocate_shared_memory(gl.int32, [NTP * BN], SPT)
        s = gl.program_id(0)
        # split bounds in 64-key units: U - 1 context tiles (page-table width) + the new-token unit (last split)
        U = gl.cdiv(max_kv, BN) + 1
        base = U // S
        rem = U % S
        u0 = s * base + gl.minimum(s, rem)
        u1 = u0 + base + (s < rem).to(gl.int32)
        c0 = u0 * BN
        c1w = gl.minimum(gl.minimum(u1, U - 1) * BN, max_kv)
        tq = c0 + gl.arange(0, NTP * BN, layout=BLP)
        ids = gl.load(pt_ptr + tq, mask=tq < c1w, other=0)
        seq = gl.load(seq_ptr)
        rq = gl.arange(0, R, layout=gl.SliceLayout(1, BLQ))
        dq = gl.arange(0, 64, layout=gl.SliceLayout(0, BLQ))
        qrow = (rq // G).to(gl.int64)[:, None] * ROW + (rq % G)[:, None] * 64 + dq[None, :]
        qx0 = gl.load(qkv_ptr + qrow)
        qx1 = gl.load(qkv_ptr + qrow + G * 64)
        kscale = gl.load(ks_ptr)
        vscale = gl.load(vs_ptr)
        ids_s.store(ids)
        gl.barrier()
        c1 = gl.minimum(c1w, seq)
        rk = gl.arange(0, BN, layout=gl.SliceLayout(1, BLKV))
        ck = gl.arange(0, 128, layout=gl.SliceLayout(0, BLKV))
        for j in gl.static_range(NT):
            phys = ids_s.slice(j * BN, BN, 0).load(gl.SliceLayout(1, BLKV))
            m = (c0 + j * BN + rk < c1)[:, None] & (ck[None, :] >= 0)
            ro = phys.to(gl.int64) * KVW
            _l8_hop.async_copy.async_load(kv.index(j).slice(0, BN, 0), kc_ptr + ro[:, None] + ck[None, :], mask=m)
            _l8_hop.async_copy.async_load(kv.index(j).slice(BN, BN, 0), vc_ptr + ro[:, None] + ck[None, :], mask=m)
            _l8_hop.async_copy.commit_group()
        # q rows (token r // G, q head h * G + r % G): rmsnorm -> E4M3, as c3 (after the K/V issue)
        qf0 = qx0.to(gl.float32)
        qf1 = qx1.to(gl.float32)
        q0 = gl.convert_layout(_l8__e4m3(_l8__rms(qf0)), QOP)
        q1 = gl.convert_layout(_l8__e4m3(_l8__rms(qf1)), QOP)
        sc = qk_mul * kscale
        lref = LREF
        a0 = _l8_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
        a1 = _l8_hop.warpgroup_mma_init(gl.zeros([64, 64], gl.float32, MO))
        p0b = gl.zeros([64, 64], gl.bfloat16, POP)
        p1b = gl.zeros([64, 64], gl.bfloat16, POP)
        l0 = gl.sum(gl.reshape(gl.zeros([64, 64], gl.float32, MS), [64, 8, 8]), axis=1)
        l1 = gl.sum(gl.reshape(gl.zeros([64, 64], gl.float32, MS), [64, 8, 8]), axis=1)
        nt = gl.cdiv(gl.maximum(c1 - c0, 0), BN)
        for j in range(nt):
            _w1v__cpwait(NT - 1 - j)
            _l8_hop.fence_async_shared()
            gl.barrier()  # B1: tile j landed (every thread's copies)
            if PMASK == 1:
                a0, a1, p0b, p1b, l0, l1 = _w1v__tile(kv.index(j).slice(0, BN, 0), kv.index(j).slice(BN, BN, 0), v16, q0, q1,
                                                      a0, a1, p0b, p1b, l0, l1, sc, lref, c0 + j * BN, c1, MS, MO, POP, BLV, 1, G, L, LG)
            elif c0 + (j + 1) * BN > c1:
                a0, a1, p0b, p1b, l0, l1 = _w1v__tile(kv.index(j).slice(0, BN, 0), kv.index(j).slice(BN, BN, 0), v16, q0, q1,
                                                      a0, a1, p0b, p1b, l0, l1, sc, lref, c0 + j * BN, c1, MS, MO, POP, BLV, 1, G, L, LG)
            else:
                a0, a1, p0b, p1b, l0, l1 = _w1v__tile(kv.index(j).slice(0, BN, 0), kv.index(j).slice(BN, BN, 0), v16, q0, q1,
                                                      a0, a1, p0b, p1b, l0, l1, sc, lref, c0 + j * BN, c1, MS, MO, POP, BLV, 0, G, L, LG)
        _l8_hop.async_copy.wait_group(0)
        if s == S - 1:
            # the block's L new tokens of both heads: rmsnorm / k_scale -> E4M3 (K), / v_scale -> E4M3 (V), single-writer cache
            # store, one extra causal tile from stage 0 (its readers retired before B2 of tile 0; PV(last) reads only v16).
            # Rows >= L of the stage keep older bytes: their K columns are masked (P = 0 exactly), their V rows convert to finite
            # BF16 by bit placement (exponent field <= 15) and meet P = 0.
            gl.barrier()
            rk8 = gl.arange(0, L, layout=gl.SliceLayout(1, BLKV))
            vx = gl.load(qkv_ptr + rk8.to(gl.int64)[:, None] * ROW + (HQ * 64 + HKV * 64) + ck[None, :]).to(gl.float32)
            kn = _l8__newk(qkv_ptr, 0, 0, rk8, ck, kscale, L, ROW, HQ)
            vn = _l8__e4m3(vx / vscale)
            cloc = gl.load(loc_ptr + rk8).to(gl.int64)
            dst = cloc[:, None] * KVW + ck[None, :]
            gl.store(kc_ptr + dst, kn)
            gl.store(vc_ptr + dst, vn)
            kv.index(0).slice(0, L, 0).store(kn)
            kv.index(0).slice(BN, L, 0).store(vn)
            _l8_hop.fence_async_shared()
            gl.barrier()
            a0, a1, p0b, p1b, l0, l1 = _w1v__tile(kv.index(0).slice(0, BN, 0), kv.index(0).slice(BN, BN, 0), v16, q0, q1,
                                                  a0, a1, p0b, p1b, l0, l1, sc, lref, 0, 0, MS, MO, POP, BLV, 2, G, L, LG)
        a0, a1, p0b, p1b = _l8_hop.warpgroup_mma_wait(0, deps=[a0, a1, p0b, p1b])
        # red.add of (A * 2^120, l) into accumulator copy s % NCOPY of each head (rows (h * NCOPY + copy) * R + r of c3's layout)
        cp = s % NCOPY
        if BP:
            # (x6 BP) BF16 split-KV partials: ws_o is a BF16 buffer; 8 values per red (v4.bf16x2)
            rr8 = gl.arange(0, R, layout=gl.SliceLayout(1, BR8))
            cc8 = gl.arange(0, 64, layout=gl.SliceLayout(0, BR8))
            ob0 = ((cp * R + rr8) * 64).to(gl.int64)[:, None] + cc8[None, :]
            ob1 = (((NCOPY + cp) * R + rr8) * 64).to(gl.int64)[:, None] + cc8[None, :]
            _w1v__red8b((ws_o_ptr + ob0).to(gl.int64), gl.convert_layout(a0, BR8) * 1.329227995784916e+36)
            _w1v__red8b((ws_o_ptr + ob1).to(gl.int64), gl.convert_layout(a1, BR8) * 1.329227995784916e+36)
        else:
            rr = gl.arange(0, R, layout=gl.SliceLayout(1, BR))
            cc = gl.arange(0, 64, layout=gl.SliceLayout(0, BR))
            o0 = ((cp * R + rr) * 64).to(gl.int64)[:, None] + cc[None, :]
            o1 = (((NCOPY + cp) * R + rr) * 64).to(gl.int64)[:, None] + cc[None, :]
            _w1v__red4((ws_o_ptr + o0).to(gl.int64), gl.convert_layout(a0, BR) * 1.329227995784916e+36)
            _w1v__red4((ws_o_ptr + o1).to(gl.int64), gl.convert_layout(a1, BR) * 1.329227995784916e+36)
        rl = gl.arange(0, R, layout=L1D)
        if LG:
            # (x6 LG) l = max_row|A| * 2^-16 in the red.add's 2^120 units (2^104 = 2.028e31): a row scale the epilogue RMS cancels
            _w1v__red1((ws_l_ptr + cp * R + rl).to(gl.int64), gl.convert_layout(gl.max(gl.abs(a0), axis=1) * 2.028240960365167e+31, L1D))
            _w1v__red1((ws_l_ptr + (NCOPY + cp) * R + rl).to(gl.int64), gl.convert_layout(gl.max(gl.abs(a1), axis=1) * 2.028240960365167e+31, L1D))
        else:
            _w1v__red1((ws_l_ptr + cp * R + rl).to(gl.int64), gl.convert_layout(gl.sum(l0, axis=1), L1D))
            _w1v__red1((ws_l_ptr + (NCOPY + cp) * R + rl).to(gl.int64), gl.convert_layout(gl.sum(l1, axis=1), L1D))


def _w1v_plan(max_kv, sms):
    U = -(-max_kv // 64) + 1
    S = max(1, min(_W1V_CFG['cps'] * sms, U))
    return S, -(-U // S)


def _w1v_owns(data):
    if not (_W1V_CFG['on'] and _L8_OK) or _INTERP_MODE:
        return False
    cfg = data['config']
    if (cfg['batch'] != 1 or cfg['window'] or cfg['rope_theta'] or cfg['page_size'] != 1 or cfg['num_kv_heads'] != 2
            or cfg['num_q_heads'] != 16 or cfg['head_dim'] != 64 or cfg['q_len'] * 8 != 64):
        return False
    qkv, kc, vc, pt = data['qkv'], data['k_cache'], data['v_cache'], data['page_table']
    if not (qkv.is_cuda and qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and qkv.numel() == cfg['q_len'] * 2304
            and torch.cuda.get_device_capability(qkv.device)[0] == 9):
        return False
    if not (kc.is_contiguous() and vc.is_contiguous() and kc.element_size() == 1 and vc.element_size() == 1
            and kc.shape[-1] == 64 and kc.shape[-2] == 2 and pt.dtype == torch.int32 and pt.is_contiguous()
            and data['seq_lens'].dtype == torch.int32 and data['cache_loc'].dtype == torch.int64):
        return False
    S, NT = _w1v_plan(pt.shape[1], _c3__w5_num_sms(qkv.device))
    return NT <= _W1V_CFG['ntmax']


def _w1v_kernel_fn(data):
    cfg = data['config']
    L, hq, hkv = cfg['q_len'], cfg['num_q_heads'], cfg['num_kv_heads']
    G = hq // hkv
    qkv, pt = data['qkv'], data['page_table']
    dev = qkv.device
    S, NT = _w1v_plan(pt.shape[1], _c3__w5_num_sms(dev))
    nc = _W1V_CFG['ncopy']
    R = G * L
    bp = int(_W1V_CFG.get('bp', 1))
    key = (str(dev), nc, R, bp)
    ws = _W1V_WS.get(key)
    if ws is None:
        ws = (torch.zeros((hkv * nc * R * 64,), dtype=torch.bfloat16 if bp else torch.float32, device=dev), torch.zeros((hkv * nc * R,), dtype=torch.float32, device=dev))
        _W1V_WS[key] = ws
    out = torch.empty((1, L, hq * 64), dtype=torch.bfloat16, device=dev)
    qk_mul = cfg['qk_scale_factor'] * cfg['sm_scale'] * _c3_LOG2E
    _w1v__ver[(S,)](qkv, data['cache_loc'], data['seq_lens'], pt, data['k_cache'], data['v_cache'], data['k_scale'], data['v_scale'],
                    ws[0], ws[1], pt.shape[1], qk_mul, L=L, HQ=hq, HKV=hkv, G=G, S=S, NT=NT, NTP=triton.next_power_of_2(NT),
                    NCOPY=nc, LREF=_W1V_CFG['lref'], PMASK=_W1V_CFG['pmask'], LG=int(_W1V_CFG.get('lg', 1)), BP=bp, num_warps=4,
                    **({'maxnreg': _W1V_CFG['maxnreg']} if _W1V_CFG['maxnreg'] else {}))
    RR = _W1V_CFG['rr']
    pdl = {} if not _SPC_PDL else dict(launch_pdl=True)
    _spc_epi3[(hkv, R // RR)](qkv, data['v_scale'], out, ws[0], ws[1], L=L, HQ=hq, HKV=hkv, G=G, NCOPY=nc, RR=RR,
                              num_warps=_W1V_CFG.get('ew', _SPC_FV_WARPS), num_stages=1, **pdl,
                              **({'maxnreg': _W1V_CFG['emr']} if _W1V_CFG.get('emr') else {}))
    return out


_W1V_OLD = kernel_fn


def kernel_fn(data):
    if _w1v_owns(data):
        return _w1v_kernel_fn(data)
    return _W1V_OLD(data)
# ==== okc general fallback (tools/add_attn_fallback.py) ====
# SGLang's attention (baseline.py at SGLang a55ab7d5, Apache-2.0), names prefixed _sgfb_: it runs every configuration
# the fast paths above do not cover (they were specialized and trimmed to fit the size limit), so any shape is correct
# at SGLang's own speed. The scored shapes never take this path.
import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache as _sgfb_flash_attn_with_kvcache
from sglang.kernels.ops.kvcache.kvcache import store_cache as _sgfb_store_cache
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm as _sgfb_FusedQKNorm
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate as _sgfb_rms_norm_gate
_sgfb_RMS_EPS = 1e-05
_sgfb_FP8 = torch.float8_e4m3fn
_sgfb__NORMS = {}
_sgfb__ROPE = {}
_sgfb_ROPE_POSITIONS = 1 << 21

def _sgfb__qk_norm(hq, hkv, d):
    key = (hq, hkv, d)
    if key not in _sgfb__NORMS:
        _sgfb__NORMS[key] = _sgfb_FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=_sgfb_RMS_EPS)
    return _sgfb__NORMS[key]

def _sgfb__cos_sin(theta, d, device):
    cache = _sgfb__ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d)
        freqs = torch.einsum('i,j -> ij', torch.arange(_sgfb_ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        cache = _sgfb__ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache

def _sgfb_kernel_fn(data):
    cfg = data['config']
    batch, length = (cfg['batch'], cfg['q_len'])
    hq, hkv, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
    tokens = batch * length
    qkv = data['qkv'].view(tokens, -1)
    device = qkv.device
    if cfg['rope_theta']:
        q, k = _sgfb__qk_norm(hq, hkv, d)(qkv, data['positions'], _sgfb__cos_sin(cfg['rope_theta'], d, device))
    else:
        q, k = _sgfb__qk_norm(hq, hkv, d)(qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
    k_cache, v_cache = (data['k_cache'], data['v_cache'])
    scaled = cfg['kv_scale'] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = (k / data['k_scale'], v / data['v_scale'])
    _sgfb_store_cache(k.to(_sgfb_FP8).view(torch.uint8), v.to(_sgfb_FP8).view(torch.uint8), k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8), data['cache_loc'], reserved_skip_index=-1)
    window = cfg['window']
    descale = {}
    if scaled:
        descale = dict(k_descale=data['k_scale'].reshape(1, 1).expand(batch, hkv), v_descale=data['v_scale'].reshape(1, 1).expand(batch, hkv))
    out = _sgfb_flash_attn_with_kvcache(q=q.view(tokens, hq, d).to(_sgfb_FP8), k_cache=k_cache, v_cache=v_cache, page_table=data['page_table'], cache_seqlens=data['cache_seqlens'], cu_seqlens_q=data['cu_seqlens_q'], max_seqlen_q=length, softmax_scale=cfg['sm_scale'] * cfg['qk_scale_factor'], causal=True, window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data['scheduler_metadata'], **descale)
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = _sgfb_rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=_sgfb_RMS_EPS, has_norm=True)
    return o.view(batch, length, hq * d)
OKC_FAST_Q_LEN=(1,4,8)  # (attn-int7 QL) q_len 4: s2 sv (sliding) / c3 w5 (full) verify kernels, 32-row blocks
OKC_FAST_PAGES=(1,16,64)
def _okc_fast_ok(cfg):
 return cfg['q_len'] in OKC_FAST_Q_LEN and cfg['head_dim']==64 and cfg['num_q_heads']==8*cfg['num_kv_heads'] and cfg['page_size'] in OKC_FAST_PAGES
_okc_fast_kernel_fn=kernel_fn
def kernel_fn(data):
 if not _okc_fast_ok(data['config']):return _sgfb_kernel_fn(data)
 try:return _okc_fast_kernel_fn(data)
 except NotImplementedError:return _sgfb_kernel_fn(data)
# ==== end okc general fallback ====

# ==== (attn-int7 QL) q_len outside (1, 8) ====
# < 8 tokens: the verify kernels are parametric in L, but < 64 rows per KV head get no wgmma (1.5-2x the time per key). When the
# key work is large the step runs on the 64-row kernels, padded to 8 tokens by repeating its last token (qkv row, position, cache
# row): the copies write the same K/V bytes into that token's cache row, the new-key causal mask is by row index so the real rows
# never see them, and their output rows are dropped. The row gathers cost 15-25 us, hence the thresholds below.
# 9 .. 16 tokens: 8 tokens, then the rest, in order, over the cache the first block wrote: the later block gets seq_lens + j0 and
# attends the earlier block's new K/V as cached keys (the same keys and causal order as one block).
# The _so_ route (tp8 B 16 / 32 sliding, 32 / 64 groups) is never padded: its fp16-overflow repair walks the page table to seq + L.
_QL_MAX = 16  # longest step served by blocks (longer: SGLang fallback)
_QL_PAD_FULL = (1 << 20, 1 << 14)  # full, < 8 tokens: padded when groups * table keys >= [0] and table keys >= [1]
_QL_PAD_SLIDING = 96  # sliding, < 8 tokens: padded from this many groups
_QL_MANY_GROUPS = 192  # from here on the SGLang fallback beats sliding blocks and the unpadded full kernel (B128 'mixed' 0.75-1.07x)
_QL_SPLIT = (32, 1 << 16)  # full, 9 .. 16 tokens: two blocks when groups >= [0] and table keys >= [1]
_QL_IDX = {}  # (device, B, L, j0, n, rows) -> token-row index tensor (a function of the shape only)
_ql_prev_kernel_fn = kernel_fn


def _ql_blocks(cfg, max_kv):
    """[(first token, tokens, rows)] of this step; None = SGLang fallback. groups = batch * num_kv_heads, max_kv = table keys."""
    L, B = cfg["q_len"], cfg["batch"]
    groups = B * cfg["num_kv_heads"]
    sliding = cfg["window"] > 0
    if L < 8:
        many = groups >= _QL_MANY_GROUPS
        if sliding:
            pad = groups >= _QL_PAD_SLIDING and not many
        else:
            pad = groups * max_kv >= _QL_PAD_FULL[0] and max_kv >= _QL_PAD_FULL[1]
        if pad:
            return [(0, L, 8)]
        return [(0, L, L)] if L in OKC_FAST_Q_LEN and not many else None
    n = L - 8
    if B == 1:
        return [(0, 8, 8), (8, n, n if n in OKC_FAST_Q_LEN else 8)]
    if not sliding and groups >= _QL_SPLIT[0] and max_kv >= _QL_SPLIT[1]:
        return [(0, 8, 8), (8, n, 8)]
    return None


def _ql_rows(B, L, j0, n, P, dev):
    key = (str(dev), B, L, j0, n, P)
    t = _QL_IDX.get(key)
    if t is None:  # row b * L + j0 + min(j, n - 1) for j < P: the block's tokens, the last one repeated up to P rows
        j = torch.clamp(torch.arange(P, device=dev), max=n - 1) + j0
        t = (torch.arange(B, device=dev)[:, None] * L + j[None, :]).reshape(-1)
        _QL_IDX[key] = t
    return t


def _ql_sub(data, j0, n, P):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    sub = dict(data)
    if B == 1 and P == n:  # contiguous slices, no copy
        sub["qkv"] = data["qkv"][:, j0:j0 + n]
        sub["positions"] = data["positions"][j0:j0 + n]
        sub["cache_loc"] = data["cache_loc"][j0:j0 + n]
    else:
        rows = _ql_rows(B, L, j0, n, P, data["qkv"].device)
        sub["qkv"] = data["qkv"].reshape(B * L, -1).index_select(0, rows).view(B, P, -1)
        sub["positions"] = data["positions"].index_select(0, rows)
        sub["cache_loc"] = data["cache_loc"].index_select(0, rows)
    sub["seq_lens"] = data["seq_lens"] + j0 if j0 else data["seq_lens"]  # cached keys incl. the earlier block's tokens
    sub["config"] = dict(cfg, q_len=P)
    return sub


def kernel_fn(data):
    cfg = data["config"]
    L = cfg["q_len"]
    if L in (1, 8) or L < 1 or L > _QL_MAX:
        return _ql_prev_kernel_fn(data)
    if not _okc_fast_ok(dict(cfg, q_len=8)):
        return _ql_prev_kernel_fn(data)  # the outer guard's SGLang fallback
    blocks = _ql_blocks(cfg, data["page_table"].shape[1] * cfg["page_size"])
    if blocks is None:
        return _sgfb_kernel_fn(data)
    if blocks == [(0, L, L)]:
        return _ql_prev_kernel_fn(data)  # q_len 4 on its own rows
    B = cfg["batch"]
    try:
        outs = [_okc_fast_kernel_fn(_ql_sub(data, j0, n, P)).view(B, P, -1)[:, :n] for j0, n, P in blocks]
    except NotImplementedError:
        return _sgfb_kernel_fn(data)
    return outs[0].contiguous() if len(outs) == 1 else torch.cat(outs, 1)
# ==== end (attn-int7 QL) ====
