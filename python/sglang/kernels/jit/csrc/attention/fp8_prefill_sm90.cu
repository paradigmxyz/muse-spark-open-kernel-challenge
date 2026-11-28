#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define DINL __device__ __forceinline__
#define F4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define F16(i) F4(i), F4(i + 4), F4(i + 8), F4(i + 12)
#define ROWS _Pragma("unroll") for (int rr = 0; rr < 2; rr++) if (const int tok = tok0 + rr; tok < L)
namespace fp8pa {
DINL void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }
DINL void mbar_init(unsigned bar, unsigned count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
        :: "r"(bar), "r"(phase) : "memory");
}
DINL void fence_f(float& x)    { asm volatile("" : "+f"(x)); }
template <int N> DINL void fence_ubank(unsigned (&b)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(b[i]));
}
template <int N> DINL void fence_fbank(float (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_f(b[i]);
}
DINL unsigned long long desc(unsigned lo, unsigned long long hi = 8) { return lo | (hi << 32); }
constexpr int SB = 16384, SBS = 17408, NST = 8;
#define LCP_SS(s) ((((unsigned)(s)) << 14) | (((unsigned)(s)) << 10))
#define LCP_SL(s) ((((unsigned)(s)) << 10) | (((unsigned)(s)) << 6))
#define M_INIT (-30000.0f)
constexpr float EOFF = 6.0f;
constexpr float LAZY = 1.75f;
DINL unsigned mbar_test(unsigned bar, unsigned phase) {
  unsigned r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(r) : "r"(bar), "r"(phase) : "memory");
  return r;
}
DINL void wgmma_pv72(float* d, unsigned* a, unsigned long long db) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3\n"
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : F16(0), F16(16), F4(32),
     "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
    : "l"(db), "n"(1));
}
DINL void issue_pvl72_h(float (&acc)[36], unsigned (&pk)[16], unsigned dlo) {
  fence_fbank(acc);
  fence_ubank(pk);
  wgmma_fence();
#pragma unroll
  for (int js = 0; js < 4; js++) wgmma_pv72(acc, pk + 4 * js, desc(dlo + js * 16, 64));
  wgmma_commit();
}
DINL void fold_l72(float (&acc)[36], float (&l)[2], const float (&al)[2], int resc) {
  if (resc) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      acc[4 * j] *= al[0]; acc[4 * j + 1] *= al[0];
      acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
    }
    l[0] = (l[0] + acc[32]) * al[0];
    l[1] = (l[1] + acc[34]) * al[1];
  } else {
    l[0] += acc[32];
    l[1] += acc[34];
  }
  float z0;
  asm("mov.b32 %0, 0;" : "=f"(z0));
  acc[32] *= z0; acc[33] *= z0; acc[34] *= z0; acc[35] *= z0;
}
template <int ACC>
DINL void wgmma_qk32(float* d, unsigned long long da, unsigned long long db) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3\n"
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
    "}, %64, %65, p, 1, 1;\n}\n"
    : F16(0), F16(16), F16(32), F16(48)
    : "l"(da), "l"(db), "n"(ACC));
}
DINL void issue_qk_f(float (&s)[64], unsigned dq, unsigned dlo) {
  wgmma_fence();
  wgmma_qk32<0>(s, desc(dq), desc(dlo));
  wgmma_qk32<1>(s, desc(dq + 128), desc(dlo + 256));
  wgmma_commit();
}
constexpr float YS = 65536.0f;
constexpr int64_t P_CODES_MIN_L = 4096;
DINL float fma_sat(float a, float b, float c) {
  float r;
  asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
DINL unsigned code2(float a, float b) { return __byte_perm(__float_as_uint(a), __float_as_uint(b), 0x0040); }
DINL unsigned code_overflow(const unsigned (&pk)[16]) {
  unsigned o = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) o |= pk[i] + 0x01010101u;
  return o & 0x80808080u;
}
template <int PC> DINL float p_off(float mn) { return PC ? (7.0f + EOFF - mn) * 0.0625f : EOFF - mn; }
DINL float2 row_max(const float (&s)[64]) {
  float r0 = fmaxf(s[0], s[1]), r1 = fmaxf(s[2], s[3]);
#pragma unroll
  for (int j = 1; j < 16; j++) {
    r0 = fmaxf(r0, fmaxf(s[4 * j], s[4 * j + 1]));
    r1 = fmaxf(r1, fmaxf(s[4 * j + 2], s[4 * j + 3]));
  }
  return make_float2(r0, r1);
}
template <int PC>
DINL void move_max(float r0, float r1, float (&m)[2], float (&al)[2], float (&off)[2], float qk2f) {
  r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
  r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
  r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
  r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
  const float mn0 = fmaxf(m[0], r0 * qk2f);
  const float mn1 = fmaxf(m[1], r1 * qk2f);
  al[0] = exp2f(m[0] - mn0);
  al[1] = exp2f(m[1] - mn1);
  m[0] = mn0; m[1] = mn1;
  off[0] = p_off<PC>(mn0);
  off[1] = p_off<PC>(mn1);
}
template <int WIN, int PC>
DINL int softmax7f(float (&s)[64], float (&m)[2], float (&al)[2], float (&off)[2], float qk2f,
         int diag, int j0, int lim0, int t, int lowm, int lo0) {
#define MASK(OP, B) \
  _Pragma("unroll") for (int j = 0; j < 16; j++) { \
    const int k0 = j0 + 2 * t + 8 * j; \
    if (k0 OP B) s[4 * j] = -INFINITY; \
    if (k0 + 1 OP B) s[4 * j + 1] = -INFINITY; \
    if (k0 OP B + 1) s[4 * j + 2] = -INFINITY; \
    if (k0 + 1 OP B + 1) s[4 * j + 3] = -INFINITY; \
  }
  if (WIN && lowm) { MASK(<, lo0) }
  if (diag) { MASK(>, lim0) }
  al[0] = 1.0f; al[1] = 1.0f;
  if (PC && !__any_sync(0xFFFFFFFFu, (m[0] == M_INIT) | (m[1] == M_INIT))) return 0;
  float2 r = row_max(s);
  float r0 = r.x, r1 = r.y;
  const int resc = PC || !__all_sync(0xFFFFFFFFu, (r0 * qk2f <= m[0] + LAZY) & (r1 * qk2f <= m[1] + LAZY));
  if (resc) move_max<PC>(r0, r1, m, al, off, qk2f);
  if (!PC) {
#pragma unroll
    for (int e = 0; e < 64; e++) s[e] = exp2f(fmaf(s[e], qk2f, off[(e >> 1) & 1]));
  }
  return resc;
}
DINL unsigned e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
template <int PC>
DINL void softmax_cvtf(const float (&s)[64], unsigned (&pk)[16], const float (&off)[2], float qk2f) {
#pragma unroll
  for (int js = 0; js < 4; js++) {
    const int e = 16 * js;
    if (PC) {
      float y[16];
#pragma unroll
      for (int i = 0; i < 16; i++) y[i] = fma_sat(s[e + i], qk2f * 0.0625f, off[(i >> 1) & 1]) + YS;
      pk[4 * js] = __byte_perm(code2(y[0], y[1]), code2(y[4], y[5]), 0x5410);
      pk[4 * js + 1] = __byte_perm(code2(y[2], y[3]), code2(y[6], y[7]), 0x5410);
      pk[4 * js + 2] = __byte_perm(code2(y[8], y[9]), code2(y[12], y[13]), 0x5410);
      pk[4 * js + 3] = __byte_perm(code2(y[10], y[11]), code2(y[14], y[15]), 0x5410);
    } else {
      pk[4 * js]     = (e4m3x2(s[e], s[e + 1]) | (e4m3x2(s[e + 4], s[e + 5]) << 16));
      pk[4 * js + 1] = (e4m3x2(s[e + 2], s[e + 3]) | (e4m3x2(s[e + 6], s[e + 7]) << 16));
      pk[4 * js + 2] = (e4m3x2(s[e + 8], s[e + 9]) | (e4m3x2(s[e + 12], s[e + 13]) << 16));
      pk[4 * js + 3] = (e4m3x2(s[e + 10], s[e + 11]) | (e4m3x2(s[e + 14], s[e + 15]) << 16));
    }
  }
}
template <int WIN, int PC>
DINL void block7f(int kt, unsigned (&pk)[16], float (&acc)[36], float (&l)[2], float (&m)[2], float (&al)[2],
                  float (&off)[2], unsigned dq, unsigned mb, unsigned dqk, unsigned dpv, int kb0, int dgt, int lim,
                  int t, int win, float qk2f, unsigned& rdy) {
    float s[64];
    const unsigned sl = (unsigned)kt & (NST - 1), slp = (unsigned)(kt - 1) & (NST - 1);
    if (!rdy) mbar_wait(mb + sl * 8, ((unsigned)kt / NST) & 1);
    issue_qk_f(s, dq, dqk + LCP_SL(sl));
    issue_pvl72_h(acc, pk, dpv + LCP_SL(slp));
    rdy = mbar_test(mb + ((unsigned)(kt + 1) & (NST - 1)) * 8, ((unsigned)(kt + 1) / NST) & 1);
    wgmma_wait<1>();
    fence_fbank(s);
    const int j0 = (kb0 + kt) << 7;
    const int resc = softmax7f<WIN, PC>(s, m, al, off, qk2f, j0 + 127 > dgt, j0, lim, t,
                                    WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
    if (WIN) fence_fbank(s);
    wgmma_wait<0>();
    fence_fbank(acc);
    fence_ubank(pk);
    mbar_arrive(mb + NST * 8 + slp * 8);
    fold_l72(acc, l, al, resc);
    softmax_cvtf<PC>(s, pk, off, qk2f);
    if (PC && __any_sync(0xFFFFFFFFu, code_overflow(pk))) {
        const float2 r = row_max(s);
        move_max<PC>(r.x, r.y, m, al, off, qk2f);
        fold_l72(acc, l, al, 1);
        softmax_cvtf<PC>(s, pk, off, qk2f);
    }
    fence_ubank(pk);
}
template <int WIN, int PC>
__global__ void __launch_bounds__(512, 1) fp8_prefill_attn(
  const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt, __nv_bfloat16* __restrict__ out,
  const int* __restrict__ lens, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
  float smqk_log2e, int L, int capblks, int win, float* __restrict__ part) {
  constexpr int NC = 3, QB = 8 * NC;
  const int tid = threadIdx.x, b = blockIdx.y >> 1, kvh = blockIdx.y & 1, qs = (gridDim.x - 1 - blockIdx.x) * QB;
  extern __shared__ __align__(1024) char smem[];
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem), mb = sbase + NST * SBS;
  if (tid == 0)
    for (int i = 0; i < NST; ++i) {
      mbar_init(mb + i * 8, 1);
      mbar_init(mb + NST * 8 + i * 8, 128 * NC);
    }
  for (int i = tid; i < NST * 256; i += blockDim.x)
    ((unsigned*)(smem + (i >> 8) * SBS + 16384))[i & 255] = 0x38383838u;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int len;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(len) : "l"(lens + b) : "memory");
  const int ctx = len - L, kb1 = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
  int kb0 = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
  int NT = kb1 - kb0;
  if (gridDim.z > 1) {
    const int t0 = NT * (int)blockIdx.z / (int)gridDim.z, t1 = NT * ((int)blockIdx.z + 1) / (int)gridDim.z;
    kb0 += t0;
    NT = t1 - t0;
  }
  const char* src = (const char*)kvt + ((size_t)(b * 2 + kvh) * capblks + kb0) * SB;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  const int wg = tid >> 7;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (tid == 0) {
      for (int kt = 0; kt < NT; kt++) {
        const int ps = kt % NST, pr = kt / NST;
        if (pr > 0)
          asm volatile("{\n.reg .pred p;\nWAIT_%=:\n"
                "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra WAIT_%=;\n}\n"
                :: "r"(mb + NST * 8 + ps * 8), "r"((pr - 1) & 1), "r"(0x989680) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb + ps * 8), "r"(SB) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
              :: "r"((unsigned)__cvta_generic_to_shared(smem + LCP_SS(ps))), "l"(src + (size_t)kt * SB),
                "r"(SB), "r"(mb + ps * 8) : "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
  const int cw = __shfl_sync(0xFFFFFFFFu, wg - 1, 0), wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);
  const int lane = tid & 31, t = lane & 3, h = lane >> 2;
  const float qk2f = k_scale[0] * smqk_log2e, vs = v_scale[0];
  const unsigned qsm = sbase + NST * SBS + 512 + cw * 4096;
  const int tok0 = qs + 8 * cw + 2 * wiw;
#pragma unroll
  for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
      const int tok = tok0 + rr;
      const unsigned char* qp = q + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + sl2 * 32 + 4 * t;
      const unsigned row = qsm + (16 * wiw + h + 8 * rr) * 16 + 4 * t;
      const unsigned q0 = (tok < L) ? *(const unsigned*)qp : 0u;
      const unsigned q1 = (tok < L) ? *(const unsigned*)(qp + 16) : 0u;
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(row + 2 * sl2 * 1024), "r"(q0) : "memory");
      asm volatile("st.shared.b32 [%0], %1;" :: "r"(row + (2 * sl2 + 1) * 1024), "r"(q1) : "memory");
    }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, %1;" :: "r"(NC + 1 + cw), "r"(128) : "memory");
  const unsigned dq = ((qsm >> 4) & 0x3FFF) | (64u << 16);
  float m[2] = {M_INIT, M_INIT}, l[2] = {0.f, 0.f}, al[2];
  float off[2] = {p_off<PC>(M_INIT), p_off<PC>(M_INIT)};
  float acc[36];
#pragma unroll
  for (int i = 0; i < 36; i++) acc[i] = 0.f;
  unsigned pk[16];
  const unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16), dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);
  const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0), dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
  unsigned rdy = 0;
  if (NT > 0) {
    {
      float s[64];
      mbar_wait(mb, 0);
      issue_qk_f(s, dq, dqk);
      wgmma_wait<0>();
      fence_fbank(s);
      const int j0 = kb0 << 7;
      softmax7f<WIN, PC>(s, m, al, off, qk2f, (j0 + 127 > dgt), j0, lim, t,
             WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
      softmax_cvtf<PC>(s, pk, off, qk2f);
    }
    for (int kt = 1; kt < NT; kt++)
      block7f<WIN, PC>(kt, pk, acc, l, m, al, off, dq, mb, dqk, dpv, kb0, dgt, lim, t, win, qk2f, rdy);
    const unsigned sll = (unsigned)(NT - 1) & (NST - 1);
    issue_pvl72_h(acc, pk, dpv + LCP_SL(sll));
    wgmma_wait<0>();
    fence_fbank(acc);
    l[0] += acc[32];
    l[1] += acc[34];
  }
  if (gridDim.z > 1) {
    const size_t rows = (size_t)(gridDim.y >> 1) * L * 16;
    ROWS {
      const size_t row = blockIdx.z * rows + (size_t)(b * L + tok) * 16 + kvh * 8 + h;
      float* po = part + row * 64 + 2 * t;
#pragma unroll
      for (int j = 0; j < 8; j++) *(float2*)(po + 8 * j) = make_float2(acc[4 * j + 2 * rr], acc[4 * j + 2 * rr + 1]);
      if (t == 0) {
        float* pml = part + gridDim.z * rows * 64 + row * 2;
        pml[0] = m[rr];
        pml[1] = l[rr];
      }
    }
    return;
  }
  const float inv0 = vs / fmaxf(l[0], 1e-37f), inv1 = vs / fmaxf(l[1], 1e-37f);
  ROWS {
    const float inv = rr ? inv1 : inv0;
    __nv_bfloat16* op = out + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
      *(unsigned*)(op + 8 * j) = *(unsigned*)&o2;
    }
  }
}
__global__ void __launch_bounds__(256) split_combine(const float* __restrict__ part, __nv_bfloat16* __restrict__ out,
                          const float* __restrict__ v_scale, int nsplit, int rows) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* ml = part + (size_t)nsplit * rows * 64;
  float mx = -INFINITY;
  for (int z = 0; z < nsplit; z++) mx = fmaxf(mx, ml[((size_t)z * rows + row) * 2]);
  float sum = 0.f, o0 = 0.f, o1 = 0.f;
  for (int z = 0; z < nsplit; z++) {
    const size_t r = (size_t)z * rows + row;
    const float w = exp2f(ml[r * 2] - mx);
    sum += w * ml[r * 2 + 1];
    const float2 p = *(const float2*)(part + r * 64 + 2 * lane);
    o0 += w * p.x;
    o1 += w * p.y;
  }
  const float inv = v_scale[0] / fmaxf(sum, 1e-37f);
  *(__nv_bfloat162*)(out + (size_t)row * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * inv, o1 * inv);
}
DINL int pi_lane(int lam) {
  return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16);
}
__global__ void __launch_bounds__(256) gather_kp(
  const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc, unsigned char* __restrict__ kvt,
  const int* __restrict__ pt, const int* __restrict__ seq, int* __restrict__ lens_out, int pt_stride, int pagelog,
  int capblks, int L, int win, int maxlen) {
  __shared__ __align__(16) unsigned char sv[128 * 68];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1, blk = blockIdx.x, tid = threadIdx.x;
  const int kss = win ? max(maxlen - L - (win - 1), 0) : 0;
  int pgs[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int pos = kss + (blk << 7) + ((i * 256 + tid) >> 2);
    pgs[i] = pos < maxlen ? pt[b * pt_stride + (pos >> pagelog)] : 0;
  }
  const int sq = seq[b], len = sq + L, kst = win ? max(sq - (win - 1), 0) : 0;
  const bool old_blk = kst + (blk << 7) + 127 < len - L;
  if (blk == 0 && kvh == 0 && tid == 0) lens_out[b] = len - kst;
  if (kst + (blk << 7) >= len) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  unsigned char* tile = kvt + ((size_t)(b * 2 + kvh) * capblks + blk) * SB;
  long rowb[2]; bool val[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int pos = kst + (blk << 7) + ((i * 256 + tid) >> 2);
    val[i] = pos < len;
    if (val[i]) {
      const int page = kst == kss ? pgs[i] : pt[b * pt_stride + (pos >> pagelog)];
      rowb[i] = ((long)page << pagelog) + (pos & ((1 << pagelog) - 1));
    } else rowb[i] = 0;
  }
  if (!old_blk) asm volatile("griddepcontrol.wait;" ::: "memory");
  uint4 kw[2], vw[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const long off = rowb[i] * 128 + kvh * 64 + ((i * 256 + tid) & 3) * 16;
    kw[i] = *(const uint4*)(kc + off);
    vw[i] = *(const uint4*)(vc + off);
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int c = i * 256 + tid, key = c >> 2, kc4 = c & 3;
    if (!val[i]) kw[i] = vw[i] = make_uint4(0, 0, 0, 0);
    *(uint4*)(tile + kc4 * 2048 + key * 16) = kw[i];
    unsigned* sp = (unsigned*)(sv + key * 68 + kc4 * 16);
    sp[0] = vw[i].x; sp[1] = vw[i].y; sp[2] = vw[i].z; sp[3] = vw[i].w;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int c = i * 256 + tid, kcv = c >> 6, d = c & 63;
    unsigned w[4];
#pragma unroll
    for (int ww = 0; ww < 4; ww++) {
      unsigned r = 0;
#pragma unroll
      for (int bb = 0; bb < 4; bb++) {
        const int lam = kcv * 16 + ww * 4 + bb;
        const int kk = (lam & ~31) | pi_lane(lam & 31);
        r |= (unsigned)sv[kk * 68 + d] << (8 * bb);
      }
      w[ww] = r;
    }
    uint4* dp = (uint4*)(tile + 8192 + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16);
    *dp = make_uint4(w[0], w[1], w[2], w[3]);
  }
  if (old_blk) asm volatile("griddepcontrol.wait;" ::: "memory");
}
}
void gather_kv(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table,
       torch::Tensor seq, torch::Tensor lens_out, int64_t pagelog, int64_t capblks, int64_t L, int64_t win,
       int64_t maxlen) {
  fp8pa::gather_kp<<<dim3(capblks, seq.size(0) * 2), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
    (const unsigned char*)k_cache.data_ptr(), (const unsigned char*)v_cache.data_ptr(),
    (unsigned char*)kvt.data_ptr(), page_table.data_ptr<int>(), seq.data_ptr<int>(), lens_out.data_ptr<int>(),
    page_table.stride(0), pagelog, capblks, L, win, maxlen);
}
void fp8_prefill_attention(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor lens,
             torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e, int64_t L,
             int64_t capblks, int64_t win, int64_t nsplit, torch::Tensor part) {
  using namespace fp8pa;
  const int B = lens.size(0);
  const bool p_codes = L >= P_CODES_MIN_L;
  auto fn = win > 0 ? (p_codes ? fp8_prefill_attn<1, 1> : fp8_prefill_attn<1, 0>)
           : (p_codes ? fp8_prefill_attn<0, 1> : fp8_prefill_attn<0, 0>);
  const int smem = NST * SBS + 512 + 3 * 4096;
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {dim3((L + 23) / 24, B * 2, (unsigned)nsplit), dim3(512), smem, st, &at, 1};
  cudaLaunchKernelEx(&cfg, fn, (const unsigned char*)q.data_ptr(), (const unsigned char*)kvt.data_ptr(),
           (__nv_bfloat16*)out.data_ptr(), lens.data_ptr<int>(), k_scale.data_ptr<float>(),
           v_scale.data_ptr<float>(), smqk_log2e, L, capblks, win,
           nsplit > 1 ? part.data_ptr<float>() : nullptr);
  if (nsplit > 1) {
    const int rows = B * L * 16;
    split_combine<<<(rows + 7) / 8, 256, 0, st>>>(part.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(),
                           v_scale.data_ptr<float>(), nsplit, rows);
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gather_kv", &gather_kv);
  m.def("fp8_prefill_attention", &fp8_prefill_attention);
}
