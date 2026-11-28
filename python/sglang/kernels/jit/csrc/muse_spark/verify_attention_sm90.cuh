// Muse Spark DFlash verify attention (sm_90a).
#pragma once

#include <sgl_kernel/tensor.h>

#include "sm90_common.cuh"

#include <climits>

namespace sglang {

using tvm::ffi::TensorView;

constexpr int64_t kPaddingSlot = 0;
constexpr float kPMaxLog2 = 8.f, kPMax = 256.f;  // E4M3 P = 2^(s - row max + 8), redone above kPMax

#define DEVI __device__ __forceinline__
#define BF16X2(P) (*(const bf16x2_t*)(P))
#define BF16F2(P) __bfloat1622float2(BF16X2(P))
#define E4M3X2(A, B) __nv_cvt_float2_to_fp8x2(float2{A, B}, __NV_SATFINITE, __NV_E4M3)
using i64 = int64_t;
#define MAXSEG 128
// bf16 per row of qkv: Q, K, V and the output gate.
#define QKV_W ((2 * Hq + 2 * Hkv) * 64)
// hr: the N query rows a lane holds of an m64 wgmma accumulator; ACC(J): column pair J's index.
#define FOR_HR(N) for (int hr = 0; hr < N; hr++)
#define ACC(J) 4 * (J) + 2 * hr
// The rows r of FOR_HR(2) that exist (R rows).
#define FOR_ROW FOR_HR(2) if (int r = r0 + 8 * hr; r < R)
DEVI void pdl_wait() { ASM("griddepcontrol.wait;"); }
#define CP_ASYNC(NAME, KIND) \
  DEVI void NAME(u32 dst, const void* src) { asm("cp.async." KIND ";\n" :: "r"(dst), "l"(src) : "memory"); }
CP_ASYNC(cp_async4, "ca.shared.global [%0], [%1], 4")
CP_ASYNC(cpl2, "cg.shared.global.L2::128B [%0], [%1], 16")
CP_ASYNC(cp16, "cg.shared.global [%0], [%1], 16")
#define ST4(A, X0, X1, X2, X3) \
  asm("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(A), "r"(X0), "r"(X1), "r"(X2), "r"(X3) : "memory")
DEVI void ld4(u32 a, u32* x) {
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(a));
}
DEVI u32 ld1(u32 a) {
  u32 x;
  asm("ld.shared.b32 %0, [%1];\n" : "=r"(x) : "r"(a));
  return x;
}
DEVI void cp_commit() { ASM("cp.async.commit_group;"); }
template <int N> DEVI void cp_wait() { asm("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
template <int MAXN> DEVI void floop(int t0, int lim, auto f) {
  for (int it = 0; it < (MAXN + 127) / 128; it++)
    if (t0 + 128 * it < lim) f(t0 + 128 * it);
}
// (cos, sin) of x.
DEVI float2 rope_cs(float x) {
  float j = fmaf(x, 0.636619772f, 12582912.f);
  int q = __float_as_int(j);
  float k = j - 12582912.f, r = fmaf(-k, 1.5707963705062866f, x);
  r = fmaf(-k, -4.371138828673793e-08f, r);
  r = fmaf(-k, -1.7151245100058819e-15f, r);
  if (!(fabsf(x) < 105615.f)) {
    double xd = x, kd = rint(xd * 0.63661977236758134308), rd = fma(-kd, 1.5707963267948965580, xd);
    r = fma(-kd, 6.1232339957367658e-17, rd);
    q = (i64)kd;
  }
  float z = r * r, ps = fmaf(fmaf(-1.95152959e-4f, z, 8.33216087e-3f), z, -1.66666546e-1f);
  float sn = fmaf(ps * z, r, r), pc = fmaf(fmaf(2.44331571e-5f, z, -1.38873163e-3f), z, 4.16666457e-2f);
  float cn = fmaf(fmaf(pc, z, -0.5f), z, 1.f), S = (q & 1) ? cn : sn, C = (q & 1) ? sn : cn, s = (q & 2) ? -S : S;
  return {((q + 1) & 2) ? -C : C, s};
}
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEVI int m8col(int s8, int q) { return 16 * (s8 >> 1) + 4 * (s8 & 1) + 8 * (q & 1) + 2 * (q >> 1); }
DEVI int f32p(int slot, int col) {
  int j = col >> 3, t4 = (col >> 1) & 3;
  return slot * 64 + 4 * ((4 * (j >> 1) + t4) ^ (4 * (slot & 1))) + 2 * (j & 1) + (col & 1);
}
DEVI float quad_sum(float v) {
  v += __shfl_xor_sync(~0u, v, 1);
  return v + __shfl_xor_sync(~0u, v, 2);
}
DEVI float rms_inv(float sum) { return rsqrtf(sum / 64.f + MUSE_SPARK_VERIFY_ATTN_RMS_EPS); }
DEVI float finite(float m) { return m == -INFINITY ? 0.f : m; }
DEVI float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
  return fmaxf(v, __shfl_xor_sync(~0u, v, 2));
}
DEVI int prefix_sum(int v) {
  for (int o = 1; o < 32; o <<= 1)
    if (int u = __shfl_up_sync(~0u, v, o); (threadIdx.x & 31) >= o) v += u;
  return v;
}
DEVI auto warp_sum(auto v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}
// Stores at DST the bf16 pair (A0, A1) * RN, each times sigmoid of its half of G.
#define GATED_OUT(DST, A0, A1, RN, G) \
  *(bf16x2_t*)(DST) = __floats2bfloat162_rn(__fdividef(A0 * RN, 1.f + __expf(-__bfloat162float(G.x))), \
                                            __fdividef(A1 * RN, 1.f + __expf(-__bfloat162float(G.y))))

// B > 1 finish, warp per (token, query head): wacc sums O, l to v_scale * O / l, RMS-normed, gated.
__global__ void __launch_bounds__(256) redm_fin_kernel(
    float* wacc, const bf16_t* __restrict__ qkv, const float* __restrict__ v_scale, bf16_t* out, int B, int L, int Hq,
    int Hkv, int rez) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 8 + warp, R = 8 * L;
  bool live = row < B * L * Hq;
  int t = live ? row / Hq : 0, qh = row % Hq, b = t / L, j = t % L, W = QKV_W;
  bf16x2_t g2 = __floats2bfloat162_rn(0.f, 0.f);
  if (live) g2 = BF16X2(qkv + (i64)t * W + (Hq + 2 * Hkv) * 64 + qh * 64 + 2 * lane);
  float vsc = v_scale[0];
  pdl_wait();
  if (!live) return;
  int hp = qh >> 4, hh = (qh >> 3) & 1, gi = qh & 7;
  i64 rr = (((i64)hp * B + b) * 2 + hh) * R + j * 8 + gi, nacc = (i64)(Hkv / 2) * B * 2 * R * 64;
  float2 a = __ldcg((const float2*)(wacc + rr * 64) + lane);
  float inv = __fdividef(vsc, __ldcg(wacc + nacc + rr));
  if (rez) {
    __stcg((float2*)(wacc + rr * 64) + lane, float2{});
    if (lane == 0) __stcg(wacc + nacc + rr, 0.f);
  }
  float a0 = a.x * inv, a1 = a.y * inv, rn = rms_inv(warp_sum(a0 * a0 + a1 * a1));
  GATED_OUT(out + ((i64)t * Hq + qh) * 64 + 2 * lane, a0, a1, rn, g2);
}

// B == 1 combine, block per (token, query head): warp sub merges CTAs c_lo + sub + 8k, warp 0 the rest.
__global__ void __launch_bounds__(256) comb1_kernel(
    const float* __restrict__ part_o, const float2* __restrict__ part_ml, const bf16_t* __restrict__ qkv,
    const int* __restrict__ seqlens, const float* __restrict__ v_scale, bf16_t* out, int L, int Hq, int Hkv, int window,
    int NC, int RP) {
  // Each warp merges up to MK CTAs: 8 warps cover NC <= 136.
  constexpr int WPR = 8, MK = 17;
  __shared__ float sm[WPR][68];
  int sub = threadIdx.x >> 5, lane = threadIdx.x & 31, t = blockIdx.x / Hq, qh = blockIdx.x % Hq;
  int cs = seqlens[0], p0 = cs - L, st = window > 0 ? max(0, p0 - window + 1) : 0, T1 = max(cs - st, 1);
  int c_lo = T1 >= NC ? 0 : (NC + T1 - 1) / T1 - 1, hp = qh >> 4, hh = (qh >> 3) & 1, gi = qh & 7;
  int prow = hh * RP + t * 8 + gi, cl = 16 * (lane >> 3) + 8 * (lane & 1) + 2 * ((lane >> 1) & 3);
  bf16x2_t g2 = __floats2bfloat162_rn(0.f, 0.f);
  float vsc = 0.f;
  if (sub == 0) {
    g2 = BF16X2(qkv + (i64)t * QKV_W + (Hq + 2 * Hkv) * 64 + qh * 64 + cl);
    vsc = v_scale[0];
  }
  int cnt = c_lo + sub <= NC - 1 ? (NC - 1 - c_lo - sub) / WPR + 1 : 0, rs = WPR * (2 * RP);
  i64 r0 = ((i64)hp * (NC + 1) + c_lo + sub) * (2 * RP) + prow;
  pdl_wait();
  float2 mlv = lane < cnt ? part_ml[r0 + lane * rs] : float2{-INFINITY, 0.f};
  auto p = (const float2*)(part_o + r0 * 64) + lane;
  float2 hv[MK];
  for (int k = 0; k < MK; k++) hv[k] = k < cnt ? p[k * rs * 32] : float2{};
  // Partial k: O_k / l_k, (m_k, l_k); weight 2^(m_k - M) * l_k, M = max m.
  float M = mlv.x;
  for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(~0u, M, o));
  float wl = exp2f(mlv.x - finite(M)), wa = wl * mlv.y, l = warp_sum(wa), a0 = 0.f, a1 = 0.f;
  for (int k = 0; k < MK; k++) {
    float wk = __shfl_sync(~0u, wa, k);
    a0 += wk * hv[k].x;
    a1 += wk * hv[k].y;
  }
  sm[sub][2 * lane] = a0;
  sm[sub][2 * lane + 1] = a1;
  if (lane == 0) { sm[sub][64] = M; sm[sub][65] = l; }
  __syncthreads();
  if (sub != 0) return;
  float ms = -INFINITY;
  for (int w = 0; w < WPR; w++) ms = fmaxf(ms, sm[w][64]);
  a0 = a1 = l = 0.f;
  for (int w = 0; w < WPR; w++) {
    float f = exp2f(sm[w][64] - finite(ms));
    l += sm[w][65] * f;
    a0 += sm[w][2 * lane] * f;
    a1 += sm[w][2 * lane + 1] * f;
  }
  float inv = __fdividef(vsc, l);
  a0 *= inv;
  a1 *= inv;
  float rr = rms_inv(warp_sum(a0 * a0 + a1 * a1));
  GATED_OUT(out + (i64)t * Hq * 64 + qh * 64 + cl, a0, a1, rr, g2);
}

constexpr u64 kDescHi = 0x4000004000000000ull;
DEVI u64 gdesc(u32 a) { return ((a & 0x3FFFF) >> 4) | (1 << 16) | kDescHi; }
DEVI void fence_async() { ASM("fence.proxy.async.shared::cta;"); }
DEVI void bar_named(int id, int n) { asm("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
// The 32 FP32 accumulator registers of an m64n64 wgmma.
#define WG_D32_REGS "{" R10() R10(1) R10(2) "%30, %31}"
#define WGMMA_QK(NAME, P, N, REGS, ...) \
  DEVI void NAME(float* d, u64 da, u64 db, int scale_d) { \
    asm("{\n.reg .pred p;\nsetp.ne.b32 p, " P ", 0;\n" \
        "wgmma.mma_async.sync.aligned.m64n" N "k32.f32.e4m3.e4m3 " REGS ", p, 1, 1;\n}\n" \
        : __VA_ARGS__ : "l"(da), "l"(db), "r"(scale_d)); \
  }
WGMMA_QK(wgmma_qk, "%34", "64", WG_D32_REGS ", %32, %33", D16(0), D16(16))
WGMMA_QK(wgmma_qk8, "%6", "8", "{%0, %1, %2, %3}, %4, %5", D4(0))
// A * B into accumulators d: A from registers a, B the tile descriptor db (Q * K; P * V as f16 or E4M3).
#define WGMMA_REG_A(NAME, PRED, TYPES, TRANS, ...) \
  DEVI void NAME(float* d, const u32* a, u64 db __VA_OPT__(, int scale_d)) { \
    asm("{\n.reg .pred p;\nsetp." PRED ";\n" \
        "wgmma.mma_async.sync.aligned.m64n64" TYPES WG_D32_REGS ", {%32, %33, %34, %35}, %36, p, 1, 1" TRANS ";\n}\n" \
        : D16(0), D16(16) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) __VA_OPT__(, "r"(scale_d))); \
  }
WGMMA_REG_A(wgmma_qkr, "ne.b32 p, %37, 0", "k32.f32.e4m3.e4m3 ", "", 1)
WGMMA_REG_A(wgmma_pv, "eq.u32 p, 1, 1", "k16.f32.f16.f16 ", ", 1")
WGMMA_REG_A(wgmma_pv8, "eq.u32 p, 1, 1", "k32.f32.e4m3.e4m3 ", "")
DEVI u32 prmt2(u32 a, u32 b, u32 sel) {
  u32 r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEVI u32 pack_f16_rn(float lo, float hi) {
  u32 r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI void mbar_cp_arrive(u32 a) { asm("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(a) : "memory"); }
DEVI void mbar_poll(auto bar, u32 ph) {
  asm("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
      :: "r"(saddr(bar)), "r"(ph) : "memory");
}
DEVI void cluster_wait() { ASM("barrier.cluster.wait.aligned;"); }
DEVI void e4m3x4_to_f16x4(u32 v, u32& a, u32& b) {
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.rn.f16x2.e4m3x2 %0, lo;\ncvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
      : "=r"(a), "=r"(b) : "r"(v));
}
// Query row `row` of token T: this lane's 16 bf16 (quarter qq), RMS-normed over 4 lanes, to E4M3 in QB.
#define Q8_ROW(T, QB) \
  int j = row >> 3, gi = row & 7; \
  auto src = (const uint4*)(qkv + (T) * QKV_W + (kvh * 8 + gi) * 64 + 16 * qq); \
  uint4 x0 = src[0], x1 = src[1]; \
  u32 wv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}; \
  float ss = 0.f; \
  for (int e = 0; e < 8; e++) { \
    float2 f = BF16F2(&wv[e]); \
    ss += f.x * f.x + f.y * f.y; \
  } \
  float r = rms_inv(quad_sum(ss)); \
  u32 o[4]; \
  for (int e = 0; e < 4; e++) { \
    float2 f0 = BF16F2(&wv[2 * e]), f1 = BF16F2(&wv[2 * e + 1]); \
    auto p0 = E4M3X2(f0.x * r, f0.y * r), p1 = E4M3X2(f1.x * r, f1.y * r); \
    o[e] = row < R ? p0 | (p1 << 16) : 0u; \
  } \
  ST4(QB + row * 128 + (((4 * hh + qq) ^ gi) << 4), o[0], o[1], o[2], o[3]);
// New K (par 0, RMS-normed) or V (par 1) values xv of token slot loc, over DV, stored as E4M3 if C.
#define KV8(MSK, DV, C) \
  float2 a = BF16F2(&xv.x), bb = BF16F2(&xv.y); \
  float ss = a.x * a.x + a.y * a.y + bb.x * bb.x + bb.y * bb.y; \
  for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(MSK, ss, o); \
  float sc = par == 0 ? rms_inv(ss) : 1.f, ds = DV; \
  auto q0 = E4M3X2(__fdiv_rn(a.x * sc, ds), __fdiv_rn(a.y * sc, ds)); \
  auto q1 = E4M3X2(__fdiv_rn(bb.x * sc, ds), __fdiv_rn(bb.y * sc, ds)); \
  if (C loc != kPaddingSlot) *(u32*)((par == 0 ? kcw : vcw) + (loc * Hkv + kvh) * 64 + d) = q0 | (q1 << 16);
// Each row hr of N: raises the running max m_r to OFF above the tile max (AJ: max of column pair j), runs NB and
// rescales l_r and O to the new max.
#define NEW_MAX(N, AJ, OFF, NB) \
  FOR_HR(N) { \
    float a[8]; \
    for (int j = 0; j < 8; j++) a[j] = AJ; \
    float mx = quad_max(fmaxf(fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])), \
                              fmaxf(fmaxf(a[4], a[5]), fmaxf(a[6], a[7])))); \
    float mnew = fmaxf(m_r[hr], mx * sl2 + OFF), corr = ex2(m_r[hr] - finite(mnew)); \
    m_r[hr] = mnew; \
    NB; \
    l_r[hr] *= corr; \
    for (int j = 0; j < 8; j++) { \
      O[ACC(j)] *= corr; \
      O[ACC(j) + 1] *= corr; \
    } \
  }
// Sets to -inf the scores of tile SX (keys kp from kfirst) that fail OK for query row hr of N (new token TOK, at pj).
#define MASK_TILE(SX, N, TOK, OK) \
  FOR_HR(N) { \
    int pj = p0 + min(TOK, L - 1); \
    for (int j = 0; j < 8; j++) \
      for (int e = 0; e < 2; e++) \
        if (int kp = kfirst + 8 * j + 2 * t4 + e; !(OK)) SX[ACC(j) + e] = -INFINITY; \
  }
// B == 1: the one segment of keys [t0, t1) (nt tiles) of request 0; NSEG segments, new tokens in reach if C.
#define ONE_SEG(NSEG, C) \
  s_b[0] = 0; s_t0[0] = t0; s_t1[0] = t1; s_st[0] = 0; s_p0[0] = cs - L; \
  s_tbeg[0] = 0; s_tend[0] = nt; \
  s_nseg = NSEG; \
  s_ntiles = nt; \
  s_dep = C nt > 0 && t1 > cs - L ? max(0, cs - L - t0) / 64 : INT_MAX;
// Full layers: CTA c takes an even share of 64-key tiles.
template <int LAG, bool QV> __global__ void __launch_bounds__(640, 1) attn_ws_kernel(
    const u8* q8, const u8* k_cache, const u8* v_cache, const int* page_table,
    const int* __restrict__ seqlens, const float* __restrict__ k_scale, float* part_o, float2* part_ml, int B, int L,
    int Hq, int Hkv, int maxp, int kv_cap, int window, int NC, float scale_log2, const bf16_t* __restrict__ qkv,
    u8* kcw, u8* vcw, const float* v_scale, const i64* __restrict__ cache_loc, float* wacc, int h16,
    int o32) {
  constexpr int RP = 128, STAGES = 8, STAGE_BYTES = 16384, PTS = 16, PLA = LAG + 1;
  window = 0;
  if (QV) L = 8;
  else B = o32 = 1;
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + (-saddr(smem_raw) & 1023u);
  u32 sbase = saddr(smem), v16base = sbase + STAGES * STAGE_BYTES;
  auto s_pt = (int*)(smem + STAGES * STAGE_BYTES + 65536 + 16384);
  __shared__ int s_b[MAXSEG], s_t0[MAXSEG], s_t1[MAXSEG], s_tbeg[MAXSEG], s_tend[MAXSEG], s_st[MAXSEG], s_p0[MAXSEG];
  __shared__ int s_nseg, s_ntiles, s_dep;
  __shared__ u64 full_bar[STAGES], empty_bar[STAGES];
  __shared__ u64 v16r_bar[4], v16e_bar[4];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = blockIdx.x, hp = blockIdx.y, R = 8 * L;
  auto pt_slot = [&](int t) { return (t % PTS) * 64 + ((tid & 15) * 4 + (tid >> 4)); };
  bool wstb = B == 1 && kv_cap > 0;
  auto cta_share = [&](int n, int& t0, int& t1) {
    int T = (n + 63) / 64, base = T / NC, ex = T % NC, a = c * base + min(c, ex);
    t0 = min(n, 64 * a);
    t1 = min(n, 64 * (a + base + (c < ex)));
  };
  int st_t0 = 0, st_t1 = 0;
  if (wstb) {
    cta_share(kv_cap, st_t0, st_t1);
    if (tid < 64) {
      for (int t = 0; t < PLA; t++)
        if (int kp = st_t0 + 64 * t + tid; kp < st_t1) cp_async4(saddr(s_pt + pt_slot(t)), page_table + kp);
      cp_commit();
    }
    if (tid == 32) {
      int cs = seqlens[0], t0 = min(cs, st_t0), t1 = min(cs, st_t1), nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      ONE_SEG(1, )
    }
  } else if (B == 1) {
    if (tid == 32) {
      int cs = seqlens[0], t0, t1;
      cta_share(cs, t0, t1);
      bool ov = t0 < cs && t1 > 0;
      int nt = ov && t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      ONE_SEG(ov, ov &&)
    }
  } else if (warp == 0) {
    int pen = B > 1 ? 640 : 0;
    i64 T = (i64)pen * (B - 1);
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = b < B ? seqlens[b] : 0;
      T += warp_sum(len);
    }
    i64 g0, g1;
    if (T < (1LL << 23) && NC <= 512) {
      g0 = c * (u32)T / NC;
      g1 = (c + 1) * (u32)T / NC;
    } else {
      g0 = c * T / NC;
      g1 = (c + 1) * T / NC;
    }
    i64 carry = 0;
    int nseg = 0, tiles = 0, dmin = INT_MAX;
    for (int base = 0; base < B; base += 32) {
      int b = base + lane, len = b < B ? seqlens[b] : 0, incl = prefix_sum(len + (b > 0 && b < B ? pen : 0));
      i64 E = carry + incl, S = E - len;
      bool ov = b < B && g0 < E && g1 > S;
      int t0 = 0, t1 = 0, nt = 0;
      if (ov) {
        t0 = max(g0, S) - S;
        t1 = min(g1, E) - S;
        nt = t1 > t0 ? (t1 - t0 + 63) / 64 : 0;
      }
      u32 m = __ballot_sync(~0u, ov);
      int idx = nseg + __popc(m & ((1u << lane) - 1)), tincl = prefix_sum(nt);
      if (ov && idx < MAXSEG) {
        s_b[idx] = b; s_t0[idx] = t0; s_t1[idx] = t1; s_st[idx] = 0; s_p0[idx] = len - L;
        s_tbeg[idx] = tiles + tincl - nt; s_tend[idx] = tiles + tincl;
      }
      int dep = ov && nt > 0 && t1 > len - L ? tiles + tincl - nt + max(0, len - L - t0) / 64 : INT_MAX;
      for (int o = 16; o; o >>= 1) dep = min(dep, __shfl_xor_sync(~0u, dep, o));
      dmin = min(dmin, dep);
      nseg += __popc(m);
      tiles += __shfl_sync(~0u, tincl, 31);
      carry += __shfl_sync(~0u, incl, 31);
    }
    if (lane == 0) { s_nseg = min(nseg, MAXSEG); s_ntiles = tiles; s_dep = dmin; }
  }
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&full_bar[s], 128);
      mbar_init(&empty_bar[s], 256);
    }
    for (int s = 0; s < 4; s++) {
      mbar_init(&v16r_bar[s], 64);
      mbar_init(&v16e_bar[s], 256);
    }
  }
  for (int i = tid; i < PTS * 64; i += 640)
    if (!wstb || i >= PLA * 64) s_pt[i] = 0;
  __syncthreads();
  int nseg = QV ? s_nseg : 1, ntiles = s_ntiles, rowstride = Hkv * 64, dep_tile = s_dep;
  if (warp < 4) {
    ASM("setmaxnreg.dec.sync.aligned.u32 32;");
    int chunk = tid & 7, rb = tid >> 3, pt_seg = 0, pt_kp = 0, pt_end = 0;
    auto pt_row = page_table;
    if (nseg > 0) {
      pt_kp = s_st[0] + s_t0[0];
      pt_end = s_st[0] + s_t1[0];
      pt_row = page_table + (i64)s_b[0] * maxp;
    }
    u32 ptbase = saddr(s_pt);
    auto issue_pt = [&](int t) {
      if (t >= ntiles) return;
      if (tid < min(64, pt_end - pt_kp))
        cp_async4(ptbase + pt_slot(t) * 4, pt_row + pt_kp + tid);
      pt_kp += 64;
      if (QV && pt_kp >= pt_end && pt_seg + 1 < nseg) {
        pt_seg++;
        pt_kp = s_st[pt_seg] + s_t0[pt_seg];
        pt_end = s_st[pt_seg] + s_t1[pt_seg];
        pt_row = page_table + (i64)s_b[pt_seg] * maxp;
      }
    };
    auto kc_col = k_cache + hp * 128 + chunk * 16;
    u32 coff = hp * 128 + chunk * 16, dofs = rb * 128 + ((chunk ^ (rb & 7)) << 4);
    if (wstb) {
      for (int t = 0; t < PLA; t++)
        if (t < ntiles) pt_kp += 64;
    } else
      for (int t = 0; t < PLA; t++) issue_pt(t);
    cp_commit();
    cp_wait<0>();
    if (wstb && tid < 64)
      for (int t = 0; t < PLA; t++)
        if (st_t0 + 64 * t + tid >= pt_end) s_pt[pt_slot(t)] = 0;
    bar_named(5, 128);
    u32 pfb = saddr(full_bar), peb = saddr(empty_bar);
    asm("" : "+r"(pfb), "+r"(peb));
    int lagc = LAG + (wstb && c < (kv_cap + 63) / 64 % NC), js = 0, jp = 0, ls = 0, lp = 0;
    // Tile j: full_bar of tile j - lagc covers tile j's page-table load; barrier 11 holds tile s_dep.
    auto ploop = [&](bool o32c) {
      for (int j = 0; j < ntiles; j++) {
        if (j >= lagc) mbar_poll(pfb + 8 * ls, lp);
        if (j >= STAGES) mbar_poll(peb + 8 * js, jp ^ 1);
        if (j == dep_tile) bar_named(11, 640);
        issue_pt(j + PLA);
        u32 kb = sbase + js * STAGE_BYTES + dofs, pev[4];
        ld4(ptbase + (j % PTS) * 256 + rb * 16, pev);
        for (int k = 0; k < 4; k++) {
          const u8* src = kc_col + (size_t)pev[k] * (u32)rowstride;
          u32 off = pev[k] * rowstride + coff;
          cp16(kb + 2048 * k, o32c ? k_cache + off : src);
          cp16(kb + 2048 * k + 8192, o32c ? v_cache + off : src + (v_cache - k_cache));
        }
        mbar_cp_arrive(pfb + 8 * js);
        if (++js == STAGES) { js = 0; jp ^= 1; }
        if (j >= lagc && ++ls == STAGES) { ls = 0; lp ^= 1; }
      }
    };
    if (o32) ploop(true);
    else ploop(false);
    pdl_launch();
    return;
  }
  ASM("setmaxnreg.inc.sync.aligned.u32 112;");
  float sl2 = scale_log2 * k_scale[0];
  auto U = [](int x) { return __shfl_sync(~0u, x, 0); };
  int ci = U(tid >> 7) - 1, hh = ci & 1, par = ci >> 1, wtid = tid & 127, w = U(tid >> 5) & 3, ntiles_c = U(ntiles);
  u32 qs = v16base + 65536 + (QV ? par * 8192 : 0);
  int g = lane >> 2, t4 = lane & 3, kvh = hp * 2 + hh, r0 = 16 * w + g;
  float S[32], O[32], m_r[2], l_r[2], nb[2];
  bool fresh = true;
  int cseg = 0;
  auto reset = [&](int seg) {
    for (int i = 0; i < 32; i++) O[i] = 0.f;
    m_r[0] = m_r[1] = -INFINITY;
    l_r[0] = l_r[1] = nb[0] = nb[1] = 0.f;
    fresh = true;
    if (seg < nseg) {
      int b = QV ? s_b[seg] : 0;
      for (int i = 0; i < (QV ? 2 : 1); i++) {
        int row = 32 * (QV ? i : par) + (wtid >> 2), qq = wtid & 3;
        Q8_ROW((i64)b * L + min(j, L - 1), qs)
      }
      fence_async();
      bar_named(QV ? 1 + ci : 12 + hh, QV ? 128 : 256);
    }
  };
  // par 1 hands (O, m, l) to par 0, merged by 2^(m - max m); then wacc += 2^m * (O, l) (atomic) or partial O / l.
  auto finalize = [&](int seg) {
    FOR_HR(2) l_r[hr] = quad_sum(l_r[hr]);
    auto xo = (float*)(smem + STAGES * STAGE_BYTES + (hh + 2) * 16384), xml = (float*)(s_pt + PTS * 64) + hh * 512;
    if (par == 1) {
      for (int i = 0; i < 32; i++) xo[i * 128 + wtid] = O[i];
      FOR_HR(2) {
        xml[hr * 128 + wtid] = m_r[hr];
        xml[(2 + hr) * 128 + wtid] = l_r[hr];
      }
    }
    bar_named(6 + hh, 256);
    if (par == 0) {
      FOR_HR(2) {
        float m1 = xml[hr * 128 + wtid], l1 = xml[(2 + hr) * 128 + wtid], mn = fmaxf(m_r[hr], m1);
        float bs = finite(mn), f0 = ex2(m_r[hr] - bs), f1 = ex2(m1 - bs);
        m_r[hr] = mn;
        l_r[hr] = l_r[hr] * f0 + l1 * f1;
        for (int j = 0; j < 8; j++)
          for (int e = 0; e < 2; e++) {
            int k = ACC(j) + e;
            O[k] = O[k] * f0 + xo[k * 128 + wtid] * f1;
          }
      }
    }
    bar_named(8 + hh, 256);
    if (par == 1) return;
    if (QV) {
      if (seg >= nseg) return;
      pdl_wait();
      i64 gq = (((i64)hp * B + s_b[seg]) * 2 + hh) * R, nacc = (i64)gridDim.y * B * 2 * R * 64;
      FOR_ROW {
        float f = ex2(m_r[hr]);
        float* dst = wacc + (gq + r) * 64 + 2 * t4;
        for (int j = 0; j < 8; j++)
          asm("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(dst + 8 * j), "f"(O[ACC(j)] * f),
              "f"(O[ACC(j) + 1] * f) : "memory");
        if (t4 == 0) asm("red.global.add.f32 [%0], %1;\n" :: "l"(wacc + nacc + gq + r), "f"(l_r[hr] * f) : "memory");
        }
      return;
    }
    i64 slotbase = ((i64)hp * (NC + B) + c + s_b[seg]) * (2 * RP) + hh * RP + par * 64;
    if (h16) {
      FOR_ROW {
        float inv = l_r[hr] > 0.f ? __fdividef(1.f, l_r[hr]) : 0.f;
        for (int sct = 0; sct < 4; sct++)
          *(float4*)(part_o + (slotbase + r) * 64 + 4 * t4 + 16 * sct) = {
              O[ACC(2 * sct)] * inv, O[ACC(2 * sct) + 1] * inv, O[ACC(2 * sct + 1)] * inv,
              O[ACC(2 * sct + 1) + 1] * inv};
        if (t4 == 0) part_ml[slotbase + r] = {m_r[hr], l_r[hr]};
        }
      return;
    }
    FOR_ROW {
      float* dst = part_o + (slotbase + r) * 64 + 2 * t4;
      for (int j = 0; j < 8; j++)
        *(float2*)(dst + 8 * j) = {O[ACC(j)], O[ACC(j) + 1]};
      if (t4 == 0) part_ml[slotbase + r] = {m_r[hr], l_r[hr]};
      }
  };
  uint2 xv = {};
  i64 loc = 0;
  bool depc = !QV && s_dep != INT_MAX;
  if (depc) {
    int t = wtid >> 4, d = (wtid & 15) * 4;
    xv = *(const uint2*)(qkv + (i64)min(t, L - 1) * QKV_W + (Hq + par * Hkv + kvh) * 64 + d);
    loc = cache_loc[min(t, L - 1)];
  }
  reset(0);
  u32 qa[8];
  auto load_q = [&] {
    if (QV)
      for (int r = 0; r < 8; r++) {
        int row = r0 + 8 * (r & 1), chunk = 4 * hh + 2 * (r >> 2) + ((r >> 1) & 1);
        qa[r] = ld1(qs + row * 128 + ((chunk ^ (row & 7)) << 4) + 4 * t4);
      }
  };
  // Store the new K/V (E4M3) to the cache; release barrier 11.
  if (QV && s_dep != INT_MAX) {
    int k = wtid >> 4, d = (wtid & 15) * 4;
    float dv = par == 0 ? k_scale[0] : v_scale[0];
    for (int i = 0, n = 0; i < nseg; i++)
      for (int jt = 0; jt < L; jt++) {
        int p = s_p0[i] + jt;
        if (p < s_st[i] + s_t0[i] || p >= s_st[i] + s_t1[i] || (n++ & 7) != k) continue;
        i64 tk = (i64)s_b[i] * L + jt;
        uint2 xv = *(const uint2*)(qkv + tk * QKV_W + (Hq + par * Hkv + kvh) * 64 + d);
        i64 loc = cache_loc[tk];
        KV8(0xffffu << (lane & 16), dv, )
      }
    __threadfence_block();
    ASM("bar.arrive 11, 640;");
  }
  if (depc) {
    int p0 = s_p0[0], lo = max(p0, s_st[0] + s_t0[0]) - p0, hi = min(p0 + L, s_st[0] + s_t1[0]) - p0;
    int t = wtid >> 4, d = (wtid & 15) * 4;
    bool mine = t >= lo && t < hi;
    KV8(~0u, par == 0 ? k_scale[0] : v_scale[0], mine &&)
    __threadfence_block();
    ASM("bar.arrive 11, 640;");
  }
  int seg_tend = 0, seg_k0 = 0, seg_kend = 0, seg_p0 = 0, seg_lim = 0, seg_wlo = 0;
  auto load_seg = [&](int s) {
    if (s < nseg) {
      seg_tend = U(s_tend[s]);
      seg_p0 = U(s_p0[s]);
      int st = U(s_st[s]);
      seg_k0 = st + U(s_t0[s]) - 64 * U(s_tbeg[s]);
      seg_kend = st + U(s_t1[s]);
      seg_lim = min(seg_kend - 1, seg_p0);
      seg_wlo = window > 0 ? seg_p0 + L - window : INT_MIN;
    } else
      seg_tend = INT_MAX;
  };
  load_seg(0);
  load_q();
  u64 dq0 = gdesc(qs + 64 * hh), dk0 = gdesc(sbase + 64 * hh);
  u32 v16w = v16base + ci * 16384;
  u64 dv0 = gdesc(v16w);
  int li = lane >> 3, lr = lane & 7, vkey = 16 * w + 2 * ((lr >> 1) + 4 * (lr & 1)) + ((lr & 1) ^ (li & 1));
  u32 vt_ld = vkey * 128 + (((4 * hh + (li >> 1)) ^ (vkey & 7)) << 4);
  int dim = 16 * (li >> 1) + 4 * (lr >> 1) + (lr & 1) + 2 * ((li & 1) ^ (lr >> 2));
  u32 vt_st = v16w + dim * 128 + ((w ^ (dim & 7)) << 4);
  u32 vt_sel = ((g & 1) ? 0x1504u : 0x5140u) ^ ((lane & 2) ? 0x2222u : 0u);
  u32 vtab = v16base + (ci >> 1) * 16384 + 9216 + 16 * (wtid + 128 * (ci & 1));
  ST4(vtab, (vt_ld << 16) | vt_sel, vt_st, (u32)dk0, (u32)dv0);
  ST4(v16base + 13312 + 16 * ci, (u32)dq0, saddr(full_bar), saddr(empty_bar), 0u);
  u32 vr0, vr1;
  asm("mov.b32 %0, %1;\n" : "=r"(vr0) : "r"((vt_ld << 16) | vt_sel));
  asm("mov.b32 %0, %1;\n" : "=r"(vr1) : "r"(vt_st));
  int cs_ = par, cp_ = 0;
  for (int kt = par; kt < ntiles_c; kt += 2) {
    if (QV && kt >= seg_tend) {
      wg_wait<0>();
      fence_regs(O);
      while (kt >= seg_tend) {
        finalize(cseg);
        cseg++;
        reset(cseg);
        load_seg(cseg);
      }
      load_q();
    }
    int p0 = seg_p0, kfirst = seg_k0 + 64 * kt;
    bool need_mask = kfirst + 63 > seg_lim || kfirst < seg_wlo;
    u32 wq = dq0;
    u64 dk = kDescHi | ((u32)dk0 + cs_ * (STAGE_BYTES >> 4)), dv = kDescHi | ((u32)dv0 + ((kt >> 1) & 1) * 4);
    mbar_poll(&full_bar[cs_], cp_);
    fence_async();
    fence_regs(S);
    wg_fence();
    if (QV) {
      wgmma_qkr(S, qa, dk, 0);
      wgmma_qkr(S, qa + 4, dk + 2, 1);
    } else {
      wgmma_qk(S, kDescHi | wq, dk, 0);
      wgmma_qk(S, kDescHi | (wq + 2), dk + 2, 1);
    }
    wg_commit();
    u32 la = sbase + cs_ * STAGE_BYTES + 8192 + (vr0 >> 16), sa = vr1 ^ (((kt >> 1) & 1) << 6), vsel = vr0 & 0xffffu;
    for (int p = 0; p < 2; p++) {
      u32 x0, y0, x1, y1;
      asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
          : "=r"(x0), "=r"(y0), "=r"(x1), "=r"(y1) : "r"(la ^ 32 * p));
      u32 u0 = prmt2(x0, y0, vsel), v0 = prmt2(x0, y0, vsel ^ 0x2222);
      u32 u1 = prmt2(x1, y1, vsel), v1 = prmt2(x1, y1, vsel ^ 0x2222);
      asm("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
          :: "r"(sa + p * 4096), "r"(u0), "r"(v0), "r"(u1), "r"(v1) : "memory");
    }
    wg_wait<0>();
    fence_regs(S);
    fence_regs(O);
    mbar_arrive(&empty_bar[cs_]);
    if (need_mask) MASK_TILE(S, 2, (r0 + 8 * hr) >> 3, kp < seg_kend && kp <= pj && (window <= 0 || kp > pj - window))
    u32 p8[2][4];
    float rs8[2] = {}, px8[2] = {};
    auto exp_tile8 = [&] {
      FOR_HR(2) {
        float base = nb[hr], f[4], mxq[4];
        for (int j = 0; j < 8; j += 2) {
          float e0 = ex2(fmaf(S[ACC(j)], sl2, base)), e1 = ex2(fmaf(S[ACC(j) + 1], sl2, base));
          float e2 = ex2(fmaf(S[ACC(j + 1)], sl2, base)), e3 = ex2(fmaf(S[ACC(j + 1) + 1], sl2, base));
          uint16_t lo, hi;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(e1), "f"(e0));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(e3), "f"(e2));
          u32 x = lo | (hi << 16);
          f[j >> 1] = (e0 + e1) + (e2 + e3);
          mxq[j >> 1] = fmaxf(fmaxf(e0, e1), fmaxf(e2, e3));
          p8[j >> 2][(j & 2) + hr] = x;
        }
        rs8[hr] = (f[0] + f[1]) + (f[2] + f[3]);
        px8[hr] = fmaxf(fmaxf(mxq[0], mxq[1]), fmaxf(mxq[2], mxq[3]));
      }
      return !(px8[0] <= kPMax) || !(px8[1] <= kPMax);
    };
    bool bad = true;
    if (!fresh) bad = exp_tile8();
    if (__any_sync(~0u, bad)) {
      NEW_MAX(2, fmaxf(S[ACC(j)], S[ACC(j) + 1]), -kPMaxLog2, nb[hr] = mnew == -INFINITY ? 0.f : -mnew)
      fresh = m_r[0] == -INFINITY || m_r[1] == -INFINITY;
      exp_tile8();
    }
    FOR_HR(2) l_r[hr] += rs8[hr];
    fence_async();
    bar_named(1 + ci, 128);
    fence_regs(O);
    wg_fence();
    wgmma_pv8(O, p8[0], dv);
    wgmma_pv8(O, p8[1], dv + 2);
    wg_commit();
    cs_ += 2;
    if (cs_ >= STAGES) { cs_ -= STAGES; cp_ ^= 1; }
  }
  wg_wait<0>();
  fence_regs(O);
  pdl_launch();
  if (QV) {
    while (cseg < nseg) {
      finalize(cseg);
      cseg++;
      reset(cseg);
    }
  } else
    finalize(0);
}

DEVI u64 gdesc64(u32 a) { return ((a & 0x3FFFF) >> 4) | (1 << 16) | ((u64)32 << 32) | ((u64)2 << 62); }
DEVI u32 swz64(int row, int c) { return row * 64 + ((c ^ ((row >> 1) & 3)) << 4); }
#define ST_ASYNC "st.async.shared::cluster.mbarrier::complete_tx::bytes"
DEVI u32 mapa_nv(u32 a, int rank) {
  u32 r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
// Thread T of 128 widens two 16-byte chunks of row T & 63 of the swizzled E4M3 V tile VB into f16 tile V16.
#define V_F16(T, VB, V16) \
  for (int i = 0; i < 2; i++) { \
    int row = (T) & 63, cc = ((T) >> 6) + 2 * i; \
    u32 x[4], y[8]; \
    ld4(VB + swz64(row, cc), x); \
    e4m3x4_to_f16x4(x[0], y[0], y[1]); \
    e4m3x4_to_f16x4(x[1], y[2], y[3]); \
    e4m3x4_to_f16x4(x[2], y[4], y[5]); \
    e4m3x4_to_f16x4(x[3], y[6], y[7]); \
    u32 d0 = V16 + row * 128 + (((2 * cc) ^ (row & 7)) << 4); \
    u32 d1 = V16 + row * 128 + (((2 * cc + 1) ^ (row & 7)) << 4); \
    ST4(d0, y[0], y[1], y[2], y[3]); \
    ST4(d1, y[4], y[5], y[6], y[7]); \
  }
// Q_SUM: 8 bf16 X to floats Y, squares into ss. Q_PACK: Y * r, RoPE'd, packed to E4M3 in PK.
#define Q_SUM(X, Y) \
  for (int i = 0; i < 4; i++) { \
    float2 x2 = BF16F2(&X[i]); \
    *(float2*)&Y[2 * i] = x2; \
    ss += x2.x * x2.x + x2.y * x2.y; \
  }
#define Q_PACK(Y, PK) \
  for (int i = 0; i < 4; i++) { \
    float a = Y[2 * i] * r, c = Y[2 * i + 1] * r; \
    if (theta > 0.f) { \
      float2 csn = s_csn[j * 32 + 4 * sub + i]; \
      float a2 = a * csn.x - c * csn.y; \
      c = a * csn.y + c * csn.x; \
      a = a2; \
    } \
    if (u32 p = E4M3X2(a, c); i & 1) PK[i >> 1] |= p << 16; else PK[i >> 1] = p; \
  }
// This CTA's query row LR (8 threads per row), prepped into PK; Q_PUSH sends it to the whole cluster.
#define Q_ROW(LR, PK_INIT, PK) \
  int lr = LR, row = qr0 + lr; \
  u32 x[4] = {}; \
  if (lr < nq) ld4(v16base + lr * 128 + 16 * sub, x); \
  float y[8], ss = 0.f; \
  Q_SUM(x, y) \
  for (int o = 1; o < 8; o <<= 1) ss += __shfl_xor_sync(~0u, ss, o); \
  PK_INIT; \
  if (lr < nq) { \
    int j = row >> 3; \
    float r = rms_inv(ss); \
    Q_PACK(y, PK) \
  }
#define Q_PUSH(PK) \
  if (lr < nq) { \
    u32 a = qs + swz64(row, sub >> 1) + 8 * (sub & 1); \
    _Pragma("unroll 1") for (int c = 0; c < CL; c++) \
      asm(ST_ASYNC ".v2.b32 [%0], {%1, %2}, [%3];\n" \
          :: "r"(mapa_nv(a, c)), "r"(PK[0]), "r"(PK[1]), "r"(mapa_nv(qb, c)) : "memory"); \
  }
// New token j: its K value KX, RMS-scaled by rk and RoPE'd, in y.
#define K_ROPE(KX) \
  float2 y = {KX.x * rk, KX.y * rk}; \
  if (theta > 0.f) { \
    float2 csn = s_csn[j * 32 + lane]; \
    y = {y.x * csn.x - y.y * csn.y, y.x * csn.y + y.y * csn.x}; \
  }
// E4M3 pairs pk (from y) and pv (from the bf16 V bits VB) of cache slot loc, stored if C.
#define KV_STORE(VB, C) \
  i64 off = (loc * Hkv + kh) * 64 + 2 * lane; \
  auto pk = E4M3X2(__fdiv_rn(y.x, ksc), __fdiv_rn(y.y, ksc)); \
  bf16x2_t v2 = BF16X2(&VB); \
  auto pv = E4M3X2(__fdiv_rn(__bfloat162float(v2.x), vsc), __fdiv_rn(__bfloat162float(v2.y), vsc)); \
  if (C loc != kPaddingSlot) { \
    *(uint16_t*)(k_cache + off) = pk; \
    *(uint16_t*)(v_cache + off) = pv; \
  }
// Writer CTA: preps the NJ new K/V rows j = warp + ST * jj, stores them to the cache if C and stages them in
// mk (E4M3) / mv (f16) for the diagonal tile.
#define KV_WRITE(NJ, ST, C) \
  u32 kb2x[NJ], vb2x[NJ]; \
  float2 kx[NJ]; \
  float ssx[NJ]; \
  for (int jj = 0; jj < NJ; jj++) { \
    int j = min(warp + ST * jj, L - 1); \
    kb2x[jj] = ld1(v16base + 8192 + j * 256 + 4 * lane); \
    vb2x[jj] = ld1(v16base + 8192 + j * 256 + 128 + 4 * lane); \
    kx[jj] = BF16F2(&kb2x[jj]); \
    ssx[jj] = kx[jj].x * kx[jj].x + kx[jj].y * kx[jj].y; \
  } \
  for (int o = 16; o; o >>= 1) \
    for (int jj = 0; jj < NJ; jj++) ssx[jj] += __shfl_xor_sync(~0u, ssx[jj], o); \
  for (int jj = 0; jj < NJ; jj++) { \
    int j = warp + ST * jj; \
    if (j >= L) continue; \
    i64 loc = __shfl_sync(~0u, loc_l, j); \
    float rk = rms_inv(ssx[jj]); \
    K_ROPE(kx[jj]) \
    KV_STORE(vb2x[jj], C) \
    asm("st.shared.u16 [%0], %1;\n" :: "r"(mk + swz64(j, lane >> 3) + ((2 * lane) & 15)), "h"(pk) : "memory"); \
    u32 vh; \
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(vh) : "h"(pv)); \
    asm("st.shared.u32 [%0], %1;\n" :: "r"(mv + j * 128 + (((lane >> 2) ^ (j & 7)) << 4) + ((4 * lane) & 15)), "r"(vh) : "memory"); \
  }
// Masks score tile SX to each query row's causal sliding window.
#define SL_MASK(SX) \
  MASK_TILE(SX, NHR, QS ? (qrb >> 3) + w : (r0 + 8 * hr) >> 3, kp >= st && kp <= pj && kp > pj - window)
// P = 2^(SX * sl2 - m_r) of a score tile as f16 pairs in PA; SUM assigns each row's sum.
#define EXP_TILE(SX, PA, SUM) \
  if (QS) \
    for (int j = 0; j < 8; j++) PA[j >> 1][(j & 1) * 2 + 1] = 0u; \
  FOR_HR(NHR) { \
    float base = finite(m_r[hr]), f[8]; \
    for (int j = 0; j < 8; j++) { \
      float e0 = ex2(fmaf(SX[ACC(j)], sl2, -base)), e1 = ex2(fmaf(SX[ACC(j) + 1], sl2, -base)); \
      f[j] = e0 + e1; \
      PA[j >> 1][(j & 1) * 2 + hr] = pack_f16_rn(e0, e1); \
    } \
    SUM ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7])); \
  }
// Query row r of this CTA's request and KV head: its gate pair in qkv, its output pair at column COL.
#define SL_GATE(COL) \
  __ldg((const u32*)(qkv + (i64)(b * L + ((qrb + r) >> 3)) * W + (Hq + 2 * Hkv) * 64 + (kh * 8 + (r & 7)) * 64 + COL))
#define SL_OUT(COL) out + ((i64)(b * L + ((qrb + r) >> 3)) * Hq + (kh * 8 + (r & 7))) * 64 + COL
// 16-byte chunk C (8 of K, then 8 of V) of the new bf16 K/V row of token T.
#define NEW_KV(T, C) qkv + T * W + (C < 8 ? (Hq + kh) * 64 + C * 8 : (Hq + Hkv + kh) * 64 + (C - 8) * 8)

struct RopeTab { float v[32]; };
// Window layers: a cluster of CL CTAs per (request, KV head) splits the 64-key tiles; row owners merge.
template <int CL, int STAGES, bool WS2, bool QS, int NW>
__global__ void __launch_bounds__(WS2 ? 256 : 128 * NW, NW > 1 || WS2 ? 1 : 4) attn_sl1_kernel(
    const bf16_t* qkv, const i64* __restrict__ positions, const i64* __restrict__ cache_loc, u8* k_cache,
    u8* v_cache, const int* page_table, const int* __restrict__ seqlens, const float* __restrict__ k_scale,
    const float* __restrict__ v_scale, bf16_t* out, int L_arg, int Hq, int Hkv, int ps, int maxp, int window,
    float theta, float scale_log2, __grid_constant__ const RopeTab rt) {
  if (NW > 1) {
    Hq = 16;
    Hkv = 2;
  }
  constexpr int L = 8, STAGE_BYTES = 8192, CSN = STAGES * STAGE_BYTES + 4096 + 16384;
  extern __shared__ u8 smem_raw[];
  u8* smem = smem_raw + (-saddr(smem_raw) & 1023u);
  u32 sbase = saddr(smem), qs = sbase + STAGES * STAGE_BYTES, v16base = qs + 4096;
  auto s_csn = (float2*)(smem + CSN);
  u32 mk = saddr(s_csn) + 2048, mv = mk + 1024;
  constexpr bool MW = NW > 1, DW = !WS2 && CL >= 9;
  constexpr int NHR = QS ? 1 : 2, FI = MW ? 1 : STAGES;
  constexpr u32 XOFF = (CSN + 5120 + CL * ((64 + CL - 1) / CL) * 264 + 1023) & ~1023u, WGB = (STAGES + 2) * 8192;
  int wgi = MW ? threadIdx.x >> 7 : 0;
  bool wg0 = wgi == 0;
  u32 sb = wgi ? sbase + XOFF + (wgi - 1) * WGB : sbase, v16b = wgi ? sb + STAGES * STAGE_BYTES : v16base;
  __shared__ u64 full_bar[STAGES * NW], empty_bar[STAGES * NW];
  u64* fb = full_bar + wgi * STAGES;
  u64* eb = empty_bar + wgi * STAGES;
  __shared__ u64 merge_bar, q_bar, w_bar;
  int tid = MW ? threadIdx.x & 127 : threadIdx.x, warp = tid >> 5, lane = tid & 31, mw = MW ? threadIdx.x >> 5 : warp;
  auto wg_sync = [&] { if (MW) bar_named(wg0 ? 3 : 11 + wgi, 128); else __syncthreads(); };
  int rank;
  asm("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
  if (threadIdx.x == 0) {
    mbar_init(&merge_bar, 1);
    mbar_init(&q_bar, 1);
    if (DW) mbar_init(&w_bar, 1);
    ASM("fence.mbarrier_init.release.cluster;");
  }
  ASM("barrier.cluster.arrive.relaxed.aligned;");
  int b = blockIdx.x / CL, kh = QS ? blockIdx.y >> 1 : blockIdx.y, qrb = QS ? 32 * (blockIdx.y & 1) : 0;
  const int R = QS ? 32 : 8 * L;
  int W = QKV_W, cs = WS2 && tid >= 128 ? 0 : seqlens[b];
  float ksc, vsc;
  i64 loc_l;
  auto load_small = [&] {
    ksc = k_scale[0];
    vsc = v_scale[0];
    loc_l = lane < L ? cache_loc[b * L + lane] : 0;
  };
  if (!WS2) load_small();
  float pos0 = theta > 0.f && warp < L ? positions[b * L + warp] : 0.f;
  float pos1 = theta > 0.f && warp + 4 < L ? positions[b * L + warp + 4] : 0.f;
  constexpr int RPC = ((QS ? 32 : 64) + CL - 1) / CL, RPW = (RPC + 4 * NW - 1) / (4 * NW);
  constexpr bool M8 = RPW > 1 && RPC <= 16 && !MW;
  bool MPRE = RPW == 1 && 72.25f * scale_log2 <= 90.f;
  u32 gate[M8 ? 4 : RPW];
  auto load_gate = [&] {
  if (M8) {
    int rr = tid >> 3, r = rank * RPC + rr, s8 = tid & 7;
    for (int q = 0; q < 4; q++) {
      gate[q] = 0;
      if (rr < RPC && r < R) gate[q] = SL_GATE(m8col(s8, q));
    }
  } else {
  for (int i = 0; i < RPW; i++) {
    int rr = mw + 4 * NW * i, r = rank * RPC + rr;
    gate[i] = 0;
    if (rr < RPC && r < R) gate[i] = SL_GATE(2 * lane);
  }
  }
  };
  if (!WS2) load_gate();
  int qr0 = rank * RPC, nq = max(0, min(RPC, R - qr0));
  if (!WS2 && wg0)
    floop<RPC * 8>(tid, nq * 8, [&](int i) {
      int row = qr0 + (i >> 3);
      cp16(v16base + 16 * i, qkv + (i64)(b * L + (row >> 3)) * W + kh * 512 + (row & 7) * 64 + (i & 7) * 8);
    });
  if (tid == 0)
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&fb[s], WS2 ? 64 : 128);
      mbar_init(&eb[s], 128);
    }
  int p0 = cs - L, st = max(0, p0 - window + 1), ntile = (p0 - st + 63) >> 6;
  int i0 = rank * ntile / CL, i1 = (rank + 1) * ntile / CL, n = i1 - i0, nw = (n - wgi + NW - 1) / NW;
  auto KT = [&](int k) { return wgi + NW * k; };
  int kbase = p0 - 64 * i1;
  bool writer = rank == 0, wload = !DW && writer;
  int wtok = DW ? rank - 1 : -1;
  bool tokr = wtok >= 0 && wtok < L;
  int chunk = tid & 3, rbase = tid >> 2, rowstride = Hkv * 64;
  auto kc_col = k_cache + kh * 64 + chunk * 16, vc_col = v_cache + kh * 64 + chunk * 16;
  auto ptr = page_table + (i64)b * maxp;
  u32 dsto0 = sb + swz64(rbase, chunk), dsto1 = sb + swz64(rbase + 32, chunk);
  auto pt_load = [&](int k, int& e0, int& e1) {
    e0 = __ldg(ptr + max(kbase + 64 * k + rbase, st));
    e1 = __ldg(ptr + max(kbase + 64 * k + rbase + 32, st));
  };
  auto issue_kv = [&](int k, int e0, int e1) {
    u32 so = (k % STAGES) * STAGE_BYTES;
    size_t o0 = (size_t)e0 * (u32)rowstride, o1 = (size_t)e1 * (u32)rowstride;
    cpl2(dsto0 + so, kc_col + o0);
    cpl2(dsto0 + so + 4096, vc_col + o0);
    cpl2(dsto1 + so, kc_col + o1);
    cpl2(dsto1 + so + 4096, vc_col + o1);
    mbar_cp_arrive(saddr(fb + k % STAGES));
  };
  auto load_new_kv = [&](int i) {
    i64 t = b * L + (i >> 4);
    int c = i & 15;
    cp16(v16base + 8192 + 16 * i, NEW_KV(t, c));
  };
  auto zero_mk = [&](int t0) {
    floop<3072 / 16>(t0, 3072 / 16, [&](int i) {
      if (DW && (i < 4 * L || (i >= 64 && i < 64 + 8 * L))) return;
      ST4(mk + 16 * i, 0, 0, 0, 0);
    });
  };
  int pe0 = 0, pe1 = 0, ce[STAGES][2], csx_pre = 0;
  if constexpr (WS2) {
    if (tid < 128) {
      int k = warp >> 1, rb = 32 * (warp & 1), eo = k < n ? __ldg(ptr + max(kbase + 64 * k + rb + lane, st)) : 0;
      int c = lane & 3, ej[4];
      for (int j = 0; j < 4; j++) ej[j] = __shfl_sync(~0u, eo, (lane >> 2) + 8 * j);
      bar_named(6, 128);
      if (k < n) {
        u32 so = sbase + (k % STAGES) * STAGE_BYTES;
        for (int j = 0; j < 4; j++) {
          int r = rb + (lane >> 2) + 8 * j;
          size_t o = (size_t)ej[j] * (u32)rowstride + kh * 64 + 16 * c;
          cpl2(so + swz64(r, c), k_cache + o);
          cpl2(so + 4096 + swz64(r, c), v_cache + o);
        }
        mbar_cp_arrive(saddr(&full_bar[k % STAGES]));
      }
      load_small();
      load_gate();
    } else {
      int pt_ = tid - 128, pw = warp - 4;
      float pj[2] = {};
      if (theta > 0.f)
        for (int jj = 0; jj < 2; jj++)
          if (int j = pw + 4 * jj; j < L) pj[jj] = positions[b * L + j];
      floop<512>(pt_, R * 8, [&](int i) {
        i += qrb * 8;
        cp16(v16base + 16 * i, qkv + (i64)(b * L + (i >> 6)) * W + kh * 512 + (i & 63) * 8);
      });
      if (writer && pt_ < L * 16) load_new_kv(pt_);
      cp_commit();
      load_small();
      load_gate();
      csx_pre = seqlens[b];
      if (theta > 0.f) {
        float inv = rt.v[lane];
        for (int jj = 0; jj < 2; jj++)
          if (int j = pw + 4 * jj; j < L) s_csn[j * 32 + lane] = rope_cs(pj[jj] * inv);
      }
      if (QS)
        for (int it = 0; it < 2; it++)
          if (int i = pt_ + 128 * it; (i >> 2) & 8) ST4(qs + 16 * i, 0, 0, 0, 0);
      if (writer) zero_mk(pt_);
      cp_wait<0>();
    }
    bar_named(7, 256);
    int sub = tid & 7;
    u32 x[2][4];
    float y[2][8], rn[2];
    for (int ps4 = 0; ps4 < 2; ps4++) {
      int row = (tid >> 3) + 32 * ps4;
      if (row < R) ld4(v16base + (qrb + row) * 128 + 16 * sub, x[ps4]);
      float ss = 0.f;
      Q_SUM(x[ps4], y[ps4])
      rn[ps4] = ss;
    }
    for (int o = 1; o < 8; o <<= 1)
      for (int ps4 = 0; ps4 < 2; ps4++) rn[ps4] += __shfl_xor_sync(~0u, rn[ps4], o);
    for (int ps4 = 0; ps4 < 2; ps4++) {
      int row = (tid >> 3) + 32 * ps4;
      if (row >= R) continue;
      int j = (qrb + row) >> 3;
      float r = rms_inv(rn[ps4]);
      u32 pk[2];
      Q_PACK(y[ps4], pk)
      asm("st.shared.v2.b32 [%0], {%1, %2};\n" :: "r"(qs + swz64(QS ? (row >> 3) * 16 + (row & 7) : row, sub >> 1) + 8 * (sub & 1)), "r"(pk[0]), "r"(pk[1]) : "memory");
    }
    if (writer) {
      KV_WRITE(1, 1, qrb == 0 &&)
    }
    cluster_wait();
  } else {
    for (int s = 0; s < STAGES; s++)
      if (s < nw) pt_load(KT(s), ce[s][0], ce[s][1]);
    if (STAGES < nw) pt_load(KT(STAGES), pe0, pe1);
    if (wload && wg0 && tid < L * 16) load_new_kv(tid);
    if (tokr && tid >= 32 && tid < 48) {
      i64 t = b * L + wtok;
      int c = tid - 32;
      cp16(v16base + 8192 + wtok * 256 + 16 * c, NEW_KV(t, c));
    }
    cp_commit();
    if (theta > 0.f && (NW == 1 || threadIdx.x < 128)) {
      float p = powf(theta, 2 * lane / 64.f), r;
      asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(p));
      float inv = fmaf(fmaf(-p, r, 1.f), r, r);
      int jlo = qr0 >> 3, jhi = nq > 0 ? (qr0 + nq - 1) >> 3 : -1;
#define ROPE_ROW(J, POS) \
  if (J < L && (wload || (J >= jlo && J <= jhi) || (tokr && J == wtok))) s_csn[(J) * 32 + lane] = rope_cs(POS * inv);
      ROPE_ROW(warp, pos0)
      ROPE_ROW(warp + 4, pos1)
    }
    wg_sync();
    for (int s = 0; s < FI; s++)
      if (s < nw) issue_kv(s, ce[s][0], ce[s][1]);
    if (wg0) {
    if (writer) zero_mk(tid);
    cp_wait<0>();
    wg_sync();
    int sub = tid & 7;
    u32 qb = saddr(&q_bar);
    if (MW) {
      u32 pk[2][2] = {};
      for (int pp = 0; pp < 2; pp++) {
        Q_ROW((tid >> 3) + 16 * pp, , pk[pp])
      }
      cluster_wait();
      for (int pp = 0; pp < 2; pp++) {
        int lr = (tid >> 3) + 16 * pp, row = qr0 + lr;
        Q_PUSH(pk[pp])
      }
    } else {
      Q_ROW(tid >> 3, u32 pk[2] = {}, pk)
      cluster_wait();
      Q_PUSH(pk)
    }
    if (tid == 0) mbar_expect_tx(qb, R * 64);
    if (DW && writer && tid == 0) mbar_expect_tx(&w_bar, L * 192);
    if (tokr && warp == 1) {
      int j = wtok;
      u32 kb2 = ld1(v16base + 8192 + j * 256 + 4 * lane), vb2 = ld1(v16base + 8192 + j * 256 + 128 + 4 * lane);
      float2 kx = BF16F2(&kb2);
      float rk = rms_inv(warp_sum(kx.x * kx.x + kx.y * kx.y));
      K_ROPE(kx)
      i64 loc = __shfl_sync(~0u, loc_l, j);
      KV_STORE(vb2, )
      u32 wb = mapa_nv(saddr(&w_bar), 0), pk2 = pk | (__shfl_down_sync(~0u, pk, 1) << 16);
      if (!(lane & 1))
        asm(ST_ASYNC ".b32 [%0], %1, [%2];\n"
            :: "r"(mapa_nv(mk + swz64(j, lane >> 3) + ((2 * lane) & 15), 0)), "r"(pk2), "r"(wb) : "memory");
      u32 vh;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(vh) : "h"(pv));
      asm(ST_ASYNC ".b32 [%0], %1, [%2];\n"
          :: "r"(mapa_nv(mv + j * 128 + (((lane >> 2) ^ (j & 7)) << 4) + ((4 * lane) & 15), 0)), "r"(vh), "r"(wb) : "memory");
    }
    if (wload) {
      KV_WRITE(2, 4, )
    }
    }
  }
  fence_async();
  wg_sync();
  if (WS2 && tid >= 128) {
    int p0x = csx_pre - L, ntx = (p0x - max(0, p0x - window + 1) + 63) >> 6;
    if ((rank + 1) * ntx / CL - rank * ntx / CL == 2)
      for (int kk = 0; kk < 2; kk++) {
        mbar_poll(&full_bar[kk], 0);
        V_F16(tid - 128, sbase + kk * STAGE_BYTES + 4096, v16base + kk * 8192)
        fence_async();
        asm("bar.arrive %0, 256;\n" :: "r"(9 + kk) : "memory");
      }
    return;
  }
  if (!WS2) {
    if (!wg0) cluster_wait();
    mbar_poll(&q_bar, 0);
    fence_async();
  }
  int w = warp, g = lane >> 2, t4 = lane & 3, r0 = 16 * w + g, wlo = max(st, p0 + L - window);
  float S[32], O[32] = {}, m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {};
  fence_regs(O);
  float sl2 = scale_log2 * ksc;
  u64 dq0 = gdesc64(qs), dq1 = gdesc64(qs + 32), dk0 = gdesc64(sb), dv0 = gdesc(v16b);
  auto qk2 = [&](float* s, u64 dk) {
    wgmma_qk(s, dq0, dk, 0);
    wgmma_qk(s, dq1, dk + 2, 1);
  };
  auto pv4 = [&](auto pa, u64 dv) {
    wg_fence();
    for (int kk = 0; kk < 4; kk++) wgmma_pv(O, pa[kk], dv + kk * 128);
    wg_commit();
  };
  if (writer && wg0) {
    if (DW) {
      mbar_poll(&w_bar, 0);
      fence_async();
    }
    float s4[4] = {};
    wg_fence();
    wgmma_qk8(s4, dq0, gdesc64(mk), 0);
    wgmma_qk8(s4, dq1, gdesc64(mk) + 2, 1);
    wg_commit();
    wg_wait<0>();
    fence_regs(s4);
    u32 pm[4] = {};
    FOR_HR(NHR) {
      int jt = min(QS ? (qrb >> 3) + w : (r0 + 8 * hr) >> 3, L - 1);
      for (int e = 0; e < 2; e++)
        if (2 * t4 + e > jt) s4[2 * hr + e] = -INFINITY;
      m_r[hr] = quad_max(fmaxf(s4[2 * hr], s4[2 * hr + 1])) * sl2;
      float e0 = ex2(fmaf(s4[2 * hr], sl2, -m_r[hr])), e1 = ex2(fmaf(s4[2 * hr + 1], sl2, -m_r[hr]));
      pm[hr] = pack_f16_rn(e0, e1);
      l_r[hr] = e0 + e1;
    }
    fence_regs(O);
    wg_fence();
    wgmma_pv(O, pm, gdesc(mv));
    wg_commit();
  }
  if (WS2 && n == 2) {
    mbar_poll(&full_bar[0], 0);
    mbar_poll(&full_bar[1], 0);
    fence_async();
    float S1[32];
    fence_regs(S);
    fence_regs(S1);
    wg_fence();
    qk2(S, dk0);
    qk2(S1, dk0 + (STAGE_BYTES >> 4));
    wg_commit();
    wg_wait<0>();
    fence_regs(S);
    fence_regs(S1);
    fence_regs(O);
    mbar_arrive(&empty_bar[0]);
    mbar_arrive(&empty_bar[1]);
    auto mask_t = [&](float* Sx, int kfirst) {
      if (kfirst + 63 > p0 || kfirst < wlo) SL_MASK(Sx)
    };
    mask_t(S, kbase);
    mask_t(S1, kbase + 64);
    NEW_MAX(NHR, fmaxf(fmaxf(S[ACC(j)], S[ACC(j) + 1]), fmaxf(S1[ACC(j)], S1[ACC(j) + 1])), 3.f, )
    u32 pa0[4][4], pa1[4][4];
    auto exp_t = [&](const float* Sx, auto pax) { EXP_TILE(Sx, pax, l_r[hr] +=) };
    exp_t(S, pa0);
    fence_async();
    bar_named(9, 256);
    fence_regs(O);
    pv4(pa0, dv0);
    exp_t(S1, pa1);
    bar_named(10, 256);
    pv4(pa1, dv0 + 512);
  } else
  for (int k = 0; k < nw; k++) {
    mbar_poll(&fb[k % STAGES], (k / STAGES) & 1);
    int kfirst = kbase + 64 * KT(k);
    bool need_mask = kfirst + 63 > p0 || kfirst < wlo;
    u32 vb = sb + (k % STAGES) * STAGE_BYTES + 4096, v16 = v16b + (k & 1) * 8192;
    u64 dk = dk0 + (k % STAGES) * (STAGE_BYTES >> 4), dv = dv0 + (k & 1) * 512;
    fence_async();
    fence_regs(S);
    wg_fence();
    qk2(S, dk);
    wg_commit();
    if (k == 0)
      for (int s = FI; s < STAGES; s++)
        if (s < nw) issue_kv(s, ce[s][0], ce[s][1]);
    if (k >= 1 && k + STAGES - 1 < nw) {
      mbar_poll(&eb[(k - 1) % STAGES], ((k - 1) / STAGES) & 1);
      issue_kv(k + STAGES - 1, pe0, pe1);
      if (k + STAGES < nw) pt_load(KT(k + STAGES), pe0, pe1);
    }
    V_F16(tid, vb, v16)
    wg_wait<0>();
    fence_regs(S);
    fence_regs(O);
    mbar_arrive(&eb[k % STAGES]);
    if (need_mask) SL_MASK(S)
    u32 pa[4][4];
    float rs[2];
    auto exp_tile = [&] {
      if (QS) rs[1] = 0.f;
      EXP_TILE(S, pa, rs[hr] =)
    };
    bool bad = true;
    if (k > 0) {
      exp_tile();
      bad = !(rs[0] <= 16384.f) || (!QS && !(rs[1] <= 16384.f)) || m_r[0] == -INFINITY || (!QS && m_r[1] == -INFINITY);
    }
    if (__any_sync(~0u, bad)) {
      NEW_MAX(NHR, fmaxf(S[ACC(j)], S[ACC(j) + 1]), 3.f, )
      exp_tile();
    }
    l_r[0] += rs[0];
    l_r[1] += rs[1];
    fence_async();
    bar_named(wg0 ? 1 : 11 + wgi, 128);
    fence_regs(O);
    pv4(pa, dv);
  }
  if constexpr (MW) {
    wg_wait<0>();
    fence_regs(O);
    if (!wg0) {
      auto xo = (float4*)(smem + (sb - sbase));
      for (int q = 0; q < 8; q++) xo[q * 128 + tid] = *(float4*)(O + 4 * q);
      xo[8 * 128 + tid] = {m_r[0], m_r[1], l_r[0], l_r[1]};
      asm("bar.arrive 15, %0;\n" :: "n"(128 * NW) : "memory");
    } else {
      bar_named(15, 128 * NW);
      for (int x = 1; x < NW; x++) {
        auto xo = (const float4*)(smem + XOFF + (x - 1) * WGB);
        float4 ml = xo[8 * 128 + tid];
        float fa[2], fx[2];
        FOR_HR(2) {
          float mo = (&ml.x)[hr], M = fmaxf(m_r[hr], mo);
          fa[hr] = ex2(m_r[hr] - finite(M));
          fx[hr] = ex2(mo - finite(M));
          m_r[hr] = M;
          l_r[hr] = fmaf(l_r[hr], fa[hr], (&ml.z)[hr] * fx[hr]);
        }
        for (int q = 0; q < 8; q++) {
          float4 v = xo[q * 128 + tid];
          for (int e = 0; e < 4; e++) O[4 * q + e] = fmaf(O[4 * q + e], fa[e >> 1], (&v.x)[e] * fx[e >> 1]);
        }
      }
    }
  }
  float pf[2] = {1.f, 1.f};
  if (MPRE)
    FOR_HR(NHR) pf[hr] = ex2(m_r[hr]);
  wg_wait<0>();
  fence_regs(O);
  FOR_HR(NHR) l_r[hr] = quad_sum(l_r[hr]);
  if (MPRE)
    FOR_HR(NHR) {
      l_r[hr] *= pf[hr];
      for (int j = 0; j < 8; j++) {
        O[ACC(j)] *= pf[hr];
        O[ACC(j) + 1] *= pf[hr];
      }
    }
  // Row partials (O: 256 B; m, l: 8 B) go to the owner CTA by st.async.
  auto pO = (float*)(smem + CSN + 2048 + 3072);
  auto pML = (float2*)(pO + CL * RPC * 64);
  FOR_HR(2)
    if (int rg = QS ? (hr == 0 ? 8 * w + g : 64) : r0 + 8 * hr; rg < R && wg0) {
      int owner = rg / RPC, slot = rank * RPC + (rg - owner * RPC);
      u32 mb = mapa_nv(saddr(&merge_bar), owner);
      if (owner == rank) {
#define O4(A) "r"(A + 16 * ((4 * k + t4) ^ (4 * (slot & 1)))), "f"(O[ACC(2 * k)]), "f"(O[ACC(2 * k) + 1]), \
              "f"(O[ACC(2 * k + 1)]), "f"(O[ACC(2 * k + 1) + 1])
        for (int k = 0; k < 4; k++)
          asm("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" :: O4(saddr(pO) + slot * 256) : "memory");
        if (t4 == 0)
          asm("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(saddr(pML + slot)), "f"(m_r[hr]), "f"(l_r[hr]) : "memory");
      } else {
        u32 dF = mapa_nv(saddr(pO) + slot * 256, owner);
        for (int k = 0; k < 4; k++)
          asm(ST_ASYNC ".v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n" :: O4(dF), "r"(mb) : "memory");
        if (t4 == 0)
          asm(ST_ASYNC ".v2.f32 [%0], {%1, %2}, [%3];\n"
              :: "r"(mapa_nv(saddr(pML + slot), owner)), "f"(m_r[hr]), "f"(l_r[hr]), "r"(mb) : "memory");
      }
    }
  float sg0 = 0.f, sg1 = 0.f;
  if (MPRE) {
    float2 g2 = BF16F2(gate);
    sg0 = __fdividef(1.f, 1.f + __expf(-g2.x));
    sg1 = __fdividef(1.f, 1.f + __expf(-g2.y));
  }
  // Owner: after CL - 1 remote partials, merge by 2^(m - max m) (MPRE: sum), v_scale / l, norm, gate.
  if (int own_rows = max(0, min(RPC, R - rank * RPC)); own_rows > 0) {
    if (threadIdx.x == 0) mbar_expect_tx(&merge_bar, (CL - 1) * own_rows * 264);
    mbar_poll(&merge_bar, 0);
    bar_named(5, 128 * NW);
  }
  if constexpr (M8) {
    int rr = tid >> 3, r = qr0 + rr, s8 = tid & 7;
    bool act = rr < RPC && r < R;
    float2 ml[CL], ov[CL][4];
    float ms = -INFINITY;
    for (int c = 0; c < CL; c++) {
      int sl = c * RPC + (act ? rr : 0), o = (s8 >> 2) & 1;
      ml[c] = pML[sl];
      auto src = (const float4*)(pO + sl * 64 + 8 * (s8 ^ (2 * (sl & 1))));
      float4 x0 = src[o], x1 = src[o ^ 1], u0 = o ? x1 : x0, u1 = o ? x0 : x1;
      ov[c][0] = {u0.x, u0.y};
      ov[c][1] = {u0.z, u0.w};
      ov[c][2] = {u1.x, u1.y};
      ov[c][3] = {u1.z, u1.w};
      ms = fmaxf(ms, ml[c].x);
    }
    float l = 0.f, a[8] = {};
    for (int c = 0; c < CL; c++) {
      float f = ex2(ml[c].x - finite(ms));
      l = fmaf(ml[c].y, f, l);
      for (int q = 0; q < 4; q++) {
        float2 v = ov[c][q];
        a[2 * q] = fmaf(v.x, f, a[2 * q]);
        a[2 * q + 1] = fmaf(v.y, f, a[2 * q + 1]);
      }
    }
    float inv = __fdividef(vsc, l), ss = 0.f;
    for (int j = 0; j < 8; j++) {
      a[j] *= inv;
      ss = fmaf(a[j], a[j], ss);
    }
    ss = quad_sum(ss);
    float rr2 = rms_inv(ss + __shfl_xor_sync(~0u, ss, 4));
    if (act) {
      for (int q = 0; q < 4; q++)
        GATED_OUT(SL_OUT(m8col(s8, q)), a[2 * q], a[2 * q + 1], rr2, BF16X2(&gate[q]));
    }
  } else if (MPRE) {
    if (int r = rank * RPC + mw; mw < RPC && r < R) {
      float2 ov[CL];
      float s0[4] = {}, s1[4] = {}, sl[4] = {};
      for (int c = 0; c < CL; c++) {
        ov[c] = *(const float2*)(pO + f32p(c * RPC + mw, 2 * lane));
        s0[c & 3] += ov[c].x;
        s1[c & 3] += ov[c].y;
        sl[c & 3] += pML[c * RPC + mw].y;
      }
      float inv = __fdividef(vsc, (sl[0] + sl[1]) + (sl[2] + sl[3]));
      float a0 = ((s0[0] + s0[1]) + (s0[2] + s0[3])) * inv, a1 = ((s1[0] + s1[1]) + (s1[2] + s1[3])) * inv;
      float rr2 = rms_inv(warp_sum(a0 * a0 + a1 * a1));
      *(bf16x2_t*)(SL_OUT(2 * lane)) = __floats2bfloat162_rn(a0 * rr2 * sg0, a1 * rr2 * sg1);
    }
  } else
#pragma unroll 1
  for (int i = 0; i < RPW; i++) {
    int rr = mw + 4 * NW * i, r = rank * RPC + rr;
    if (rr >= RPC || r >= R) break;
    float2 ml[CL], ov[CL];
    for (int c = 0; c < CL; c++) {
      ml[c] = pML[c * RPC + rr];
      ov[c] = *(const float2*)(pO + f32p(c * RPC + rr, 2 * lane));
    }
    float ms = -INFINITY, l = 0.f, a0 = 0.f, a1 = 0.f;
    for (int c = 0; c < CL; c++) ms = fmaxf(ms, ml[c].x);
    for (int c = 0; c < CL; c++) {
      float f = ex2(ml[c].x - finite(ms));
      l = fmaf(ml[c].y, f, l);
      a0 = fmaf(ov[c].x, f, a0);
      a1 = fmaf(ov[c].y, f, a1);
    }
    float inv = __fdividef(vsc, l);
    a0 *= inv;
    a1 *= inv;
    float rr2 = rms_inv(warp_sum(a0 * a0 + a1 * a1));
    bf16_t* dst = SL_OUT(2 * lane);
    u32 gi = gate[0];
#pragma unroll
    for (int q = 1; q < RPW; q++)
      if (i == q) gi = gate[q];
    bf16x2_t g2 = BF16X2(&gi);
    GATED_OUT(dst, a0, a1, rr2, g2);
  }
}

// Launches clusters of CL CTAs; false if under `need` can be active.
template <int CL, int STAGES, bool WS2 = false, bool QS = false, int NW = 1>
static bool sl1(int need, int B, cudaStream_t stream, auto... args) {
  auto kern = attn_sl1_kernel<CL, STAGES, WS2, QS, NW>;
  // Warpgroup 0's stages, Q, V and merge regions, (STAGES + 2) * 8192 per extra warpgroup, 1024 align.
  constexpr int smem0 = STAGES * 8192 + 4096 + 16384 + 5120 + CL * ((64 + CL - 1) / CL) * 264;
  constexpr int smem = 1024 + (NW > 1 ? ((smem0 + 1023) & ~1023) + (NW - 1) * (STAGES + 2) * 8192 : smem0);
  cudaLaunchAttribute a = {cudaLaunchAttributeClusterDimension};
  a.val.clusterDim = {CL, 1, 1};
  cudaLaunchConfig_t c = {dim3(B * CL, QS ? 4 : 2), dim3(WS2 ? 256 : 128 * NW), smem, stream, &a, 1};
  static int ncl = -1;
  if (ncl < 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    ncl = 0;
    cudaOccupancyMaxActiveClusters(&ncl, kern, &c);
  }
  if (need > ncl) return false;
  host::RuntimeDeviceCheck(cudaLaunchKernelEx(&c, kern, args...));
  return true;
}

struct Ptr {
  void* p;
  Ptr(const TensorView& t) : p(t.data_ptr()) {}
  template <typename T> operator T*() const { return (T*)p; }
};

// Entry: window > 0 runs attn_sl1, else attn_ws and its finish kernel.
inline void muse_spark_verify_attention_sm90(
    TensorView qkv, TensorView positions, TensorView cache_loc, TensorView cache_seqlens, TensorView page_table,
    TensorView k_cache, TensorView v_cache, TensorView k_scale, TensorView v_scale, TensorView rope_inv_freq,
    TensorView out, TensorView part_o, TensorView part_ml, TensorView accum, int64_t window, double theta,
    double scale_log2, int64_t kv_bound) {
  using namespace host;
  int Hq = 16, Hkv = 2, B = cache_seqlens.size(0), T = qkv.size(0), L = 8;
  RuntimeCheck(is_type<bf16_t>(qkv.dtype()) && qkv.stride(1) == 1 && qkv.size(1) == 36 * 64 && qkv.stride(0) == 36 * 64);
  for (auto x : {positions, cache_loc}) RuntimeCheck(is_type<int64_t>(x.dtype()) && x.size(0) == T && x.stride(0) == 1);
  RuntimeCheck(is_type<int32_t>(cache_seqlens.dtype()) && cache_seqlens.stride(0) == 1 &&
               is_type<int32_t>(page_table.dtype()) && page_table.size(0) == B && page_table.stride(1) == 1);
  for (auto c : {k_cache, v_cache})
    RuntimeCheck(c.size(1) == 2 && c.size(2) == 64 && c.stride(0) == 128 && c.stride(1) == 64 && c.stride(2) == 1 &&
                 c.size(0) == k_cache.size(0));
  RuntimeCheck(theta <= 0.0 || window > 0);
  cudaStream_t stream = LaunchKernel::resolve_device(qkv.device());
  RopeTab rt = {};
  if (theta > 0.0) std::copy_n((const float*)rope_inv_freq.data_ptr(), 32, rt.v);
  Ptr qp = qkv, pos = positions, loc = cache_loc, csl = cache_seqlens, pt = page_table, kc = k_cache, vc = v_cache;
  Ptr ks = k_scale, vs = v_scale, op = out, po = part_o, pml = part_ml, wap = accum;
  int pitch = page_table.stride(0);
  float sl2 = scale_log2, th = theta;
  if (window > 0) {
    int nclu = 2 * B, win = window;
    bool ws2 = (win + 62) / 64 <= 32;
#define SA B, stream, qp, pos, loc, kc, vc, pt, csl, ks, vs, op, L, Hq, Hkv, 1, pitch, win, th, sl2, rt
    if (!(nclu > 32 && sl1<2, 2, false, false, 3>(nclu, SA)) &&
        !(nclu <= 16 && ((nclu <= 2 && ws2 && sl1<16, 3, true, true>(2 * nclu, SA)) || (ws2 && sl1<16, 3, true>(nclu, SA)) ||
                         sl1<16, 3>(nclu, SA))))
      sl1<7, 2>(0, SA);
    return;
  }
  int sms;
  RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, qkv.device().device_id));
  int64_t width = page_table.size(1), per_req = kv_bound > 0 ? std::min(kv_bound, width) : width;
  int NC = std::clamp<int64_t>((B * per_req + 255) / 256, 1, sms);
  bool redm = B > 1;
  static const std::array wk = {attn_ws_kernel<5, false>, attn_ws_kernel<5, true>, attn_ws_kernel<2, false>,
                                attn_ws_kernel<2, true>};
  constexpr int wsm = 222208;
  static bool init = false;
  if (!init) {
    for (auto k : wk) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, wsm);
    cudaFuncSetAttribute(comb1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 118784);
    init = true;
  }
  // q8 is unused; B == 1 writes normalized partials (h16) for comb1; the K pool is at most 4 GB (o32).
  LaunchKernel(NC, 640, stream, wsm)(
      wk[2 * (B * per_req < 2048LL * NC) + redm], nullptr, kc, vc, pt, csl, ks, po, pml, B, L, Hq, Hkv, pitch,
      kv_bound > 0 ? (int)per_req : 0, 0, NC, sl2, qp, kc, vc, vs, loc, redm ? (float*)wap : nullptr, (int)!redm, 1);
  if (redm)
    LaunchKernel(2 * T, 256, stream).enable_pdl()(redm_fin_kernel, wap, qp, vs, op, B, L, Hq, Hkv, 1);
  else
    LaunchKernel(128, 256, stream, 118784).enable_pdl()(comb1_kernel, po, pml, qp, csl, vs, op, L, Hq, Hkv, 0, NC, 128);
}

}
