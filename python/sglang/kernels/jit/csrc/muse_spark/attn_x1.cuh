#pragma once

/**
 * \brief Muse Spark gated attention for a target verify step on Hopper: FP8 KV write, FA3's softmax over the paged FP8 cache,
 * output norm and gate in one kernel per layer: what MuseSpark1xAttention.gated_attention computes.
 * Precision: same input/output precision as stock's FA3 FP8 KV path on SM90 (E4M3 q, k, v, P; BF16 output), FP32
 * accumulation; reduction order differs: own key splits of 64-key tiles (FA3: 128), merged as an FP32 sum of unnormalised partials, not an LSE merge.
 *
 * Portions adapted from vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e), Apache License 2.0. The q_len 8 row
 * sum restart idea came from ZhimaoL/sglang okc/x-n72-naw via keell0renz/muse-open-kernel-challenge (Apache-2.0); the sum is now
 * FP32 on the CUDA cores.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace sglang {
namespace muse_spark_attn_x1 {

__device__ __noinline__ void spin_fail() { __trap(); }  // deadlock guard: 2^24 polls for the launch's other CTAs; the occupancy-sized grid is resident on an unshared device
#define U4_AT(p) *reinterpret_cast<uint4*>(p)
#define CU4_AT(p) *reinterpret_cast<const uint4*>(p)
#define PIN_PA for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]))
#define OWN_ROW [&](int r, int& b_, int& pair_, int& bp_, int& j_, int& hh_) { b_ = b; pair_ = pair; bp_ = bp; j_ = r >> 4; hh_ = r & 15; }
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)
template <int L, bool F>
struct Cfg {
  static_assert(L == 8, "built for the verify width 8 only (BLOCK in the Python module)");
  static constexpr int NT = 256;
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;
  static constexpr int NTX = NT + NP;
  static constexpr int MINB = 2;
  static constexpr int PREGS = 32;
  static constexpr int CREGS = (65536 / (MINB * NTX) / 8 * 8 * NTX - PREGS * NP) / NT / 8 * 8;
  static constexpr int STAGES = F ? 4 : 3;
};
constexpr int TILE = 64;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;
constexpr unsigned long long CHAIN_TREE = 0xFF7F3F1F0F070301ull;

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const long long* positions;
  const float* cos_sin;
  const unsigned long long* tree;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, nc, lgc, ld_qkv, row_bytes;
  float scale_log2;
  int coop, lp, lrb, off32;
  unsigned ns_magic;
  int pmode, pw, qv4, ng8, wave1;
};
SGL_DEVICE uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
SGL_DEVICE void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
SGL_DEVICE void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
SGL_DEVICE void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
SGL_DEVICE void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

SGL_DEVICE void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
SGL_DEVICE void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
SGL_DEVICE void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
SGL_DEVICE void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
SGL_DEVICE void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
SGL_DEVICE void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
SGL_DEVICE void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
SGL_DEVICE void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
SGL_DEVICE void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}

SGL_DEVICE float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
SGL_DEVICE uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
SGL_DEVICE uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
SGL_DEVICE uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
SGL_DEVICE void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
SGL_DEVICE void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
      : "memory");
}

SGL_DEVICE void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
SGL_DEVICE void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
SGL_DEVICE void reg_fence32(float* d) {
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(d[e]);
}
#define WG_ACC "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, " \
  "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
#define WG_ACC_REGS "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), \
  "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), \
  "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), \
  "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
SGL_DEVICE void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      WG_ACC
      "%32, %33, p, 1, 1;\n}\n"
      : WG_ACC_REGS
      : "l"(da), "l"(db), "r"(scale_d));
}
SGL_DEVICE void wgmma_pv(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      WG_ACC
      "{%32, %33, %34, %35}, %36, 1, 1, 1;\n"
      : WG_ACC_REGS
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
SGL_DEVICE int fdiv_i(int x, int d) {
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
SGL_DEVICE float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}
SGL_DEVICE void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
SGL_DEVICE void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
SGL_DEVICE int add_acq_rel(int* c, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(v) : "memory");
  return old;
}
SGL_DEVICE void spin_ge(const int* c, int n) {
  int v;
  SPIN_T0;
  for (;;) {
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
    if (v >= n) break;
    SPIN_CHECK;
    __nanosleep(64);
  }
}
typedef int ix_t;
SGL_DEVICE const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
SGL_DEVICE void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
SGL_DEVICE uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

SGL_DEVICE float f_add(float a, float b) { float d; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
SGL_DEVICE float f_sub(float a, float b) { float d; asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
SGL_DEVICE float f_mul(float a, float b) { float d; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
SGL_DEVICE float f_fma(float a, float b, float c) { float d; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c)); return d; }
SGL_DEVICE float n_add(float a, float b) { float d; asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
SGL_DEVICE float n_mul(float a, float b) { float d; asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d; }
SGL_DEVICE float n_fma(float a, float b, float c) { float d; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c)); return d; }
SGL_DEVICE float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <int ND, bool QV4>
SGL_DEVICE float tri_ss(const float* x) {
  constexpr int QV = QV4 ? 4 : 2, NLT = ND / QV, TPR = 64 / ND;
  float v[NLT];
#pragma unroll
  for (int i = 0; i < NLT; ++i) {
    const float* u = x + QV * i;
    v[i] = n_fma(u[0], u[0], n_mul(u[1], u[1]));
    if constexpr (QV4) v[i] = n_add(v[i], n_fma(u[2], u[2], n_mul(u[3], u[3])));
  }
#pragma unroll
  for (int d = TPR / 2; d >= 1; d >>= 1)
#pragma unroll
    for (int i = 0; i < NLT; ++i) v[i] = n_add(v[i], __shfl_xor_sync(0xffffffffu, v[i], d));
#pragma unroll
  for (int m = NLT / 2; m >= 1; m >>= 1)
#pragma unroll
    for (int i = 0; i < NLT; ++i)
      if (!(i & m)) { const float t = n_add(v[i], v[i ^ m]); v[i] = t; v[i ^ m] = t; }
  return v[0];
}
template <int ND>
SGL_DEVICE float tri_rstd(const float* x, bool qv4) {
  const float z = qv4 ? tri_ss<ND, true>(x) : tri_ss<ND, false>(x);
  float var, r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(var) : "f"(z), "f"(64.f));
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(n_add(var, 1e-5f)));
  return r;
}
SGL_DEVICE void rope2(float& x0, float& x1, float c, float s) {
  const float a = x0, b = x1;
  x0 = bf16r(n_fma(a, c, -n_mul(b, s)));
  x1 = bf16r(n_fma(b, c, n_mul(a, s)));
}

constexpr float P_SHIFT = 8.f;
SGL_DEVICE uint32_t p_pack(float a, float b, float c, float d, float sc, float off, float& l) {
  const float pa = ex2(f_fma(a, sc, -off)), pb = ex2(f_fma(b, sc, -off)), pc = ex2(f_fma(c, sc, -off)), pd = ex2(f_fma(d, sc, -off));
  l = f_add(l, f_add(f_add(f_add(pa, pb), pc), pd));
  return e4m3x4f(pa, pb, pc, pd);
}
SGL_DEVICE uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}

SGL_DEVICE float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
SGL_DEVICE float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
SGL_DEVICE float ng_ss(const float* y, bool ng8) {
  float a = 0.f, b = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) a = __fmaf_rn(y[e], y[e], a);
  if (ng8) {
#pragma unroll
    for (int e = 4; e < 8; ++e) a = __fmaf_rn(y[e], y[e], a);
  } else {
#pragma unroll
    for (int e = 4; e < 8; ++e) b = __fmaf_rn(y[e], y[e], b);
  }
#pragma unroll
  for (int d = 4; d >= 1; d >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, d);
    b += __shfl_xor_sync(0xffffffffu, b, d);
  }
  return __fadd_rn(__fdiv_rn(ng8 ? a : __fadd_rn(a, b), 64.f), 1e-5f);
}

SGL_DEVICE uint4 norm_gate8(const float* y, const uint4 graw, const bool ng8) {
  const float rn = rsqrtf(ng_ss(y, ng8));
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 ov;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 gt = __bfloat1622float2(g2[e]);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * sigm(gt.x), y[2 * e + 1] * rn * sigm(gt.y));
    ow[e] = *reinterpret_cast<uint32_t*>(&r2);
  }
  return ov;
}
template <int L>
SGL_DEVICE uint4 gate_at(const Params& p, int b, int j, int pair, int hh, int part) {
  return CU4_AT(p.qkv + (b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
}
template <int L>
SGL_DEVICE void gate_out(const Params& p, float* y, float l, float vscale, uint4 graw, bool st, int b, int j, int pair,
    int hh, int part) {
  const float inv = l > 0.f ? __fdividef(vscale, l) : 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) y[e] = bf16r(y[e] * inv);
  const uint4 ov = norm_gate8(y, graw, p.ng8 != 0);
  if (st) U4_AT(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
}

SGL_DEVICE uint32_t cl_mapa(uint32_t a, int r) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r));
  return d;
}
SGL_DEVICE void cl_sta4(uint32_t a, float4 x, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
      :: "r"(a), "f"(x.x), "f"(x.y), "f"(x.z), "f"(x.w), "r"(mb) : "memory");
}
SGL_DEVICE void cl_sta1(uint32_t a, float x, uint32_t mb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
      :: "r"(a), "r"(__float_as_uint(x)), "r"(mb) : "memory");
}
constexpr int CL_ROWB = 64 * 4 + 4;

template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];
  uint64_t pbar[4];
  int pgc;
  int vidx;
  alignas(128) int pidx[4][80];
  uint64_t full[8];
  uint64_t empty[8];
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  alignas(1024) uint8_t kvq[18432];
  alignas(1024) uint8_t q8s[8192];
  SGL_DEVICE __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];
  __nv_bfloat16 gst[L * 4 * 64];
  uint8_t kn[L * ROWB];
  uint8_t vn[L * ROWB];
  alignas(16) float cs[L * 32];
  alignas(16) float sn[L * 32];
  alignas(16) long long pos[L];
  float scl[4];
  long long cloc[L];
  int flag;
  int sense;
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;
  int fsl[4][2];
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};
struct ClRecv {
  float o[80 * 64];
  float l[80];
  uint64_t bar;
};
template <class SM>
SGL_DEVICE ClRecv& cl_recv(SM& S) {
  return *reinterpret_cast<ClRecv*>(reinterpret_cast<uint8_t*>(&S) + (sizeof(SM) + 15) / 16 * 16);
}

template <int L, int NT>
SGL_DEVICE void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale) {
  const int tid = threadIdx.x;
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = gate_at<L>(p, b, j, pair, hh, part);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((bp * L + j) * 16 + hh) * 64 + part * 8;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      float y[8] = {xa[u].x, xa[u].y, xa[u].z, xa[u].w, xb[u].x, xb[u].y, xb[u].z, xb[u].w};
      gate_out<L>(p, y, lc[u], vscale, graw[u], true, b, j, pair, hh, part);
    }
  }
}

template <int L, bool WS, int NT, class RowF, class SlotF, class WaitF, class NsF>
SGL_DEVICE void fin_ordered(const Params& p, float* red, const int r_lo, const int r_hi, const float vscale,
    RowF rowf, SlotF slotf, WaitF waitf, NsF nsf) {
  constexpr int NG = NT / 8;
  constexpr int SSTR = L * 16 * 64, LSTR = L * 16;
  const int tid = threadIdx.x, part = tid & 7, grp = tid >> 3;
  waitf();
  const int R = r_hi - r_lo;
  if (R <= 0) return;
  const int ns = nsf();
  int lg = 0;
  while ((4 << lg) < ns && (2 << lg) * R <= NG) ++lg;
  const int GPR = 1 << lg, ri = grp >> lg, gk = grp & (GPR - 1);
  for (int rbase = r_lo; rbase < r_hi; rbase += NG >> lg) {
    const int r = rbase + ri;
    const bool act = r < r_hi;
    int b = 0, pair = 0, bp = 0, j = 0, hh = 0;
    if (act) rowf(r, b, pair, bp, j, hh);
    const uint4 graw = (act && gk == 0) ? gate_at<L>(p, b, j, pair, hh, part) : make_uint4(0, 0, 0, 0);
    int s_lo = 0, s_hi = 0;
    if (act) slotf(bp, s_lo, s_hi);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    constexpr int RU = WS ? 5 : 8;
    for (int s0 = s_lo + gk; s0 < s_hi; s0 += RU * GPR) {
      const float* a0 = p.ws_acc + ((s0 * L + j) * 16 + hh) * 64 + part * 8;
      const float* l0 = p.ws_l + (s0 * L + j) * 16 + hh;
      float4 xa[RU], xb[RU];
      float lc[RU];
#pragma unroll
      for (int u = 0; u < RU; ++u) {
        const bool ok = s0 + u * GPR < s_hi;
        xa[u] = ok ? __ldcg(reinterpret_cast<const float4*>(a0 + u * GPR * SSTR)) : make_float4(0.f, 0.f, 0.f, 0.f);
        xb[u] = ok ? __ldcg(reinterpret_cast<const float4*>(a0 + u * GPR * SSTR) + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
        lc[u] = ok ? __ldcg(l0 + u * GPR * LSTR) : 0.f;
      }
#pragma unroll
      for (int u = 0; u < RU; ++u) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
      }
    }
#pragma unroll 1
    for (int d = 8; d <= 16 && d < (GPR << 3); d <<= 1) {
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] += __shfl_xor_sync(0xffffffffu, y[e], d);
      lsum += __shfl_xor_sync(0xffffffffu, lsum, d);
    }
    if (GPR >= 8) {
      if ((tid & 31) < 8) {
        float* rp = red + ((tid >> 5) * 8 + part) * 9;
#pragma unroll
        for (int e = 0; e < 8; ++e) rp[e] = y[e];
        rp[8] = lsum;
      }
      csync<WS, NT>();
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] = 0.f;
      lsum = 0.f;
#pragma unroll 1
      for (int k = 0; k < (GPR >> 2); ++k) {
        const float* q = red + (((ri * GPR >> 2) + k) * 8 + part) * 9;
#pragma unroll
        for (int e = 0; e < 8; ++e) y[e] += q[e];
        lsum += q[8];
      }
    }
    gate_out<L>(p, y, lsum, vscale, graw, act && gk == 0, b, j, pair, hh, part);
  }
}

SGL_DEVICE int64_t fdiv64(const int64_t a, const int64_t b) {
  int64_t q = (int64_t)((double)a / (double)b);
  if (q * b > a) --q;
  else if ((q + 1) * b <= a) ++q;
  return q;
}
constexpr int SEGK = 1200;
SGL_DEVICE void flat_range(const Params& p, const int* cum, const int r, const int G, const bool pm, int& cs, int& ce) {
  const int64_t T = (int64_t)cum[p.B] + (int64_t)(p.B - 1) * SEGK;
  int64_t a, z;
  if (pm) {
    const int nR = G >> 1, s_ = r >> 1;
    const int64_t A_ = fdiv64((int64_t)s_ * T, nR), B_ = fdiv64((int64_t)(s_ + 1) * T, nR);
    const int64_t M_ = A_ + fdiv64((B_ - A_) * p.pw, 1024);
    a = (r & 1) ? M_ : A_;
    z = (r & 1) ? B_ : M_;
  } else {
    a = fdiv64((int64_t)r * T, G);
    z = fdiv64((int64_t)(r + 1) * T, G);
  }
  auto vmap = [&](int v) -> int {
    int lo_b = 0, hi_b = p.B - 1;
    while (lo_b < hi_b) {
      const int mid = (lo_b + hi_b + 1) >> 1;
      if (cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
    }
    return min(v - lo_b * SEGK, cum[lo_b + 1]);
  };
  cs = vmap((int)a);
  ce = vmap((int)z);
}
SGL_DEVICE int flat_rank_of(const Params& p, const int* cum, const int64_t v, const int G, const bool pm) {
  const int64_t T = (int64_t)cum[p.B] + (int64_t)(p.B - 1) * SEGK;
  if (!pm) return (int)fdiv64((v + 1) * G - 1, T);
  const int nR = G >> 1;
  const int64_t s_ = fdiv64((v + 1) * nR - 1, T);
  const int64_t A_ = fdiv64(s_ * T, nR), B_ = fdiv64((s_ + 1) * T, nR);
  return (int)(2 * s_) + (A_ + fdiv64((B_ - A_) * p.pw, 1024) <= v ? 1 : 0);
}
SGL_DEVICE void flat_slots(const Params& p, const int* cum, const int b, const int G, const bool pm, int& s_lo, int& s_hi) {
  s_lo = b + flat_rank_of(p, cum, (int64_t)cum[b] + (int64_t)b * SEGK, G, pm);
  s_hi = b + flat_rank_of(p, cum, (int64_t)cum[b + 1] + (int64_t)b * SEGK - 1, G, pm) + 1;
}

template <int L, int NT, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      U4_AT(S.k + st * STAGE_BYTES + r * ROWB + sw) = CU4_AT(S.kn + (pos - seq) * ROWB + c * 16);
      U4_AT(S.v + st * STAGE_BYTES + r * ROWB + sw) = CU4_AT(S.vn + (pos - seq) * ROWB + c * 16);
    }
    fence_proxy_async();
  }
  return lo < hi;
}

template <int L, bool FLAT, int ROLE, int MODE = 0>
SGL_DEVICE bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
    const int start_, const int end_, const int seq_, const int n_keys_,
    const int copy_, const int nact_, const long long pos_ = 0) {
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
#define OPQ(x) __shfl_xor_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), nact_r = UNI(nact_);
#undef UNI
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  constexpr bool HSM = !FLAT && (MODE & 32) != 0;
  constexpr bool CLM = HSM && (MODE & 3) == 2;
  const int hsel = HSM ? (int)(blockIdx.z & 1) : 0;
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = (end - start + TILE - 1) / TILE;
  auto tp = [&](int x) { return FLAT ? start + x * TILE : start + (ntiles - 1 - x) * TILE; };

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;
    constexpr int PK = TILE / PR;
    if (ROLE == 2 && tid == 0) {
      for (int st = 0; st < STAGES; ++st) {
        mbar_init_n(&S.full[st], NP);
        mbar_init_n(&S.empty[st], NT);
      }
      mbar_fence_init();
    }
    __syncthreads();
    fence_proxy_async();
    if constexpr (ROLE == 1) {
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int cache_end = min(end, seq);
      int pg[PK];
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      constexpr int PS = 4, PD = 3;
      if (q == 0) {
        for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
        mbar_fence_init();
      }
      asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = x % PS;
          const long long e0 = (long long)b * p.max_pages + ((tp(x)) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      for (int x = 0; x < PD; ++x) fetch_pages(x);
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = x % PS;
        mbar_wait_full(&S.pbar[slot], (x / PS) & 1);
        const int fp = (tp(x)) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = tp(x) + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };

      for (int x = 0; x < ntiles; ++x) {
        const int st = x % STAGES;
        fetch_pages(x + PD);
        load_pages_t(x, pg);
        if (x >= STAGES) mbar_wait_full(&S.empty[st], ((x / STAGES) - 1) & 1);
        fence_proxy_async();
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        if (pfast && tp(x) + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = tp(x) + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
      }
      cp_wait<0>();
      __syncthreads();
      return true;
    }
  }
  if constexpr (ROLE != 1) {
  constexpr bool WGD = !FLAT && ((MODE & 12) == 8);
  const int prow = WGD ? ((tid & 127) >> 1) : (tid >> 1), phalf = tid & 1;
  static_assert(!WGD || sizeof(S.gst) >= sizeof(int) * IDX_SLOTS * TILE, "gst holds a page-index ring");
  int* const idxw = (WGD && (tid >> 7)) ? reinterpret_cast<int*>(S.gst) : S.idx;
  const int* pt_row = p.page_table + b * p.max_pages;
  const int part = tid & 7;

  const int cchunk = WGD ? (((tid >> 7) << 2) | (tid & 3)) : (tid & 7);
  const int crow0 = WGD ? ((tid & 127) >> 2) : (tid >> 3);
  constexpr int RPP = NT / 8;
  auto issue_kv = [&](int x, bool with_new) {
    if (HSM && (cchunk >> 2) != hsel) return;
    const int st = x % STAGES;
    const int* idxs = &idxw[(x % IDX_SLOTS) * TILE];
    bool generic = false;
    if (with_new && p.off32 && p.lp == 0 && tp(x) + TILE <= min(end, seq)) {
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = tp(x) + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (p.off32) {
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          U4_AT(dk) = CU4_AT(S.kn + (pos - seq) * ROWB + cchunk * 16);
          U4_AT(dv) = CU4_AT(S.vn + (pos - seq) * ROWB + cchunk * 16);
          generic = true;
        }
      } else {
        U4_AT(dk) = make_uint4(0, 0, 0, 0);
        U4_AT(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = tp(y) + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&idxw[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };

  int tidL = tid, partL = part;
  constexpr int QPASS = L * 16 / RPP;
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
  constexpr bool LATE1 = !FLAT && (MODE & 15) == 11;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  } else {
    if (p.rope && tid >= NT - L / 2) cp_async16(smem_u32(&S.pos[2 * (tid - (NT - L / 2))]), p.positions + b * L + 2 * (tid - (NT - L / 2)), 16);
  }
  cp_commit();
  if (!WS && (MODE & 8)) {
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  pdl_wait();
  if constexpr (HSM) {
    tfor<L * 8 * 8, NT>(tidL, [&](int e) {
      const int r8 = e >> 3, ch = e & 7;
      const int j = r8 >> 3, hh = hsel * 8 + (r8 & 7), rr = j * 16 + hh;
      cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
    });
  } else
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (!FLAT && M_COOP && tidL == 10)
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if constexpr (!WS) {
    if (p.rope && tid < L * 16) {
      const int hs_ = (tid >> 3) & 1, ch = tid & 7;
      cp_async16(smem_u32((hs_ ? S.sn : S.cs) + (tid >> 4) * 32 + ch * 4), p.cos_sin + pos_ * 64 + hs_ * 32 + ch * 4, 16);
    }
    cp_commit();
  }
  if (split == 0) {
    tfor<L * 16, NT>(tidL, [&](int e) {
      const __nv_bfloat16* gp = p.qkv + (b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }

  cp_wait<!WS ? 2 : 0>();
  csync<WS, NT>();
  if constexpr (WS) {
    if (p.rope && tidL < L * 16) {
      const int jj = tidL >> 4, hs_ = (tidL >> 3) & 1, ch = tidL & 7;
      cp_async16(smem_u32((hs_ ? S.sn : S.cs) + jj * 32 + ch * 4), p.cos_sin + S.pos[jj] * 64 + hs_ * 32 + ch * 4, 16);
    }
    cp_commit();
    cp_wait<0>();
  } else {
    constexpr int PRE = STAGES - 1;
#pragma unroll
    for (int k = 0; k < (LATE1 ? 1 : STAGES - 1); ++k) {
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
  }
  }

  if constexpr (!WS) {
    cp_wait<(LATE1 ? 1 : STAGES - 1)>();
    csync<WS, NT>();
  }
  csync<WS, NT>();

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float ssc = p.scale_log2 * kscale;

  if constexpr (!WS) {
    constexpr int RP4 = NT / 4;
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < (HSM ? 1 : QP4); ++ps) {
      const int rr = HSM ? (((tidL >> 2) >> 3) * 16 + hsel * 8 + ((tidL >> 2) & 7)) : ps * RP4 + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      const uint4 qa = CU4_AT(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = CU4_AT(&S.qst()[rr * 64 + q4 * 16 + 8]);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]);
        const float2 fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
      }
      const float r = tri_rstd<16>(x, p.qv4 != 0);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] = bf16r(n_mul(x[e], r));
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          rope2(x[2 * e], x[2 * e + 1], S.cs[j * 32 + i], S.sn[j * 32 + i]);
        }
      }
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      U4_AT(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
              e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#pragma unroll
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4;
    const uint4 qv = CU4_AT(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    const float r = tri_rstd<8>(x, p.qv4 != 0);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] = bf16r(n_mul(x[e], r));
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        rope2(x[2 * e], x[2 * e + 1], S.cs[j * 32 + i], S.sn[j * 32 + i]);
      }
    }
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e], x[2 * e + 1]);
    U4_AT(S.kvq + rr * 128 + partL * 16) = qw;
  }
  if constexpr (!WS) fence_proxy_async();

  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4 && (!HSM || (rr & 1) == hsel);
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? CU4_AT(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      const float r = tri_rstd<8>(x, p.qv4 != 0);
      float sc;
      if (kind == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = bf16r(n_mul(x[e], r));
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            rope2(x[2 * e], x[2 * e + 1], S.cs[jj * 32 + i], S.sn[jj * 32 + i]);
          }
        }
        sc = __fdividef(1.f, kscale);
      } else {
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          if (row != 0) {
            uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
            *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
          }
          if constexpr (!WS) {
            const int kx = FLAT ? (pos - start) >> 6 : ntiles - 1 - ((pos - start) >> 6);
            if (kx < STAGES - 1) {
              const int kr = (pos - start) & (TILE - 1), kc = hh * 4 + (partL >> 1);
              *reinterpret_cast<uint2*>((kind == 0 ? S.k : S.v) + (kx % STAGES) * STAGE_BYTES + kr * ROWB +
                  ((kc ^ (kr & 7)) << 4) + (partL & 1) * 8) = make_uint2(w0, w1);
            }
          }
        }
      }
    }
    if (!WS) fence_proxy_async();
  }
  csync<WS, NT>();

  if constexpr (LATE1) {
    if (1 < ntiles) issue_kv(1, false);
    issue_idx(STAGES);
    cp_commit();
  }

  constexpr int MT = 1;
  constexpr int NROW = 2;
  const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0);
  const int wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
  const int wgi = hk;
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  const int lo_all = !p.window ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  uint32_t qa8[2][4];
  if constexpr (WS) {
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    const uint8_t* q0 = S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128;
    const uint8_t* q1 = S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int kb = 32 * ks + 16 * hf + 4 * tig;
        *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
            qa8[ks][2 * hf];
        *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
            qa8[ks][2 * hf + 1];
      }
    fence_proxy_async();
  }
  float cr[2] = {0.f, 0.f};
  float mr[2] = {-INFINITY, -INFINITY};
  constexpr float psh = P_SHIFT;
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
  reg_fence32(&o[0][0][0]);
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
  const uint32_t vsel0 = OPQ((vw >= 4) ? 0x7531u : 0x6420u), vsel1 = OPQ((vw >= 4) ? 0x6420u : 0x7531u);
  const int vr0 = (vw >= 4) ? 1 : 0;
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = OPQ(vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4));
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = OPQ(smem_u32(S.kvq + hk * 4608) + 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4));
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  int st_c = 0;
  uint32_t ph_c = 0u;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* const vtb_c = S.kvq + hk * 4608;
  const uint64_t vdesc_c = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(vtb_c) & 0x3FFFFu) >> 4) | 0x10000u, 0);
  const int i_new = seq > start ? (seq - start) / TILE : 0;

  const unsigned am2 = (unsigned)((p.tree ? __ldg(p.tree + b) : CHAIN_TREE) >> (16 * wsub)) & 0xffffu;
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  constexpr int UNR8 = WS ? 2 : 1;
#pragma unroll (UNR8)
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      mbar_wait_full(&S.full[st_c], ph_c);
      const bool patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT>(&S, i, st_c, start, seq, end, tid);
      if (patched || i == 0) csync<WS, NT>();
    } else {
      if constexpr (WGD) {
        if (i == 0 && wgi == 1) bar_sync_n(5, 256);
      }
      cp_wait<STAGES - 2>();
      if constexpr (WGD) wgsync(wgi);
      else __syncthreads();
    }
    if constexpr (HSM) {
      if (hk != hsel) {
        if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
        issue_idx(i + 2 * STAGES - 2);
        cp_commit();
        continue;
      }
    }
    const int st = st_c;
    float s[32];
    wgmma_fence();
    const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
    const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
    const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
    const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
    wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
    wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
    wgmma_commit();
    if constexpr (!WS) {
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
      wgmma_wait<1>();
#pragma unroll
      PIN_PA;
      reg_fence32(&o[0][0][0]);
    }
    const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
      if constexpr (!FLAT) {
        stsm_x4(vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0), prmt(r2, r3, vsel1));
      } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb_c + vt_off0 + 1024 * (2 * u + g2)) = w0;
          *reinterpret_cast<uint32_t*>(vtb_c + vt_off1 + 1024 * (2 * u + g2)) = w1;
        }
      }
    }
    wgmma_wait<0>();
    reg_fence32(s);
    if constexpr (WGD) {
      if (i == 0 && wgi == 0) bar_arrive_n(5, 256);
    }
#pragma unroll
    PIN_PA;
    if constexpr (WS) mbar_arrive(&S.empty[st]);
    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = tp(i);
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
    if (!interior) {
      auto low = [](int n) { return n <= 0 ? 0ull : n >= 64 ? ~0ull : (1ull << n) - 1ull; };
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const unsigned am = (am2 >> (8 * hf)) & 255u;
        const int pj = seq + __popc(am) - 1;
        const int lo = (p.window ? max(start, pj - p.window + 1) : start) - t0, sq = seq - t0;
        const unsigned long long anc = sq >= 0 ? (sq < 64 ? (unsigned long long)am << sq : 0ull) : (sq > -8 ? am >> -sq : 0ull);
        const unsigned long long vw = (low(end - t0) & ~low(lo) & (low(sq) | anc)) >> (2 * tig);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (!((vw >> (8 * nt + e)) & 1ull)) s[4 * nt + 2 * hf + e] = -INFINITY;
      }
    }
    float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    float dlo, dhi;
    if (first) {
      mlo = quad_max(mlo); mhi = quad_max(mhi);
      mr[0] = mlo; mr[1] = mhi;
      cr[0] = f_fma(mlo, ssc, -psh); cr[1] = f_fma(mhi, ssc, -psh);
      dlo = (mlo == -INFINITY) ? 0.f : cr[0];
      dhi = (mhi == -INFINITY) ? 0.f : cr[1];
      first = false;
    } else {
      dlo = (mr[0] == -INFINITY) ? 0.f : cr[0]; dhi = (mr[1] == -INFINITY) ? 0.f : cr[1];
      if (__any_sync(0xffffffffu, (mlo > mr[0] || mhi > mr[1]))) {
        mlo = quad_max(mlo); mhi = quad_max(mhi);
        const float nlo = fmaxf(mlo, mr[0]), nhi = fmaxf(mhi, mr[1]);
        const float alo = (mr[0] == -INFINITY) ? 1.f : ex2(f_mul(f_sub(mr[0], nlo), ssc));
        const float ahi = (mr[1] == -INFINITY) ? 1.f : ex2(f_mul(f_sub(mr[1], nhi), ssc));
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[0][t][0] = f_mul(o[0][t][0], alo); o[0][t][1] = f_mul(o[0][t][1], alo);
          o[0][t][2] = f_mul(o[0][t][2], ahi); o[0][t][3] = f_mul(o[0][t][3], ahi);
        }
        lacc[0] = f_mul(lacc[0], alo); lacc[2] = f_mul(lacc[2], ahi);
        mr[0] = nlo; mr[1] = nhi;
        cr[0] = f_fma(nlo, ssc, -psh); cr[1] = f_fma(nhi, ssc, -psh);
        dlo = (nlo == -INFINITY) ? 0.f : cr[0]; dhi = (nhi == -INFINITY) ? 0.f : cr[1];
      }
    }
    auto pack_p = [&](int kk, float* lsv) {
      const float* sv = s + 16 * kk;
      pa[kk][0] = p_pack(sv[0], sv[1], sv[4], sv[5], ssc, dlo, lsv[0]);
      pa[kk][1] = p_pack(sv[2], sv[3], sv[6], sv[7], ssc, dhi, lsv[1]);
      pa[kk][2] = p_pack(sv[8], sv[9], sv[12], sv[13], ssc, dlo, lsv[0]);
      pa[kk][3] = p_pack(sv[10], sv[11], sv[14], sv[15], ssc, dhi, lsv[1]);
    };
    if constexpr (WS) {
      float lsv[2] = {lacc[0], lacc[2]};
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        for (int e = 16; e < 32 * kk; ++e) asm volatile("" : "+f"(s[e]));
        pack_p(kk, lsv);
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
        if (!kk) {
          reg_fence32(&o[0][0][0]);
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();
        wgmma_pv(&o[0][0][0], pa[kk], vdesc_c + 2 * kk);
        wgmma_commit();
      }
      lacc[0] = lsv[0]; lacc[2] = lsv[1];
    } else {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        float lsv[2] = {0.f, 0.f};
        pack_p(kk, lsv);
        lacc[0] += lsv[0]; lacc[2] += lsv[1];
        if (kk == 0) {
          fence_proxy_async();
          wgsync(wgi);
          reg_fence32(&o[0][0][0]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
        wgmma_fence();
        wgmma_pv(&o[0][0][0], pa[kk], vdesc_c + 2 * kk);
        wgmma_commit();
      }
    }
    wgmma_wait<0>();
    reg_fence32(&o[0][0][0]);
#pragma unroll
    PIN_PA;
    if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
  }
  pdl_launch_dependents();
  wgmma_wait<0>();
#pragma unroll
  PIN_PA;
  reg_fence32(&o[0][0][0]);
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = lacc[0];
  l_r[1] = lacc[2];
  // Split merge: a plain FP32 sum of partials scaled by 2^m_r (m_r < 100 by the bind-time guard; clamp 126).
  bool do_red = true;
  if constexpr (HSM) do_red = (hk == hsel);
  if constexpr (CLM) {
    const int nact = nact_r;
    const int nslot = fdiv_i(64 + nact - 1, nact);
    const int me = (int)blockIdx.x;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (do_red) {
#pragma unroll
      for (int r = 0; r < NROW; ++r) {
        const int mt = r >> 1, hf = r & 1;
        const int j = 2 * (wsub + mt) + hf;
        const int lr = j * 8 + g;
        const float lsum = quad_sum(l_r[r]);
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        const int own = fdiv_i(lr, nslot);
        const int idx = me * nslot + (lr - own * nslot);
        const uint32_t mb = cl_mapa(smem_u32(&cl_recv(S).bar), own);
        const uint32_t dst = cl_mapa(smem_u32(&cl_recv(S).o[idx * 64]), own);
        const bool odd = tig & 1;
#pragma unroll
        for (int t = 0; t < 8; t += 2) {
          const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
          const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
          const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
          const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
          cl_sta4(dst + 4 * (8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1)),
              make_float4(odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1), mb);
        }
        if (tig == 0) cl_sta1(cl_mapa(smem_u32(&cl_recv(S).l[idx]), own), lsum * f, mb);
      }
    }
    const int owned = max(0, min(nslot, 64 - me * nslot));
    const int part = tid & 7, grp = tid >> 3;
    for (int s0 = 0; s0 < owned; s0 += NT / 8) {
      const int sl = s0 + grp < owned ? s0 + grp : s0;
      const bool act = s0 + grp < owned;
      const int lr = me * nslot + sl, j = lr >> 3, hh = hsel * 8 + (lr & 7);
      const uint4 graw = gate_at<L>(p, b, j, pair, hh, part);
      if (s0 == 0) {
        mbar_wait_full(&cl_recv(S).bar, 0);
      }
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float ls = 0.f;
#pragma unroll 1
      for (int s = 0; s < nact; ++s) {
        const float4 xa = *reinterpret_cast<const float4*>(&cl_recv(S).o[(s * nslot + sl) * 64 + part * 8]);
        const float4 xb = *reinterpret_cast<const float4*>(&cl_recv(S).o[(s * nslot + sl) * 64 + part * 8 + 4]);
        y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
        y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
        ls += cl_recv(S).l[s * nslot + sl];
      }
      gate_out<L>(p, y, ls, vscale, graw, act, b, j, pair, hh, part);
    }
    return true;
  }
  if (do_red) {
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        __stcg(reinterpret_cast<float4*>(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1)),
            make_float4(odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1));
      }
    if (tig == 0) __stcg(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  // no per-thread fences: one acq_rel atomic by thread 0 after the CTA barrier releases every thread's stores
  // (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the others' for the finalize's reads
  csync<WS, NT>();
  if (FLAT && M_COOP) {
  } else if (M_COOP) {
    const int split_idx_ = (int)blockIdx.x;
    const int split_idx = HSM ? 2 * split_idx_ + hsel : split_idx_;
    int nact = nact_r;
    if constexpr (HSM) nact *= 2;
    int R = fdiv_i(L * 16 + nact - 1, nact);
    asm volatile("" : "+r"(nact), "+r"(R));
    const int fp_tp = NT - 32;
    const int fp_m = min(nact, L * 16);
    const int fp_lo = split_idx < fp_m ? fdiv_i(split_idx * (L * 16) + fp_m - 1, fp_m) : L * 16;
    const int fp_hi = split_idx < fp_m ? fdiv_i((split_idx + 1) * (L * 16) + fp_m - 1, fp_m) : L * 16;
    const int ns_act = HSM ? nact / 2 : nact;
    fin_ordered<L, WS, NT>(p, reinterpret_cast<float*>(S.kvq), fp_lo, fp_hi, vscale, OWN_ROW,
        [&](int bp_, int& s_lo, int& s_hi) { s_lo = bp_ * p.nc; s_hi = bp_ * p.nc + min(p.nc, ns_act); },
        [&]() {
          if (tid == fp_tp) {
            const int ep = S.sense;
            int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
            const int mine = end - start;
            if (add_acq_rel(c, mine) + mine == (HSM ? 2 * n_keys : n_keys)) {
              p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
              p.ws_cnt[24576 + bp] = ep + 1;
            } else {
              spin_ge(c, HSM ? 2 * n_keys : n_keys);
            }
          }
          csync<WS, NT>();
        },
        [&]() { return min(p.nc, ns_act); });
  } else {
  if (tid == 0) {
    const int mine = end - start;
    S.flag = (add_acq_rel(p.ws_cnt + bp, mine) + mine == (HSM ? 2 * n_keys : n_keys));
  }
  csync<WS, NT>();
  if (S.flag) {
  if constexpr (FLAT) {
    int s_lo = 0, s_hi = 0;
    flat_slots(p, S.cum, b, (int)gridDim.x, S.vidx >= 0, s_lo, s_hi);
    fin_ordered<L, WS, NT>(p, reinterpret_cast<float*>(S.kvq), 0, L * 16, vscale,
        OWN_ROW,
        [&](int, int& lo_, int& hi_) { lo_ = s_lo; hi_ = s_hi; }, []() {}, [&]() { return s_hi - s_lo; });
  } else if (p.nc == 1) {
    fin_nc1<L, NT>(p, b, pair, bp, vscale);
  } else {
    const int ns_act = nact_r;
    fin_ordered<L, WS, NT>(p, reinterpret_cast<float*>(S.kvq), 0, L * 16, vscale,
        OWN_ROW,
        [&](int bp_, int& s_lo, int& s_hi) { s_lo = bp_ * p.nc; s_hi = bp_ * p.nc + min(p.nc, ns_act); }, []() {},
        [&]() { return min(p.nc, ns_act); });
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  }
  }
   __syncthreads();
  }
  return true;
}

template <int L, bool WS, int NT, class SM>
SGL_DEVICE void flat_finalize(const Params& p, SM& S) {
  const int* sense_s = &S.sense;
  const int tid = threadIdx.x;
  pdl_wait();
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const int bp0 = r_lo / (L * 16);
  const float vscale = __ldg(p.v_scale);
  fin_ordered<L, WS, NT>(p, reinterpret_cast<float*>(S.kvq), r_lo, r_hi, vscale,
      [&](int r, int& b_, int& pair_, int& bp_, int& j_, int& hh_) {
        bp_ = r / (L * 16);
        const int rr = r - bp_ * (L * 16);
        j_ = rr >> 4; hh_ = rr & 15;
        b_ = (pairs == 1) ? bp_ : fdiv_i(bp_, pairs); pair_ = bp_ - b_ * pairs;
      },
      [&](int bp_, int& s_lo, int& s_hi) {
        const int k = bp_ - bp0;
        if (k < 4) { s_lo = S.fsl[k][0]; s_hi = S.fsl[k][1]; }
        else {
          const int b_ = (pairs == 1) ? bp_ : bp_ / pairs;
          flat_slots(p, S.cum, b_, G, S.vidx >= 0, s_lo, s_hi);
          s_lo += bp_ - b_; s_hi += bp_ - b_;
        }
      },
      [&]() {
        csync<WS, NT>();
        if (tid == 0) {
          cp_wait<0>();
          const int ep = *reinterpret_cast<const volatile int*>(sense_s);
          int* ac = p.ws_cnt + 30020 + (ep & 1);
          int old;
          asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
          if (old + 1 == G) {
            p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
            p.ws_cnt[30022] = ep + 1;
          } else {
            spin_ge(ac, G);
          }
        } else if (tid >= 32 && tid < 36) {
          const int bpk = bp0 + tid - 32;
          if (r_lo < r_hi && bpk <= (r_hi - 1) / (L * 16)) {
            const int bk = (pairs == 1) ? bpk : bpk / pairs;
            int s_lo, s_hi;
            flat_slots(p, S.cum, bk, G, S.vidx >= 0, s_lo, s_hi);
            S.fsl[tid - 32][0] = s_lo - bk + bpk;
            S.fsl[tid - 32][1] = s_hi - bk + bpk;
          }
        }
        csync<WS, NT>();
        if (p.pmode && tid == 0 && c < (G >> 1))
          reinterpret_cast<unsigned long long*>(p.ws_cnt + 31744)[c] = 0ull;
      },
      [&]() {
        int m = 0;
        for (int k = 0; k < 4 && r_lo < r_hi && bp0 + k <= (r_hi - 1) / (L * 16); ++k) m = max(m, S.fsl[k][1] - S.fsl[k][0]);
        return m;
      });
}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = ((MODE & 32) != 0) ? (int)(blockIdx.z >> 1) : (int)blockIdx.z;
  if (!FLAT) {
    const int split = blockIdx.x, b = blockIdx.y;
    const long long pos_r = (p.rope && threadIdx.x < L * 16) ? (long long)__ldg(p.positions + b * L + (threadIdx.x >> 4)) : 0ll;
    const int seq = __ldg(p.seq_lens + b) - L;
    {
    const int nb0 = (p.window ? max(0, seq + 1 - p.window) : 0) >> p.lgc;
    const int ntl = ((seq + L + (1 << p.lgc) - 1) >> p.lgc) - nb0;
    const int lo = nb0 << p.lgc;
    const int n_keys = seq + L - lo;
    int t1 = p.ns_magic ? (int)__umulhi((unsigned)(ntl + p.n_splits - 1), p.ns_magic) : ntl, t2 = t1, s1 = p.n_splits;
    if (p.wave1 > 0 && p.wave1 < p.n_splits) {
      s1 = p.wave1;
      const int s2 = p.n_splits - s1, w = p.pw;
      t2 = max(1, (int)(((long long)ntl * (1024 - w) + (long long)s1 * w + (long long)s2 * (1024 - w) - 1) / ((long long)s1 * w + (long long)s2 * (1024 - w))));
      t1 = max(t2, fdiv_i(max(0, ntl - s2 * t2) + s1 - 1, s1));
    }
    const int t0 = split < s1 ? split * t1 : s1 * t1 + (split - s1) * t2;
    int start = lo + (t0 << p.lgc);
    int end = min(seq + L, start + ((split < s1 ? t1 : t2) << p.lgc));
    const int nact = ntl <= s1 * t1 ? fdiv_i(ntl + t1 - 1, t1) : s1 + fdiv_i(ntl - s1 * t1 + t2 - 1, t2);

    if constexpr ((MODE & 32) != 0 && (MODE & 3) == 2) {
      if (threadIdx.x == 0) {
        const int nslot = fdiv_i(64 + nact - 1, nact);
        const int owned = max(0, min(nslot, 64 - split * nslot));
        mbar_init_n(&cl_recv(S).bar, 1);
        mbar_fence_init();
        mbar_expect_tx(&cl_recv(S).bar, (split < nact ? owned : 0) * nact * CL_ROWB);
      }
      asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
      if (start >= end) {
        asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
        return;
      }
    }
    if (start >= end) {
      return;
    }
    segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc, nact, pos_r);
    return;
    }
  }
  if (p.coop && threadIdx.x == 0) {
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
    cp_commit();
  }
  unsigned long long pm_old = 0ull;
  unsigned pm_smid = 0u, pm_nsm = 0u;
  bool pm_on = false;
  if (threadIdx.x == 0) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(pm_smid));
    asm volatile("mov.u32 %0, %%nsmid;" : "=r"(pm_nsm));
    pm_on = p.pmode != 0 && p.coop != 0 && gridDim.y == 1 && gridDim.z == 1 && gridDim.x == 2 * pm_nsm && pm_smid < pm_nsm;
    if (pm_on)
      pm_old = atomicAdd(reinterpret_cast<unsigned long long*>(p.ws_cnt + 31744) + pm_smid, (1ull << 32) | (unsigned long long)blockIdx.x);
  }

  if (threadIdx.x < 32) {
    int run = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b) - L;
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (threadIdx.x == 0) {
      int vi = -1;
      if (pm_on) {
        const unsigned rk = (unsigned)(pm_old >> 32);
        unsigned partner = (unsigned)pm_old;
        if (rk == 0) {
          unsigned long long v;
          SPIN_T0;
          for (;;) {
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(reinterpret_cast<unsigned long long*>(p.ws_cnt + 31744) + pm_smid) : "memory");
            if ((v >> 32) >= 2ull) break;
            SPIN_CHECK;
          }
          partner = (unsigned)v - blockIdx.x;
        }
        const int mem = blockIdx.x < partner ? 0 : 1;
        if (rk >= 2) spin_fail();
        vi = 2 * (int)pm_smid + mem;
      }
      S.vidx = vi;
    }
  }
  __syncthreads();
  const int c = blockIdx.x, G = gridDim.x;
  const int vi_ = S.vidx;
  const int vc = vi_ >= 0 ? vi_ : c;
  int cs, ce;
  flat_range(p, S.cum, vc, G, vi_ >= 0, cs, ce);

  if (threadIdx.x == 0) {
    int n = 0;
    if (cs < ce) { int b = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    }
    S.nseg = n;
  }
  __syncthreads();
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b) - L;
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc, 0);
      }
    }
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    if (threadIdx.x < Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, S);
    } else {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    }
  }
}

constexpr int SM_N = (int)sizeof(Smem<8, false>) + 1024, SM_F = (int)sizeof(Smem<8, true>) + 1024;
constexpr int SM_ONE = 120 * 1024;
static_assert(SM_ONE >= SM_N + (int)sizeof(ClRecv) + 16, "cluster-merge build: its shared memory and the receive area");
// MODE: &3 = split merge (1 last CTA, 3 all CTAs after a counter barrier, 2 cluster DSMEM); &8 per-warpgroup barriers,
// &15 == 11 tile 1 late; &32 one CTA per KV head.
typedef void (*KernFn)(const Params);
static const KernFn kKern[5] = {attn_kernel<8, false, 1>, attn_kernel<8, false, 11>, attn_kernel<8, false, 33>,
                                attn_kernel<8, false, 35>, attn_kernel<8, false, 34>};

struct DevState {
  bool done = false, ok = false;
  int nsm = 0, occ_f = 0;
  int occ[5] = {};
};
constexpr int kMaxDevices = 64;
static DevState g_dev[kMaxDevices];
static std::mutex g_setup_mutex;

static void attn_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) TVM_FFI_THROW(RuntimeError) << "attn_x: " << what << ": " << cudaGetErrorString(e);
}

static void cluster_attr(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, unsigned x) {
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = x;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
}
static bool setup() {
  int dev, nsm;
  attn_check(cudaGetDevice(&dev), "device");
  if (dev < 0 || dev >= kMaxDevices) return false;
  std::lock_guard<std::mutex> lock(g_setup_mutex);
  DevState& d = g_dev[dev];
  if (d.done) return d.ok;
  attn_check(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev), "sm count");
  attn_check(cudaFuncSetAttribute(kKern[4], cudaFuncAttributeNonPortableClusterSizeAllowed, 1), "cluster");
  for (int m = 0; m < 5; ++m) {
    attn_check(cudaFuncSetAttribute(kKern[m], cudaFuncAttributeMaxDynamicSharedMemorySize, m == 4 ? SM_ONE : SM_N), "smem");
    attn_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d.occ[m], kKern[m], Cfg<8, false>::NTX, SM_N), "occupancy");
  }
  attn_check(cudaFuncSetAttribute(attn_kernel<8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_F), "smem");
  attn_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d.occ_f, attn_kernel<8, true>, Cfg<8, true>::NTX, SM_F), "occupancy");
  d.nsm = nsm;
  d.ok = d.occ_f > 0 && d.occ[4] > 0;
  d.done = true;
  return d.ok;
}

constexpr int64_t kQkvWidth = (2 * 16 + 2 * 2) * 64;
constexpr int64_t kWsRows = 1 << 16;

struct TreeBegin {
  const long long* tokens; const long long* words; const long long* chain; const long long* prefix;
  long long* draft; long long* word; long long* pos; long long enable;
};
__global__ void tree_begin_kernel(TreeBegin p) {
  const int b = blockIdx.x;
  unsigned long long w = (unsigned long long)p.words[b];
  bool use = p.enable && w != CHAIN_TREE;
  for (int j = 1; j < 8; ++j) use &= p.draft[8 * b + j] == p.chain[7 * b + j - 1];
  if (!use) w = CHAIN_TREE;
  p.word[b] = (long long)w;
  for (int j = 0; j < 8; ++j) {
    p.pos[8 * b + j] = p.prefix[b] + __popcll((w >> (8 * j)) & 255ull) - 1;
    if (use && j) p.draft[8 * b + j] = p.tokens[7 * b + j - 1];
  }
}

struct TreeCommit {
  const long long* draft; const long long* word; const long long* top; const long long* prefix;
  int* accept; int* commit; long long* bonus; long long* out; long long* new_len; int* path; unsigned long long* counters;
  const long long* bufs; const long long* loc; const long long* swa; uint32_t* hidden; long long n_bufs, n_full, hidden_words;
};
__global__ void tree_commit_kernel(TreeCommit p) {
  const int b = blockIdx.x, t = threadIdx.x;
  int* path = p.path + 8 * b;
  if (t == 0) {
    const unsigned long long w = (unsigned long long)p.word[b];
    const long long* d = p.draft + 8 * b;
    const long long* top = p.top + 8 * b;
    int row = 0, n = 0, left = 0;
    for (int j = 0; j < 8; ++j) path[j] = j;
    for (;;) {
      const unsigned mine = (unsigned)(w >> (8 * row)) & 255u;
      int next = row + 1;
      while (next < 8 && !(((unsigned)(w >> (8 * next)) & 255u) == (mine | (1u << next)) && d[next] == top[row])) ++next;
      if (next == 8) break;
      left |= next != n + 1;
      path[++n] = next;
      row = next;
    }
    for (int i = 0; i < 8; ++i) p.out[8 * b + i] = i < n ? d[path[i + 1]] : i == n ? top[row] : i < 7 ? d[i + 1] : 0;
    p.accept[b] = n;
    p.commit[b] = n + 1;
    p.bonus[b] = top[row];
    p.new_len[b] = p.prefix[b] + n + 1;
    atomicAdd(p.counters, 1ull);
    atomicAdd(p.counters + 1, (unsigned long long)(w != CHAIN_TREE));
    atomicAdd(p.counters + 2, (unsigned long long)left);
    atomicAdd(p.counters + 3, (unsigned long long)(n + 1));
  }
  __syncthreads();
  const int n = p.accept[b];
  for (int i = 1; i <= n; ++i) {
    const int s = path[i];
    if (s == i) continue;
    const long long d0 = __ldg(p.loc + 8 * b + i), s0 = __ldg(p.loc + 8 * b + s);
    const long long d1 = p.swa ? __ldg(p.swa + 8 * b + i) : 0, s1 = p.swa ? __ldg(p.swa + 8 * b + s) : 0;
    for (int w = t; w < 32 * (int)p.n_bufs + (int)p.hidden_words; w += blockDim.x) {
      const int l = w >> 5, k = w - 32 * (int)p.n_bufs;
      if (k >= 0) {
        p.hidden[(long long)(8 * b + i) * p.hidden_words + k] = p.hidden[(long long)(8 * b + s) * p.hidden_words + k];
      } else {
        uint32_t* base = reinterpret_cast<uint32_t*>(__ldg(p.bufs + l));
        base[(l < p.n_full ? d0 : d1) * 32 + (w & 31)] = base[(l < p.n_full ? s0 : s1) * 32 + (w & 31)];
      }
    }
  }
}

#undef SPIN_T0
#undef SPIN_CHECK
#undef OPQ
#undef WG_ACC
#undef WG_ACC_REGS
#undef PIN_PA
#undef OWN_ROW
#undef U4_AT
#undef CU4_AT

}

inline int muse_spark_attn_x1_setup() { return muse_spark_attn_x1::setup() ? 1 : 0; }

inline int64_t muse_spark_attn_x1_clusters(int64_t splits) {
  using namespace muse_spark_attn_x1;
  if (!setup() || splits < 1 || splits > 16) return 0;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[2];
  cfg.gridDim = dim3((unsigned)splits, 1u, 2u);
  cfg.blockDim = dim3(Cfg<8, false>::NTX, 1, 1);
  cfg.dynamicSmemBytes = SM_ONE;
  cluster_attr(cfg, attr, (unsigned)splits);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, kKern[4], &cfg) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return n;
}

inline void muse_spark_attn_x1_run(tvm::ffi::TensorView qkv, tvm::ffi::TensorView cache_seqlens, tvm::ffi::TensorView cache_loc,
    tvm::ffi::TensorView k_cache, tvm::ffi::TensorView v_cache, tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView k_scale, tvm::ffi::TensorView v_scale,
    tvm::ffi::Optional<tvm::ffi::TensorView> positions, tvm::ffi::Optional<tvm::ffi::TensorView> cos_sin,
    tvm::ffi::Optional<tvm::ffi::TensorView> tree,
    tvm::ffi::TensorView out, tvm::ffi::TensorView ws_acc, tvm::ffi::TensorView ws_l,
    tvm::ffi::TensorView ws_cnt, int64_t window, int64_t n_splits, int64_t flat, int64_t nc,
    int64_t coop, int64_t pm, double scale_log2, int64_t lgc, int64_t hs, int64_t qv4, int64_t ng8,
    int64_t stream) {
  using namespace muse_spark_attn_x1;
  using namespace host;
  auto T = SymbolicSize{"num_tokens"};
  auto B = SymbolicSize{"batch"};
  auto W = SymbolicSize{"page_table_width"};
  auto NL = SymbolicSize{"cache_loc_len"};
  auto NK = SymbolicSize{"k_cache_rows"};
  auto NV = SymbolicSize{"v_cache_rows"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({T, kQkvWidth}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(qkv);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(cache_seqlens);
  TensorMatcher({NL}).with_dtype<int64_t>().with_device(device).verify(cache_loc);
  TensorMatcher({NK, 2, 64}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(k_cache);
  TensorMatcher({NV, 2, 64}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(v_cache);
  TensorMatcher({B, W}).with_dtype<int32_t>().with_device(device).verify(page_table);
  TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(k_scale).verify(v_scale);
  TensorMatcher({T, 1024}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);
  TensorMatcher({kWsRows * 64}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(ws_acc);
  TensorMatcher({kWsRows}).with_dtype<fp32_t>().with_device(device).verify(ws_l);
  TensorMatcher({kWsRows}).with_dtype<int32_t>().with_device(device).verify(ws_cnt);
  const bool rope = positions.has_value();
  RuntimeCheck(rope == cos_sin.has_value(), "attn_x1: positions and cos_sin_cache must both be given or both omitted");
  if (rope) {
    auto P = SymbolicSize{"cos_sin_rows"};
    TensorMatcher({T}).with_dtype<int64_t>().with_device(device).ensure_alignment(16).verify(positions.value());
    TensorMatcher({P, 64}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(cos_sin.value());
  }
  if (tree.has_value()) TensorMatcher({B}).with_dtype<int64_t>().with_device(device).verify(tree.value());
  RuntimeCheck(reinterpret_cast<uintptr_t>(page_table.data_ptr()) % 16 == 0, "attn_x1: page_table not 16-byte aligned");
  const int64_t nb = B.unwrap();
  RuntimeCheck(nb > 0 && T.unwrap() == 8 * nb, "attn_x1: num_tokens must be 8 x batch, got ", T.unwrap(), " for batch ", nb);
  RuntimeCheck(NL.unwrap() >= T.unwrap(), "attn_x1: cache_loc shorter than num_tokens");
  RuntimeCheck(window >= 0 && n_splits >= 1 && nc >= 1, "attn_x1: bad plan");
  RuntimeCheck(flat ? (nb + n_splits) * 128 <= kWsRows && nb <= MAXB : nb * nc * 128 <= kWsRows, "attn_x1: workspace too small for this grid");
  const int dev = device.unwrap().device_id;
  int cur = -1;
  attn_check(cudaGetDevice(&cur), "device");
  RuntimeCheck(cur == dev && dev < kMaxDevices, "attn_x1: tensors on device ", dev, ", current device ", cur);
  const DevState& ds = g_dev[dev];
  RuntimeCheck((ds.done || setup()) && ds.ok, "attn_x1: device ", dev, " can't run the kernels");
  Params p = {};
  p.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = static_cast<const int*>(cache_seqlens.data_ptr());
  p.cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr());
  p.k_cache = static_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = static_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = static_cast<const int*>(page_table.data_ptr());
  p.k_scale = static_cast<const float*>(k_scale.data_ptr());
  p.v_scale = static_cast<const float*>(v_scale.data_ptr());
  p.positions = rope ? static_cast<const long long*>(positions.value().data_ptr()) : nullptr;
  p.cos_sin = rope ? static_cast<const float*>(cos_sin.value().data_ptr()) : nullptr;
  p.tree = tree.has_value() ? static_cast<const unsigned long long*>(tree.value().data_ptr()) : nullptr;
  p.qv4 = (int)qv4;
  p.ng8 = (int)ng8;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = static_cast<float*>(ws_acc.data_ptr());
  p.ws_l = static_cast<float*>(ws_l.data_ptr());
  p.ws_cnt = static_cast<int*>(ws_cnt.data_ptr());
  p.B = (int)nb; p.Hq = 16; p.Hkv = 2; p.P = 1; p.lp = 0;
  p.max_pages = (int)W.unwrap();
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.nc = (int)nc;
  p.ns_magic = n_splits >= 2 ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  p.ld_qkv = (int)kQkvWidth; p.row_bytes = 128; p.lrb = 7;
  p.off32 = (int)(std::max(NK.unwrap(), NV.unwrap()) * 128 < (int64_t{1} << 32));
  p.scale_log2 = (float)scale_log2;
  p.lgc = (int)lgc;
  p.coop = (int)coop;
  p.pmode = (pm && flat && ds.occ_f == 2) ? 2 : 0;
  p.pw = pm ? (int)pm : 512;
  p.wave1 = (!flat && pm && nb == 1 && n_splits > ds.nsm) ? ds.nsm : 0;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute cattr[1];
  cfg.gridDim = dim3((unsigned)n_splits, flat ? 1u : (unsigned)nb, hs ? 2u : 1u);
  cfg.stream = (cudaStream_t)stream;
  const long long cta = (long long)n_splits * (flat ? 1 : nb) * (hs ? 2 : 1);
  if (flat) {
    if (p.coop && cta > (long long)ds.occ_f * ds.nsm) p.coop = 0;
    cfg.blockDim = dim3(Cfg<8, true>::NTX, 1, 1);
    cfg.dynamicSmemBytes = SM_F;
    attn_check(cudaLaunchKernelEx(&cfg, attn_kernel<8, true>, p), "flat");
    return;
  }
  const bool clm = hs && p.coop == 2 && n_splits <= 16;
  if (p.coop >= 2 && !clm) p.coop = 1;
  int m = clm ? 4 : hs ? (p.coop ? 3 : 2) : (p.coop ? 1 : 0);
  if (clm) p.coop = 0;
  if (p.coop && cta > (long long)ds.occ[m] * ds.nsm) { p.coop = 0; m = hs ? 2 : 0; }
  cfg.blockDim = dim3(Cfg<8, false>::NTX, 1, 1);
  cfg.dynamicSmemBytes = clm ? SM_ONE : SM_N;
  if (clm) cluster_attr(cfg, cattr, (unsigned)n_splits);
  attn_check(cudaLaunchKernelEx(&cfg, kKern[m], p), "per-request");
}

inline void muse_spark_attn_x1_tree(tvm::ffi::TensorView fields, int64_t commit, int64_t batch, int64_t stream) {
  using namespace muse_spark_attn_x1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)batch, 1, 1);
  cfg.blockDim = dim3(commit ? 1024 : 1, 1, 1);
  cfg.stream = (cudaStream_t)stream;
  if (commit) {
    TreeCommit p;
    std::memcpy(&p, fields.data_ptr(), sizeof p);
    attn_check(cudaLaunchKernelEx(&cfg, tree_commit_kernel, p), "tree commit");
  } else {
    TreeBegin p;
    std::memcpy(&p, fields.data_ptr(), sizeof p);
    attn_check(cudaLaunchKernelEx(&cfg, tree_begin_kernel, p), "tree begin");
  }
}

}
